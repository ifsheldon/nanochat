"""Assistant-only episode supervision for recurrent SFT."""

import copy
import json

import pytest
import torch
import torch.nn.functional as F

from nanochat.rlm import RecurrentGPT, RLMConfig
from nanochat.sft_dataloader import (
    SFTDataState, RenderedSFTUpdate, parse_episode_mix, plan_sft_epoch,
    render_sft_planned_updates, sft_mixed_episode_loader,
)
from nanochat.rlm_sft import clip_gradient_norm, eom_supervision, evaluate_sft_loss, sft_episode_loss, sft_update


TEXT = 4
CYCLES = 3


@pytest.fixture(autouse=True)
def cpu_float32(monkeypatch):
    # The reference gradients are compared at FP32 precision on every host.
    monkeypatch.setattr("nanochat.gpt.COMPUTE_DTYPE", torch.float32)
    monkeypatch.setattr("nanochat.rlm.COMPUTE_DTYPE", torch.float32)
    monkeypatch.setattr("nanochat.flash_attention.USE_FA3", False)


def small_model():
    torch.manual_seed(812)
    model = RecurrentGPT(RLMConfig(
        sequence_len=9, text_length=TEXT, memory_tokens=2,
        vocab_size=32, n_layer=2, n_head=2, n_kv_head=2,
        n_embd=32, window_pattern="L",
    ))
    model.init_weights()
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=0.05)
            block.mlp.c_proj.weight.normal_(std=0.05)
    return model


def episode():
    # Chunks start at inputs 0, 4, and 8. Row 0's assistant span covers input 8
    # only; row 1's covers inputs 4 and 8. Supervised text targets: 6 and 8.
    inputs = torch.tensor([
        [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
    ], dtype=torch.int32)
    mask = torch.tensor([
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
    ])
    shifted = torch.tensor([
        [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
    ])
    next_mask = torch.cat((mask[:, 1:], torch.zeros(2, 1, dtype=mask.dtype)), dim=1)
    targets = shifted.masked_fill(next_mask == 0, -1)
    return inputs, targets, mask


def test_eom_supervised_only_where_chunk_starts_with_assistant_token():
    _, targets, mask = episode()
    valid = eom_supervision(targets, TEXT, CYCLES)
    assert valid.tolist() == [[False, False, True], [False, True, True]]
    # The rule equals the supervision mask of each chunk's first input token.
    assert valid[:, 1:].tolist() == (mask[:, TEXT::TEXT] == 1).tolist()


def test_episode_loss_matches_manual_assistant_only_average():
    model = small_model()
    inputs, targets, _ = episode()
    loss, sums, counts = sft_episode_loss(model.forward_cycle, inputs.long(), targets, TEXT, CYCLES)
    memory = None
    manual_sum = 0.0
    manual_count = 0
    valid = eom_supervision(targets, TEXT, CYCLES)
    for cycle in range(CYCLES):
        chunk = inputs[:, cycle * TEXT:(cycle + 1) * TEXT].long()
        chunk_targets = targets[:, cycle * TEXT:(cycle + 1) * TEXT]
        output = model.forward_cycle(chunk, memory=memory, write_memory=cycle < CYCLES - 1)
        memory = output.memory
        eom_targets = chunk[:, 0].masked_fill(~valid[:, cycle], -1)
        joint = torch.cat((eom_targets[:, None], chunk_targets), dim=1)
        manual_sum = manual_sum + F.cross_entropy(
            output.logits.reshape(-1, output.logits.size(-1)), joint.reshape(-1), ignore_index=-1, reduction="sum",
        )
        manual_count += int(joint.ne(-1).sum())
        assert counts[cycle].item() == int(joint.ne(-1).sum())
    assert manual_count == 6 + 8 + 3
    assert counts.sum().item() == manual_count
    assert torch.allclose(loss, manual_sum / manual_count, atol=1e-5)
    assert torch.allclose(sums.sum(), manual_sum, atol=1e-4)


def test_update_steps_optimizer_and_reports_progress():
    model = small_model()
    inputs, targets, _ = episode()
    state = {"consumed": 0}

    def loader():
        while True:
            state["consumed"] += 2
            yield inputs.clone(), targets.clone(), dict(state)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    metrics, data_state = sft_update(
        model, model.forward_cycle, optimizer, loader(), 0,
        episode_mix=parse_episode_mix('3x2:2'), loss_config=configured_loss('microbatch', cycles=(3,)),
    )
    assert data_state == {"consumed": 4}
    assert metrics["completed_updates"] == 1
    assert metrics["supervised_targets"] == 2 * 17
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert any(not torch.equal(old, new) for old, new in zip(before, model.parameters()))
    assert all(parameter.grad is None for parameter in model.parameters())


def test_evaluation_averages_over_all_supervised_targets():
    model = small_model()
    inputs, targets, _ = episode()
    loader = iter([(inputs, targets, None)] * 3)
    value = evaluate_sft_loss(model.forward_cycle, loader, 3, TEXT)
    loss, _, _ = sft_episode_loss(model.forward_cycle, inputs.long(), targets, TEXT, CYCLES)
    assert abs(value - loss.item()) < 1e-5


def mixed_batches():
    """Three batches with 7, 18, and 6 supervised predictions, including EOM."""
    short_inputs = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [0, 8, 9, 10, 11, 12, 13, 14]], dtype=torch.int32)
    sparse_targets = torch.tensor([[-1, -1, -1, 4, 5, 6, 7, 8], [-1, -1, -1, -1, -1, -1, -1, 15]])
    dense_targets = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [8, 9, 10, 11, 12, 13, 14, 15]])
    long_inputs = torch.arange(12, dtype=torch.int32)[None, :]
    long_targets = torch.tensor([[-1, -1, -1, -1, -1, -1, -1, 8, 9, 10, 11, 12]])
    return [(short_inputs, sparse_targets, 'first'), (short_inputs, dense_targets, 'second'), (long_inputs, long_targets, 'last')]


def manual_target_sums(model, batches):
    """Independent cross-entropy reduction over text and eligible boundary labels."""
    sums = []
    for inputs, targets, _ in batches:
        total = torch.zeros(())
        memory = None
        cycles = inputs.size(1) // TEXT
        for cycle in range(cycles):
            start, stop = cycle * TEXT, (cycle + 1) * TEXT
            chunk = inputs[:, start:stop].long()
            result = model.forward_cycle(chunk, memory=memory, write_memory=cycle < cycles - 1)
            memory = result.memory
            boundary = chunk[:, :1].clone()
            if cycle == 0:
                boundary.fill_(-1)
            else:
                boundary[targets[:, start - 1] == -1] = -1
            labels = torch.cat((boundary, targets[:, start:stop]), dim=1)
            total = total + F.cross_entropy(result.logits.flatten(0, 1), labels.flatten(), ignore_index=-1, reduction='sum')
        sums.append(total)
    return sums


def configured_loss(mode, weights=None, cycles=(2, 3)):
    from nanochat.sft_training import SFTLossConfig
    return SFTLossConfig.parse(mode, weights, cycles)


@pytest.mark.parametrize('mode', ['global-token', 'group-token', 'microbatch'])
def test_mixed_update_gradient_and_metrics_match_the_selected_objective(mode):
    actual = small_model()
    reference = copy.deepcopy(actual)
    batches = mixed_batches()
    sums = manual_target_sums(reference, batches)
    expected_token_loss = sum(sums) / 31
    if mode == 'global-token':
        objective = expected_token_loss
    elif mode == 'microbatch':
        objective = (sums[0] / 7 + sums[1] / 18 + sums[2] / 6) / 3
    else:
        objective = 0.4 * (sums[0] + sums[1]) / 25 + 0.6 * sums[2] / 6
    expected_group_losses = [(sums[0] + sums[1]) / 25, sums[2] / 6]
    ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.05)
    objective.backward()
    ref_optimizer.step()
    optimizer = torch.optim.SGD(actual.parameters(), lr=0.05)
    metrics, state = sft_update(
        actual, actual.forward_cycle, optimizer, iter(batches), 9,
        episode_mix=parse_episode_mix('2x2:2,3x1:1'),
        loss_config=configured_loss(mode, '2:0.4,3:0.6' if mode == 'group-token' else None),
    )
    for parameter, expected in zip(actual.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter, expected, atol=1e-6, rtol=1e-5)
    assert state == 'last'
    assert metrics['completed_updates'] == 10
    assert metrics['loss'] == pytest.approx(objective.item(), abs=1e-6)
    assert metrics['token_loss'] == pytest.approx(expected_token_loss.item(), abs=1e-6)
    if mode == 'global-token':
        assert metrics['loss'] == pytest.approx(metrics['token_loss'], abs=1e-6)
    assert metrics['supervised_targets'] == 31
    assert metrics['episode_groups']['2']['supervised_targets'] == 25
    assert metrics['episode_groups']['3']['supervised_targets'] == 6
    for cycles, expected_loss in zip((2, 3), expected_group_losses):
        assert metrics['episode_groups'][str(cycles)]['loss'] == pytest.approx(expected_loss.item(), abs=1e-6)
        assert len(metrics['episode_groups'][str(cycles)]['cycle_losses']) == cycles
    assert all(parameter.grad is None for parameter in actual.parameters())


@pytest.mark.parametrize('mode,unchanged', [('microbatch', False), ('group-token', True), ('global-token', True)])
def test_repartitioning_microbatches_preserves_token_normalized_objectives(mode, unchanged):
    whole = small_model()
    split = copy.deepcopy(whole)
    batches = mixed_batches()
    split_batches = [(x[i:i+1], y[i:i+1], state) for x, y, state in batches[:2] for i in range(2)] + batches[2:]
    config = configured_loss(mode, '2:0.4,3:0.6' if mode == 'group-token' else None)
    metrics = []
    for model, data, mix in [(whole, batches, '2x2:2,3x1:1'), (split, split_batches, '2x1:4,3x1:1')]:
        result, _ = sft_update(model, model.forward_cycle, torch.optim.SGD(model.parameters(), lr=0.05),
                               iter(data), 0, episode_mix=parse_episode_mix(mix), loss_config=config)
        metrics.append(result)
    if unchanged:
        for parameter, expected in zip(split.parameters(), whole.parameters()):
            torch.testing.assert_close(parameter, expected, atol=1e-6, rtol=1e-5)
        assert metrics[0]['loss'] == pytest.approx(metrics[1]['loss'], abs=1e-6)
    else:
        assert any(not torch.allclose(a, b, atol=1e-6, rtol=1e-5) for a, b in zip(split.parameters(), whole.parameters()))
        assert abs(metrics[0]['loss'] - metrics[1]['loss']) > 1e-5


def test_mixed_evaluation_uses_all_targets_independently_of_microbatch_partition():
    model = small_model()
    batches = mixed_batches()
    with torch.no_grad():
        expected = sum(manual_target_sums(model, batches)).item() / 31
    actual = evaluate_sft_loss(model.forward_cycle, iter(batches), 3, TEXT)
    assert actual == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize('invalid', ['pattern', 'zero-targets'])
def test_invalid_update_fails_before_forward_or_optimizer_step(invalid):
    batches = mixed_batches()
    if invalid == 'pattern':
        batches[2] = batches[0]
        error = 'episode mix'
    else:
        x, y, state = batches[-1]
        batches[-1] = (x, torch.full_like(y, -1), state)
        error = 'supervised targets'
    model = small_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    def forbidden_forward(*args, **kwargs):
        pytest.fail('Invalid update reached the model')
    with pytest.raises(ValueError, match=error):
        sft_update(model, forbidden_forward, optimizer, iter(batches), 0,
                   episode_mix=parse_episode_mix('2x2:2,3x1:1'), loss_config=configured_loss('microbatch'))


def test_update_rejects_single_cycle_only_and_duplicate_cycle_mixes():
    from nanochat.sft_dataloader import EpisodeShape

    model = small_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

    def forbidden_forward(*args, **kwargs):
        pytest.fail('Invalid episode mix reached the model')

    with pytest.raises(ValueError, match='multi-cycle'):
        sft_update(model, forbidden_forward, optimizer, iter([]), 0,
                   episode_mix=(EpisodeShape(1, 2, 1),), loss_config=configured_loss('global-token', cycles=(1,)))
    with pytest.raises(ValueError, match='distinct'):
        sft_update(model, forbidden_forward, optimizer, iter([]), 0,
                   episode_mix=(EpisodeShape(2, 2, 1), EpisodeShape(2, 1, 1)),
                   loss_config=configured_loss('global-token', cycles=(2,)))


def test_update_rejects_nonfinite_state_after_optimizer_step():
    model = small_model()
    batches = mixed_batches()

    class CorruptingOptimizer(torch.optim.SGD):
        def step(self, closure=None):
            result = super().step(closure)
            with torch.no_grad():
                model.summary_embedding.fill_(float('nan'))
            return result

    optimizer = CorruptingOptimizer(model.parameters(), lr=0.05)
    with pytest.raises(FloatingPointError, match='Non-finite model or optimizer state'):
        sft_update(model, model.forward_cycle, optimizer, iter(batches), 0,
                   episode_mix=parse_episode_mix('2x2:2,3x1:1'), loss_config=configured_loss('global-token'))


def test_bos_padded_tail_row_contributes_zero_loss_and_zero_targets():
    actual = small_model()
    reference = copy.deepcopy(actual)
    inputs, targets, _ = episode()
    # Pad row 1 with masked BOS (all -1 targets).
    bos_row_inputs = torch.zeros((1, CYCLES * TEXT), dtype=torch.int32)
    bos_row_targets = torch.full((1, CYCLES * TEXT), -1, dtype=torch.int64)
    padded_inputs = torch.cat((inputs[:1], bos_row_inputs), dim=0)
    padded_targets = torch.cat((targets[:1], bos_row_targets), dim=0)

    ref_upd = RenderedSFTUpdate(
        batches=((inputs[:1], targets[:1]),),
        data_state=SFTDataState(consumed=1, epoch=1),
        allocated_text_positions=CYCLES * TEXT,
        non_padding_text_positions=CYCLES * TEXT,
    )
    pad_upd = RenderedSFTUpdate(
        batches=((padded_inputs, padded_targets),),
        data_state=SFTDataState(consumed=1, epoch=1),
        allocated_text_positions=2 * CYCLES * TEXT,
        non_padding_text_positions=CYCLES * TEXT,
    )
    mix_ref = parse_episode_mix("3x1:1")
    mix_pad = parse_episode_mix("3x2:1")
    # Use a 2-shape mix so max(cycles) >= 2 and test global-token equivalence.
    loss_cfg = configured_loss("global-token", cycles=(3,))
    # Wrap via 2c+3c mix where 2c is absent to test both global-token and group-token renormalization!
    for mode in ("global-token", "group-token"):
        m1, m2 = copy.deepcopy(actual), copy.deepcopy(actual)
        cfg = configured_loss(mode, "2:0.3,3:0.7" if mode == "group-token" else None, cycles=(2, 3))
        mix2 = parse_episode_mix("2x1:1,3x1:1")
        mix2_pad = parse_episode_mix("2x1:1,3x2:1")
        res1, _ = sft_update(m1, m1.forward_cycle, torch.optim.SGD(m1.parameters(), lr=0.05), None, 0,
                             episode_mix=mix2, loss_config=cfg, planned_update=ref_upd)
        res2, _ = sft_update(m2, m2.forward_cycle, torch.optim.SGD(m2.parameters(), lr=0.05), None, 0,
                             episode_mix=mix2_pad, loss_config=cfg, planned_update=pad_upd)
        assert res1["loss"] == pytest.approx(res2["loss"], abs=1e-6)
        assert res1["supervised_targets"] == res2["supervised_targets"]
        assert res2["episode_groups"]["2"] == {
            "loss": None, "supervised_targets": 0,
            "cycle_losses": [None, None], "cycle_supervised_targets": [0, 0],
        }
        json.dumps(res2, allow_nan=False)
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            torch.testing.assert_close(p1, p2, atol=1e-6, rtol=1e-5)


def test_single_cycle_only_update_preserves_summary_embedding_and_next_update_trains_it():
    class Tok:
        def get_bos_token_id(self):
            return 0

        def render_conversation(self, conv, max_tokens=None):
            return conv[0][:max_tokens], conv[1][:max_tokens]

    def conv(length, start=1):
        return [0, *range(start, start + length - 1)], [0, *([1] * (length - 1))]

    # 11x1c, 1x2c, 1x3c on 1x3:2,2x1:1,3x1:1 (B=11 chunks) -> update 0 is 1c-only, update 1 has 1c, 2c, 3c.
    dataset = [
        *[conv(5, start=1 + i) for i in range(11)],
        conv(9, start=10),
        conv(13, start=20),
    ]
    mix = parse_episode_mix("1x3:2,2x1:1,3x1:1")
    loss_cfg = configured_loss("group-token", "1:0.2,2:0.3,3:0.5", cycles=(1, 2, 3))
    plan = plan_sft_epoch(dataset, Tok(), TEXT, mix, 11 * TEXT, loss_config=loss_cfg)
    assert plan.active_updates == 2
    assert all(mb.cycles == 1 for mb in plan.updates[0].microbatches)
    assert any(mb.cycles > 1 for mb in plan.updates[1].microbatches)

    model = small_model()
    optimizer = model.setup_optimizer(embedding_lr=0.1, unembedding_lr=0.01, matrix_lr=0.01, scalar_lr=0.1, weight_decay=0.0)
    # Prime Adam state with one multi-cycle step first so moments/step count exist and are non-zero.
    prime_batches = mixed_batches()
    sft_update(model, model.forward_cycle, optimizer, iter(prime_batches), 0,
               episode_mix=parse_episode_mix("2x2:2,3x1:1"), loss_config=configured_loss("global-token"))

    summary_before = model.summary_embedding.detach().clone()
    summary_state_before = {
        k: v.clone() if isinstance(v, torch.Tensor) else v
        for k, v in optimizer.state[model.summary_embedding].items()
    }
    updates = render_sft_planned_updates(plan, dataset, Tok(), torch.device("cpu"))
    upd0 = next(updates)
    metrics0, _ = sft_update(model, model.forward_cycle, optimizer, None, 1,
                             episode_mix=mix, loss_config=loss_cfg, planned_update=upd0)
    assert model.summary_embedding.requires_grad is True
    torch.testing.assert_close(model.summary_embedding, summary_before)
    for k, before_val in summary_state_before.items():
        after_val = optimizer.state[model.summary_embedding][k]
        if isinstance(before_val, torch.Tensor):
            torch.testing.assert_close(after_val, before_val)
        else:
            assert after_val == before_val
    assert metrics0["episode_groups"]["2"]["loss"] is None
    assert metrics0["episode_groups"]["3"]["loss"] is None
    json.dumps(metrics0, allow_nan=False)

    upd1 = next(updates)
    sft_update(model, model.forward_cycle, optimizer, None, 2,
               episode_mix=mix, loss_config=loss_cfg, planned_update=upd1)
    assert not torch.equal(model.summary_embedding, summary_before)


def test_masked_cycle_and_measured_zero_loss_reporting_and_reconstruction():
    model = small_model()
    reference = copy.deepcopy(model)
    # 3 cycles of width 4: cycle 0 fully masked, cycle 1 supervised (EOM=False, text=4),
    # cycle 2 supervised including EOM readout (targets[7] != -1) with measured zero loss.
    inputs = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]], dtype=torch.int32)
    targets = torch.tensor([[-1, -1, -1, -1, 5, 6, 7, 8, 9, 10, 11, 12]], dtype=torch.int64)

    class ZeroCycle2Wrapper:
        def __init__(self, inner):
            self.inner = inner

        def __call__(self, text_ids, memory=None, targets=None, loss_reduction="none", *, write_memory=True):
            out = self.inner(text_ids, memory=memory, targets=targets, loss_reduction=loss_reduction, write_memory=write_memory)
            if not write_memory:  # final cycle (cycle 2) -> exact 0.0 measured loss
                out = copy.copy(out)
                out.loss = torch.zeros_like(out.loss)
            return out

    upd = RenderedSFTUpdate(
        batches=((inputs, targets),),
        data_state=SFTDataState(consumed=1, epoch=1),
        allocated_text_positions=12,
        non_padding_text_positions=12,
    )
    mix = parse_episode_mix("3x1:1,2x1:1")
    loss_cfg = configured_loss("global-token", cycles=(2, 3))
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    metrics, _ = sft_update(model, ZeroCycle2Wrapper(model.forward_cycle), opt, None, 0,
                            episode_mix=mix, loss_config=loss_cfg, planned_update=upd)
    group3 = metrics["episode_groups"]["3"]
    assert group3["cycle_supervised_targets"] == [0, 4, 5]  # cycle 2 includes EOM + 4 text targets
    assert group3["cycle_losses"][0] is None
    assert group3["cycle_losses"][1] > 0.0
    assert group3["cycle_losses"][2] == 0.0
    reconstructed = sum(
        loss * count for loss, count in zip(group3["cycle_losses"], group3["cycle_supervised_targets"]) if count > 0
    ) / group3["supervised_targets"]
    assert reconstructed == pytest.approx(group3["loss"], abs=1e-6)
    json.dumps(metrics, allow_nan=False)

    # Compare optimizer update against manual objective over the same masked/zero-loss cycles.
    ref_opt = torch.optim.SGD(reference.parameters(), lr=0.05)
    loss, _, _ = sft_episode_loss(ZeroCycle2Wrapper(reference.forward_cycle), inputs.long(), targets, TEXT, 3)
    loss.backward()
    ref_opt.step()
    for p, p_ref in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(p, p_ref, atol=1e-6, rtol=1e-5)


def test_sft_episode_loss_and_evaluate_sft_loss_guard_zero_targets_nonfinite_and_shortfall():
    model = small_model()
    inputs, targets, _ = episode()
    all_masked = torch.full_like(targets, -1)
    with pytest.raises(ValueError, match="no supervised targets"):
        sft_episode_loss(model.forward_cycle, inputs.long(), all_masked, TEXT, CYCLES)

    # One masked cycle within a supervised microbatch is valid.
    partial_masked = targets.clone()
    partial_masked[:, :TEXT] = -1
    loss, _, counts = sft_episode_loss(model.forward_cycle, inputs.long(), partial_masked, TEXT, CYCLES)
    assert counts[0].item() == 0 and torch.isfinite(loss)

    with pytest.raises(ValueError, match="no supervised targets"):
        evaluate_sft_loss(model.forward_cycle, iter([(inputs, all_masked, None)]), 1, TEXT)

    def nonfinite_forward(text_ids, memory=None, targets=None, loss_reduction="none", *, write_memory=True):
        out = model.forward_cycle(text_ids, memory=memory, targets=targets, loss_reduction=loss_reduction, write_memory=write_memory)
        out = copy.copy(out)
        out.loss = torch.full_like(out.loss, float("nan"))
        return out

    with pytest.raises(FloatingPointError, match="eval batch 1 of 2"):
        evaluate_sft_loss(nonfinite_forward, iter([(inputs, targets, None)] * 2), 2, TEXT)

    # Undersized non-wrapping validation loader reports shortfall instead of wrapping.
    class Tok:
        def get_bos_token_id(self):
            return 0

        def render_conversation(self, conv, max_tokens=None):
            return conv[0][:max_tokens], conv[1][:max_tokens]

    val_ds = [([0, 1, 2, 3, 4], [0, 1, 1, 1, 1]), ([0, 1, 2, 3, 4, 5, 6, 7, 8], [0, *([1] * 8)])]
    val_loader = sft_mixed_episode_loader(
        val_ds, Tok(), TEXT, parse_episode_mix("1x1:1,2x1:1"), torch.device("cpu"), allow_wrap=False,
    )
    with pytest.raises(ValueError, match="shortfall: 2"):
        evaluate_sft_loss(model.forward_cycle, val_loader, 4, TEXT)


def test_gradient_norm_is_reported_and_capped_before_the_optimizer_step():
    inputs, targets, _ = episode()

    def run(max_grad_norm):
        model = small_model()

        def loader():
            while True:
                yield inputs.clone(), targets.clone(), {}

        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        before = [parameter.detach().clone() for parameter in model.parameters()]
        metrics, _ = sft_update(
            model, model.forward_cycle, optimizer, loader(), 0,
            episode_mix=parse_episode_mix('3x2:2'), loss_config=configured_loss('microbatch', cycles=(3,)),
            max_grad_norm=max_grad_norm,
        )
        # With plain SGD at lr 1 the parameter change is the gradient that was applied.
        applied = torch.sqrt(sum((new.detach() - old).pow(2).sum() for old, new in zip(before, model.parameters())))
        return metrics["grad_norm"], applied.item()

    norm, applied = run(None)
    assert norm > 0 and applied == pytest.approx(norm, rel=1e-4)

    capped_norm, capped_applied = run(norm / 4)
    assert capped_norm == pytest.approx(norm, rel=1e-6)  # reported before clipping
    assert capped_applied == pytest.approx(norm / 4, rel=1e-4)

    loose_norm, loose_applied = run(norm * 4)
    assert loose_applied == pytest.approx(applied, rel=1e-6)  # a cap above the norm changes nothing


def test_gradient_norm_survives_values_whose_squares_overflow_float32():
    model = torch.nn.Linear(2, 1, bias=False)
    model.weight.grad = torch.tensor([[3e30, 4e30]])
    assert clip_gradient_norm(model, max_norm=1.0) == pytest.approx(5e30, rel=1e-6)
    assert torch.allclose(model.weight.grad, torch.tensor([[0.6, 0.8]]))

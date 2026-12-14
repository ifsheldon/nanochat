"""Regression tests for SFT packing, supervision masks, and dataset progress."""

import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from nanochat.sft_dataloader import (
    EpisodeShape, episode_mix_chunks, parse_episode_mix, plan_sft_epoch,
    render_sft_planned_updates, sft_data_loader_bos_bestfit, sft_mixed_episode_loader,
)
from nanochat.sft_training import SFTLossConfig


class TokenizedConversations:
    """Use explicit tokens to make packing choices and loss boundaries observable."""

    def get_bos_token_id(self):
        return 0

    def render_conversation(self, conversation, max_tokens=2048):
        ids, mask = conversation
        return ids[:max_tokens], mask[:max_tokens]


def conversation(length, start=1):
    ids = [0, *range(start, start + length - 1)]
    return ids, [0, *([1] * (length - 1))]


def loader(dataset, **kwargs):
    options = dict(batch_size=1, sequence_len=7, device=torch.device("cpu"), buffer_size=len(dataset))
    options.update(kwargs)
    return sft_data_loader_bos_bestfit(dataset, TokenizedConversations(), **options)


def test_natural_fit_precedes_truncated_conversation():
    long = conversation(12, start=20)
    short = conversation(7)
    x, y, _ = next(loader([long, short]))
    assert x[0].tolist() == short[0]
    assert y[0].tolist() == [*short[0][1:], -1]


def test_partial_row_is_padded_instead_of_truncating_another_conversation():
    short = conversation(5)
    long = conversation(12, start=20)
    x, y, state = next(loader([short, long]))
    assert x[0].tolist() == [*short[0], 0, 0]
    assert y[0].tolist() == [*short[0][1:], -1, -1, -1]
    assert state.consumed == 1


def test_empty_row_truncates_the_shortest_oversized_conversation():
    longer = conversation(12, start=20)
    shorter = conversation(10)
    x, y, state = next(loader([longer, shorter]))
    assert x[0].tolist() == shorter[0][:7]
    assert y[0].tolist() == shorter[0][1:8]
    assert state.consumed == 1


def test_packed_conversations_preserve_assistant_masks_and_bos_boundaries():
    doc = ([0, 1, 2, 3], [0, 0, 1, 1])
    x, y, state = next(loader([doc]))
    assert x[0].tolist() == [0, 1, 2, 3, 0, 1, 2]
    assert y[0].tolist() == [-1, 2, 3, -1, -1, 2, 3]
    assert state.consumed == 2


def test_unusable_prefixes_are_excluded_and_counted_as_consumed():
    masked = ([0, 1, 2], [0, 0, 0])
    bos_only = ([0, 1, 2], [1, 0, 0])
    late_reply = (list(range(10)), [0] * 8 + [1, 1])
    usable = conversation(8, start=20)
    x, y, state = next(loader([masked, bos_only, late_reply, usable], buffer_size=1))
    assert x[0].tolist() == usable[0][:-1]
    assert y[0].tolist() == usable[0][1:]
    assert state.consumed == 4


def test_skipped_conversations_count_toward_distributed_progress():
    masked = ([0, 1, 2], [0, 0, 0])
    selected = conversation(8, start=20)
    dataset = [conversation(8), masked, conversation(8), selected, conversation(8), masked]
    x, _, state = next(loader(dataset, rank=1, world_size=2, buffer_size=1))
    assert x[0].tolist() == selected[0][:-1]
    assert state.consumed == 5


@pytest.mark.parametrize("world_size,rank", [(1, 0), (2, 1)])
def test_no_usable_targets_on_rank_raises_instead_of_looping(world_size, rank):
    masked = ([0, 1, 2], [0, 0, 0])
    dataset = [masked, masked] if world_size == 1 else [conversation(8), masked, conversation(8), masked]
    with pytest.raises(ValueError, match=f"SFT rank {rank} has no supervised targets"):
        next(loader(dataset, rank=rank, world_size=world_size))


def test_large_context_preserves_conversations_beyond_2048_tokens():
    doc = conversation(3000)
    x, y, _ = next(loader([doc], sequence_len=4096))
    assert x[0, :3000].tolist() == doc[0]
    assert y[0, :2999].tolist() == doc[0][1:]
    assert (y[0, 2999:] == -1).all()


def test_oversized_buffer_keeps_producing_finite_training_loss():
    batches = loader([conversation(10), conversation(12, start=20)], batch_size=3)
    for _ in range(8):
        _, targets, _ = next(batches)
        assert (targets != -1).any(dim=1).all()
        logits = torch.zeros(*targets.shape, 64)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-1)
        assert loss.isfinite()


def mixed_loader(dataset, episode_mix, **kwargs):
    options = dict(text_length=4, device=torch.device("cpu"), buffer_size=len(dataset))
    options.update(kwargs)
    return sft_mixed_episode_loader(dataset, TokenizedConversations(), episode_mix=parse_episode_mix(episode_mix), **options)


def test_episode_mix_parses_shapes_shortest_first():
    mix = parse_episode_mix("24x1:2, 4x8:29,12x2:2")
    assert mix == (EpisodeShape(4, 8, 29), EpisodeShape(12, 2, 2), EpisodeShape(24, 1, 2))
    assert episode_mix_chunks(mix) == 1024


@pytest.mark.parametrize("text", ["", "4x8", "4x8:0", "0x8:1", "4x8:1,4x2:1", "4x8:1;12x2:1"])
def test_invalid_episode_mix_is_rejected(text):
    with pytest.raises(ValueError):
        parse_episode_mix(text)


def test_single_length_mix_matches_original_packer_when_every_conversation_fits():
    dataset = [conversation(length, start=10 * index) for index, length in enumerate([3, 9, 5, 2, 7, 4, 6, 8], start=1)]
    original = sft_data_loader_bos_bestfit(dataset, TokenizedConversations(), 2, 8, torch.device("cpu"), buffer_size=4)
    mixed = mixed_loader(dataset, "2x2:1", buffer_size=4)
    for _ in range(6):
        x, y, state = next(original)
        mixed_x, mixed_y, mixed_state = next(mixed)
        assert torch.equal(x, mixed_x) and torch.equal(y, mixed_y)
        assert state == mixed_state


def test_long_conversation_opens_a_longer_episode_and_short_ones_fill_it():
    short, long, other = conversation(5), conversation(12, start=20), conversation(4, start=40)
    batches = mixed_loader([short, long, other], "2x1:1,4x1:1")
    x, y, _ = next(batches)
    assert x.shape == (1, 8)
    assert x[0].tolist() == [*short[0], *other[0]][:8]
    x, y, _ = next(batches)
    assert x.shape == (1, 16)
    assert x[0].tolist() == [*long[0], *short[0]][:16]
    assert y[0].tolist() == [*long[0][1:], -1, *short[0][1:]]


def test_long_conversations_never_displace_short_ones_from_the_buffer():
    long = [conversation(12, start=20 + index) for index in range(6)]
    dataset = [conversation(5), *long, conversation(4, start=40)]
    batches = mixed_loader(dataset, "2x1:3,4x1:1", buffer_size=2)
    for index in range(12):
        x, y, _ = next(batches)
        if index % 4 != 2:
            assert x.shape == (1, 8)
            assert (x[0] == 0).sum() == 2 and not ((x[0] >= 20) & (x[0] < 40)).any()
            assert (y[0] != -1).sum() == 7
        else:
            assert x.shape == (1, 16) and x[0, 1] >= 20


def test_longer_episode_without_a_waiting_long_conversation_uses_short_ones():
    dataset = [conversation(5), conversation(4, start=40)]
    batches = mixed_loader(dataset, "4x1:1,2x1:1")
    x, _, _ = next(batches)
    assert x.shape == (1, 8)
    x, y, _ = next(batches)
    assert x.shape == (1, 16)
    assert x[0].tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 40, 41, 42, 0, 0]
    assert (y[0] != -1).sum() == 11


def test_conversation_beyond_the_longest_episode_is_truncated_or_skipped():
    late_reply = (list(range(100, 130)), [0] * 20 + [1] * 10)
    early_reply = conversation(30, start=50)
    x, y, state = next(mixed_loader([late_reply, early_reply], "4x1:1", buffer_size=1))
    assert x[0].tolist() == early_reply[0][:16]
    assert y[0].tolist() == early_reply[0][1:17]
    assert state.consumed == 2


def test_mix_without_any_fitting_conversation_raises_instead_of_looping():
    with pytest.raises(ValueError, match="no conversation that fits a 2-cycle episode"):
        next(mixed_loader([conversation(12)], "2x1:1,4x1:1"))


def test_mixed_loader_refill_makes_at_most_one_pass_when_short_is_scarce():
    short = conversation(9)
    longs = [conversation(12, start=20 * (index + 1)) for index in range(9)]
    batches = mixed_loader([short, *longs], "2x1:1,4x1:1", buffer_size=100)
    x, _, state = next(batches)
    assert x.shape == (1, 8)
    assert state.epoch <= 2

    seen_longs = []
    for index in range(9):
        long_x, _, _ = next(batches)
        assert long_x.shape == (1, 16)
        seen_longs.append(long_x[0, 1].item())
        if index < 8:
            short_x, _, _ = next(batches)
            assert short_x.shape == (1, 8)
    assert seen_longs == [conv[0][1] for conv in longs]


def test_mixed_loader_opens_long_episodes_fifo_instead_of_longest_first():
    short = conversation(9)
    longs = [conversation(10, start=20), conversation(12, start=40), conversation(15, start=60)]
    batches = mixed_loader([short, *longs], "2x1:1,4x1:1", buffer_size=4)
    for expected in longs:
        short_x, _, _ = next(batches)
        assert short_x.shape == (1, 8)
        long_x, _, _ = next(batches)
        assert long_x.shape == (1, 16)
        assert long_x[0, :len(expected[0])].tolist() == expected[0]


def test_arrival_cropping_prevents_buffer_clog_and_matches_single_length_mixed_loader():
    late_reply = ([0, *range(100, 120)], [0] * 12 + [1] * 9)
    dataset = [
        conversation(12, start=10),
        conversation(4, start=30),
        late_reply,
        conversation(11, start=50),
        conversation(5, start=70),
        conversation(3, start=80),
    ]
    cropped = sft_data_loader_bos_bestfit(
        dataset, TokenizedConversations(), batch_size=2, sequence_len=8,
        device=torch.device("cpu"), buffer_size=2, crop_long_conversations=True,
    )
    mixed = mixed_loader(dataset, "2x2:1", buffer_size=2)
    for _ in range(6):
        x, y, state = next(cropped)
        mixed_x, mixed_y, mixed_state = next(mixed)
        assert torch.equal(x, mixed_x) and torch.equal(y, mixed_y)
        assert state == mixed_state


def test_chat_sft_cli_requires_explicit_crop_long_conversations_choice(tmp_path):
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "NANOCHAT_BASE_DIR": str(tmp_path / "run"),
        "NANOCHAT_DATASETS_DIR": str(tmp_path / "datasets"),
    }
    missing = subprocess.run(
        [sys.executable, "-m", "scripts.chat_sft"],
        env=env, capture_output=True, text=True, check=False,
    )
    assert missing.returncode == 2
    assert "--crop-long-conversations/--no-crop-long-conversations" in missing.stderr

    help_out = subprocess.run(
        [sys.executable, "-m", "scripts.chat_sft", "--help"],
        env=env, capture_output=True, text=True, check=True,
    )
    assert "--crop-long-conversations" in help_out.stdout
    assert "--no-crop-long-conversations" in help_out.stdout


def test_planned_epoch_1_short_99_long_uses_every_example_once_and_centers_short():
    short = conversation(17, start=10)
    longs = [conversation(97, start=100 + i * 100) for i in range(99)]
    dataset = [short, *longs]
    mix = parse_episode_mix("4x1:1,24x1:1")
    text_length = 4
    budget_positions = 28 * text_length

    plan = plan_sft_epoch(dataset, TokenizedConversations(), text_length, mix, budget_positions)
    assert plan.eligible_conversations == 100
    assert plan.skipped_unsupervised == 0
    assert plan.planned_updates == 85
    assert plan.active_updates == 85
    assert plan.microbatches_by_cycles == {4: 1, 24: 99}
    assert plan.min_allocated_text_positions == 24 * text_length
    assert plan.max_allocated_text_positions == 48 * text_length

    long_counts = [sum(1 for mb in u.microbatches if mb.cycles == 24) for u in plan.updates]
    assert max(long_counts) - min(long_counts) <= 1
    short_updates = [idx for idx, u in enumerate(plan.updates) if any(mb.cycles == 4 for mb in u.microbatches)]
    assert short_updates == [42]

    seen_indices = [idx for u in plan.updates for mb in u.microbatches for row in mb.rows for idx in row]
    assert sorted(seen_indices) == list(range(100))
    seen_long_indices = [
        idx for u in plan.updates for mb in u.microbatches if mb.cycles == 24
        for row in mb.rows for idx in row
    ]
    assert seen_long_indices == list(range(1, 100))

    stream = render_sft_planned_updates(plan, dataset, TokenizedConversations(), torch.device("cpu"))
    rendered_first_tokens = []
    for _ in range(plan.active_updates):
        upd = next(stream)
        for inputs, _ in upd.batches:
            if inputs.size(1) == 24 * text_length:
                rendered_first_tokens.append(inputs[0, 1].item())
    assert rendered_first_tokens == [conv[0][1] for conv in longs]


def test_planned_epoch_realistic_mixture_balances_shapes_and_preserves_static_shapes():
    # Mix short conversations (packing into both 4c and spare space in 12c) plus long surplus.
    shorts = [conversation(8 + (i % 6), start=100 + i * 20) for i in range(40)]
    meds = [conversation(30, start=2000 + i * 40) for i in range(6)]
    longs = [conversation(90, start=5000 + i * 100) for i in range(10)]
    dataset = [*shorts, *meds, *longs]
    mix = parse_episode_mix("4x2:2,12x1:1,24x1:1")
    text_length = 4
    budget = episode_mix_chunks(mix) * text_length

    plan = plan_sft_epoch(dataset, TokenizedConversations(), text_length, mix, budget)
    assert plan.eligible_conversations == len(dataset)
    seen = [idx for u in plan.updates for mb in u.microbatches for row in mb.rows for idx in row]
    assert sorted(seen) == list(range(len(dataset)))

    for cycles in (12, 24):
        counts = [sum(1 for mb in u.microbatches if mb.cycles == cycles) for u in plan.updates]
        assert max(counts) - min(counts) <= 1

    stream = render_sft_planned_updates(plan, dataset, TokenizedConversations(), torch.device("cpu"))
    expected_shapes = {(s.cycles * text_length, s.batch_size) for s in mix}
    for _ in range(plan.active_updates):
        upd = next(stream)
        for inputs, targets in upd.batches:
            assert (inputs.size(1), inputs.size(0)) in expected_shapes
            assert targets.shape == inputs.shape


def test_planned_epoch_exact_fit_reproduces_configured_episode_mix():
    dataset = [
        *[conversation(5, start=10 + i * 10) for i in range(6)],
        *[conversation(9, start=100 + i * 10) for i in range(4)],
        *[conversation(13, start=200 + i * 20) for i in range(2)],
    ]
    mix = parse_episode_mix("1x3:1,2x2:1,3x1:1")
    budget = episode_mix_chunks(mix) * 4
    plan = plan_sft_epoch(dataset, TokenizedConversations(), 4, mix, budget)
    assert plan.complete_base_updates == 2
    assert plan.surplus_long_rows_by_cycles == {2: 0, 3: 0}
    assert plan.active_updates == 2
    for upd in plan.updates:
        assert [(mb.cycles, mb.batch_size) for mb in upd.microbatches] == [(1, 3), (2, 2), (3, 1)]


def test_planned_epoch_skips_unsupervised_pads_tail_and_filters_zero_weight_updates():
    unsupervised = ([0, 1, 2], [0, 0, 0])
    # 11x1c, 1x2c, 1x3c on 1x3:2,2x1:1,3x1:1 (B=11 chunks) -> update 0 has only 1x3 rows (including padded tail).
    dataset = [
        unsupervised,
        *[conversation(5, start=10 + i * 10) for i in range(11)],
        conversation(9, start=200),
        conversation(13, start=300),
    ]
    mix = parse_episode_mix("1x3:2,2x1:1,3x1:1")
    text_length = 4
    budget = episode_mix_chunks(mix) * text_length

    loss_cfg = SFTLossConfig.parse("group-token", "1:0.0,2:0.5,3:0.5", (1, 2, 3))
    plan = plan_sft_epoch(dataset, TokenizedConversations(), text_length, mix, budget, loss_config=loss_cfg)
    assert plan.skipped_unsupervised == 1
    assert plan.eligible_conversations == 13
    assert plan.planned_updates == 2
    assert plan.skipped_zero_weight_updates == 1
    assert plan.active_updates == 1
    # Ensure BOS-padded tail row exists in the 4x(1x3) packing (11 rows -> 3 full + 1 tail with 2 real + 1 BOS pad).
    plan_all = plan_sft_epoch(dataset, TokenizedConversations(), text_length, mix, budget)
    assert plan_all.planned_updates == 2
    assert all(mb.cycles == 1 for mb in plan_all.updates[0].microbatches)
    padded_mbs = [mb for u in plan_all.updates for mb in u.microbatches if () in mb.rows]
    assert len(padded_mbs) == 1
    stream = render_sft_planned_updates(plan_all, dataset, TokenizedConversations(), torch.device("cpu"))
    upd0 = next(stream)
    upd1 = next(stream)
    assert upd0.non_padding_text_positions == upd0.allocated_text_positions
    assert upd1.non_padding_text_positions < upd1.allocated_text_positions
    assert upd1.data_state.consumed == len(dataset)

    only_1c_dataset = [conversation(5, start=10 + i * 10) for i in range(6)]
    with pytest.raises(ValueError, match="positive loss weight"):
        plan_sft_epoch(only_1c_dataset, TokenizedConversations(), text_length, mix, budget, loss_config=loss_cfg)


def test_three_bucket_fifo_pops_oldest_from_middle_bucket_when_longest_empty():
    # Bucket 0 (1c <= 5), Bucket 1 (2c <= 9), Bucket 2 (4c <= 17). Longest bucket is empty.
    short = conversation(5, start=1)
    three_mix = parse_episode_mix("1x1:1,2x1:1,4x1:1")
    # 2c consumes med1; then 4c (bucket 2 empty!) MUST open FIFO with med2_older (len 6), not med3_newer (len 8).
    med1 = conversation(7, start=10)
    med2_older = conversation(6, start=30)
    med3_newer = conversation(8, start=50)
    ds = [short, med1, med2_older, med3_newer]

    plan3 = plan_sft_epoch(ds, TokenizedConversations(), 4, three_mix, 7 * 4)
    row_4c = [mb.rows[0] for u in plan3.updates for mb in u.microbatches if mb.cycles == 4][0]
    assert row_4c[0] == 2  # med2_older (index 2), NOT med3_newer (index 3)

    stream3 = sft_mixed_episode_loader(ds, TokenizedConversations(), 4, three_mix, torch.device("cpu"), buffer_size=4)
    next(stream3)  # 1c -> short
    next(stream3)  # 2c -> med1
    x4, _, _ = next(stream3)  # 4c -> opens FIFO with med2_older (start=30)
    assert x4[0, :6].tolist() == med2_older[0]


def test_streaming_loader_bounded_reads_and_non_wrapping_validation():
    reads = {"count": 0}

    class CountingDataset:
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            reads["count"] += 1
            return self.items[idx]

    short = conversation(5, start=1)
    longs = [conversation(12, start=20 + i * 20) for i in range(9)]
    ds2 = CountingDataset([short, *longs])
    loader_long_only = sft_mixed_episode_loader(ds2, TokenizedConversations(), 4, parse_episode_mix("2x1:1,4x1:9"), torch.device("cpu"), buffer_size=10)
    next(loader_long_only)  # 1st batch (4x1) reads all 10 items once
    reads_after_first = reads["count"]
    for _ in range(3):
        x, _, _ = next(loader_long_only)
        assert x.shape == (1, 16)
    assert reads["count"] == reads_after_first == 10

    # Non-wrapping cursor never repeats validation examples.
    reads["count"] = 0
    val_ds = CountingDataset([short, longs[0], longs[1]])
    val_loader = sft_mixed_episode_loader(
        val_ds, TokenizedConversations(), 4, parse_episode_mix("2x1:1,4x1:1"),
        torch.device("cpu"), buffer_size=10, allow_wrap=False,
    )
    assert next(val_loader)[0].shape == (1, 8)
    assert next(val_loader)[0].shape == (1, 16)
    assert reads["count"] == 3
    with pytest.raises(StopIteration):
        next(val_loader)
    assert reads["count"] == 3


def test_planned_epoch_row_shuffle_mixes_lengths_without_changing_what_is_packed():
    # Many one-per-row long conversations and many tiny ones that pack several per row.
    longs = [conversation(16, start=100 + i * 20) for i in range(48)]
    tiny = [conversation(4, start=5000 + i * 10) for i in range(192)]
    filler = [conversation(40, start=9000 + i * 50) for i in range(6)]
    dataset = [*longs, *tiny, *filler]
    mix = parse_episode_mix("4x2:4,12x1:1")
    text_length = 4
    budget = episode_mix_chunks(mix) * text_length

    def conversations_per_update(plan):
        return [sum(len(row) for mb in u.microbatches for row in mb.rows) for u in plan.updates]

    packed = plan_sft_epoch(dataset, TokenizedConversations(), text_length, mix, budget)
    shuffled = plan_sft_epoch(dataset, TokenizedConversations(), text_length, mix, budget, shuffle_seed=42)
    again = plan_sft_epoch(dataset, TokenizedConversations(), text_length, mix, budget, shuffle_seed=42)

    rows = lambda plan: sorted(row for u in plan.updates for mb in u.microbatches for row in mb.rows)
    assert rows(shuffled) == rows(packed)  # same rows, every conversation still used once
    assert shuffled.updates == again.updates  # deterministic for a seed
    assert shuffled.updates != packed.updates
    assert shuffled.active_updates == packed.active_updates
    assert [u.allocated_text_positions for u in shuffled.updates] == [u.allocated_text_positions for u in packed.updates]

    # Packing order front-loads the long conversations: the last quarter of
    # updates holds several times more conversations than the first quarter.
    def last_to_first_quarter(plan):
        counts = conversations_per_update(plan)
        quarter = len(counts) // 4
        return sum(counts[-quarter:]) / sum(counts[:quarter])

    assert last_to_first_quarter(packed) > 2.0
    assert 0.6 < last_to_first_quarter(shuffled) < 1.6

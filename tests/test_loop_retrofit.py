"""CPU checks for the frozen GPT loop and its single-pass LoRA control."""

import pytest
import torch

from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig, norm
from nanochat.loop_retrofit import LoopGPT, LoopSpec


@pytest.fixture(autouse=True)
def cpu_environment(monkeypatch):
    monkeypatch.setattr("nanochat.gpt.COMPUTE_DTYPE", torch.float32)
    monkeypatch.setattr("nanochat.flash_attention.USE_FA3", False)


def make_base(n_layer=6):
    torch.manual_seed(72)
    config = GPTConfig(sequence_len=512, n_layer=n_layer, n_head=4, n_kv_head=2, n_embd=32, vocab_size=64)
    model = GPT(config)
    model.init_weights()
    with torch.no_grad():
        # Make the trained projection, smear and backout paths nontrivial.
        model.lm_head.weight.normal_(std=0.08)
        model.smear_lambda.fill_(0.35)
        model.smear_gate.weight.normal_(std=0.2)
        model.backout_lambda.fill_(0.4)
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=0.05)
            block.mlp.c_proj.weight.normal_(std=0.05)
    # Compare identical CPU linear kernels for the two frozen models.
    return model.eval().requires_grad_(False)


def hard_replay(base, tokens):
    """Independent unrolling of physical layers 1..4, with the first midpoint retained."""
    x0 = x = base._apply_smear(norm(base.transformer.wte(tokens)))
    rotary = (base.cos[:, :tokens.size(1)], base.sin[:, :tokens.size(1)])
    for visit, i in enumerate([0, 1, 2, 3, 4, 1, 2, 3, 4, 5]):
        x = base.resid_lambdas[i] * x + base.x0_lambdas[i] * x0
        ve = base.value_embeds[str(i)](tokens) if str(i) in base.value_embeds else None
        x = base.transformer.h[i](x, ve, rotary, base.window_sizes[i], None)
        if visit == 3:
            midpoint = x
    return base._compute_logits(norm(x - base.backout_lambda * midpoint))


@pytest.mark.parametrize("mode", ["input", "output"])
@torch.no_grad()
def test_fixed_endpoints_match_original_and_explicit_replay(mode):
    base = make_base()
    tokens = torch.randint(64, (2, 8))
    original = base(tokens)
    repeated = hard_replay(base, tokens)
    assert not torch.allclose(original, repeated)
    model = LoopGPT.from_base(base, LoopSpec(1, 4, mode, "fixed", 0.0))
    torch.testing.assert_close(model(tokens), original, rtol=0, atol=0)
    model.adapter.set_alpha(1.0)
    torch.testing.assert_close(model(tokens), repeated, rtol=0, atol=0)
    torch.testing.assert_close(base(tokens), original, rtol=0, atol=0)


@pytest.mark.parametrize("mode,gate,rank", [
    ("input", "scalar", 0),
    ("output", "vector", 2),
    ("input", "dynamic", 2),
    ("single", "fixed", 2),
])
def test_adapter_trains_and_reloads_without_changing_base(mode, gate, rank):
    base = make_base().requires_grad_(True)
    tokens = torch.randint(64, (2, 9))
    original = base(tokens).detach()
    spec = LoopSpec(1, 4, mode, gate, 0.05, rank)
    model = LoopGPT.from_base(base, spec).train()
    reference = LoopGPT.from_base(base, LoopSpec(1, 4, mode, "fixed", 0.05))
    torch.testing.assert_close(model(tokens), reference(tokens))

    trainable = {p for p in model.parameters() if p.requires_grad}
    assert trainable == set(model.adapter.parameters())
    frozen_storage = {p.data_ptr() for p in model.parameters() if not p.requires_grad}
    assert frozen_storage == {p.data_ptr() for p in base.parameters()}
    counts = model.num_scaling_params()
    assert counts["total"] == sum(p.numel() for p in model.parameters())
    assert counts["total"] - counts["adapter"] == base.num_scaling_params()["total"]
    optimizer = torch.optim.SGD(model.adapter.parameters(), lr=0.25)
    # LoRA's zero-initialized output projection delays input gradients by one step.
    for _ in range(2):
        optimizer.zero_grad()
        model(tokens[:, :-1], tokens[:, 1:].contiguous()).backward()
        optimizer.step()
    for p in trainable:
        assert torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
    assert all(p.requires_grad and p.grad is None for p in base.parameters())
    torch.testing.assert_close(base(tokens), original, rtol=0, atol=0)
    assert not torch.equal(model(tokens), reference(tokens))

    restored = LoopGPT.from_base(base, spec)
    restored.adapter.load_state_dict(model.adapter.state_dict())
    torch.testing.assert_close(restored(tokens), model(tokens), rtol=0, atol=0)


@torch.no_grad()
def test_output_gate_can_bypass_nonzero_second_pass_lora():
    base = make_base()
    tokens = torch.randint(64, (2, 8))
    model = LoopGPT.from_base(base, LoopSpec(1, 4, "output", "fixed", 0.0, 2))
    for delta in model.adapter.lora.values():
        delta[1].weight.normal_(std=0.1)
    torch.testing.assert_close(model(tokens), base(tokens), rtol=0, atol=0)
    model.adapter.set_alpha(1.0)
    assert not torch.allclose(model(tokens), hard_replay(base, tokens))


@pytest.mark.parametrize("mode,start,width", [
    ("input", 0, 1),
    ("output", 23, 1),
    ("input", 0, 24),
    ("output", 6, 12),
    ("single", 6, 12),
])
@torch.no_grad()
def test_cached_prefill_and_decode_match_full_forward(mode, start, width):
    base = make_base(n_layer=24)
    model = LoopGPT.from_base(base, LoopSpec(start, width, mode, "dynamic", 0.3, 2))
    for delta in model.adapter.lora.values():
        delta[1].weight.normal_(std=0.1)
    if mode != "single":
        model.adapter.gate.weight.normal_(std=0.2)
    tokens = torch.randint(64, (2, 9))
    cfg = base.config
    cache = KVCache(
        batch_size=2, num_heads=cfg.n_kv_head, head_dim=cfg.n_embd // cfg.n_head,
        seq_len=9, num_layers=model.cache_layers, device="cpu", dtype=model.cos.dtype,
    )
    full = model(tokens)
    for start_pos, end_pos in [(0, 4), (4, 7), (7, 8), (8, 9)]:
        logits = model(tokens[:, start_pos:end_pos], kv_cache=cache)
        torch.testing.assert_close(logits, full[:, start_pos:end_pos], rtol=1e-5, atol=2e-6)
        assert cache.get_pos() == end_pos
    # Each visit must own a distinct, populated cache for every token.
    assert cache.k_cache.abs().sum(dim=(-2, -1)).min() > 0


def test_inference_estimates_include_extra_visits_and_adapters():
    base = make_base()
    model = LoopGPT.from_base(base, LoopSpec(1, 4, "input", "dynamic", 0.3, 2))
    cfg = base.config
    repeated = base.transformer.h[1:5]
    # Include the gate's weight but exclude its bias from matrix multiplication work.
    extra_matrices = sum(p.numel() for p in repeated.parameters())
    extra_matrices += sum(p.numel() for p in model.adapter.parameters() if p.ndim == 2)
    context = 200
    windows = [min(w, context) for w, _ in base.window_sizes[1:5]]
    attended = sum(w * (w + 1) // 2 + (context - w) * w for w in windows)
    decode_extra = 2 * extra_matrices + 4 * cfg.n_embd * sum(windows)
    prefill_extra = 2 * extra_matrices * context + 4 * cfg.n_embd * attended
    assert model.estimate_decode_flops(context) - base.estimate_decode_flops(context) == decode_extra
    assert model.estimate_prefill_flops(context) - base.estimate_prefill_flops(context) == prefill_extra
    bytes_per_layer = base.kv_bytes_per_token() // cfg.n_layer
    assert model.kv_read_bytes(context) - base.kv_read_bytes(context) == sum(windows) * bytes_per_layer

"""
Test Engine class. Example run:

python -m pytest tests/test_engine.py -v
"""

import os
import signal
import threading
import pytest
import torch
from nanochat.engine import KVCache, Engine, RowState, use_calculator
from nanochat.gpt import GPT, GPTConfig
from dataclasses import dataclass


# -----------------------------------------------------------------------------
# Mock classes for testing Engine without loading a real model

@dataclass
class MockConfig:
    """Minimal config for Engine tests."""
    n_kv_head: int = 4
    n_head: int = 4
    n_embd: int = 64
    n_layer: int = 2
    sequence_len: int = 128


class MockModel:
    """
    Mock model that returns uniform logits over the vocab.
    This ensures that with temperature > 0, different samples should
    (with very high probability) produce different tokens.
    """
    def __init__(self, vocab_size=262):  # 256 bytes + 6 special tokens
        self.vocab_size = vocab_size
        self.config = MockConfig()
        self.cache_layers = self.config.n_layer
        self._device = torch.device("cpu")

    def get_device(self):
        return self._device

    def forward(self, ids, kv_cache=None):
        """Return uniform logits so sampling is spread across vocab."""
        B, T = ids.shape
        # With FA3, flash_attn_with_kvcache updates cache in-place and we advance position
        if kv_cache is not None:
            kv_cache.advance(T)
        # Uniform logits -> equal probability for all tokens
        logits = torch.zeros(B, T, self.vocab_size)
        return logits


class ByteTokenizer:
    """
    Simple byte-level tokenizer for testing.
    Tokens 0-255 are raw bytes, 256+ are special tokens.
    """
    def __init__(self):
        # Special tokens start at 256
        self._special_tokens = {
            "<|python_start|>": 256,
            "<|python_end|>": 257,
            "<|output_start|>": 258,
            "<|output_end|>": 259,
            "<|assistant_end|>": 260,
            "<|bos|>": 261,
        }
        self._bos = 261

    def encode_special(self, s):
        return self._special_tokens[s]

    def get_bos_token_id(self):
        return self._bos

    def encode(self, s, prepend=None):
        tokens = list(s.encode("utf-8"))  # bytes 0-255
        if prepend is not None:
            tokens = [prepend] + tokens
        return tokens

    def decode(self, tokens):
        # Filter out special tokens before decoding
        byte_tokens = [t for t in tokens if t < 256]
        return bytes(byte_tokens).decode("utf-8", errors="replace")

def test_kv_cache_basic():
    """Test basic KVCache functionality for FA3."""
    batch_size = 2
    num_heads = 3
    seq_len = 64
    head_dim = 5
    num_layers = 6

    kv_cache = KVCache(
        batch_size=batch_size,
        num_heads=num_heads,
        seq_len=seq_len,
        head_dim=head_dim,
        num_layers=num_layers,
        device="cpu",
        dtype=torch.float32,
    )

    # Check initial state
    assert kv_cache.get_pos() == 0
    assert kv_cache.k_cache.shape == (num_layers, batch_size, seq_len, num_heads, head_dim)
    assert kv_cache.v_cache.shape == (num_layers, batch_size, seq_len, num_heads, head_dim)

    # Test advance
    kv_cache.advance(10)
    assert kv_cache.get_pos() == 10

    kv_cache.advance(5)
    assert kv_cache.get_pos() == 15

    # Test reset
    kv_cache.reset()
    assert kv_cache.get_pos() == 0

    # Test get_layer_cache returns correct views
    k_layer0, v_layer0 = kv_cache.get_layer_cache(0)
    assert k_layer0.shape == (batch_size, seq_len, num_heads, head_dim)
    assert v_layer0.shape == (batch_size, seq_len, num_heads, head_dim)


def test_kv_cache_prefill():
    """Test KVCache.prefill() copies data correctly."""
    batch_size = 1
    num_heads = 4
    head_dim = 8
    num_layers = 2

    # Create source cache and advance it
    src_cache = KVCache(
        batch_size=batch_size, num_heads=num_heads, seq_len=32,
        head_dim=head_dim, num_layers=num_layers, device="cpu", dtype=torch.float32,
    )
    # Write some data to source cache
    src_cache.k_cache[0, 0, :16, :, :] = 1.0
    src_cache.v_cache[0, 0, :16, :, :] = 2.0
    src_cache.advance(16)

    # Create destination cache with larger seq_len
    dst_cache = KVCache(
        batch_size=batch_size, num_heads=num_heads, seq_len=64,
        head_dim=head_dim, num_layers=num_layers, device="cpu", dtype=torch.float32,
    )

    # Prefill
    dst_cache.prefill(src_cache)

    # Check position was copied
    assert dst_cache.get_pos() == 16

    # Check data was copied
    assert (dst_cache.k_cache[0, 0, :16, :, :] == 1.0).all()
    assert (dst_cache.v_cache[0, 0, :16, :, :] == 2.0).all()


def test_multi_sample_first_token_diversity():
    """
    Test that when generating multiple samples, each sample gets an independently
    sampled first token (not a broadcast of the same token to all rows).

    Previously, the first token after prefill was sampled once and broadcast to all
    rows, causing all samples to start identically. The fix expands the prefill logits
    to num_samples and samples independently for each row.

    With uniform logits over 262 tokens and 16 samples, the probability that all
    samples independently pick the same token is (1/262)^15 ≈ 10^-36. So if they're
    all identical, it indicates tokens are being broadcast instead of independently sampled.
    """
    model = MockModel(vocab_size=262)
    tokenizer = ByteTokenizer()
    engine = Engine(model, tokenizer)

    # Generate 16 samples with temperature=1.0 (stochastic sampling)
    prompt_tokens = [261, 72, 101, 108, 108, 111]  # <bos> + "Hello"
    num_samples = 16

    # Collect the first generated token from each sample
    first_tokens = []
    gen = engine.generate(
        prompt_tokens,
        num_samples=num_samples,
        max_tokens=1,  # We only need the first token
        temperature=1.0,
        seed=42,
    )
    for token_column, token_masks in gen:
        first_tokens = token_column  # This is the first (and only) yield

    # With uniform distribution and 16 samples, they should NOT all be identical
    # If they are all identical, the bug exists (broadcasting instead of sampling)
    unique_tokens = set(first_tokens)
    assert len(unique_tokens) > 1, (
        f"All {num_samples} samples got the same first token ({first_tokens[0]}). "
        f"With uniform logits, this is statistically impossible (~10^-36 probability) "
        f"unless tokens are being broadcast instead of independently sampled."
    )


def test_seed_reproducibility():
    """Same seed must produce identical output."""
    model = MockModel()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72, 101, 108, 108, 111]  # <bos> + "Hello"

    for seed in [1, 42, 123, 999]:
        r1, _ = engine.generate_batch(prompt, max_tokens=5, seed=seed)
        r2, _ = engine.generate_batch(prompt, max_tokens=5, seed=seed)
        r3, _ = engine.generate_batch(prompt, max_tokens=5, seed=seed)
        assert r1 == r2 == r3, "Same seed must produce identical output for the same prompt."


def test_temperature_zero_determinism():
    """Temperature=0 is deterministic regardless of seed."""
    model = MockModel()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72, 101, 108, 108, 111]

    r1, _ = engine.generate_batch(prompt, temperature=0.0, max_tokens=5, seed=1)
    r2, _ = engine.generate_batch(prompt, temperature=0.0, max_tokens=5, seed=42)
    r3, _ = engine.generate_batch(prompt, temperature=0.0, max_tokens=5, seed=123)
    assert r1 == r2 == r3, "Temperature=0 must result in the same output for the same prompt regardless of seed."


def test_max_tokens_respected():
    """Generation stops at max_tokens limit."""
    model = MockModel()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72, 101, 108, 108, 111]

    for max_tokens in [1, 4, 16, 64]:
        results, _ = engine.generate_batch(prompt, max_tokens=max_tokens)
        num_generated_tokens = len(results[0]) - len(prompt)
        assert num_generated_tokens <= max_tokens, f"Generated {num_generated_tokens} tokens, expected max_tokens={max_tokens} or less."


def test_num_samples_count():
    """num_samples=N produces exactly N sequences."""
    model = MockModel()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72, 101, 108, 108, 111]

    for num_samples in [1, 4, 16, 64]:
        results, _ = engine.generate_batch(prompt, num_samples=num_samples, max_tokens=3)
        assert len(results) == num_samples, f"Expected {num_samples} sequences from {num_samples} samples, got {len(results)}"


def test_different_seeds_introduce_variation_when_temperature_nonzero():
    """With temperature > 0, different seeds should introduce sampling variation."""
    model = MockModel()
    engine = Engine(model, ByteTokenizer())
    prompt = [261, 72, 101, 108, 108, 111]  # <bos> + "Hello"

    outputs = set()

    for seed in [1, 42, 123, 999, 1000, 1001, 1002, 1003, 1004, 1005]:
        results, _ = engine.generate_batch(
            prompt,
            temperature=1.0,
            max_tokens=5,
            seed=seed,
        )
        outputs.add(tuple(results[0]))

    # Sanity check: sampling actually introduces variation
    assert len(outputs) > 1, "All seeds produced the same output which is statistically highly improbable."


# -----------------------------------------------------------------------------
# Finding #20: Bounded AST calculator tests


def test_use_calculator_arithmetic_and_count_edge_cases():
    # Ordinary arithmetic & unary operators
    assert use_calculator("6 * 7") == "42"
    assert use_calculator("10 + 2 * 3 - 4 // 2") == "14"
    assert use_calculator("12 / 60") == "0.2"
    assert use_calculator("-5 + +8") == "3"

    # Grouped thousands in numeric operands
    assert use_calculator("1,000 + 2,500") == "3500"
    assert use_calculator("1,234,567.5 * 2") == "2469135.0"
    assert use_calculator("1,000 + 'a,b'.count(',')") == "1001"

    # Comma-containing strings and bounded .count() calls
    assert use_calculator("'a,b,c'.count(',')") == "2"
    assert use_calculator("'banana'.count('a', 1, 5)") == "2"
    assert use_calculator("'1,000'.count(',', 1, 5)") == "1"
    assert use_calculator("'123456'.count('2',1,100)") == "1"
    assert use_calculator("'123456'.count('1',1,100)") == "0"

    # Non-finite, non-number, tuple, Ellipsis, disallowed ops, and oversized inputs
    for rejected in (
        "...",
        "()",
        "(1, 2)",
        "(1,2)",
        "True",
        "False",
        "True + 1",
        "'hello'",
        "'a' * 100000",
        "'a' + 'b'",
        "2 ** 10",
        "10 % 3",
        "1 << 4",
        "1 / 0",
        "1 // 0",
        "1e308 * 10",
        "1e309",
        "__import__('os')",
        "'9'*4000 + '*' + '9'*4000",
        "9" * 4000 + "*" + "9" * 4000,
        "1+" * 40 + "1",  # > 64 AST nodes
        "1" + " + 1" * 90,  # > 256 chars
    ):
        assert use_calculator(rejected) is None, f"Expected None for {rejected!r}"


def test_use_calculator_int_bit_length_cap(monkeypatch):
    import nanochat.engine as engine_mod
    monkeypatch.setattr(engine_mod, "_MAX_CALC_INT_BITS", 16)
    assert use_calculator("256 * 256") is None  # 65536 has 17 bits
    assert use_calculator("255 * 255") == "65025"  # 16 bits


def test_use_calculator_worker_thread_preserves_sigalrm():
    prev_handler = signal.getsignal(signal.SIGALRM)
    sentinel_handler = lambda signum, frame: None
    signal.signal(signal.SIGALRM, sentinel_handler)
    results = []
    try:
        worker = threading.Thread(
            target=lambda: results.append((use_calculator("12 * 13"), use_calculator("'a,b'.count(',')"))),
        )
        worker.start()
        worker.join(timeout=5)
        assert results == [("156", "1")]
        assert signal.getsignal(signal.SIGALRM) is sentinel_handler
    finally:
        signal.signal(signal.SIGALRM, prev_handler)


def test_use_calculator_gsm8k_parity_when_cached():
    from nanochat.common import get_datasets_dir
    manifest = os.path.join(get_datasets_dir(), "task_data", "openai--gsm8k", "main", "test", "manifest.json")
    if not os.path.exists(manifest):
        pytest.skip("GSM8K test dataset not cached in NANOCHAT_DATASETS_DIR")
    from tasks.gsm8k import GSM8K
    ds = GSM8K("main", "test")
    count = 0
    for i in range(len(ds)):
        for part in ds[i]["messages"][1]["content"]:
            if part["type"] == "python":
                expr = part["text"]
                expected = str(eval(expr.replace(",", ""), {"__builtins__": {}}, {}))
                assert use_calculator(expr) == expected
                count += 1
    assert count == 4282


def test_engine_calculator_tool_valid_and_rejected_expressions():
    tokenizer = ByteTokenizer()
    py_start = tokenizer.encode_special("<|python_start|>")
    py_end = tokenizer.encode_special("<|python_end|>")
    out_start = tokenizer.encode_special("<|output_start|>")
    out_end = tokenizer.encode_special("<|output_end|>")
    end_tok = tokenizer.encode_special("<|assistant_end|>")

    huge_expr = "9" * 4000 + "*" + "9" * 4000
    scripted = [
        py_start, *tokenizer.encode(huge_expr), py_end,
        py_start, *tokenizer.encode("()"), py_end,
        py_start, *tokenizer.encode("'a,b,c'.count(',')"), py_end,
        *tokenizer.encode("ok"),
        end_tok,
    ]

    expected_forced = [out_start, *tokenizer.encode("2"), out_end]
    forced_set = set(expected_forced)

    class ScriptedModel:
        def __init__(self):
            self.config = MockConfig()
            self.cache_layers = self.config.n_layer
            self._device = torch.device("cpu")
            self.cursor = 0

        def get_device(self):
            return self._device

        def forward(self, ids, kv_cache=None):
            B, T = ids.shape
            if kv_cache is not None:
                kv_cache.advance(T)
            if T == 1 and int(ids[0, 0].item()) not in forced_set:
                self.cursor += 1
            logits = torch.full((B, T, 262), -20.0)
            target = scripted[min(self.cursor, len(scripted) - 1)]
            logits[:, -1, target] = 20.0
            return logits

    model = ScriptedModel()
    engine = Engine(model, tokenizer)
    prompt = [tokenizer.get_bos_token_id(), *tokenizer.encode("q")]
    out_tokens = []
    out_masks = []
    for col, mask_col in engine.generate(prompt, num_samples=1, max_tokens=len(scripted) + 10, temperature=0.0):
        if col[0] == end_tok:
            break
        out_tokens.append(col[0])
        out_masks.append(mask_col[0])

    expected_tokens = [
        py_start, *tokenizer.encode(huge_expr), py_end,
        py_start, *tokenizer.encode("()"), py_end,
        py_start, *tokenizer.encode("'a,b,c'.count(',')"), py_end,
        *expected_forced,
        *tokenizer.encode("ok"),
    ]
    assert out_tokens == expected_tokens
    # Reset cursor to re-run identical scripted generation via generate_batch
    model.cursor = 0
    batch_tokens, batch_masks = engine.generate_batch(
        prompt, num_samples=1, max_tokens=len(scripted) + 10, temperature=0.0,
    )
    assert batch_tokens[0][len(prompt):] == out_tokens
    assert batch_masks[0][len(prompt):] == out_masks


def test_row_state_omits_current_tokens():
    state = RowState()
    assert not hasattr(state, "current_tokens")


# -----------------------------------------------------------------------------
# Finding #27: Base GPT smear, KV bounds, and Engine generation bounds


def _tiny_active_gpt(*, sequence_len=8):
    torch.manual_seed(11)
    cfg = GPTConfig(
        sequence_len=sequence_len,
        vocab_size=32,
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=32,
        window_pattern="L",
    )
    model = GPT(cfg)
    model.init_weights()
    with torch.no_grad():
        model.smear_lambda.fill_(0.4)
        model.smear_gate.weight.normal_(std=0.25)
        model.backout_lambda.fill_(0.2)
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=0.05)
            block.mlp.c_proj.weight.normal_(std=0.05)
            if block.attn.ve_gate is not None:
                block.attn.ve_gate.weight.normal_(std=0.2)
    return model.eval()


def test_gpt_cached_smear_parity_and_1token_grad_guard():
    model = _tiny_active_gpt(sequence_len=8)
    ids = torch.tensor([[3, 7, 11, 15]], dtype=torch.long)

    with torch.inference_mode():
        full_logits = model.forward(ids)

        # 2 + 2 cached append
        cache_2_2 = KVCache(
            batch_size=1, num_heads=2, seq_len=8, head_dim=16,
            num_layers=2, device="cpu", dtype=model.cos.dtype,
        )
        logits_a = model.forward(ids[:, :2], kv_cache=cache_2_2)
        logits_b = model.forward(ids[:, 2:], kv_cache=cache_2_2)
        torch.testing.assert_close(torch.cat([logits_a, logits_b], dim=1), full_logits, atol=1e-5, rtol=1e-5)

        # 1 + 1 + 1 + 1 cached appends
        cache_1x4 = KVCache(
            batch_size=1, num_heads=2, seq_len=8, head_dim=16,
            num_layers=2, device="cpu", dtype=model.cos.dtype,
        )
        step_logits = [model.forward(ids[:, i:i + 1], kv_cache=cache_1x4) for i in range(4)]
        torch.testing.assert_close(torch.cat(step_logits, dim=1), full_logits, atol=1e-5, rtol=1e-5)

        # 1-token uncached GPT.generate succeeds under inference mode
        gen = list(model.generate([5], max_tokens=2, temperature=0.0))
        assert len(gen) == 2

    # 1-token uncached forward with gradients enabled still raises AssertionError
    model.train()
    with torch.enable_grad():
        with pytest.raises(AssertionError, match="T > 1"):
            model.forward(torch.tensor([[5]], dtype=torch.long))


def test_gpt_cache_and_rotary_overflow_leaves_cache_intact():
    model = _tiny_active_gpt(sequence_len=4)
    # rotary_seq_len is 40; test both KV capacity overflow and rotary overflow
    cache = KVCache(
        batch_size=1, num_heads=2, seq_len=4, head_dim=16,
        num_layers=2, device="cpu", dtype=model.cos.dtype,
    )
    with torch.inference_mode():
        model.forward(torch.tensor([[1, 2]], dtype=torch.long), kv_cache=cache)
        pos_before = cache.get_pos()
        prev_emb_before = cache.prev_embedding.clone()
        k_before = cache.k_cache.clone()
        v_before = cache.v_cache.clone()

        # Exceeds KV cache capacity (2 + 3 > 4)
        with pytest.raises(AssertionError, match="KV cache capacity"):
            model.forward(torch.tensor([[3, 4, 5]], dtype=torch.long), kv_cache=cache)
        assert cache.get_pos() == pos_before
        torch.testing.assert_close(cache.prev_embedding, prev_emb_before)
        torch.testing.assert_close(cache.k_cache, k_before)
        torch.testing.assert_close(cache.v_cache, v_before)

        # Exceeds rotary capacity (2 + 39 > 40)
        large_cache = KVCache(
            batch_size=1, num_heads=2, seq_len=64, head_dim=16,
            num_layers=2, device="cpu", dtype=model.cos.dtype,
        )
        model.forward(torch.tensor([[1, 2]], dtype=torch.long), kv_cache=large_cache)
        l_pos_before = large_cache.get_pos()
        l_prev_before = large_cache.prev_embedding.clone()
        l_k_before = large_cache.k_cache.clone()
        with pytest.raises(AssertionError, match="rotary embeddings cache"):
            model.forward(torch.ones((1, 39), dtype=torch.long), kv_cache=large_cache)
        assert large_cache.get_pos() == l_pos_before
        torch.testing.assert_close(large_cache.prev_embedding, l_prev_before)
        torch.testing.assert_close(large_cache.k_cache, l_k_before)


def test_engine_generation_bounds_and_rotary_limits():
    class CountingGPT(GPT):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.forward_calls = 0
            self.max_cache_seen = 0

        def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean'):
            self.forward_calls += 1
            if kv_cache is not None:
                self.max_cache_seen = max(self.max_cache_seen, kv_cache.max_seq_len)
            return super().forward(idx, targets=targets, kv_cache=kv_cache, loss_reduction=loss_reduction)

    class TinyTokenizer:
        def __init__(self):
            self._special = {
                "<|python_start|>": 26,
                "<|python_end|>": 27,
                "<|output_start|>": 28,
                "<|output_end|>": 29,
                "<|assistant_end|>": 30,
                "<|bos|>": 31,
            }

        def encode_special(self, s):
            return self._special[s]

        def get_bos_token_id(self):
            return 31

        def encode(self, s, prepend=None):
            return [ord(c) % 25 for c in s]

        def decode(self, ids):
            return "".join(str(i) for i in ids)

    torch.manual_seed(3)
    cfg = GPTConfig(sequence_len=4, vocab_size=32, n_layer=2, n_head=2, n_kv_head=2, n_embd=32, window_pattern="L")
    model = CountingGPT(cfg)
    model.init_weights()
    # Keep special tokens (26..31) unpreferred so greedy decoding won't terminate early unless configured
    with torch.no_grad():
        model.lm_head.weight[:26].normal_(std=1.0)
        model.lm_head.weight[26:].fill_(-5.0)
    model.eval()
    tok = TinyTokenizer()
    engine = Engine(model, tok)
    rotary_limit = model.cos.size(1)  # 40

    # 0 requested outputs: 0 forwards
    model.forward_calls = 0
    assert list(engine.generate([1, 2, 3], max_tokens=0, temperature=0.0)) == []
    assert model.forward_calls == 0

    # 1 requested output: 1 forward (prefill only), max cache positions == P
    model.forward_calls = 0
    model.max_cache_seen = 0
    out_one = list(engine.generate([1, 2, 3], max_tokens=1, temperature=0.0))
    assert len(out_one) == 1
    assert model.forward_calls == 1
    assert model.max_cache_seen == 3

    # Prompt beyond training window (P = 7 > sequence_len = 4) with max_tokens=None grows decode cache cleanly
    model.forward_calls = 0
    model.max_cache_seen = 0
    out_beyond = list(engine.generate([1, 2, 3, 4, 5, 6, 7], max_tokens=None, temperature=0.0))
    assert len(out_beyond) == rotary_limit - 7 + 1
    assert model.forward_calls == len(out_beyond)
    assert model.max_cache_seen == rotary_limit

    # Prompt near rotary limit with max_tokens=256 hitting remaining capacity (3 tokens)
    model.forward_calls = 0
    model.max_cache_seen = 0
    near_prompt = [1] * (rotary_limit - 2)
    out_near = list(engine.generate(near_prompt, max_tokens=256, temperature=0.0))
    assert len(out_near) == 3
    assert model.forward_calls == 3
    assert model.max_cache_seen == rotary_limit

    # Prompt near rotary limit with max_tokens=256 hitting early EOS
    with torch.no_grad():
        saved_head = model.lm_head.weight.clone()
        model.lm_head.weight[30].fill_(20.0)
    try:
        model.forward_calls = 0
        out_eos = list(engine.generate(near_prompt, max_tokens=256, temperature=0.0))
        assert len(out_eos) == 1 and out_eos[0][0] == [30]
        assert model.forward_calls == 1
    finally:
        with torch.no_grad():
            model.lm_head.weight.copy_(saved_head)

    # Exact rotary-limit prompt yields 1 token with 1 forward
    model.forward_calls = 0
    model.max_cache_seen = 0
    exact_prompt = [1] * rotary_limit
    out_exact = list(engine.generate(exact_prompt, max_tokens=256, temperature=0.0))
    assert len(out_exact) == 1
    assert model.forward_calls == 1
    assert model.max_cache_seen == rotary_limit

    # Rejected prompt overflow (> rotary_limit) before prefill
    model.forward_calls = 0
    with pytest.raises(ValueError, match="rotary capacity"):
        list(engine.generate([1] * (rotary_limit + 1), max_tokens=5, temperature=0.0))
    assert model.forward_calls == 0


def test_engine_finished_lane_emits_masked_placeholder_and_skips_tools(monkeypatch):
    import nanochat.engine as engine_mod
    tokenizer = ByteTokenizer()
    py_start = tokenizer.encode_special("<|python_start|>")
    py_end = tokenizer.encode_special("<|python_end|>")
    end_tok = tokenizer.encode_special("<|assistant_end|>")
    bos = tokenizer.get_bos_token_id()

    # Lane 0 opens python block, then finishes with assistant_end at step 2.
    # On step 3, logits still point to py_end, which MUST be ignored for finished lane 0!
    lane0_tokens = [py_start, ord("6"), end_tok, py_end, ord("x")]
    lane1_tokens = [ord("a"), ord("b"), ord("c"), end_tok, ord("y")]

    class TwoLaneModel:
        def __init__(self):
            self.config = MockConfig()
            self.cache_layers = self.config.n_layer
            self._device = torch.device("cpu")
            self.forward_calls = 0
            self.step = 0

        def get_device(self):
            return self._device

        def forward(self, ids, kv_cache=None):
            B, T = ids.shape
            self.forward_calls += 1
            if kv_cache is not None:
                kv_cache.advance(T)
            logits = torch.full((B, T, 262), -20.0)
            idx = min(self.step, len(lane0_tokens) - 1)
            if B == 1:
                logits[0, -1, lane0_tokens[idx]] = 20.0
            else:
                logits[0, -1, lane0_tokens[idx]] = 20.0
                logits[1, -1, lane1_tokens[idx]] = 20.0
            self.step += 1
            return logits

    calc_calls = []
    monkeypatch.setattr(engine_mod, "use_calculator", lambda expr: calc_calls.append(expr) or "99")

    model = TwoLaneModel()
    engine = Engine(model, tokenizer)
    columns = []
    masks = []
    for col, mask_col in engine.generate([bos, ord("h")], num_samples=2, max_tokens=10, temperature=0.0):
        columns.append(col)
        masks.append(mask_col)

    # Stopped right after lane 1 finished at step 4 (4 forwards total: 1 prefill + 3 decode)
    assert model.forward_calls == 4
    assert len(columns) == 4
    # Step 3 (index 3): lane 0 was already completed -> masked bos placeholder, no calculator call
    assert columns[3] == [bos, end_tok]
    assert masks[3] == [0, 1]
    assert calc_calls == []


def test_use_calculator_preserves_triple_quoted_strings():
    assert use_calculator("'''don't 1,000'''.count(',')") == "1"
    assert use_calculator('"""a "quote" 1,000""".count(",")') == "1"

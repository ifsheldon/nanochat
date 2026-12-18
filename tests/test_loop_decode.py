"""Compare independent greedy decoding against variable-length batched decoding on CPU."""

import pytest
import torch

from nanochat.engine import Engine
from nanochat.gpt import GPT, GPTConfig
from nanochat.loop_retrofit import LoopGPT, LoopSpec
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS
from scripts.loop_decode import decode


@pytest.fixture(scope="module")
def tokenizer():
    return RustBPETokenizer.train_from_iterator(iter(["a = 2 + 3"] * 8), 256 + len(SPECIAL_TOKENS))


def _individual(model, tokenizer, prompts, budget):
    engine = Engine(model, tokenizer)
    outputs = []
    for prompt in prompts:
        rows, _ = engine.generate_batch(prompt, temperature=0.0, max_tokens=budget)
        outputs.append(rows[0][len(prompt):])
    return outputs


@pytest.mark.parametrize("budget, capacity", [(0, None), (1, None), (7, None), (12, None), (12, 6)])
def test_mixed_prompts_and_per_row_tool_stop_and_budget(tokenizer, budget, capacity):
    bos = tokenizer.get_bos_token_id()
    stop = tokenizer.encode_special("<|assistant_end|>")
    start = tokenizer.encode_special("<|python_start|>")
    end = tokenizer.encode_special("<|python_end|>")
    output_start = tokenizer.encode_special("<|output_start|>")
    output_end = tokenizer.encode_special("<|output_end|>")
    a, b, x = tokenizer.encode("abx")
    call = [start, *tokenizer.encode("2+3"), end]
    expected = call + [output_start, *tokenizer.encode("5"), output_end, *tokenizer.encode("!")]
    # Greedy prediction after the tool call is EOS. Forced calculator output must take priority.
    next_id = torch.full((tokenizer.get_vocab_size(),), stop, dtype=torch.long)
    for previous, token in zip([x, *call], call):
        next_id[previous] = token
    next_id[output_end] = expected[-1]
    next_id[a] = a
    next_id[b] = bos

    class Scripted:
        config = GPTConfig(n_layer=2, n_head=1, n_kv_head=1, n_embd=32)
        cache_layers = 4
        rotary_seq_len = capacity

        def get_device(self):
            return torch.device("cpu")

        def _forward_hidden(self, ids, kv_cache):
            assert kv_cache.n_layers == self.cache_layers
            self.calls.append(ids.clone())
            kv_cache.advance(ids.size(1))
            return ids

        def _compute_logits(self, ids):
            return torch.nn.functional.one_hot(next_id[ids], tokenizer.get_vocab_size()).float()

        def forward(self, ids, kv_cache):
            return self._compute_logits(self._forward_hidden(ids, kv_cache))

    model = Scripted()
    # The first prompt contains a stop marker in its teacher-forced suffix.
    prompts = [[bos, x, end, stop, b], [bos, x], [bos, x, a]]
    model.calls = []
    outputs, positions = decode(model, tokenizer, prompts, budget)
    assert positions == sum(ids.numel() for ids in model.calls)
    if budget:
        assert model.calls[0].shape == (3, 2)
        inputs = torch.cat(model.calls, dim=1).tolist()
        for prompt, tokens in zip(prompts, inputs):
            assert tokens[:len(prompt)] == prompt
    assert outputs[0] == []
    assert outputs[1] == expected[:budget if capacity is None else capacity - 1]
    assert outputs[2] == [a] * (budget if capacity is None else capacity - 2)
    assert outputs == _individual(model, tokenizer, prompts, budget)


def test_loop_cache_matches_single_prompt_engine(monkeypatch, tokenizer):
    monkeypatch.setattr("nanochat.gpt.COMPUTE_DTYPE", torch.float32)
    monkeypatch.setattr("nanochat.engine.COMPUTE_DTYPE", torch.float32)
    monkeypatch.setattr("scripts.loop_decode.COMPUTE_DTYPE", torch.float32)
    monkeypatch.setattr("nanochat.flash_attention.USE_FA3", False)
    torch.manual_seed(48)
    base = GPT(GPTConfig(sequence_len=512, n_layer=4, n_head=4, n_kv_head=2,
                         n_embd=32, vocab_size=tokenizer.get_vocab_size()))
    base.init_weights()
    with torch.no_grad():
        base.lm_head.weight.normal_(std=0.1)
        base.smear_lambda.fill_(0.3)
        for layer in base.transformer.h:
            layer.attn.c_proj.weight.normal_(std=0.12)
    model = LoopGPT.from_base(base.eval(), LoopSpec(1, 2, "output", "dynamic", 0.25, 2))
    prompts = [tokenizer.encode(text) for text in ("ab", "12345", "longer prompt")]
    outputs, positions = decode(model, tokenizer, prompts, 6)
    assert outputs == _individual(model, tokenizer, prompts, 6)
    assert positions == len(prompts) * max(
        len(p) + len(o) - int(len(o) == 6) for p, o in zip(prompts, outputs)
    )

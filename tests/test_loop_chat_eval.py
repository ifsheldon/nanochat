"""Exercise paired ChatCORE sampling and the real generation path without downloads."""

import json
import subprocess

import pyarrow as pa
import pytest
import torch

from nanochat.gpt import GPTConfig
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS
from scripts.loop_chat_eval import evaluate
from tasks.common import HubDataset


@pytest.fixture(scope="module")
def tokenizer():
    return RustBPETokenizer.train_from_iterator(iter(["A B C D"] * 8), 256 + len(SPECIAL_TOKENS))


def _items(folder):
    return [json.loads(line) for line in (folder / "chat_items.jsonl").read_text().splitlines()]


def test_paired_questions_use_last_unpadded_position_and_only_valid_choices(tmp_path, monkeypatch, tokenizer):
    dataset = HubDataset(pa.Table.from_pylist([
        {"question": "Q" * n, "choices": {"text": list("xyzw"[:n % 2 + 3]), "label": list("ABCD"[:n % 2 + 3])},
         "answerKey": "B"}
        for n in range(1, 10)
    ]))
    monkeypatch.setattr("tasks.arc.load_hub_dataset", lambda *args, **kwargs: dataset)

    class Choices(torch.nn.Module):
        cache_layers = 2

        def get_device(self):
            return torch.device("cpu")

        def _forward_hidden(self, ids):
            return ids

        def _compute_logits(self, ids):
            logits = torch.zeros(*ids.shape, tokenizer.get_vocab_size())
            logits[..., tokenizer.encode("X")[0]] = 3.0  # invalid answer
            logits[..., tokenizer.encode("A")[0]] = 1.0  # would win at padding
            logits[..., tokenizer.encode("B")[0]] = 2.0 * (ids == tokenizer.encode_special("<|assistant_start|>"))
            return logits

    model = Choices()
    samples = []
    for batch_size in (1, 3):
        folder = tmp_path / str(batch_size)
        result = evaluate(model, tokenizer, folder, tasks=["ARC-Easy"], limit=5, batch_size=batch_size,
                          seed=7, max_tokens=10)
        assert result["results"] == {"ARC-Easy": 1.0}
        assert result["chatcore"] is None
        assert model.training
        rows = _items(folder)
        expected = dataset.shuffle(seed=42)
        for row in rows:
            count = len(expected[row["index"]]["choices"]["label"])
            assert row["choice_logits"] == [1.0, 2.0] + [0.0] * (count - 2)
            assert row["gold_index"] == 1
        samples.append([item["index"] for item in rows])
    assert len(set(samples[0])) == 5
    assert samples[0] == samples[1]


@pytest.mark.parametrize("max_tokens, passed, positions", [(8, True, 7), (6, False, 5)])
def test_gsm8k_greedy_generation_keeps_separate_loop_caches_and_counts_truncation(
    tmp_path, monkeypatch, tokenizer, max_tokens, passed, positions,
):
    dataset = HubDataset(pa.Table.from_pylist([{"question": "Two dozen?", "answer": "#### 24"}]))
    monkeypatch.setattr("tasks.gsm8k.load_hub_dataset", lambda *args, **kwargs: dataset)
    response = tokenizer.encode("#### 24") + [tokenizer.encode_special("<|assistant_end|>")]

    class Scripted(torch.nn.Module):
        config = GPTConfig(n_layer=2, n_head=1, n_kv_head=1, n_embd=32)
        cache_layers = 4
        step = 0

        def get_device(self):
            return torch.device("cpu")

        def _forward_hidden(self, ids, kv_cache):
            if kv_cache.get_pos() == 0:
                prompt = tokenizer.decode(ids[0].tolist())
                assert "#### <answer>" in prompt and "#### 24" not in prompt
                kv_cache.get_layer_cache(3)[0][0, 0, 0, 0] = 1.0
            else:
                assert kv_cache.get_layer_cache(3)[0][0, 0, 0, 0] == 1.0
            kv_cache.advance(ids.size(1))
            return ids

        def _compute_logits(self, ids):
            logits = torch.zeros(*ids.shape, tokenizer.get_vocab_size())
            logits[:, response[self.step]] = 1.0
            self.step += 1
            return logits

    result = evaluate(Scripted(), tokenizer, tmp_path, tasks=["GSM8K"], limit=-1, batch_size=2,
                      seed=7, max_tokens=max_tokens)
    item, = _items(tmp_path)
    assert item["correct"] is passed
    assert item["truncated"] is not passed
    assert item["forward_positions"] == item["prompt_tokens"] + positions
    assert result["tasks"]["GSM8K"]["generation_tokens"] == min(7, max_tokens)
    assert json.loads((tmp_path / "chat_summary.json").read_text()) == result


def test_humaneval_isolated_grading_aborts_on_infrastructure_failure(tmp_path, monkeypatch, tokenizer):
    dataset = HubDataset(pa.Table.from_pylist([{
        "prompt": "from math import isqrt\n\ndef root(n):\n", "entry_point": "root",
        "canonical_solution": "    return isqrt(n)", "test": "def check(fn):\n    assert fn(4) == 2",
    }]))
    monkeypatch.setattr("tasks.humaneval.load_hub_dataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr("tasks.humaneval.execute_code", lambda code: pytest.fail("Executed code on the host"))
    answer = tokenizer.encode("```python\ndef root(n):\n    return isqrt(n)\n```")
    monkeypatch.setattr("scripts.loop_chat_eval.decode", lambda *args: ([answer], 100))

    def failed_docker(command, *, input, **kwargs):
        assert "from math import isqrt" in input and "return isqrt(n)" in input and "check(root)" in input
        assert "```" not in input
        assert command[0] == "docker" and command[command.index("--network") + 1] == "none"
        assert "--read-only" in command and "--mount" not in command and "-v" not in command
        return subprocess.CompletedProcess(command, 125)

    monkeypatch.setattr("scripts.loop_chat_eval.subprocess.run", failed_docker)
    model = torch.nn.Module()
    model.cache_layers = 2
    model.get_device = lambda: torch.device("cpu")
    with pytest.raises(RuntimeError, match="HumanEval container failed"):
        evaluate(model, tokenizer, tmp_path, tasks=["HumanEval"], limit=-1, batch_size=1, seed=7, max_tokens=64)
    assert _items(tmp_path) == []
    assert model.training

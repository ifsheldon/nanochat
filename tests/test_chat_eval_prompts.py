"""Exercise the prompts and graders together, without model weights or downloads."""

from types import SimpleNamespace

import pyarrow as pa
import pytest
import torch

from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS
from scripts import chat_eval, rlm_chat_eval
from tasks.common import HubDataset
from tasks.gsm8k import GSM8K
from tasks.humaneval import HumanEval
from tasks.releases import HUMANEVAL_PLUS, Release


@pytest.fixture(scope="module")
def tokenizer():
    return RustBPETokenizer.train_from_iterator(iter(["def f(x): return x"] * 8), 256 + len(SPECIAL_TOKENS))


@pytest.fixture(params=["base", "rlm"])
def evaluate(request, tokenizer):
    def run(task, completion):
        prompts = []

        def generate_batch(tokens, **kwargs):
            prompts.append(tokenizer.decode(tokens))
            return [tokens + tokenizer.encode(completion)], None

        engine = SimpleNamespace(generate_batch=generate_batch)
        settings = dict(num_samples=1, max_new_tokens=512, temperature=0.0, top_k=50)
        if request.param == "base":
            model = SimpleNamespace(get_device=lambda: torch.device("cpu"))
            assert chat_eval.run_generative_eval(task, tokenizer, model, engine, **settings) == 1.0
        else:
            assert rlm_chat_eval.run_generative_eval(
                type(task).__name__, task, tokenizer, engine, **settings,
            ) == (1, 1)
        return prompts[0]

    return run


def test_humaneval_instructs_model_but_grades_with_original_imports(monkeypatch, evaluate):
    code = 'from math import isqrt\n\ndef root(n):\n    """Return the integer square root."""\n'
    dataset = HubDataset(pa.Table.from_pylist([{
        "prompt": code, "entry_point": "root", "canonical_solution": "    return int(n ** 0.5)",
        "test": "def check(candidate):\n    assert candidate(15) == 3",
    }]))
    monkeypatch.setattr("tasks.humaneval.load_hub_dataset", lambda *args, **kwargs: dataset)
    task = HumanEval()
    # The completion can only pass if the grader still sees the original leading import.
    prompt = evaluate(task, "def root(n):\n    return isqrt(n)")
    assert task[0]["messages"][0]["content"] == code
    assert "Complete the following Python function" in prompt
    assert "single Python code block" in prompt
    assert f"\n\n{code}<|user_end|><|assistant_start|>" in prompt
    assert "n ** 0.5" not in prompt


def test_humaneval_plus_uses_only_the_published_user_turn_and_grades_with_raw_imports(monkeypatch, evaluate):
    code = 'from math import isqrt\n\ndef root(n):\n    """Return the integer square root."""\n'
    # A distinct instruction catches any attempt to rebuild the prompt in Python.
    user = f"Implement this function in a Python block.\n\n{code}"
    splits = {
        "conversation/test/00000.parquet": {"messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": "Reference solution"},
        ]},
        "completion/test/00000.parquet": {
            "prompt": code, "test": "def check(candidate):\n    assert candidate(15) == 3",
        },
    }

    def load(release, name):
        assert release == HUMANEVAL_PLUS
        return HubDataset(pa.Table.from_pylist([dict(task_id="HumanEval/0", entry_point="root", **splits[name])]))

    monkeypatch.setattr(Release, "load", load)
    prompt = evaluate(HumanEval(plus=True), "```python\ndef root(n):\n    return isqrt(n)\n```")
    assert prompt == f"<|bos|><|user_start|>{user}<|user_end|><|assistant_start|>"


def test_gsm8k_appends_answer_format_only_at_evaluation(monkeypatch, evaluate):
    question = "How many eggs are in two dozen?"
    dataset = HubDataset(pa.Table.from_pylist([{
        "question": question, "answer": "Two dozen is <<2*12=24>>24.\n#### 24",
    }]))
    monkeypatch.setattr("tasks.gsm8k.load_hub_dataset", lambda *args, **kwargs: dataset)
    task = GSM8K("main", "test")
    prompt = evaluate(task, "#### 24")
    assert task[0]["messages"][0]["content"] == question
    assert f"<|user_start|>{question}\n\nSolve the problem step by step." in prompt
    assert "#### <answer>.<|user_end|><|assistant_start|>" in prompt
    assert "24" not in prompt

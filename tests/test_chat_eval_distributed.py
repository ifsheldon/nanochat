"""
Distributed evaluation tests for scripts/chat_eval.py (Finding 16):
verifies multi-rank error propagation before score all-reduce using CPU/Gloo workers.

python -m pytest tests/test_chat_eval_distributed.py -v
"""

from datetime import timedelta
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import nanochat.execution as execution
from scripts.chat_eval import run_categorical_eval, run_generative_eval
from tasks.humaneval import HumanEval


class _DummyModel:
    def __init__(self, vocab_size=8, preferred_token=1):
        self.vocab_size = vocab_size
        self.preferred_token = preferred_token

    def get_device(self):
        return torch.device("cpu")

    def __call__(self, prompt_ids):
        batch, seq_len = prompt_ids.shape
        logits = torch.zeros(batch, seq_len, self.vocab_size)
        logits[:, :, self.preferred_token] = 5.0
        return logits


class _DummyTokenizer:
    def get_bos_token_id(self):
        return 0

    def render_for_completion(self, conversation):
        return [1, 2]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)

    def encode(self, text):
        return [{"A": 1, "B": 2}[text]]


class _DummyEngine:
    def __init__(self, completions_by_prompt_idx):
        self.completions_by_prompt_idx = completions_by_prompt_idx
        self.call_count = 0

    def generate_batch(self, encoded_prompt, num_samples, max_tokens, temperature, top_k):
        text = self.completions_by_prompt_idx[self.call_count]
        self.call_count += 1
        tokens = list(encoded_prompt) + [ord(ch) for ch in text]
        return [tokens], None


class _FakeHumanEvalTask(HumanEval):
    def __init__(self, problems):
        self.plus = False
        self.start = 0
        self.stop = None
        self.step = 1
        self.problems = problems

    def num_examples(self):
        return len(self.problems)

    def get_example(self, index):
        return self.problems[index]


class _FakeCategoricalTask:
    eval_type = "categorical"

    def __init__(self, fail_on_index=None):
        self.fail_on_index = fail_on_index

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return {"index": index, "letters": ("A", "B")}

    def evaluate(self, conversation, predicted_letter):
        if self.fail_on_index is not None and conversation["index"] == self.fail_on_index:
            raise RuntimeError("injected categorical rank failure")
        return predicted_letter == "A"


def _humaneval_problems():
    return [
        {
            "messages": [{"role": "user", "content": "def add(a, b):\n"}],
            "imports": "",
            "entry_point": "add",
            "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
        },
        {
            "messages": [{"role": "user", "content": "def mul(a, b):\n"}],
            "imports": "",
            "entry_point": "mul",
            "test": "def check(candidate):\n    assert candidate(2, 3) == 6\n",
        },
    ]


def _generative_worker(rank, world_size, rendezvous, result_dir, inject_setup_failure_rank):
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=10),
    )
    try:
        task = _FakeHumanEvalTask(_humaneval_problems())
        # Rank 0 solves problem 0 (passing), rank 1 solves problem 1 (failing check on happy path)
        completion = "def add(a, b):\n    return a + b\n" if rank == 0 else "def mul(a, b):\n    return a - b\n"
        engine = _DummyEngine([completion])
        tokenizer = _DummyTokenizer()
        model = _DummyModel()

        patch_ctx = (
            patch.object(execution, "GUARD", "raise ValueError('injected setup failure')")
            if inject_setup_failure_rank == rank
            else patch.object(execution, "GUARD", execution.GUARD)
        )
        with patch_ctx:
            try:
                acc = run_generative_eval(
                    task,
                    tokenizer,
                    model,
                    engine,
                    num_samples=1,
                    max_new_tokens=16,
                    temperature=0.0,
                    top_k=1,
                )
                payload = {"status": "ok", "accuracy": acc}
            except RuntimeError as exc:
                payload = {"status": "error", "message": str(exc)}
        Path(result_dir, f"rank_{rank}.json").write_text(json.dumps(payload), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def _categorical_worker(rank, world_size, rendezvous, result_dir, fail_rank):
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=10),
    )
    try:
        task = _FakeCategoricalTask(fail_on_index=fail_rank)
        try:
            acc = run_categorical_eval(task, _DummyTokenizer(), _DummyModel(), batch_size=1)
            payload = {"status": "ok", "accuracy": acc}
        except RuntimeError as exc:
            payload = {"status": "error", "message": str(exc)}
        Path(result_dir, f"rank_{rank}.json").write_text(json.dumps(payload), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_distributed_humaneval_happy_path(tmp_path):
    mp.spawn(
        _generative_worker,
        args=(2, str(tmp_path / "rendezvous"), str(tmp_path), None),
        nprocs=2,
        join=True,
    )
    for rank in (0, 1):
        payload = json.loads((tmp_path / f"rank_{rank}.json").read_text(encoding="utf-8"))
        assert payload["status"] == "ok"
        assert payload["accuracy"] == pytest.approx(0.5)


def test_distributed_humaneval_setup_failure_on_one_rank_aborts_all_ranks(tmp_path):
    # Finding 16 acceptance check: inject setup failure on rank 1 of a 2-rank evaluation;
    # every rank must abort cleanly with RuntimeError instead of hanging or scoring 0.00%.
    mp.spawn(
        _generative_worker,
        args=(2, str(tmp_path / "rendezvous"), str(tmp_path), 1),
        nprocs=2,
        join=True,
    )
    rank0 = json.loads((tmp_path / "rank_0.json").read_text(encoding="utf-8"))
    rank1 = json.loads((tmp_path / "rank_1.json").read_text(encoding="utf-8"))
    assert rank0["status"] == "error"
    assert rank1["status"] == "error"
    assert "Sandbox guard setup failed" in rank1["message"]
    assert "rank 1" in rank0["message"]


def test_distributed_categorical_eval_propagates_rank_error(tmp_path):
    mp.spawn(
        _categorical_worker,
        args=(2, str(tmp_path / "rendezvous"), str(tmp_path), 1),
        nprocs=2,
        join=True,
    )
    rank0 = json.loads((tmp_path / "rank_0.json").read_text(encoding="utf-8"))
    rank1 = json.loads((tmp_path / "rank_1.json").read_text(encoding="utf-8"))
    assert rank0["status"] == "error"
    assert rank1["status"] == "error"
    assert "injected categorical rank failure" in rank1["message"]
    assert "rank 1" in rank0["message"]

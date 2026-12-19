"""Regression tests for Findings #3 (base_train), #13 (chat_sft), #24 (base_train), #25 (chat_rl), and #26 (chat_sft)."""

from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import nanochat.checkpoint_manager as cm
import nanochat.common as common_module
import nanochat.dataloader as dataloader_module
import nanochat.dataset as dataset_module
import nanochat.gpt as gpt_module
import nanochat.loss_eval as loss_eval_module
import nanochat.optim as optim_module
import nanochat.sft_dataloader as sft_dataloader_module
from nanochat.sft_dataloader import SFTDataState
import nanochat.tokenizer as tokenizer_module
from nanochat.checkpoint_manager import find_last_step, load_checkpoint, load_model, save_checkpoint
from nanochat.gpt import GPT, GPTConfig
from nanochat.optim import MuonAdamW
import scripts.chat_eval as chat_eval_module
import tasks.gsm8k as gsm8k_module
import tasks.mmlu as mmlu_module
import tasks.smoltalk as smoltalk_module


@pytest.fixture(autouse=True, scope="module")
def _reset_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


class _GlooWork:
    """Adapter for Gloo Work objects lacking get_future()."""

    def __init__(self, work):
        self.work = work

    def get_future(self):
        return self

    def wait(self):
        return self.work.wait()


def _gloo_collective(function, reduction_input=None):
    def call(*args, **kwargs):
        if reduction_input is not None and kwargs.get("op") == dist.ReduceOp.AVG:
            args[reduction_input].div_(dist.get_world_size(kwargs.get("group")))
            kwargs["op"] = dist.ReduceOp.SUM
        work = function(*args, **kwargs)
        return _GlooWork(work) if kwargs.get("async_op") else work
    return call


@contextmanager
def _cpu_execution(distributed=False):
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with ExitStack() as stack:
        for module in (common_module, gpt_module, optim_module):
            stack.enter_context(patch.object(module, "COMPUTE_DTYPE", torch.float32))
        for name in ("adamw_step_fused", "muon_step_fused"):
            fn = getattr(optim_module, name)
            if hasattr(fn, "_torchdynamo_orig_callable"):
                stack.enter_context(patch.object(optim_module, name, fn._torchdynamo_orig_callable))
        if distributed:
            for name, reduction_input in (("all_reduce", 0), ("reduce_scatter_tensor", 1), ("all_gather_into_tensor", None)):
                stack.enter_context(patch.object(dist, name, _gloo_collective(getattr(dist, name), reduction_input)))
        try:
            yield
        finally:
            torch.set_num_threads(prev_threads)


class _TinyTokenizer:
    def __init__(self, vocab_size=64):
        self._vocab_size = vocab_size

    def get_vocab_size(self):
        return self._vocab_size

    def get_bos_token_id(self):
        return 0

    def encode_special(self, name):
        return 1

    def render_for_completion(self, conversation):
        return [0, 2, 3, 1]

    def decode(self, tokens):
        return "42"

    def __call__(self, text, prepend=None):
        return [0, 2, 3]


def _snapshot_dir(directory: Path):
    return {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in sorted(directory.iterdir())
        if path.is_file()
    }


def _fake_base_loader(batch_size, seq_len, vocab_size, device, with_state=True):
    step = 0
    while True:
        step += 1
        x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
        y = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
        if with_state:
            yield x, y, {"epoch": 0, "pq_idx": 0, "rg_idx": step}
        else:
            yield x, y


@contextmanager
def _patched_script_env(monkeypatch, base_dir, argv, *, eval_bpb_fn=None, compile_noop=True):
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(base_dir))
    monkeypatch.setattr(sys, "argv", argv)
    tok = _TinyTokenizer(64)
    monkeypatch.setattr(tokenizer_module, "get_tokenizer", lambda: tok)
    monkeypatch.setattr(tokenizer_module, "get_token_bytes", lambda device="cpu": torch.ones(64, dtype=torch.int32, device=device))
    monkeypatch.setattr(cm, "get_tokenizer", lambda: tok)
    if compile_noop:
        monkeypatch.setattr(torch, "compile", lambda model, **kwargs: model)
    if eval_bpb_fn is not None:
        monkeypatch.setattr(loss_eval_module, "evaluate_bpb", eval_bpb_fn)
    yield tok


def _run_base_train(monkeypatch, base_dir, extra_args):
    argv = [
        "scripts.base_train",
        "--device-type=cpu",
        "--run=dummy",
        "--depth=2",
        "--aspect-ratio=16",
        "--head-dim=16",
        "--device-batch-size=1",
        "--target-param-data-ratio=-1",
        "--core-metric-every=-1",
        "--sample-every=-1",
        "--model-tag=d2-test",
        *extra_args,
    ]
    monkeypatch.setattr(
        dataloader_module,
        "tokenizing_distributed_data_loader_with_state_bos_bestfit",
        lambda tok, bs, seq_len, split="train", device="cpu", resume_state_dict=None: _fake_base_loader(bs, seq_len, 64, device, with_state=True),
    )
    monkeypatch.setattr(
        dataloader_module,
        "tokenizing_distributed_data_loader_bos_bestfit",
        lambda tok, bs, seq_len, split="val", device="cpu": _fake_base_loader(bs, seq_len, 64, device, with_state=False),
    )
    with _patched_script_env(
        monkeypatch,
        base_dir,
        argv,
        eval_bpb_fn=lambda model, loader, steps, token_bytes: 1.25,
    ):
        runpy.run_module("scripts.base_train", run_name="__main__")


def test_base_train_resume_rejects_window_and_seq_len_and_handles_unmeasured_min_val_bpb(tmp_path, monkeypatch, capsys):
    base_dir = tmp_path / "run"
    # Step 0 -> pause at step 1 with --eval-every=-1 (Finding #24: min_val_bpb is None, strict JSON succeeds)
    _run_base_train(
        monkeypatch,
        base_dir,
        [
            "--max-seq-len=32",
            "--window-pattern=SL",
            "--total-batch-size=32",
            "--num-iterations=2",
            "--stop-after-step=1",
            "--eval-every=-1",
        ],
    )
    ckpt_dir = base_dir / "base_checkpoints" / "d2-test"
    meta1 = json.loads((ckpt_dir / "meta_000001.json").read_text(encoding="utf-8"))
    assert meta1["val_bpb"] is None
    assert meta1["loop_state"]["min_val_bpb"] is None
    snapshot_before = _snapshot_dir(ckpt_dir)

    # Finding #3: changing only window_pattern fails before loading weights or touching files
    load_called = {"count": 0}
    orig_load = cm.load_checkpoint

    def spy_load(*args, **kwargs):
        load_called["count"] += 1
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(cm, "load_checkpoint", spy_load)
    with pytest.raises(ValueError, match="window_pattern"):
        _run_base_train(
            monkeypatch,
            base_dir,
            [
                "--max-seq-len=32",
                "--window-pattern=L",
                "--total-batch-size=32",
                "--num-iterations=2",
                "--resume-from-step=1",
                "--eval-every=-1",
            ],
        )
    assert load_called["count"] == 0
    assert _snapshot_dir(ckpt_dir) == snapshot_before

    # Finding #3: changing only --max-seq-len (sequence_len) fails before loading weights or touching files
    with pytest.raises(ValueError, match="sequence_len"):
        _run_base_train(
            monkeypatch,
            base_dir,
            [
                "--max-seq-len=64",
                "--window-pattern=SL",
                "--total-batch-size=32",
                "--num-iterations=2",
                "--resume-from-step=1",
                "--eval-every=-1",
            ],
        )
    assert load_called["count"] == 0
    assert _snapshot_dir(ckpt_dir) == snapshot_before
    monkeypatch.undo()

    # Finding #24 + #3: resume with --eval-every=-1 and a supported batch-budget change (32 -> 64)
    capsys.readouterr()
    _run_base_train(
        monkeypatch,
        base_dir,
        [
            "--max-seq-len=32",
            "--window-pattern=SL",
            "--total-batch-size=64",
            "--num-iterations=2",
            "--resume-from-step=1",
            "--eval-every=-1",
        ],
    )
    out_disabled = capsys.readouterr().out
    assert "Minimum validation bpb" not in out_disabled
    meta2 = json.loads((ckpt_dir / "meta_000002.json").read_text(encoding="utf-8"))
    assert meta2["val_bpb"] is None
    assert meta2["loop_state"]["min_val_bpb"] is None

    # Finding #24: resume from step 1 with validation enabled -> first finite measurement becomes minimum
    _run_base_train(
        monkeypatch,
        base_dir,
        [
            "--max-seq-len=32",
            "--window-pattern=SL",
            "--total-batch-size=32",
            "--num-iterations=2",
            "--resume-from-step=1",
            "--eval-every=1",
            "--eval-tokens=32",
        ],
    )
    out_enabled = capsys.readouterr().out
    assert "Minimum validation bpb: 1.250000" in out_enabled
    meta2_eval = json.loads((ckpt_dir / "meta_000002.json").read_text(encoding="utf-8"))
    assert meta2_eval["val_bpb"] == 1.25
    assert meta2_eval["loop_state"]["min_val_bpb"] == 1.25


def test_base_train_resume_rebases_global_rg_idx_when_earlier_shard_changed(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    class _ParquetTokenizer(_TinyTokenizer):
        def encode(self, documents, prepend=None, num_threads=1):
            bos = self.get_bos_token_id() if prepend is None else prepend
            return [[bos, *(int(tok) % self._vocab_size for tok in doc.split())] for doc in documents]

    data_dir = tmp_path / "parquet_data"
    data_dir.mkdir()
    schema = pa.schema([("text", pa.string())])

    def write_shard(idx, row_groups):
        with pq.ParquetWriter(data_dir / f"shard_{idx:05d}.parquet", schema) as writer:
            for rg in row_groups:
                writer.write_table(pa.table({"text": rg}, schema=schema))

    # Original shards: shard 0 has 2 nonempty row groups (global 0..1), shard 1 has [nonempty, empty, nonempty, nonempty].
    # Give shard 1 rg 3 and shard 2 rg 0 enough documents to fill base_train's default buffer_size=1000 in one row group.
    write_shard(0, [["2 3 4 5 6 7 8 9 10"], ["11 12 13 14 15 16 17 18 19"]])
    write_shard(1, [["20 21 22 23 24 25 26 27 28"], [], ["29 30 31 32 33 34 35 36 37"], ["38 39 40 41 42 43 44 45 46"] * 1024])
    write_shard(2, [["1 2 3 4 5 6 7 8 9"] * 1024])
    write_shard(3, [["50 51 52 53 54 55 56 57 58"]])  # val shard

    base_dir = tmp_path / "base_run"
    config = GPTConfig(
        sequence_len=8, vocab_size=64, n_layer=2, n_head=2, n_kv_head=2, n_embd=32, window_pattern="L",
    )
    model = GPT(config)
    model.init_weights()
    opt = model.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02, weight_decay=0.1)
    ckpt_dir = base_dir / "base_checkpoints" / "d2-test"
    # Saved cursor at shard 1 physical rg_idx=2, stale global_rg_idx=3 (from 2 nonempty row groups in shard 0).
    save_checkpoint(
        ckpt_dir,
        1,
        model.state_dict(),
        opt.state_dict(),
        {
            "step": 1,
            "val_bpb": None,
            "model_config": asdict(config),
            "user_config": {"embedding_lr": 0.2, "unembedding_lr": 0.004, "matrix_lr": 0.02},
            "device_batch_size": 1,
            "max_seq_len": 8,
            "total_batch_size": 8,
            "dataloader_state_dict": {"pq_idx": 1, "rg_idx": 2, "epoch": 1, "global_rg_idx": 3},
            "loop_state": {"min_val_bpb": None, "smooth_train_loss": 0.0, "total_training_time": 0.0},
        },
        rank=0,
    )

    # Change earlier shard 0 before resume: now 1 empty + 3 nonempty row groups.
    write_shard(0, [[], ["2 3 4 5 6 7 8 9 10"], ["11 12 13 14 15 16 17 18 19"], ["20 21 22 23 24 25 26 27 28"]])

    observed_states = []
    real_loader = dataloader_module.tokenizing_distributed_data_loader_with_state_bos_bestfit

    def spy_loader(*args, **kwargs):
        assert kwargs.get("inventory_matches", False) is False
        for x, y, state in real_loader(*args, **kwargs):
            observed_states.append(dict(state))
            yield x, y, state

    monkeypatch.setattr(dataset_module, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(dataloader_module, "tokenizing_distributed_data_loader_with_state_bos_bestfit", spy_loader)
    argv = [
        "scripts.base_train",
        "--device-type=cpu",
        "--run=dummy",
        "--depth=2",
        "--aspect-ratio=16",
        "--head-dim=16",
        "--max-seq-len=8",
        "--window-pattern=L",
        "--device-batch-size=1",
        "--total-batch-size=8",
        "--num-iterations=2",
        "--resume-from-step=1",
        "--eval-every=-1",
        "--core-metric-every=-1",
        "--sample-every=-1",
        "--target-param-data-ratio=-1",
        "--model-tag=d2-test",
    ]
    tok = _ParquetTokenizer(64)
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(base_dir))
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(tokenizer_module, "get_tokenizer", lambda: tok)
    monkeypatch.setattr(tokenizer_module, "get_token_bytes", lambda device="cpu": torch.ones(64, dtype=torch.int32, device=device))
    monkeypatch.setattr(cm, "get_tokenizer", lambda: tok)
    monkeypatch.setattr(torch, "compile", lambda m, **kwargs: m)
    with _cpu_execution():
        runpy.run_module("scripts.base_train", run_name="__main__")

    # Shard 0 has 3 nonempty + shard 1 up to rg_idx=2 has 2 nonempty -> resumed yield and saved cursor rebase to global 5.
    assert observed_states[0] == {"pq_idx": 1, "rg_idx": 3, "epoch": 1, "global_rg_idx": 5}
    meta2 = json.loads((ckpt_dir / "meta_000002.json").read_text(encoding="utf-8"))
    assert meta2["dataloader_state_dict"] == {"pq_idx": 1, "rg_idx": 3, "epoch": 1, "global_rg_idx": 5}


def _seed_base_checkpoint(base_dir, *, step=1, model_tag="d2", muon_wd=0.15, base_lr=1e-5, rank=0, weight_val=None):
    config = GPTConfig(
        sequence_len=32,
        vocab_size=64,
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=32,
        window_pattern="L",
    )
    model = GPT(config)
    model.init_weights()
    if weight_val is not None:
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(weight_val)
    optimizer = model.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02, weight_decay=muon_wd)
    # Run one update so momentum buffers and step counters exist in state_dict
    x = torch.randint(0, 64, (1, 16))
    y = torch.randint(0, 64, (1, 16))
    loss = model(x, y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    for group in optimizer.param_groups:
        group["lr"] = base_lr
        if group["kind"] == "muon":
            group["weight_decay"] = muon_wd
    ckpt_dir = Path(base_dir) / "base_checkpoints" / model_tag
    save_checkpoint(
        ckpt_dir,
        step,
        model.state_dict(),
        optimizer.state_dict(),
        {
            "step": step,
            "val_bpb": None,
            "model_config": asdict(config),
            "user_config": {"embedding_lr": 0.3, "unembedding_lr": 0.004, "matrix_lr": 0.02},
            "device_batch_size": 1,
            "max_seq_len": 32,
            "total_batch_size": 32,
        },
        rank=rank,
    )
    return ckpt_dir, optimizer.state_dict(), asdict(config)


def _patch_sft_tasks_and_loader(monkeypatch, *, fail_on_val_factory=False, eval_calls=None, chatcore_calls=None):
    class _FakeTask:
        def __init__(self, length):
            self._length = length

        def __len__(self):
            return self._length

    def make_smoltalk(split="train", **kwargs):
        if fail_on_val_factory and split == "test":
            raise AssertionError("SmolTalk validation dataset must not be constructed when --eval-every <= 0")
        return _FakeTask(20)

    def make_mmlu(subset="all", split="auxiliary_train", **kwargs):
        if fail_on_val_factory and split == "test":
            raise AssertionError("MMLU validation dataset must not be constructed when --eval-every <= 0")
        return _FakeTask(10)

    def make_gsm8k(subset="main", split="train", **kwargs):
        if fail_on_val_factory and split == "test":
            raise AssertionError("GSM8K validation dataset must not be constructed when --eval-every <= 0")
        return _FakeTask(10)

    monkeypatch.setattr(smoltalk_module, "SmolTalk", make_smoltalk)
    monkeypatch.setattr(mmlu_module, "MMLU", make_mmlu)
    monkeypatch.setattr(gsm8k_module, "GSM8K", make_gsm8k)
    monkeypatch.setattr("tasks.humaneval.PythonCompletion", lambda: _FakeTask(2))

    def fake_sft_loader(dataset, tok, bs, seq_len, device, rank=0, world_size=1, buffer_size=100, crop_long_conversations=True):
        consumed = 0
        while True:
            consumed += 1
            x = torch.randint(0, 64, (bs, seq_len), device=device)
            y = torch.randint(0, 64, (bs, seq_len), device=device)
            yield x, y, SFTDataState(consumed=consumed, epoch=1)

    monkeypatch.setattr(sft_dataloader_module, "sft_data_loader_bos_bestfit", fake_sft_loader)

    def fake_eval_bpb(model, val_loader, eval_steps, token_bytes):
        if fail_on_val_factory:
            raise AssertionError("evaluate_bpb must not be called when --eval-every <= 0")
        if eval_calls is not None:
            eval_calls.append(len(eval_calls))
        return 1.5

    def fake_chat_eval(task_name, model, tok, engine, batch_size=1, max_problems=None):
        if chatcore_calls is not None:
            chatcore_calls.append(task_name)
        return 0.5

    monkeypatch.setattr(chat_eval_module, "run_chat_eval", fake_chat_eval)
    return fake_eval_bpb


def test_chat_sft_disabled_validation_and_interval_overlap(tmp_path, monkeypatch, capsys):
    base_dir = tmp_path / "run"
    _seed_base_checkpoint(base_dir, step=1, model_tag="d2")

    # 1) Disabled validation: validation-data factory fails if called, final checkpoint has val_bpb=None
    fake_eval = _patch_sft_tasks_and_loader(monkeypatch, fail_on_val_factory=True)
    argv = [
        "scripts.chat_sft",
        "--device-type=cpu",
        "--model-tag=d2",
        "--model-step=1",
        "--num-iterations=1",
        "--eval-every=-1",
        "--chatcore-every=-1",
        "--device-batch-size=1",
        "--total-batch-size=32",
        "--max-seq-len=32",
        "--crop-long-conversations",
    ]
    with _cpu_execution(), _patched_script_env(monkeypatch, base_dir, argv, eval_bpb_fn=fake_eval):
        runpy.run_module("scripts.chat_sft", run_name="__main__")

    out = capsys.readouterr().out
    assert "Minimum validation bpb: unmeasured" in out
    sft_dir = base_dir / "chatsft_checkpoints" / "d2"
    assert find_last_step(sft_dir) == 1
    _, _, sft_meta = load_checkpoint(sft_dir, 1, "cpu")
    assert sft_meta["step"] == 1
    assert sft_meta["val_bpb"] is None

    # 2) Validation enabled with last step on interval (step 0 + single final measurement at step 2),
    #    and ChatCORE cadence remains independent.
    eval_calls = []
    chatcore_calls = []
    fake_eval = _patch_sft_tasks_and_loader(monkeypatch, eval_calls=eval_calls, chatcore_calls=chatcore_calls)
    argv_enabled = [
        "scripts.chat_sft",
        "--device-type=cpu",
        "--model-tag=d2",
        "--model-step=1",
        "--num-iterations=2",
        "--eval-every=2",
        "--eval-tokens=32",
        "--chatcore-every=1",
        "--chatcore-max-cat=1",
        "--chatcore-max-sample=1",
        "--device-batch-size=1",
        "--total-batch-size=32",
        "--max-seq-len=32",
        "--crop-long-conversations",
    ]
    with _cpu_execution(), _patched_script_env(monkeypatch, base_dir, argv_enabled, eval_bpb_fn=fake_eval):
        runpy.run_module("scripts.chat_sft", run_name="__main__")
    assert len(eval_calls) == 2  # once at step 0, once (single measurement) at final step 2
    assert len(chatcore_calls) == 10  # step 1 (5 tasks) and step 2 (5 tasks)
    _, _, sft_meta2 = load_checkpoint(sft_dir, 2, "cpu")
    assert sft_meta2["val_bpb"] == 1.5

    # 3) Disabled validation + active ChatCORE cadence confirms ChatCORE runs independently
    chatcore_only_calls = []
    fake_eval_no_val = _patch_sft_tasks_and_loader(monkeypatch, fail_on_val_factory=True, chatcore_calls=chatcore_only_calls)
    argv_chatcore_only = [
        "scripts.chat_sft",
        "--device-type=cpu",
        "--model-tag=d2",
        "--model-step=1",
        "--num-iterations=1",
        "--eval-every=-1",
        "--chatcore-every=1",
        "--chatcore-max-cat=1",
        "--chatcore-max-sample=1",
        "--device-batch-size=1",
        "--total-batch-size=32",
        "--max-seq-len=32",
        "--crop-long-conversations",
    ]
    with _cpu_execution(), _patched_script_env(monkeypatch, base_dir, argv_chatcore_only, eval_bpb_fn=fake_eval_no_val):
        runpy.run_module("scripts.chat_sft", run_name="__main__")
    assert len(chatcore_only_calls) == 5


@pytest.mark.parametrize("pretrain_muon_wd,step", [(0.15, 1), (0.03, 5)])
def test_chat_sft_resets_muon_weight_decay_and_preserves_history(tmp_path, monkeypatch, pretrain_muon_wd, step):
    base_dir = tmp_path / "run"
    _, saved_opt_state, _ = _seed_base_checkpoint(base_dir, step=step, model_tag="d2", muon_wd=pretrain_muon_wd, base_lr=1e-5)
    expected_adamw_wds = [g["weight_decay"] for g in saved_opt_state["param_groups"] if g["kind"] == "adamw"]
    raw_step = next(v["step"] for v in saved_opt_state["state"].values() if "step" in v)
    expected_step_val = raw_step.clone() if isinstance(raw_step, torch.Tensor) else raw_step

    observed_groups = []
    observed_steps = []
    orig_opt_step = MuonAdamW.step

    def spy_opt_step(self, *args, **kwargs):
        observed_groups.append([
            {"kind": g["kind"], "weight_decay": g["weight_decay"], "lr": g["lr"], "initial_lr": g["initial_lr"]}
            for g in self.param_groups
        ])
        observed_steps.append([
            v["step"].clone() if isinstance(v["step"], torch.Tensor) else v["step"]
            for v in self.state.values()
            if "step" in v
        ])
        return orig_opt_step(self, *args, **kwargs)

    monkeypatch.setattr(MuonAdamW, "step", spy_opt_step)
    fake_eval = _patch_sft_tasks_and_loader(monkeypatch, fail_on_val_factory=True)
    argv = [
        "scripts.chat_sft",
        "--device-type=cpu",
        "--model-tag=d2",
        f"--model-step={step}",
        "--load-optimizer=1",
        "--embedding-lr=0.3",
        "--unembedding-lr=0.004",
        "--matrix-lr=0.02",
        "--init-lr-frac=0.8",
        "--num-iterations=1",
        "--eval-every=-1",
        "--chatcore-every=-1",
        "--device-batch-size=1",
        "--total-batch-size=32",
        "--max-seq-len=32",
        "--crop-long-conversations",
    ]
    with _cpu_execution(), _patched_script_env(monkeypatch, base_dir, argv, eval_bpb_fn=fake_eval):
        runpy.run_module("scripts.chat_sft", run_name="__main__")

    assert len(observed_groups) == 1
    groups = observed_groups[0]
    muon_groups = [g for g in groups if g["kind"] == "muon"]
    adamw_groups = [g for g in groups if g["kind"] == "adamw"]
    assert muon_groups and all(g["weight_decay"] == 0.0 for g in muon_groups)
    assert all(pytest.approx(0.02 * 0.8) == g["lr"] for g in muon_groups)
    assert [g["weight_decay"] for g in adamw_groups] == expected_adamw_wds
    # Optimizer history was retained before the first SFT step incremented it
    if isinstance(expected_step_val, torch.Tensor):
        assert any(isinstance(s, torch.Tensor) and torch.equal(s, expected_step_val) for s in observed_steps[0])
    else:
        assert any(s == expected_step_val for s in observed_steps[0])


def _chat_sft_concurrent_retry_worker(rank, world_size, rendezvous, base_dir, staging_dir, scenario):
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29517"
    os.environ["NANOCHAT_BASE_DIR"] = str(base_dir)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size)

    mp_patch = pytest.MonkeyPatch()
    try:
        tok = _TinyTokenizer(64)
        mp_patch.setattr(tokenizer_module, "get_tokenizer", lambda: tok)
        mp_patch.setattr(tokenizer_module, "get_token_bytes", lambda device="cpu": torch.ones(64, dtype=torch.int32, device=device))
        mp_patch.setattr(cm, "get_tokenizer", lambda: tok)
        mp_patch.setattr(torch, "compile", lambda model, **kwargs: model)
        _patch_sft_tasks_and_loader(mp_patch, fail_on_val_factory=True)

        orig_load_ckpt = cm.load_checkpoint
        injected = {"count": 0}

        def racy_load_checkpoint(ckpt_dir, step, device, load_optimizer=False, rank=0, expected_publication_id=None):
            if scenario == "always_mismatch" and rank == 1 and expected_publication_id is not None:
                raise cm.CheckpointPublicationMismatchError("injected persistent mismatch")
            if scenario == "retry_to_newer_step" and rank == 1 and injected["count"] == 0:
                injected["count"] += 1
                # Copy pre-staged same-step overwrite (step 1) and newer step (step 2) without collectives
                target = Path(ckpt_dir)
                for src in Path(staging_dir).iterdir():
                    tmp_dest = target / f"{src.name}.stage"
                    shutil.copy2(src, tmp_dest)
                    os.replace(tmp_dest, target / src.name)
            result = orig_load_ckpt(
                ckpt_dir,
                step,
                device,
                load_optimizer=load_optimizer,
                rank=rank,
                expected_publication_id=expected_publication_id,
            )
            recorded["verified_step"] = step
            recorded["verified_publication_id"] = result[2].get("publication_id")
            return result

        mp_patch.setattr(cm, "load_checkpoint", racy_load_checkpoint)

        recorded = {}
        orig_save = cm.save_checkpoint

        def capture_save(ckpt_dir, step, model_data, optimizer_data, meta_data, rank=0):
            recorded["loaded_weight_sample"] = next(iter(model_data.values())).flatten()[0].item()
            recorded["opt_groups"] = [
                {"kind": g["kind"], "weight_decay": g["weight_decay"]} for g in optimizer_data["param_groups"]
            ]
            return orig_save(ckpt_dir, step, model_data, optimizer_data, meta_data, rank=rank)

        mp_patch.setattr(cm, "save_checkpoint", capture_save)
        mp_patch.setattr(
            sys,
            "argv",
            [
                "scripts.chat_sft",
                "--device-type=cpu",
                "--model-tag=d2",
                "--load-optimizer=1",
                "--num-iterations=1",
                "--eval-every=-1",
                "--chatcore-every=-1",
                "--device-batch-size=1",
                "--total-batch-size=64",
                "--max-seq-len=32",
                "--crop-long-conversations",
            ],
        )

        mp_patch.setattr(common_module, "compute_init", lambda dt: (True, rank, rank, world_size, torch.device("cpu")))
        mp_patch.setattr(common_module, "compute_cleanup", lambda: None)

        with _cpu_execution(distributed=True):
            if scenario == "always_mismatch":
                with pytest.raises(RuntimeError, match="consistent base checkpoint"):
                    runpy.run_module("scripts.chat_sft", run_name="__main__")
                Path(base_dir, f"worker_{rank}_result.json").write_text(json.dumps({"failed_cleanly": True}))
            else:
                runpy.run_module("scripts.chat_sft", run_name="__main__")
                Path(base_dir, f"worker_{rank}_result.json").write_text(json.dumps(recorded))
    finally:
        mp_patch.undo()
        if dist.is_initialized():
            dist.destroy_process_group()


def _seed_two_rank_worker(rank, world_size, rendezvous, specs):
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29519"
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size)
    try:
        config = GPTConfig(
            sequence_len=32,
            vocab_size=64,
            n_layer=2,
            n_head=2,
            n_kv_head=2,
            n_embd=32,
            window_pattern="L",
        )
        with _cpu_execution(distributed=True):
            for ckpt_dir_str, step, weight_val in specs:
                torch.manual_seed(100 + step)
                model = GPT(config)
                model.init_weights()
                with torch.no_grad():
                    for p in model.parameters():
                        p.fill_(weight_val)
                opt = model.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02, weight_decay=0.12)
                x = torch.randint(0, 64, (1, 16))
                y = torch.randint(0, 64, (1, 16))
                model(x, y).backward()
                opt.step()
                opt.zero_grad()
                save_checkpoint(
                    ckpt_dir_str,
                    step,
                    model.state_dict(),
                    opt.state_dict(),
                    {
                        "step": step,
                        "val_bpb": None,
                        "model_config": asdict(config),
                        "user_config": {"embedding_lr": 0.3, "unembedding_lr": 0.004, "matrix_lr": 0.02},
                        "device_batch_size": 1,
                        "max_seq_len": 32,
                        "total_batch_size": 64,
                    },
                    rank=rank,
                )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_chat_sft_distributed_retries_on_publication_mismatch_and_fails_cleanly_when_exhausted(tmp_path):
    base_dir = tmp_path / "run_retry"
    staging_dir = tmp_path / "staging"
    base_dir_fail = tmp_path / "run_fail"
    mp.spawn(
        _seed_two_rank_worker,
        args=(
            2,
            str(tmp_path / "seed_rendezvous"),
            [
                (str(base_dir / "base_checkpoints" / "d2"), 1, 1.0),
                (str(staging_dir), 1, 1.5),
                (str(staging_dir), 2, 2.5),
                (str(base_dir_fail / "base_checkpoints" / "d2"), 1, 1.0),
            ],
        ),
        nprocs=2,
        join=True,
    )
    expected_step2_pub = json.loads((staging_dir / "meta_000002.json").read_text(encoding="utf-8"))["publication_id"]
    mp.spawn(
        _chat_sft_concurrent_retry_worker,
        args=(2, str(tmp_path / "rendezvous_retry"), str(base_dir), str(staging_dir), "retry_to_newer_step"),
        nprocs=2,
        join=True,
    )
    r0 = json.loads((base_dir / "worker_0_result.json").read_text(encoding="utf-8"))
    r1 = json.loads((base_dir / "worker_1_result.json").read_text(encoding="utf-8"))
    # Both ranks discarded step 1 and moved together to step 2 with identical publication_id
    assert r0["verified_step"] == 2
    assert r1["verified_step"] == 2
    assert r0["verified_publication_id"] == r1["verified_publication_id"] == expected_step2_pub
    assert abs(r0["loaded_weight_sample"] - r1["loaded_weight_sample"]) < 0.2
    assert r0["loaded_weight_sample"] > 2.0
    assert all(g["weight_decay"] == 0.0 for g in r0["opt_groups"] if g["kind"] == "muon")
    assert all(g["weight_decay"] == 0.0 for g in r1["opt_groups"] if g["kind"] == "muon")

    mp.spawn(
        _chat_sft_concurrent_retry_worker,
        args=(2, str(tmp_path / "rendezvous_fail"), str(base_dir_fail), str(staging_dir), "always_mismatch"),
        nprocs=2,
        join=True,
    )
    for r in (0, 1):
        assert json.loads((base_dir_fail / f"worker_{r}_result.json").read_text(encoding="utf-8"))["failed_cleanly"] is True


def _run_chat_rl_worker(rank, world_size, rendezvous, base_dir):
    if world_size > 1:
        os.environ["RANK"] = str(rank)
        os.environ["LOCAL_RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = "29518"
        dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size)
    os.environ["NANOCHAT_BASE_DIR"] = str(base_dir)
    torch.set_num_threads(1)

    mp_patch = pytest.MonkeyPatch()
    try:
        tok = _TinyTokenizer(64)
        mp_patch.setattr(tokenizer_module, "get_tokenizer", lambda: tok)
        mp_patch.setattr(cm, "get_tokenizer", lambda: tok)

        class _FakeGSM8K:
            def __init__(self, subset="main", split="train"):
                self._len = 6

            def __len__(self):
                return self._len

            def __getitem__(self, idx):
                return {"messages": []}

            def reward(self, conv, text):
                return 1.0

            def evaluate(self, conv, text):
                return True

        mp_patch.setattr(gsm8k_module, "GSM8K", _FakeGSM8K)

        import nanochat.engine as engine_module

        class _FakeEngine:
            def __init__(self, model, tokenizer):
                pass

            def generate_batch(self, tokens, num_samples=1, max_tokens=8, temperature=1.0, top_k=50, seed=0):
                seqs = [[0, 2, 3, 1, 4, 5] for _ in range(num_samples)]
                masks = [[0, 0, 0, 0, 1, 1] for _ in range(num_samples)]
                return seqs, masks

        mp_patch.setattr(engine_module, "Engine", _FakeEngine)

        import nanochat.common as common_module
        mp_patch.setattr(
            common_module,
            "compute_init",
            lambda dt: (world_size > 1, rank, rank, world_size, torch.device("cpu")),
        )
        mp_patch.setattr(common_module, "compute_cleanup", lambda: None)

        mp_patch.setattr(
            sys,
            "argv",
            [
                "scripts.chat_rl",
                "--device-type=cpu",
                "--model-tag=d2",
                "--model-step=1",
                "--num-epochs=1",
                "--examples-per-step=2",
                "--num-samples=2",
                "--device-batch-size=2",
                "--max-new-tokens=4",
                "--eval-every=10",
                "--save-every=1",
            ],
        )
        with _cpu_execution(distributed=world_size > 1):
            runpy.run_module("scripts.chat_rl", run_name="__main__")
    finally:
        mp_patch.undo()
        if dist.is_initialized():
            dist.destroy_process_group()


def _seed_sft_for_rl(base_dir):
    config = GPTConfig(
        sequence_len=32,
        vocab_size=64,
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=32,
        window_pattern="L",
    )
    model = GPT(config)
    model.init_weights()
    sft_dir = Path(base_dir) / "chatsft_checkpoints" / "d2"
    save_checkpoint(sft_dir, 1, model.state_dict(), None, {"step": 1, "model_config": asdict(config)})


@pytest.mark.parametrize("world_size", [1, 2])
def test_chat_rl_saves_complete_model_only_checkpoints_across_ranks(tmp_path, monkeypatch, world_size):
    base_dir = tmp_path / f"rl_w{world_size}"
    _seed_sft_for_rl(base_dir)
    if world_size == 1:
        _run_chat_rl_worker(0, 1, "", str(base_dir))
    else:
        mp.spawn(
            _run_chat_rl_worker,
            args=(world_size, str(tmp_path / "rl_rendezvous"), str(base_dir)),
            nprocs=world_size,
            join=True,
        )

    rl_dir = base_dir / "chatrl_checkpoints" / "d2"
    # 6 examples / 2 examples_per_step = 3 steps (0, 1, 2); --save-every=1 saves step 1 and final step 2
    assert find_last_step(rl_dir) == 2
    for expected_step in (1, 2):
        meta = json.loads((rl_dir / f"meta_{expected_step:06d}.json").read_text(encoding="utf-8"))
        assert meta["step"] == expected_step
        assert meta["optimizer_shards"] == {"saved": False, "ranks": []}

    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(base_dir))
    monkeypatch.setattr(cm, "get_tokenizer", lambda: _TinyTokenizer(64))
    model, _, loaded_meta = load_model("rl", torch.device("cpu"), phase="eval", model_tag="d2")
    assert loaded_meta["step"] == 2
    assert model.config.n_layer == 2

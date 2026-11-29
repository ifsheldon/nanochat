"""The diagnostic profile must contain a real warmed recurrent backward/update."""

import copy
import json
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from nanochat.rlm import RecurrentGPT, RLMConfig
from nanochat.rlm_training import TrainingConfig, episode_loss
from scripts.rlm_profile import export_device_events, profile_workload


class ReusingEpisodes:
    def __init__(self):
        self.calls = 0
        self.generator = torch.Generator().manual_seed(91)
        self.inputs = torch.empty((2, 8), dtype=torch.long)
        self.targets = torch.empty_like(self.inputs)

    def __next__(self):
        tokens = torch.randint(0, 32, (2, 9), generator=self.generator)
        self.inputs.copy_(tokens[:, :-1])
        self.targets.copy_(tokens[:, 1:])
        self.calls += 1
        return self.inputs, self.targets, {"consumed": self.calls}


class RecordingAdamW(torch.optim.AdamW):
    def __init__(self, parameters):
        super().__init__(parameters, lr=0.001)
        self.steps = 0
        for group in self.param_groups:
            group.update(initial_lr=group["lr"], kind="adamw")

    def step(self, closure=None):
        self.steps += 1
        return super().step(closure)


def fixture():
    torch.manual_seed(19)
    model = RecurrentGPT(RLMConfig(
        sequence_len=9, text_length=4, memory_tokens=2, vocab_size=32,
        n_embd=32, n_layer=2, n_head=2, n_kv_head=2,
        activation_checkpointing=True,
    ))
    model.init_weights()
    optimizer = RecordingAdamW(model.parameters())
    config = TrainingConfig(device_batch_size=2, total_batch_size=32, compile=False)
    return model, optimizer, config, ReusingEpisodes()


@pytest.mark.parametrize("freeze_input_embedding", [False, True])
def test_profile_warms_resident_state_and_exports_real_backward_and_optimizer_events(tmp_path, freeze_input_embedding):
    model, optimizer, config, loader = fixture()
    config = replace(config, num_iterations=10, input_embedding_freeze="scheduled" if freeze_input_embedding else "none")
    initial_embedding = model.transformer.wte.weight.detach().clone()
    initial_eom = model.eom_embedding.detach().clone()
    initial_summary = model.summary_embedding.detach().clone()
    result = profile_workload(
        model, model.forward_cycle, optimizer, loader, config, 0.0, tmp_path,
        warmup_episodes=2,
    )
    assert loader.calls == 3
    assert optimizer.steps == 2
    assert optimizer.state
    assert result["real_text_tokens"] == 16
    assert result["supervised_predictions"] == 20
    assert result["gradient_scale"] == 0.5
    assert result["dataloader_state"] == {"consumed": 3}
    operators = json.loads((tmp_path / "operators.json").read_text())
    by_name = {event["name"]: event for event in operators}
    for name in ("rlm.forward.cycle_1", "rlm.forward.cycle_2", "rlm.episode.backward", "rlm.optimizer.step"):
        assert by_name[name]["calls"] == 1
        assert by_name[name]["total_cpu_us"] > 0
    assert any("Backward" in name for name in by_name)
    trace = json.loads((tmp_path / "trace.json").read_text())
    assert any(event.get("name") == "rlm.episode.backward" for event in trace["traceEvents"])
    assert all(parameter.grad is None for parameter in model.parameters())
    assert result["input_embedding_frozen"] is freeze_input_embedding
    assert not torch.equal(model.eom_embedding, initial_eom)
    assert not torch.equal(model.summary_embedding, initial_summary)
    if freeze_input_embedding:
        assert torch.equal(model.transformer.wte.weight, initial_embedding)
        assert model.transformer.wte.weight not in optimizer.state
    else:
        assert not torch.equal(model.transformer.wte.weight, initial_embedding)
        assert model.transformer.wte.weight in optimizer.state


def test_profile_rejects_nonfinite_warmup_without_creating_optimizer_state(tmp_path):
    model, optimizer, config, loader = fixture()
    model.summary_embedding.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
    with pytest.raises(FloatingPointError, match="Non-finite gradients"):
        profile_workload(model, model.forward_cycle, optimizer, loader, config, 0.0, tmp_path, warmup_episodes=2)
    assert optimizer.steps == 0
    assert not optimizer.state
    assert loader.calls == 1
    failure = json.loads((tmp_path / "failure.json").read_text())
    assert failure["completed_warmup_episodes"] == 0
    assert failure["error_type"] == "FloatingPointError"


def test_device_export_excludes_nested_annotations_and_cpu_attribution(tmp_path):
    trace = {"traceEvents": [
        {"cat": "gpu_user_annotation", "name": "episode", "ph": "X", "dur": 1000},
        {"cat": "gpu_user_annotation", "name": "cycle", "ph": "X", "dur": 900},
        {"cat": "cpu_op", "name": "matmul", "ph": "X", "dur": 800},
        {"cat": "kernel", "name": "matmul", "ph": "X", "dur": 400},
        {"cat": "kernel", "name": "matmul", "ph": "X", "dur": 300},
        {"cat": "kernel", "name": "matmul", "ph": "B", "dur": 9999},
        {"cat": "gpu_memcpy", "name": "copy", "ph": "X", "dur": 20},
        {"cat": "gpu_memset", "name": "zero", "ph": "X", "dur": 10},
    ]}
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(trace))

    result = export_device_events(trace_path, tmp_path)

    assert result["cuda_kernel_total_us"] == 700
    assert result["cuda_device_event_total_us"] == 730
    events = json.loads((tmp_path / "device-events.json").read_text())
    assert events[0] == {"category": "kernel", "name": "matmul", "calls": 2, "total_us": 700.0}
    assert len(events) == 3
    annotations = json.loads((tmp_path / "device-annotations.json").read_text())
    assert {event["name"] for event in annotations} == {"episode", "cycle"}


def test_one_update_permanent_freeze_keeps_embeddings_frozen_and_moments_absent(tmp_path):
    model, optimizer, config, loader = fixture()
    config = replace(config, num_iterations=1, input_embedding_freeze="permanent")
    initial_embedding = model.transformer.wte.weight.detach().clone()
    result = profile_workload(
        model, model.forward_cycle, optimizer, loader, config, 0.0, tmp_path,
        warmup_episodes=2,
    )
    assert result["reference_step"] == 0
    assert result["warmup_optimizer_steps"] == 1
    assert result["input_embedding_frozen"] is True
    assert model.transformer.wte.weight.requires_grad is False
    assert model.transformer.wte.weight.grad is None
    assert torch.equal(model.transformer.wte.weight, initial_embedding)
    assert model.transformer.wte.weight not in optimizer.state


def test_two_update_scheduled_freeze_warms_embedding_moments_before_profile_window(tmp_path, monkeypatch):
    model, optimizer, config, loader = fixture()
    config = replace(config, num_iterations=2, input_embedding_freeze="scheduled")
    assert config.input_embedding_frozen_updates == 1
    embedding = model.transformer.wte.weight
    state_at_profile_start = []
    real_profile = torch.profiler.profile

    class ObservingProfile(real_profile):
        def __enter__(self):
            state_at_profile_start.append(embedding in optimizer.state)
            return super().__enter__()

    monkeypatch.setattr(torch.profiler, "profile", ObservingProfile)
    result = profile_workload(
        model, model.forward_cycle, optimizer, loader, config, 0.0, tmp_path,
        warmup_episodes=2,
    )
    assert state_at_profile_start == [True]
    assert optimizer.steps == 2
    assert result["reference_step"] == 1
    assert result["warmup_optimizer_steps"] == 1
    assert result["input_embedding_frozen"] is False
    assert embedding in optimizer.state


@pytest.mark.parametrize("world_size,expected_accum", [(1, 4), (2, 2), (4, 1)])
def test_multi_gpu_reference_contract_uses_per_rank_accumulation_and_local_scale(tmp_path, world_size, expected_accum):
    model, optimizer, config, loader = fixture()
    config = replace(config, device_batch_size=2, total_batch_size=64, cycles=2, num_iterations=4)
    reference = copy.deepcopy(model)
    observed_grads = []
    model.summary_embedding.register_hook(lambda grad: observed_grads.append(grad.detach().clone()))

    result = profile_workload(
        model, model.forward_cycle, optimizer, loader, config, 0.0, tmp_path,
        warmup_episodes=2, world_size=world_size,
    )
    assert result["reference_world_size"] == world_size
    assert result["reference_step"] == 1
    assert result["production_accumulation_steps"] == expected_accum
    assert result["gradient_scale"] == pytest.approx(1 / expected_accum)
    assert "per-rank" in result["gradient_scale_scope"].lower()
    assert "ReduceOp.AVG" in result["gradient_scale_scope"]
    assert "one device processing one local episode" in result["scope"].lower()
    assert len(observed_grads) == 3

    # Replay the first episode against a fresh copy to verify the exact local backward scale.
    replay_loader = ReusingEpisodes()
    inputs, targets, _ = next(replay_loader)
    ref_loss, _, _ = episode_loss(reference.forward_cycle, inputs, targets, 4, 2)
    (ref_loss / expected_accum).backward()
    torch.testing.assert_close(observed_grads[0], reference.summary_embedding.grad)


def test_multi_gpu_nondivisible_budget_rejected_before_warmup(tmp_path):
    model, optimizer, config, loader = fixture()
    config = replace(config, device_batch_size=2, total_batch_size=32, cycles=2, num_iterations=4)
    with pytest.raises(ValueError, match="divisible"):
        profile_workload(
            model, model.forward_cycle, optimizer, loader, config, 0.0, tmp_path,
            warmup_episodes=2, world_size=4,
        )
    assert loader.calls == 0
    assert optimizer.steps == 0


@pytest.mark.parametrize("case", [
    "fa3_supported",
    "sdpa_override",
    "cpu_auto_on_cuda_host",
    "cpu_explicit_fa3",
    "cpu_reference_fa3",
    "unavailable_fa3",
])
def test_fresh_process_attention_selection_and_failure_reporting(tmp_path, case):
    run_dir = tmp_path / "run"
    output_dir = tmp_path / "profile-out"
    (run_dir / "train").mkdir(parents=True)
    (run_dir / "tokenizer").mkdir()
    tokenizer_path = run_dir / "tokenizer" / "tokenizer.pkl"
    tokenizer_path.write_bytes(b"tok")
    import hashlib
    tokenizer_sha = hashlib.sha256(b"tok").hexdigest()
    data_sha = "data-sha-123"

    reference_impl = "fa3" if case in ("fa3_supported", "sdpa_override", "cpu_reference_fa3", "unavailable_fa3") else "auto"
    device_arg = "cpu" if case.startswith("cpu_") else "cuda"
    contract = {
        "model_config": {
            "sequence_len": 9, "text_length": 4, "memory_tokens": 2, "vocab_size": 32,
            "n_embd": 32, "n_layer": 1, "n_head": 2, "n_kv_head": 2,
            "activation_checkpointing": False, "window_pattern": "L",
        },
        "training_config": {
            "cycles": 2, "device_batch_size": 2, "total_batch_size": 64,
            "num_iterations": 4, "compile": False, "input_embedding_freeze": "none",
        },
        "world_size": 2,
        "tokenizer_sha256": tokenizer_sha,
        "data_inventory_sha256": data_sha,
        "attention_impl": reference_impl,
    }
    run_config = run_dir / "train" / "run.json"
    run_config.write_text(json.dumps({"contract": contract}))

    script = r'''
import json
import os
import sys
from types import ModuleType
import torch
import torch.nn.functional as F

case = sys.argv[1]
run_dir = sys.argv[2]
data_sha = sys.argv[3]
sys.argv = ["scripts.rlm_profile", *sys.argv[4:]]
kernels_calls = []

# Simulate CUDA-capable Hopper host except when testing unavailable FA3.
torch.cuda.is_available = lambda: True
torch.cuda.get_device_capability = lambda *args: (9, 0)
torch.cuda.manual_seed = lambda *args: None
torch.cuda.reset_peak_memory_stats = lambda *args: None
torch.cuda.memory_allocated = lambda *args: 0
torch.cuda.max_memory_allocated = lambda *args: 0
torch.cuda.memory_reserved = lambda *args: 0
torch.cuda.max_memory_reserved = lambda *args: 0

fake_kernels = ModuleType("kernels")
def get_kernel(name):
    kernels_calls.append(name)
    if case == "unavailable_fa3":
        raise RuntimeError("no FA3 kernel wheel")
    iface = ModuleType("flash_attn_interface")
    def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal,
        ).transpose(1, 2)
    iface.flash_attn_func = flash_attn_func
    mod = ModuleType("kernel_pkg")
    mod.flash_attn_interface = iface
    return mod
fake_kernels.get_kernel = get_kernel
fake_kernels.has_kernel = lambda name: case != "unavailable_fa3"
sys.modules["kernels"] = fake_kernels

def fake_loader(tokenizer, batch_size, seq_len, *, split, device):
    gen = torch.Generator().manual_seed(7)
    step = 0
    while True:
        step += 1
        tokens = torch.randint(0, 32, (batch_size, seq_len + 1), generator=gen)
        yield tokens[:, :-1].clone(), tokens[:, 1:].clone(), {"consumed": step}

class TinyTokenizer:
    def get_vocab_size(self): return 32
    def get_bos_token_id(self): return 0

import scripts.rlm_profile as profiler_mod
assert "nanochat.common" not in sys.modules
assert "nanochat.flash_attention" not in sys.modules
assert "nanochat.rlm_training" not in sys.modules

import builtins
real_import = builtins.__import__
def hook_import(name, *args, **kwargs):
    mod = real_import(name, *args, **kwargs)
    target = sys.modules.get(name, mod)
    if name == "nanochat.common":
        target.compute_init = lambda dev: (False, 0, 0, 1, torch.device("cpu"))
    elif name == "nanochat.training_runtime":
        target.check_training_memory = lambda *a: None
    elif name == "nanochat.tokenizer":
        target.get_tokenizer = lambda: TinyTokenizer()
    elif name == "nanochat.dataloader":
        target.tokenizing_distributed_data_loader_with_state_bos_bestfit = fake_loader
    elif name == "scripts.rlm_train":
        target.dataset_inventory = lambda: {"sha256": data_sha}
    return mod
builtins.__import__ = hook_import

try:
    profiler_mod.main()
finally:
    if case in ("cpu_explicit_fa3", "cpu_reference_fa3", "unavailable_fa3"):
        assert "nanochat.rlm_training" not in sys.modules, "main except handler must not import nanochat.rlm_training"
    (profiler_mod.Path(sys.argv[sys.argv.index("--output-dir") + 1]) / "kernels_calls.json").write_text(json.dumps(kernels_calls))
'''

    env = {key: value for key, value in os.environ.items() if key not in ("NANOCHAT_ATTENTION_IMPL", "NANOCHAT_DTYPE")}
    env["NANOCHAT_BASE_DIR"] = str(run_dir)
    if case == "sdpa_override":
        env["NANOCHAT_ATTENTION_IMPL"] = "sdpa"
    elif case == "cpu_explicit_fa3":
        env["NANOCHAT_ATTENTION_IMPL"] = "fa3"

    cli = [
        "--run-config", str(run_config),
        "--output-dir", str(output_dir),
        "--device", device_arg,
        "--warmup-episodes", "2",
    ]
    proc = subprocess.run(
        [sys.executable, "-c", script, case, str(run_dir), data_sha, *cli],
        cwd=Path(__file__).resolve().parents[1],
        env=env, capture_output=True, text=True, check=False,
    )
    if case in ("cpu_explicit_fa3", "cpu_reference_fa3", "unavailable_fa3"):
        assert proc.returncode != 0
        failure = json.loads((output_dir / "failure.json").read_text())
        assert failure["status"] == "failed"
        assert "FlashAttention 3" in failure["error"]
        assert not (output_dir / "invocation.json").exists()
        assert not (output_dir / "warmup.json").exists()
        assert json.loads((output_dir / "kernels_calls.json").read_text()) == (
            ["varunneal/flash-attention-3"] if case == "unavailable_fa3" else []
        )
        return

    assert proc.returncode == 0, proc.stderr + proc.stdout
    invocation = json.loads((output_dir / "invocation.json").read_text())
    result = json.loads((output_dir / "result.json").read_text())
    kernels_calls = json.loads((output_dir / "kernels_calls.json").read_text())

    expected_effective = "fa3" if case == "fa3_supported" else "sdpa"
    expected_requested = {
        "fa3_supported": "fa3",
        "sdpa_override": "sdpa",
        "cpu_auto_on_cuda_host": "auto",
    }[case]
    assert invocation["reference_attention_impl"] == reference_impl
    assert invocation["requested_attention_impl"] == expected_requested
    assert invocation["effective_attention_impl"] == expected_effective
    assert invocation["attention_impl"] == expected_effective
    assert invocation["reference_step"] == 1
    assert invocation["reference_world_size"] == 2
    assert invocation["per_rank_accumulation_steps"] == 2
    assert result["production_accumulation_steps"] == 2
    assert result["gradient_scale"] == 0.5
    if case == "cpu_auto_on_cuda_host":
        assert kernels_calls == []
    elif case == "fa3_supported":
        assert kernels_calls == ["varunneal/flash-attention-3"]
    else:
        assert kernels_calls == []

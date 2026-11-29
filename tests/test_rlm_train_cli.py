"""Exercise fresh initialization, durable per-update checkpoints, and resume."""

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import logging
import math
from pathlib import Path
import sys
from threading import Event

import pytest
import torch

import nanochat.checkpoint_manager as checkpoint_module
import nanochat.common as common_module
import nanochat.dataloader as dataloader_module
import nanochat.gpt as gpt_module
import nanochat.rlm as rlm_module
import nanochat.rlm_training as training_module
import nanochat.tokenizer as tokenizer_module
from nanochat.checkpoint_manager import load_checkpoint
from nanochat.gpt import GPT, GPTConfig
from scripts import rlm_train


class TinyTokenizer:
    def get_vocab_size(self):
        return 32

    def get_bos_token_id(self):
        return 0


def stochastic_loader(tokenizer, batch_size, sequence_length, *, split, device, resume_state_dict, inventory_matches=False):
    """Global RNG makes exact continuation depend on restoring the saved state."""
    assert split == "train" and device == "cpu"
    consumed = 0 if resume_state_dict is None else resume_state_dict["consumed"]
    while True:
        tokens = torch.randint(1, tokenizer.get_vocab_size(), (batch_size, sequence_length + 1))
        tokens[:, 0] = tokenizer.get_bos_token_id()
        consumed += 1
        yield tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous(), {"consumed": consumed}


@pytest.fixture
def training_environment(tmp_path, monkeypatch):
    # Optimizer kernels specialize globally across tests with unrelated model
    # shapes. Keep this trainer fixture's FP32 shapes in an independent cache.
    torch.compiler.reset()
    try:
        for module in (common_module, gpt_module, rlm_module):
            monkeypatch.setattr(module, "COMPUTE_DTYPE", torch.float32)
        monkeypatch.setenv("WORLD_SIZE", "1")
        monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path / "cache"))
        monkeypatch.delenv("NANOCHAT_MIN_SYSTEM_AVAILABLE_GB", raising=False)
        monkeypatch.delenv("NANOCHAT_CHECKPOINT_RESERVE_GB", raising=False)
        tokenizer_path = tmp_path / "cache" / "tokenizer" / "tokenizer.pkl"
        tokenizer_path.parent.mkdir(parents=True)
        tokenizer_path.write_bytes(b"tiny tokenizer fixture")
        monkeypatch.setattr(tokenizer_module, "get_tokenizer", TinyTokenizer)
        monkeypatch.setattr(dataloader_module, "tokenizing_distributed_data_loader_with_state_bos_bestfit", stochastic_loader)
        # Hold external inventories fixed while exercising the actual trainer,
        # model, optimizer, checkpoint publication, pruning, and resume contracts.
        monkeypatch.setattr(rlm_train, "dataset_inventory", lambda: {"sha256": "fixture-data", "files": []})
        monkeypatch.setattr(training_module, "source_manifest", lambda root: {"sha256": "fixture-source", "files": {}})

        torch.manual_seed(813)
        source = GPT(GPTConfig(
            sequence_len=8, vocab_size=32, n_layer=1, n_head=2,
            n_kv_head=2, n_embd=32, window_pattern="L",
        ))
        source.init_weights()
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        torch.save(source.state_dict(), source_dir / "model_000007.pt")
        (source_dir / "meta_000007.json").write_text(json.dumps({
            "step": 7, "model_config": asdict(source.config),
        }))
        source_tokenizer = tmp_path / "source-tokenizer.pkl"
        source_tokenizer.write_bytes(tokenizer_path.read_bytes())
        yield source_dir, source_tokenizer, source.transformer.wte.weight.detach().clone()

    finally:
        torch.compiler.reset()


def arguments(monkeypatch, output_dir, *extra):
    resuming = "--resume-latest" in extra or "--resume-from-step" in extra
    profile = output_dir / "checkpoints" / "model-profile.jsonc" if resuming else output_dir.parent / "tiny-model-profile.jsonc"
    if not resuming and not profile.exists():
        profile.write_text(json.dumps({
            "n_layer": 2, "n_embd": 32, "n_head": 2, "n_kv_head": 2,
            "text_length": 4, "memory_tokens": 2, "eom_tokens": 1,
        }))
    argv = [
        "rlm_train", "--output-dir", str(output_dir), "--mode", "train",
        "--device-type", "cpu", "--cycles", "2",
        "--device-batch-size", "2", "--total-batch-token-size", "16", "--num-iterations", "4",
        "--warmup-steps", "0", "--no-compile",
        "--model-profile", str(profile), *map(str, extra),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    return rlm_train.parse_args()


def source_arguments(source_dir, source_tokenizer):
    return (
        "--init-embedding-checkpoint-dir", source_dir,
        "--init-embedding-step", "7", "--init-embedding-tokenizer", source_tokenizer,
    )


def run_attempt(args, name):
    attempt = args.output_dir / "attempts" / name
    attempt.mkdir(parents=True)
    rlm_train.run(args, attempt)
    return attempt


def published_steps(output_dir):
    return sorted(int(path.stem.split("_")[1]) for path in (output_dir / "checkpoints").glob("meta_*.json"))


def assert_state_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_state_equal(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for item, reference in zip(actual, expected):
            assert_state_equal(item, reference)
    else:
        assert actual == expected


def test_fresh_transfer_retention_and_resume_match_uninterrupted_training(training_environment, tmp_path, monkeypatch):
    source_dir, source_tokenizer, source_embedding = training_environment
    init_args = source_arguments(source_dir, source_tokenizer)
    policy_args = ("--save-every", "1", "--keep-checkpoints", "2")

    reference_dir = tmp_path / "reference"
    run_attempt(arguments(monkeypatch, reference_dir, *init_args, *policy_args), "complete")
    expected_model, expected_optimizer, expected_metadata = load_checkpoint(
        reference_dir / "checkpoints", 4, torch.device("cpu"), load_optimizer=True,
    )

    resumed_dir = tmp_path / "resumed"
    first = run_attempt(arguments(
        monkeypatch, resumed_dir, *init_args, *policy_args, "--stop-after-step", "3",
    ), "first")
    assert published_steps(resumed_dir) == [2, 3]
    for prefix in ("model_000001", "optim_000001_rank0", "meta_000001"):
        assert not list((resumed_dir / "checkpoints").glob(f"{prefix}.*"))
    proof = json.loads((first / "embedding-initialization.json").read_text())
    assert proof["source_sha256"] == proof["copied_sha256"]
    saved_contract = json.loads((resumed_dir / "run.json").read_text())["contract"]
    assert saved_contract["initialization"]["embedding_sha256"] == proof["source_sha256"]
    assert proof["trainable"] is True
    paused_model, _, paused_metadata = load_checkpoint(resumed_dir / "checkpoints", 3, torch.device("cpu"))
    assert not torch.equal(paused_model["transformer.wte.weight"], source_embedding)
    assert paused_metadata["dataloader_state_dict"] == {"consumed": 3}

    # Resume must require neither the original checkpoint nor its tokenizer.
    for path in source_dir.iterdir():
        path.unlink()
    source_dir.rmdir()
    source_tokenizer.unlink()
    resumed = run_attempt(arguments(
        monkeypatch, resumed_dir, *policy_args, "--resume-from-step", "3",
    ), "resume")
    assert not (resumed / "embedding-initialization.json").exists()
    assert published_steps(resumed_dir) == [3, 4]
    actual_model, actual_optimizer, actual_metadata = load_checkpoint(
        resumed_dir / "checkpoints", 4, torch.device("cpu"), load_optimizer=True,
    )
    assert_state_equal(actual_model, expected_model)
    assert_state_equal(actual_optimizer, expected_optimizer)
    assert actual_metadata["rng_state"] == expected_metadata["rng_state"]
    assert actual_metadata["dataloader_state_dict"] == {"consumed": 4}
    assert actual_metadata["run_contract"] == saved_contract
    assert not torch.equal(actual_model["transformer.wte.weight"], paused_model["transformer.wte.weight"])
    result = json.loads((resumed / "result.json").read_text())
    assert result["status"] == "completed" and result["attempt_updates"] == 1


def test_frozen_pretrained_embedding_resumes_exactly_before_and_after_unfreezing(
    training_environment, tmp_path, monkeypatch, caplog,
):
    from nanochat.rlm_latest import LatestCheckpoint

    caplog.set_level(logging.INFO, logger=rlm_train.logger.name)
    source_dir, source_tokenizer, source_embedding = training_environment
    init_args = source_arguments(source_dir, source_tokenizer)
    policy_args = ("--input-embedding-freeze", "scheduled", "--num-iterations", "20", "--total-batch-token-size", "32")
    initialized_models = []
    parameter_ids = []
    build_optimizer = training_module.build_optimizer

    def capture_initialization(model, config):
        optimizer, decay = build_optimizer(model, config)
        initialized_models.append({name: value.detach().clone() for name, value in model.state_dict().items()})
        saved_groups = optimizer.state_dict()["param_groups"]
        ids = {
            id(parameter): saved_id
            for group, saved_group in zip(optimizer.param_groups, saved_groups)
            for parameter, saved_id in zip(group["params"], saved_group["params"])
        }
        parameter_ids.append({name: ids[id(parameter)] for name, parameter in model.named_parameters()})
        return optimizer, decay

    def assert_logged_updates(attempt):
        records = [record for record in caplog.records if record.name == rlm_train.logger.name]
        events = [json.loads(record.getMessage()) for record in records if record.getMessage().startswith("{")]
        logged_updates = [item for item in events if "completed_updates" in item and "loss" in item]
        progress = [record for record in records if record.getMessage().startswith("Update ")]
        updates = [json.loads(line) for line in (attempt / "updates.jsonl").read_text().splitlines()]
        report = json.loads((attempt / "result.json").read_text())
        assert logged_updates == updates == report["updates"]
        assert len(progress) == len(updates)
        assert all(record.levelno == logging.INFO for record in records)
        assert [record.getMessage() for record in progress] == [
            f"Update {update['completed_updates']}/20: {update['duration_seconds']:.2f} s"
            for update in updates
        ]
        for update in updates:
            assert update["duration_seconds"] > 0
            assert isinstance(update["last_batch_loss"], float)
            assert update["cycle_1_loss"] == update["cycle_losses"][0]
            assert update["cycle_2_loss"] == update["cycle_losses"][1]
            assert update["loss"] == pytest.approx(sum(update["cycle_losses"]) / 2, rel=1e-6)
            assert update["input_embedding_frozen"] is (update["completed_updates"] <= 18)
        caplog.clear()
        return updates

    monkeypatch.setattr(training_module, "build_optimizer", capture_initialization)
    reference_dir = tmp_path / "frozen-reference"
    reference_attempt = run_attempt(arguments(monkeypatch, reference_dir, *init_args, *policy_args), "complete")
    reference_updates = assert_logged_updates(reference_attempt)
    assert any(abs(item["last_batch_loss"] - item["loss"]) > 1e-5 for item in reference_updates)
    expected_model, expected_optimizer, expected_metadata = LatestCheckpoint(
        reference_dir / "checkpoints",
    ).load(torch.device("cpu"))

    resumed_dir = tmp_path / "frozen-resumed"
    latest = LatestCheckpoint(resumed_dir / "checkpoints")
    first = run_attempt(arguments(
        monkeypatch, resumed_dir, *init_args, *policy_args, "--stop-after-step", "18",
    ), "frozen")
    frozen_updates = assert_logged_updates(first)
    assert len(frozen_updates) == 18 and all(item["input_embedding_frozen"] for item in frozen_updates)
    frozen_model, frozen_optimizer, frozen_metadata = latest.load(torch.device("cpu"))
    assert_state_equal(frozen_model["transformer.wte.weight"], source_embedding)
    wte_id = parameter_ids[-1]["transformer.wte.weight"]
    assert wte_id not in frozen_optimizer["state"]
    for name in ("eom_embedding", "summary_embedding"):
        assert not torch.equal(frozen_model[name], initialized_models[-1][name])
        assert frozen_optimizer["state"][parameter_ids[-1][name]]["step"] == 18
    saved_contract = json.loads((resumed_dir / "run.json").read_text())["contract"]
    assert saved_contract["training_config"]["input_embedding_freeze"] == "scheduled"
    assert saved_contract["training_config"]["num_iterations"] == 20
    assert frozen_metadata["run_contract"] == saved_contract
    assert frozen_metadata["dataloader_state_dict"] == {"consumed": 36}

    # Continuation restores checkpoint provenance and the full-horizon schedule.
    for path in source_dir.iterdir():
        path.unlink()
    source_dir.rmdir()
    source_tokenizer.unlink()
    crossing = run_attempt(arguments(
        monkeypatch, resumed_dir, *policy_args, "--resume-latest", "--stop-after-step", "19",
    ), "cross-boundary")
    assert len(assert_logged_updates(crossing)) == 1
    unfrozen_model, unfrozen_optimizer, _ = latest.load(torch.device("cpu"))
    assert not torch.equal(unfrozen_model["transformer.wte.weight"], source_embedding)
    assert unfrozen_optimizer["state"][wte_id]["step"] == 1
    assert not (crossing / "embedding-initialization.json").exists()

    final = run_attempt(arguments(
        monkeypatch, resumed_dir, *policy_args, "--resume-latest",
    ), "after-boundary")
    assert len(assert_logged_updates(final)) == 1
    actual_model, actual_optimizer, actual_metadata = latest.load(torch.device("cpu"))
    assert_state_equal(actual_model, expected_model)
    assert_state_equal(actual_optimizer, expected_optimizer)
    assert actual_optimizer["state"][wte_id]["step"] == 2
    assert actual_metadata["rng_state"] == expected_metadata["rng_state"]
    assert actual_metadata["dataloader_state_dict"] == {"consumed": 40}
    assert actual_metadata["run_contract"] == saved_contract


def test_resume_rejects_freezing_random_initialization(training_environment, tmp_path, monkeypatch):
    from nanochat.rlm_latest import LatestCheckpoint

    output_dir = tmp_path / "random-freeze"
    run_attempt(arguments(monkeypatch, output_dir, "--stop-after-step", "1"), "random")
    latest = LatestCheckpoint(output_dir / "checkpoints")
    previous_metadata = latest.metadata()
    with pytest.raises(ValueError, match="pretrained"):
        run_attempt(arguments(
            monkeypatch, output_dir, "--resume-latest", "--input-embedding-freeze", "scheduled",
        ), "reject-freeze")
    assert latest.metadata() == previous_metadata


@pytest.mark.parametrize("initially_frozen", [False, True])
def test_resume_uses_changed_embedding_freeze_schedule_and_training_budget(
    training_environment, tmp_path, monkeypatch, initially_frozen,
):
    from nanochat.rlm_latest import LatestCheckpoint

    source_dir, source_tokenizer, _ = training_environment
    output_dir = tmp_path / "changed-schedule"
    freeze_args = ("--input-embedding-freeze", "scheduled",) if initially_frozen else ()
    run_attempt(arguments(
        monkeypatch, output_dir, *source_arguments(source_dir, source_tokenizer), *freeze_args,
        "--num-iterations", "10", "--stop-after-step", "1",
    ), "original")
    latest = LatestCheckpoint(output_dir / "checkpoints")
    previous_model, _, _ = latest.load(torch.device("cpu"))
    changed_args = () if initially_frozen else ("--input-embedding-freeze", "scheduled",)
    run_attempt(arguments(
        monkeypatch, output_dir, *changed_args, "--num-iterations", "12", "--resume-latest",
        "--stop-after-step", "2",
    ), "changed-schedule")
    model, _, metadata = latest.load(torch.device("cpu"))
    assert metadata["step"] == 2
    assert metadata["training_config"]["num_iterations"] == 12
    expected_freeze = "none" if initially_frozen else "scheduled"
    assert metadata["training_config"]["input_embedding_freeze"] == expected_freeze
    if initially_frozen:
        assert not torch.equal(model["transformer.wte.weight"], previous_model["transformer.wte.weight"])
    else:
        assert_state_equal(model["transformer.wte.weight"], previous_model["transformer.wte.weight"])


def test_training_saves_update_two_before_final_without_periodic_saves(training_environment, tmp_path, monkeypatch):
    output_dir = tmp_path / "early-checkpoint"
    attempt = run_attempt(arguments(monkeypatch, output_dir, "--save-every", "0"), "complete")
    assert published_steps(output_dir) == [2, 4]
    assert not (attempt / "embedding-initialization.json").exists()
    run_contract = json.loads((output_dir / "run.json").read_text())["contract"]
    assert run_contract["initialization"] == {"kind": "random"}
    measurements = json.loads((attempt / "checkpoint-measurements.json").read_text())
    assert [item["step"] for item in measurements] == [1, 2, 3, 4]
    assert all(item["latest_duration_seconds"] > 0 for item in measurements)
    assert [item["step"] for item in measurements if item["numbered_duration_seconds"] > 0] == [2, 4]


@pytest.mark.parametrize("checkpoint_mode", ["sync", "async"])
@pytest.mark.parametrize("interrupted_after", [1, 3])
def test_latest_saves_every_update_and_resumes_interruption_exactly(training_environment, tmp_path, monkeypatch, interrupted_after, checkpoint_mode):
    from nanochat.rlm_latest import LatestCheckpoint

    policy_args = ("--keep-checkpoints", "1", "--checkpoint-mode", checkpoint_mode)
    reference_dir = tmp_path / "reference"
    run_attempt(arguments(monkeypatch, reference_dir, *policy_args), "complete")
    expected_model, expected_optimizer, expected_metadata = LatestCheckpoint(
        reference_dir / "checkpoints",
    ).load(torch.device("cpu"))

    resumed_dir = tmp_path / "resumed"
    latest = LatestCheckpoint(resumed_dir / "checkpoints")
    saved_steps = []
    save = LatestCheckpoint.save
    measured_update = training_module.measured_update

    def record_save(self, model, optimizer, metadata):
        published = save(self, model, optimizer, metadata)
        saved_steps.append(self.metadata()["step"])
        return published

    def interrupt_next_update(model, forward_cycle, optimizer, loader, config, step, *args, **kwargs):
        # Sync publication finishes before the next forward. Async publication
        # may still be in flight and is drained on the interruption path.
        if checkpoint_mode == "sync":
            assert saved_steps == list(range(1, step + 1))
        if step and checkpoint_mode == "sync":
            saved_model, _, metadata = latest.load(torch.device("cpu"))
            assert metadata["step"] == step
            assert metadata["dataloader_state_dict"] == {"consumed": step}
            assert_state_equal(saved_model, model.state_dict())
        if step == interrupted_after:
            raise KeyboardInterrupt("simulated interruption before next update")
        return measured_update(model, forward_cycle, optimizer, loader, config, step, *args, **kwargs)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(LatestCheckpoint, "save", record_save)
        interrupted.setattr(training_module, "measured_update", interrupt_next_update)
        with pytest.raises(KeyboardInterrupt, match="before next update"):
            run_attempt(arguments(monkeypatch, resumed_dir, *policy_args), "interrupted")

    assert saved_steps == list(range(1, interrupted_after + 1))
    assert latest.metadata()["step"] == interrupted_after
    assert published_steps(resumed_dir) == ([2] if interrupted_after == 3 else [])

    # A numbered checkpoint cannot rewind the newer completed update saved
    # only in latest, even though it is the newest numbered checkpoint.
    if interrupted_after == 3:
        with pytest.raises(ValueError, match="latest|published"):
            run_attempt(arguments(
                monkeypatch, resumed_dir, *policy_args, "--resume-from-step", "2",
            ), "reject-rewind")

    resumed = run_attempt(arguments(
        monkeypatch, resumed_dir, *policy_args, "--resume-latest",
    ), "resume")
    actual_model, actual_optimizer, actual_metadata = latest.load(torch.device("cpu"))
    assert_state_equal(actual_model, expected_model)
    assert_state_equal(actual_optimizer, expected_optimizer)
    assert actual_metadata["step"] == 4
    assert actual_metadata["rng_state"] == expected_metadata["rng_state"]
    assert actual_metadata["dataloader_state_dict"] == {"consumed": 4}
    assert actual_metadata["run_contract"] == expected_metadata["run_contract"]
    assert published_steps(resumed_dir) == [4]
    result = json.loads((resumed / "result.json").read_text())
    assert result["status"] == "completed" and result["attempt_updates"] == 4 - interrupted_after


@pytest.mark.parametrize("checkpoint_mode", ["sync", "async"])
def test_latest_save_failure_warns_and_next_update_recovers(training_environment, tmp_path, monkeypatch, caplog, checkpoint_mode):
    from nanochat.rlm_latest import LatestCheckpoint

    caplog.set_level(logging.INFO, logger="nanochat.rlm_checkpointing")
    reference_dir = tmp_path / "reference"
    run_attempt(arguments(
        monkeypatch, reference_dir, "--checkpoint-mode", checkpoint_mode, "--num-iterations", "3",
    ), "complete")
    expected_model, expected_optimizer, expected_metadata = LatestCheckpoint(
        reference_dir / "checkpoints",
    ).load(torch.device("cpu"))
    caplog.clear()
    output_dir = tmp_path / "save-failure"
    latest = LatestCheckpoint(output_dir / "checkpoints")
    save = LatestCheckpoint.save
    measured_update = training_module.measured_update
    attempted_updates = []

    def fail_second_save(self, model, optimizer, metadata):
        if metadata["step"] == 2:
            raise OSError("simulated checkpoint write failure")
        return save(self, model, optimizer, metadata)

    def record_update(model, forward_cycle, optimizer, loader, config, step, *args, **kwargs):
        attempted_updates.append(step + 1)
        return measured_update(model, forward_cycle, optimizer, loader, config, step, *args, **kwargs)

    monkeypatch.setattr(LatestCheckpoint, "save", fail_second_save)
    monkeypatch.setattr(training_module, "measured_update", record_update)
    attempt = run_attempt(arguments(
        monkeypatch, output_dir, "--checkpoint-mode", checkpoint_mode, "--num-iterations", "3",
    ), "complete")
    assert attempted_updates == [1, 2, 3]
    actual_model, actual_optimizer, actual_metadata = latest.load(torch.device("cpu"))
    assert actual_metadata["step"] == 3
    assert actual_metadata["dataloader_state_dict"] == {"consumed": 3}
    assert_state_equal(actual_model, expected_model)
    assert_state_equal(actual_optimizer, expected_optimizer)
    assert actual_metadata["rng_state"] == expected_metadata["rng_state"]
    result = json.loads((attempt / "result.json").read_text())
    assert result["status"] == "completed" and result["attempt_updates"] == 3
    measurements = json.loads((attempt / "checkpoint-measurements.json").read_text())
    assert [item["step"] for item in measurements] == [1, 2, 3]
    assert measurements[1]["latest_published"] is False
    assert measurements[1]["latest_step"] == 1
    assert measurements[2]["latest_published"] is True
    assert measurements[2]["latest_step"] == 3
    warnings = [record for record in caplog.records if record.getMessage().startswith('{"checkpoint_warning":')]
    assert len(warnings) == 1 and warnings[0].levelno == logging.WARNING
    assert "simulated checkpoint write failure" in warnings[0].getMessage()
    published = [json.loads(record.getMessage())["checkpoint_latest"] for record in caplog.records
                 if record.getMessage().startswith('{"checkpoint_latest":')]
    assert [item["step"] for item in published] == [1, 3]


@pytest.mark.parametrize("checkpoint_mode", ["sync", "async"])
@pytest.mark.parametrize("first_failed_step", [1, 2])
def test_repeated_checkpoint_failures_report_missing_or_stale_latest(training_environment, tmp_path, monkeypatch, caplog, checkpoint_mode, first_failed_step):
    from nanochat.rlm_latest import LatestCheckpoint

    output_dir = tmp_path / "stale-latest"
    save = LatestCheckpoint.save

    def fail_through_final(self, model, optimizer, metadata):
        if metadata["step"] >= first_failed_step:
            raise OSError("simulated persistent checkpoint failure")
        return save(self, model, optimizer, metadata)

    monkeypatch.setattr(LatestCheckpoint, "save", fail_through_final)
    with pytest.raises(RuntimeError, match="Final checkpoint latest.pt publication failed at step 3"):
        run_attempt(arguments(
            monkeypatch, output_dir, "--checkpoint-mode", checkpoint_mode, "--num-iterations", "3",
        ), "failed-final")
    latest = LatestCheckpoint(output_dir / "checkpoints")
    if first_failed_step == 1:
        assert not latest.exists()
    else:
        assert latest.metadata()["step"] == 1
    assert not (output_dir / "result.json").exists()
    assert not (output_dir / "attempts" / "failed-final" / "result.json").exists()
    warnings = [record for record in caplog.records if record.getMessage().startswith('{"checkpoint_warning":')]
    assert len(warnings) == 4 - first_failed_step
    assert all(record.levelno == logging.WARNING for record in warnings)


def test_final_numbered_failure_reports_repair_needed_and_terminal_repair_finishes_with_zero_updates(
    training_environment, tmp_path, monkeypatch,
):
    import nanochat.rlm_checkpoints as retention_module
    from nanochat.rlm_latest import LatestCheckpoint

    output_dir = tmp_path / "terminal-repair"
    checkpoint_dir = output_dir / "checkpoints"
    latest = LatestCheckpoint(checkpoint_dir)
    save_numbered = retention_module.save_numbered_checkpoint

    def fail_step4_numbered(directory, step, model_data, optimizer_data, metadata):
        if step == 4:
            raise OSError("simulated final numbered checkpoint failure")
        return save_numbered(directory, step, model_data, optimizer_data, metadata)

    with monkeypatch.context() as injected:
        injected.setattr("nanochat.rlm_checkpointing.save_numbered_checkpoint", fail_step4_numbered)
        attempt = run_attempt(arguments(
            monkeypatch, output_dir, "--checkpoint-mode", "sync", "--save-every", "2", "--num-iterations", "4",
        ), "initial")
    result = json.loads((attempt / "result.json").read_text())
    assert result["status"] == "completed"
    assert result["completed_updates"] == 4
    assert result["numbered_publication_repair_needed"] is True
    assert result["checkpoint_status"]["latest_step"] == 4
    assert result["checkpoint_status"]["numbered_publication_repair_needed"] is True
    assert latest.metadata()["step"] == 4
    assert published_steps(output_dir) == [2]

    # Clear failure and retry at horizon 4: must repair numbered step 4 without allocating model/optimizer/compile/loader.
    monkeypatch.setattr(rlm_module.RecurrentGPT, "to_empty", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("model must not allocate")))
    monkeypatch.setattr(training_module, "build_optimizer", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("optimizer must not build")))
    monkeypatch.setattr(torch, "compile", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("torch.compile must not run")))
    monkeypatch.setattr(dataloader_module, "tokenizing_distributed_data_loader_with_state_bos_bestfit", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("loader must not open")))

    repair1 = run_attempt(arguments(
        monkeypatch, output_dir, "--checkpoint-mode", "sync", "--save-every", "2", "--num-iterations", "4", "--resume-latest",
    ), "repair-1")
    r1 = json.loads((repair1 / "result.json").read_text())
    assert r1["status"] == "completed" and r1["attempt_updates"] == 0 and r1["completed_updates"] == 4
    assert r1["numbered_publication_repair_needed"] is False
    assert r1["text_tokens"] == result["text_tokens"]
    assert r1["supervised_tokens"] == result["supervised_tokens"]
    assert published_steps(output_dir) == [2, 4]
    assert checkpoint_module.checkpoint_is_complete(checkpoint_dir, 4, load_optimizer=True)

    # Retrying a second time at horizon 4 stays idempotent with zero updates.
    repair2 = run_attempt(arguments(
        monkeypatch, output_dir, "--checkpoint-mode", "sync", "--save-every", "2", "--num-iterations", "4", "--resume-latest",
    ), "repair-2")
    r2 = json.loads((repair2 / "result.json").read_text())
    assert r2["status"] == "completed" and r2["attempt_updates"] == 0 and r2["completed_updates"] == 4
    assert (r2["text_tokens"], r2["supervised_tokens"]) == (result["text_tokens"], result["supervised_tokens"])

    # step > endpoint is rejected cleanly.
    with pytest.raises(ValueError, match="exceeds configured training endpoint"):
        run_attempt(arguments(
            monkeypatch, output_dir, "--num-iterations", "3", "--resume-latest",
        ), "too-short")


@pytest.mark.parametrize("checkpoint_mode", ["sync", "async"])
def test_numbered_save_failure_preserves_latest_and_recovers(training_environment, tmp_path, monkeypatch, caplog, checkpoint_mode):
    import nanochat.rlm_checkpoints as retention_module
    from nanochat.rlm_latest import LatestCheckpoint

    output_dir = tmp_path / "numbered-failure"
    replace = retention_module.os.replace
    failure_injected = False

    def fail_second_optimizer_publication(source, target, *args, **kwargs):
        nonlocal failure_injected
        if Path(target).name == "optim_000002_rank0.pt" and not failure_injected:
            failure_injected = True
            # The older numbered set survives while the new publication is incomplete.
            assert checkpoint_module.checkpoint_is_complete(output_dir / "checkpoints", 1, load_optimizer=True)
            raise OSError("simulated numbered checkpoint write failure")
        return replace(source, target, *args, **kwargs)

    monkeypatch.setattr(retention_module.os, "replace", fail_second_optimizer_publication)
    attempt = run_attempt(arguments(
        monkeypatch, output_dir, "--checkpoint-mode", checkpoint_mode,
        "--save-every", "1", "--keep-checkpoints", "1", "--num-iterations", "3",
    ), "complete")
    assert LatestCheckpoint(output_dir / "checkpoints").metadata()["step"] == 3
    assert published_steps(output_dir) == [3]
    assert checkpoint_module.checkpoint_is_complete(output_dir / "checkpoints", 3, load_optimizer=True)
    result = json.loads((attempt / "result.json").read_text())
    assert result["completed_updates"] == 3
    assert result["checkpoint_measurements"][1]["latest_published"] is True
    assert result["checkpoint_measurements"][1]["numbered_published"] is False
    assert any(record.levelno == logging.WARNING and "simulated numbered checkpoint write failure" in record.getMessage()
               for record in caplog.records)


def test_latest_resume_repairs_interrupted_numbered_checkpoint(training_environment, tmp_path, monkeypatch):
    import nanochat.rlm_checkpoints as retention_module
    from nanochat.rlm_latest import LatestCheckpoint

    output_dir = tmp_path / "numbered-interruption"
    checkpoint_dir = output_dir / "checkpoints"
    latest = LatestCheckpoint(checkpoint_dir)
    replace = retention_module.os.replace

    def interrupt_optimizer_publication(source, target, *args, **kwargs):
        if Path(target).name == "optim_000002_rank0.pt":
            raise KeyboardInterrupt("simulated interruption during numbered checkpoint")
        return replace(source, target, *args, **kwargs)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(retention_module.os, "replace", interrupt_optimizer_publication)
        with pytest.raises(KeyboardInterrupt, match="during numbered checkpoint"):
            run_attempt(arguments(monkeypatch, output_dir), "interrupted")

    paused_model, paused_optimizer, paused_metadata = latest.load(torch.device("cpu"))
    assert paused_metadata["step"] == 2
    assert (checkpoint_dir / "model_000002.pt").is_file()
    assert not checkpoint_module.checkpoint_is_complete(checkpoint_dir, 2, load_optimizer=True)
    measured_update = training_module.measured_update
    resumed_steps = []

    def require_repaired_checkpoint(model, forward_cycle, optimizer, loader, config, step, *args, **kwargs):
        if not resumed_steps:
            assert step == 2
            repaired_model, repaired_optimizer, repaired_metadata = load_checkpoint(
                checkpoint_dir, 2, torch.device("cpu"), load_optimizer=True,
            )
            assert_state_equal(repaired_model, paused_model)
            assert_state_equal(repaired_optimizer, paused_optimizer)
            assert repaired_metadata["rng_state"] == paused_metadata["rng_state"]
        resumed_steps.append(step + 1)
        return measured_update(model, forward_cycle, optimizer, loader, config, step, *args, **kwargs)

    monkeypatch.setattr(training_module, "measured_update", require_repaired_checkpoint)
    run_attempt(arguments(monkeypatch, output_dir, "--resume-latest"), "resume")
    assert resumed_steps == [3, 4]
    assert published_steps(output_dir) == [2, 4]
    assert latest.metadata()["step"] == 4


@pytest.mark.parametrize("interrupt_stage", ["before_pruning", "after_metadata_unlink"])
def test_latest_resume_finishes_retention_before_next_update(training_environment, tmp_path, monkeypatch, interrupt_stage):
    import nanochat.rlm_checkpointing as writer_module
    import nanochat.rlm_checkpoints as retention_module
    from nanochat.rlm_latest import LatestCheckpoint

    output_dir = tmp_path / "retention-interruption"
    checkpoint_dir = output_dir / "checkpoints"
    latest = LatestCheckpoint(checkpoint_dir)
    policy_args = ("--save-every", "1", "--keep-checkpoints", "1")
    prune_checkpoints = retention_module.prune_checkpoints
    unlink = retention_module.os.unlink

    def interrupt_second_prune(directory, keep_last, published_step):
        if published_step == 2:
            assert checkpoint_module.checkpoint_is_complete(directory, 2, load_optimizer=True)
            raise KeyboardInterrupt("simulated interruption before pruning")
        return prune_checkpoints(directory, keep_last, published_step)

    def interrupt_after_metadata_unlink(path, *args, **kwargs):
        result = unlink(path, *args, **kwargs)
        if Path(path).name == "meta_000001.json":
            raise KeyboardInterrupt("simulated interruption after metadata unlink")
        return result

    with monkeypatch.context() as interrupted:
        if interrupt_stage == "before_pruning":
            interrupted.setattr(writer_module, "prune_checkpoints", interrupt_second_prune)
        else:
            interrupted.setattr(retention_module.os, "unlink", interrupt_after_metadata_unlink)
        with pytest.raises(KeyboardInterrupt, match="simulated interruption"):
            run_attempt(arguments(monkeypatch, output_dir, *policy_args), "interrupted")

    assert latest.metadata()["step"] == 2
    assert checkpoint_module.checkpoint_is_complete(checkpoint_dir, 2, load_optimizer=True)
    assert published_steps(output_dir) == ([1, 2] if interrupt_stage == "before_pruning" else [2])
    if interrupt_stage == "after_metadata_unlink":
        assert (checkpoint_dir / ".retention.json").is_file()
        assert (checkpoint_dir / "model_000001.pt").is_file()
        assert (checkpoint_dir / "optim_000001_rank0.pt").is_file()
    measured_update = training_module.measured_update
    resumed_steps = []

    def require_completed_retention(model, forward_cycle, optimizer, loader, config, step, *args, **kwargs):
        if not resumed_steps:
            assert step == 2
            assert published_steps(output_dir) == [2]
            assert latest.metadata()["step"] == 2
            assert not (checkpoint_dir / ".retention.json").exists()
            assert not (checkpoint_dir / "model_000001.pt").exists()
            assert not (checkpoint_dir / "optim_000001_rank0.pt").exists()
        resumed_steps.append(step + 1)
        return measured_update(model, forward_cycle, optimizer, loader, config, step, *args, **kwargs)

    monkeypatch.setattr(training_module, "measured_update", require_completed_retention)
    run_attempt(arguments(monkeypatch, output_dir, *policy_args, "--resume-latest"), "resume")
    assert resumed_steps == [3, 4]
    assert published_steps(output_dir) == [4]
    assert latest.metadata()["step"] == 4


@pytest.mark.parametrize("resume_flag", ["--resume-latest", "--resume-from-step"])
def test_resume_after_provenance_and_checkpoint_policy_changes_preserves_training(
    training_environment, tmp_path, monkeypatch, resume_flag,
):
    from nanochat.rlm_latest import LatestCheckpoint

    def manifest(names):
        root = Path(rlm_train.__file__).resolve().parents[1]
        files = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}
        return {"sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), "files": files}

    old_source = manifest(("scripts/rlm_train.py",))
    new_source = manifest(("scripts/rlm_train.py", "nanochat/rlm_latest.py"))
    output_dir = tmp_path / "changed-provenance"
    latest = LatestCheckpoint(output_dir / "checkpoints")
    monkeypatch.setattr(training_module, "source_manifest", lambda root: old_source)
    run_attempt(arguments(
        monkeypatch, output_dir, "--keep-checkpoints", "2", "--stop-after-step", "2",
    ), "original")
    origin_record = (output_dir / "run.json").read_bytes()
    original_metadata = latest.metadata()

    # Source, dataset inventory, runtime version, and checkpoint policy changes
    # resume cleanly when the tokenizer and model architecture still match.
    monkeypatch.setattr(training_module, "source_manifest", lambda root: new_source)
    monkeypatch.setattr(rlm_train, "dataset_inventory", lambda: {"sha256": "new-data", "files": []})
    monkeypatch.setattr(rlm_train, "version", lambda name: "new-runtime-version")
    policy = ("--keep-checkpoints", "1", "--checkpoint-mode", "sync")
    reference_dir = tmp_path / "reference"
    run_attempt(arguments(monkeypatch, reference_dir, *policy), "complete")
    expected_model, expected_optimizer, expected_metadata = LatestCheckpoint(
        reference_dir / "checkpoints",
    ).load(torch.device("cpu"))

    resume = (resume_flag,) if resume_flag == "--resume-latest" else (resume_flag, "2")
    run_attempt(arguments(
        monkeypatch, output_dir, *policy, *resume, "--stop-after-step", "3",
    ), "changed-provenance")
    metadata = latest.metadata()
    assert metadata["step"] == 3
    assert metadata["run_contract"] == expected_metadata["run_contract"]
    assert metadata["run_contract"] != original_metadata["run_contract"]
    assert (output_dir / "run.json").read_bytes() == origin_record

    resumed = run_attempt(arguments(
        monkeypatch, output_dir, *policy, "--resume-latest", "--activation-checkpointing",
    ), "finish")
    actual_model, actual_optimizer, actual_metadata = latest.load(torch.device("cpu"))
    assert_state_equal(actual_model, expected_model)
    assert_state_equal(actual_optimizer, expected_optimizer)
    assert actual_metadata["rng_state"] == expected_metadata["rng_state"]
    assert actual_metadata["dataloader_state_dict"] == {"consumed": 4}
    assert actual_metadata["model_config"]["activation_checkpointing"] is True
    assert (output_dir / "run.json").read_bytes() == origin_record
    result = json.loads((resumed / "result.json").read_text())
    assert result["status"] == "completed" and result["attempt_updates"] == 1


@pytest.mark.parametrize("resume_flag", ["--resume-latest", "--resume-from-step"])
def test_resume_rejects_mismatched_tokenizer_and_missing_sidecar_architecture_changes(
    training_environment, tmp_path, monkeypatch, resume_flag,
):
    output_dir = tmp_path / "strict-resume"
    run_attempt(arguments(
        monkeypatch, output_dir, "--save-every", "1", "--stop-after-step", "2",
    ), "original")
    ckpt_dir = output_dir / "checkpoints"
    sidecar = ckpt_dir / "model-profile.jsonc"
    assert sidecar.is_file()
    resume = (resume_flag,) if resume_flag == "--resume-latest" else (resume_flag, "2")

    def snapshot_ckpt():
        return {p.name: p.read_bytes() for p in sorted(ckpt_dir.iterdir()) if p.is_file()}

    # 1) Tokenizer mismatch (different bytes, same vocab size) fails before touching files.
    tokenizer_path = tmp_path / "cache" / "tokenizer" / "tokenizer.pkl"
    saved_tok = tokenizer_path.read_bytes()
    before = snapshot_ckpt()
    tokenizer_path.write_bytes(b"different tokenizer with same vocab size")
    with pytest.raises(ValueError, match="tokenizer"):
        run_attempt(arguments(monkeypatch, output_dir, *resume), "bad-tokenizer")
    assert snapshot_ckpt() == before
    tokenizer_path.write_bytes(saved_tok)

    # 2) Remove model-profile.jsonc sidecar (pre-profile checkpoint) and change memory_tokens / text_length / sequence_len.
    sidecar.unlink()
    before_no_sidecar = snapshot_ckpt()
    for bad_field, bad_value in (("memory_tokens", 3), ("text_length", 8)):
        bad_profile = tmp_path / f"bad-{bad_field}.jsonc"
        bad_profile.write_text(json.dumps({
            "n_layer": 2, "n_embd": 32, "n_head": 2, "n_kv_head": 2,
            "text_length": 4, "memory_tokens": 2, "eom_tokens": 1,
            bad_field: bad_value,
        }))
        monkeypatch.setattr(rlm_module, "RecurrentGPT", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("model must not allocate")))
        argv = [
            "rlm_train", "--output-dir", str(output_dir), "--mode", "train",
            "--device-type", "cpu", "--cycles", "2", "--device-batch-size", "2",
            "--total-batch-token-size", "32", "--num-iterations", "4", "--warmup-steps", "0",
            "--no-compile", "--model-profile", str(bad_profile), *resume,
        ]
        monkeypatch.setattr(sys, "argv", argv)
        attempt = output_dir / "attempts" / f"bad-{bad_field}"
        attempt.mkdir(parents=True)
        with pytest.raises(ValueError, match="model_config"):
            rlm_train.run(rlm_train.parse_args(), attempt)
        assert snapshot_ckpt() == before_no_sidecar
        assert list(attempt.iterdir()) == []


def test_legacy_muon_checkpoint_persists_reconstructed_initial_weight_decay_across_resumes(
    training_environment, tmp_path, monkeypatch,
):
    from nanochat.rlm_latest import LatestCheckpoint

    # Continuous reference run at batch budget 32 from step 2..4 (simulated after resuming legacy step 2).
    legacy_dir = tmp_path / "legacy"
    run_attempt(arguments(
        monkeypatch, legacy_dir, "--total-batch-token-size", "16", "--num-iterations", "4", "--stop-after-step", "2",
    ), "init-16")
    latest = LatestCheckpoint(legacy_dir / "checkpoints")
    model2, opt2, meta2 = latest.load(torch.device("cpu"))
    # Simulate pre-ee0c8af checkpoint lacking "initial_weight_decay" on Muon groups.
    for group in opt2["param_groups"]:
        if group["kind"] == "muon":
            group.pop("initial_weight_decay", None)
    latest.save(model2, opt2, meta2)

    # Fork an uninterrupted-at-32 branch starting from the same legacy step 2 -> step 4.
    cont_dir = tmp_path / "continuous-32"
    (cont_dir / "checkpoints").mkdir(parents=True)
    (cont_dir / "run.json").write_bytes((legacy_dir / "run.json").read_bytes())
    LatestCheckpoint(cont_dir / "checkpoints").save(model2, opt2, meta2)
    (cont_dir / "checkpoints" / "model-profile.jsonc").write_bytes((legacy_dir / "checkpoints" / "model-profile.jsonc").read_bytes())
    run_attempt(arguments(
        monkeypatch, cont_dir, "--total-batch-token-size", "32", "--num-iterations", "4", "--resume-latest",
    ), "cont-32")
    cont_model, cont_opt, _ = LatestCheckpoint(cont_dir / "checkpoints").load(torch.device("cpu"))

    # Two-restart branch: resume legacy at 32 -> stop at 3 -> resume again at 32 -> finish at 4.
    run_attempt(arguments(
        monkeypatch, legacy_dir, "--total-batch-token-size", "32", "--num-iterations", "4",
        "--stop-after-step", "3", "--resume-latest",
    ), "resume-3")
    _, opt3, _ = latest.load(torch.device("cpu"))
    muon3 = [g for g in opt3["param_groups"] if g["kind"] == "muon"]
    cont_muon = [g for g in cont_opt["param_groups"] if g["kind"] == "muon"]
    assert muon3 and all("initial_weight_decay" in g for g in muon3)
    for g3, gc in zip(muon3, cont_muon):
        assert g3["initial_weight_decay"] == pytest.approx(gc["initial_weight_decay"])

    run_attempt(arguments(
        monkeypatch, legacy_dir, "--total-batch-token-size", "32", "--num-iterations", "4", "--resume-latest",
    ), "resume-4")
    final_model, final_opt, _ = latest.load(torch.device("cpu"))
    assert_state_equal(final_model, cont_model)
    assert_state_equal(final_opt, cont_opt)


def test_rlm_resume_rejects_wrong_step_milestone_and_repairs_from_numbered_without_latest(
    training_environment, tmp_path, monkeypatch,
):
    from nanochat.rlm_latest import LatestCheckpoint, LatestCheckpointError

    source_dir, source_tokenizer, _ = training_environment
    init_args = source_arguments(source_dir, source_tokenizer)
    policy = ("--input-embedding-freeze", "scheduled", "--checkpoint-mode", "sync", "--save-every", "1")

    # 1) Before any milestone is earned (num_iterations=8 -> milestone at 7, stopped at step 2),
    # a stray valid pretrain-90pct.pt from step 1 on disk must be rejected.
    before_dir = tmp_path / "wrong-before"
    run_attempt(arguments(
        monkeypatch, before_dir, *init_args, *policy, "--num-iterations", "8", "--stop-after-step", "1",
    ), "step1")
    store_before = LatestCheckpoint(before_dir / "checkpoints")
    m1, o1, meta1 = store_before.load(torch.device("cpu"))
    run_attempt(arguments(
        monkeypatch, before_dir, *policy, "--num-iterations", "8", "--stop-after-step", "2", "--resume-latest",
    ), "step2")
    store_before.preserve_milestone_from_snapshot(1, m1, o1, meta1)
    with pytest.raises(LatestCheckpointError, match="Unexpected milestone"):
        run_attempt(arguments(
            monkeypatch, before_dir, *policy, "--num-iterations", "8", "--resume-latest",
        ), "reject-stray")

    # 2) At/after an earned milestone boundary (num_iterations=4 -> milestone at 3, stopped at step 4? No, stopped at 3 then 4),
    # replace pretrain-90pct.pt with a valid bundle from step 2 -> must reject wrong-step milestone.
    earned_dir = tmp_path / "wrong-earned"
    run_attempt(arguments(
        monkeypatch, earned_dir, *init_args, *policy, "--num-iterations", "4", "--stop-after-step", "2",
    ), "step2")
    store_earned = LatestCheckpoint(earned_dir / "checkpoints")
    m2, o2, meta2 = store_earned.load(torch.device("cpu"))
    run_attempt(arguments(
        monkeypatch, earned_dir, *policy, "--num-iterations", "4", "--stop-after-step", "3", "--resume-latest",
    ), "step3")
    store_earned.milestone_path.unlink()
    store_earned.preserve_milestone_from_snapshot(2, m2, o2, meta2)
    with pytest.raises(LatestCheckpointError, match="must preserve update 3, found 2"):
        run_attempt(arguments(
            monkeypatch, earned_dir, *policy, "--num-iterations", "4", "--resume-latest",
        ), "reject-wrong-earned")

    # 3) Resume via --resume-from-step 3 with latest.pt ABSENT:
    # (a) missing milestone rebuilds atomically from numbered step 3;
    # (b) existing matching milestone verifies and fsyncs file+dir without latest.pt;
    # (c) weight-mismatched milestone fails cleanly.
    store_earned.milestone_path.unlink()
    store_earned.path.unlink()
    run_attempt(arguments(
        monkeypatch, earned_dir, *policy, "--num-iterations", "4", "--stop-after-step", "3", "--resume-from-step", "3",
    ), "rebuild-from-numbered")
    assert not store_earned.path.exists()
    assert store_earned.verify_milestone(3)["step"] == 3

    # Corrupt a weight in pretrain-90pct.pt and ensure --resume-from-step 3 rejects it.
    mm, mo, mmeta = store_earned._load(torch.device("cpu"), name=store_earned.milestone_path.name)
    good_mm = deepcopy(mm)
    next(iter(mm.values())).add_(1.0)
    store_earned.milestone_path.unlink()
    store_earned.preserve_milestone_from_snapshot(3, mm, mo, mmeta)
    with pytest.raises(LatestCheckpointError, match="conflicts"):
        run_attempt(arguments(
            monkeypatch, earned_dir, *policy, "--num-iterations", "4", "--resume-from-step", "3",
        ), "reject-weight-mismatch")

    # Restore matching milestone with latest.pt still absent and finish step 4 cleanly.
    store_earned.milestone_path.unlink()
    store_earned.preserve_milestone_from_snapshot(3, good_mm, mo, mmeta)
    run_attempt(arguments(
        monkeypatch, earned_dir, *policy, "--num-iterations", "4", "--resume-from-step", "3",
    ), "finish-without-latest")
    assert store_earned.metadata()["step"] == 4
    assert store_earned.verify_milestone(3)["step"] == 3


def test_rlm_train_passes_inventory_matches_on_resume(training_environment, tmp_path, monkeypatch):
    seen = []

    def tracking_loader(tokenizer, batch_size, sequence_length, *, split, device, resume_state_dict, inventory_matches=False):
        seen.append(inventory_matches)
        yield from stochastic_loader(
            tokenizer, batch_size, sequence_length, split=split, device=device, resume_state_dict=resume_state_dict,
        )

    monkeypatch.setattr(dataloader_module, "tokenizing_distributed_data_loader_with_state_bos_bestfit", tracking_loader)
    output_dir = tmp_path / "inv-check"
    run_attempt(arguments(monkeypatch, output_dir, "--stop-after-step", "2"), "fresh")
    run_attempt(arguments(monkeypatch, output_dir, "--resume-latest", "--stop-after-step", "3"), "same-inv")
    monkeypatch.setattr(rlm_train, "dataset_inventory", lambda: {"sha256": "changed-inv", "files": []})
    run_attempt(arguments(monkeypatch, output_dir, "--resume-latest"), "diff-inv")
    assert seen == [False, True, False]


def test_resume_preserves_cumulative_counts_when_batch_and_cycles_change(training_environment, tmp_path, monkeypatch):
    from nanochat.rlm_latest import LatestCheckpoint

    output_dir = tmp_path / "changed-batch"
    run_attempt(arguments(monkeypatch, output_dir, "--stop-after-step", "2"), "original")
    latest = LatestCheckpoint(output_dir / "checkpoints")
    assert latest.metadata()["text_tokens"] == 32
    changed = ("--total-batch-token-size", "32", "--cycles", "4", "--resume-latest")
    for stop, counts in ((3, (64, 80, 120)), (4, (96, 120, 184))):
        attempt = run_attempt(arguments(
            monkeypatch, output_dir, *changed, "--stop-after-step", str(stop),
        ), f"resume-{stop}")
        metadata = latest.metadata()
        assert metadata["step"] == stop
        assert tuple(metadata[name] for name in ("text_tokens", "supervised_tokens", "internal_positions")) == counts
        result = json.loads((attempt / "result.json").read_text())
        assert (result["text_tokens"], result["supervised_tokens"]) == counts[:2]
        assert result["attempt_updates"] == 1


def test_resume_preserves_saved_optimizer_hyperparameters_and_initial_decay(
    training_environment, tmp_path, monkeypatch,
):
    from nanochat.rlm_latest import LatestCheckpoint

    output_dir = tmp_path / "resume-hyperparams"
    run_attempt(arguments(monkeypatch, output_dir, "--stop-after-step", "2"), "original")
    latest = LatestCheckpoint(output_dir / "checkpoints")
    _, saved_optimizer, saved_metadata = latest.load(torch.device("cpu"))
    saved_muon = [group for group in saved_optimizer["param_groups"] if group["kind"] == "muon"]
    assert saved_muon

    resumed_attempt = run_attempt(arguments(
        monkeypatch, output_dir, "--resume-latest",
        "--total-batch-token-size", "32",
        "--weight-decay", "0.9", "--embedding-lr", "0.8", "--matrix-lr", "0.1",
    ), "resumed")
    _, resumed_optimizer, resumed_metadata = latest.load(torch.device("cpu"))
    resumed_muon = [group for group in resumed_optimizer["param_groups"] if group["kind"] == "muon"]
    assert len(resumed_muon) == len(saved_muon)
    # Last update ran at step = resumed_metadata["step"] - 1 (= 3 of 4).
    schedule_factor = 0.5 * (1 + math.cos(math.pi * (resumed_metadata["step"] - 1) / 4))
    for saved_group, resumed_group in zip(saved_muon, resumed_muon):
        assert resumed_group["initial_weight_decay"] == pytest.approx(saved_group["initial_weight_decay"])
        assert resumed_group["weight_decay"] == pytest.approx(saved_group["initial_weight_decay"] * schedule_factor)
        assert resumed_group["initial_lr"] == pytest.approx(saved_group["initial_lr"])

    invocation_config = json.loads((resumed_attempt / "invocation.json").read_text())["contract"]["training_config"]
    saved_config = saved_metadata["training_config"]
    resumed_config = resumed_metadata["training_config"]
    for key in ("embedding_lr", "unembedding_lr", "matrix_lr", "scalar_lr", "weight_decay"):
        assert invocation_config[key] == saved_config[key]
        assert resumed_config[key] == saved_config[key]
    assert invocation_config["total_batch_size"] == 32
    assert resumed_config["total_batch_size"] == 32


def test_sync_and_async_save_identical_training_state_for_each_update(training_environment, tmp_path, monkeypatch):
    from nanochat.rlm_latest import LatestCheckpoint

    snapshots = {"sync": {}, "async": {}}
    save = LatestCheckpoint.save

    def capture_saved_state(self, model, optimizer, metadata):
        result = save(self, model, optimizer, metadata)
        snapshots[self.checkpoint_dir.parent.name][metadata["step"]] = self.load(torch.device("cpu"))
        return result

    monkeypatch.setattr(LatestCheckpoint, "save", capture_saved_state)
    reports = {}
    for checkpoint_mode in snapshots:
        attempt = run_attempt(arguments(
            monkeypatch, tmp_path / checkpoint_mode, "--checkpoint-mode", checkpoint_mode,
            "--num-iterations", "3", "--warmup-steps", "2", "--save-every", "1",
        ), "complete")
        reports[checkpoint_mode] = json.loads((attempt / "result.json").read_text())
        # Returning from run must include a completed final save in both modes.
        assert sorted(snapshots[checkpoint_mode]) == [1, 2, 3]
        assert reports[checkpoint_mode]["checkpoint_status"]["latest_step"] == 3
        assert reports[checkpoint_mode]["checkpoint_status"]["pending_step"] is None

    for step in (1, 2, 3):
        sync_model, sync_optimizer, sync_metadata = snapshots["sync"][step]
        async_model, async_optimizer, async_metadata = snapshots["async"][step]
        assert_state_equal(async_model, sync_model)
        assert_state_equal(async_optimizer, sync_optimizer)
        for name in ("rng_state", "dataloader_state_dict", "training_config", "model_config",
                     "step", "text_tokens", "supervised_tokens", "internal_positions"):
            assert async_metadata[name] == sync_metadata[name]
        assert async_metadata["dataloader_state_dict"] == {"consumed": step}
    for actual, expected in zip(reports["async"]["updates"], reports["sync"]["updates"]):
        assert actual["loss"] == expected["loss"]
        assert actual["cycle_losses"] == expected["cycle_losses"]
        assert actual["lr_multiplier"] == expected["lr_multiplier"]


def test_async_save_overlaps_backward_and_finishes_before_optimizer_mutation(training_environment, tmp_path, monkeypatch):
    from nanochat.rlm_latest import LatestCheckpoint

    saving = Event()
    second_gradients_ready = Event()
    first_save_finished = Event()
    save = LatestCheckpoint.save
    require_gradients = training_module.require_finite_gradients
    build_optimizer = training_module.build_optimizer
    optimizer_updates = []

    def save_during_backward(self, model, optimizer, metadata):
        if metadata["step"] == 1:
            model_before = deepcopy(model)
            optimizer_before = deepcopy(optimizer)
            saving.set()
            assert second_gradients_ready.wait(timeout=10), "the second backward never overlapped the first save"
            assert_state_equal(model, model_before)
            assert_state_equal(optimizer, optimizer_before)
        result = save(self, model, optimizer, metadata)
        if metadata["step"] == 1:
            first_save_finished.set()
        return result

    def mark_second_backward(model, step, *, frozen_parameter=None):
        require_gradients(model, step, frozen_parameter=frozen_parameter)
        if step == 1:
            assert saving.wait(timeout=10), "the checkpoint worker never started"
            assert not first_save_finished.is_set()
            second_gradients_ready.set()

    def instrument_optimizer(model, config):
        optimizer, decay = build_optimizer(model, config)
        optimizer_step = optimizer.step

        def require_saved_previous_update():
            if len(optimizer_updates) == 1:
                assert first_save_finished.is_set(), "optimizer mutated tensors before their save finished"
            optimizer_step()
            optimizer_updates.append(len(optimizer_updates) + 1)

        monkeypatch.setattr(optimizer, "step", require_saved_previous_update)
        return optimizer, decay

    monkeypatch.setattr(LatestCheckpoint, "save", save_during_backward)
    monkeypatch.setattr(training_module, "require_finite_gradients", mark_second_backward)
    monkeypatch.setattr(training_module, "build_optimizer", instrument_optimizer)
    attempt = run_attempt(arguments(
        monkeypatch, tmp_path / "overlap", "--checkpoint-mode", "async",
        "--num-iterations", "3", "--warmup-steps", "2",
    ), "complete")
    assert optimizer_updates == [1, 2, 3]
    assert second_gradients_ready.is_set() and first_save_finished.is_set()
    result = json.loads((attempt / "result.json").read_text())
    assert all(item["latest_published"] for item in result["checkpoint_measurements"])
    assert result["checkpoint_status"]["latest_step"] == 3


def test_default_ten_update_archive_interval_and_retirement(training_environment, tmp_path, monkeypatch):
    from nanochat.rlm_latest import LatestCheckpoint

    output_dir = tmp_path / "default-interval"
    attempt = run_attempt(arguments(
        monkeypatch, output_dir, "--num-iterations", "21", "--keep-checkpoints", "2",
    ), "complete")
    measurements = json.loads((attempt / "checkpoint-measurements.json").read_text())
    assert [item["step"] for item in measurements if item["numbered_published"]] == [2, 10, 20, 21]
    assert published_steps(output_dir) == [20, 21]
    assert LatestCheckpoint(output_dir / "checkpoints").metadata()["step"] == 21
    for step in (2, 10):
        assert not (output_dir / "checkpoints" / f"model_{step:06d}.pt").exists()
        assert not (output_dir / "checkpoints" / f"optim_{step:06d}_rank0.pt").exists()


def test_probe_does_not_publish_checkpoints(training_environment, tmp_path, monkeypatch):
    from nanochat.rlm_latest import LatestCheckpoint

    def unexpected_save(*args, **kwargs):
        pytest.fail("a probe must not save a rolling checkpoint")

    monkeypatch.setattr(LatestCheckpoint, "save", unexpected_save)
    output_dir = tmp_path / "probe"
    attempt = run_attempt(arguments(
        monkeypatch, output_dir, "--mode", "probe", "--num-iterations", "2",
    ), "complete")
    assert not (output_dir / "checkpoints" / "latest.pt").exists()
    assert not (output_dir / "checkpoints" / "model-profile.jsonc").exists()
    assert published_steps(output_dir) == []
    result = json.loads((attempt / "result.json").read_text())
    assert result["completed_updates"] == 2
    assert result["checkpoint_overhead_measured"] is False


@pytest.mark.parametrize("extra", [
    ("--mode", "probe"), ("--mode", "capacity-probe"), ("--mode", "attention-probe"),
    ("--mode", "train", "--num-iterations", "4"),
    ("--mode", "train", "--num-iterations", "4", "--resume-latest"),
    ("--mode", "train", "--num-iterations", "4", "--resume-from-step", "2"),
])
def test_cli_requires_model_profile_for_fresh_and_resume(monkeypatch, capsys, extra):
    monkeypatch.setattr(sys, "argv", ["rlm_train", "--total-batch-token-size", "32", *extra])
    with pytest.raises(SystemExit) as error:
        rlm_train.parse_args()
    assert error.value.code == 2
    assert "required: --model-profile" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [
    ("--mode", "probe"), ("--mode", "capacity-probe"), ("--mode", "attention-probe"),
    ("--mode", "train", "--num-iterations", "4"),
    ("--mode", "train", "--num-iterations", "4", "--resume-latest"),
    ("--mode", "train", "--num-iterations", "4", "--resume-from-step", "2"),
])
def test_cli_requires_explicit_text_token_budget(monkeypatch, capsys, extra):
    monkeypatch.setattr(sys, "argv", ["rlm_train", "--model-profile", "profile.jsonc", *extra])
    with pytest.raises(SystemExit) as error:
        rlm_train.parse_args()
    assert error.value.code == 2
    assert "required: --total-batch-token-size" in capsys.readouterr().err


def test_cli_rejects_removed_total_batch_size_flag(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        arguments(monkeypatch, tmp_path / "unused", "--total-batch-size", "32")
    assert error.value.code == 2
    assert "unrecognized arguments: --total-batch-size" in capsys.readouterr().err


@pytest.mark.parametrize("extra,match", [
    (("--input-embedding-freeze", "scheduled",), "embedding"),
    (("--init-embedding-checkpoint-dir", "source"), "requires checkpoint directory, step, and source tokenizer together"),
    (("--init-embedding-step", "7", "--init-embedding-tokenizer", "tokenizer.pkl"), "requires checkpoint directory, step, and source tokenizer together"),
    (("--init-embedding-checkpoint-dir", "source", "--init-embedding-step", "7", "--init-embedding-tokenizer", "tokenizer.pkl", "--resume-from-step", "3"), "fresh-run only"),
    (("--init-embedding-checkpoint-dir", "source", "--init-embedding-step", "7", "--init-embedding-tokenizer", "tokenizer.pkl", "--resume-latest"), "fresh-run only"),
    (("--resume-from-step", "3", "--resume-latest"), "not allowed with argument"),
    (("--mode", "probe", "--resume-latest"), "no resume"),
])
def test_cli_rejects_invalid_initialization_and_resume_options(monkeypatch, tmp_path, capsys, extra, match):
    with pytest.raises(SystemExit) as error:
        arguments(monkeypatch, tmp_path / "unused", *extra)
    assert error.value.code == 2
    assert match in capsys.readouterr().err


def test_main_initializes_workers_before_coordinator_creates_artifacts(tmp_path, monkeypatch):
    from nanochat.rlm_distributed import DistributedRuntime

    output = tmp_path / "coordinator"
    arguments(monkeypatch, output)
    calls = []
    runtime = DistributedRuntime(torch.device("cpu"), rank=0, world_size=2)

    def initialize(device_type):
        assert device_type == "cpu"
        assert not output.exists()
        calls.append("initialize")
        return runtime

    def primary(function, phase):
        calls.append(phase)
        return function()

    def train(args, attempt, *, runtime):
        assert calls[:2] == ["initialize", "run directory and lock"]
        assert runtime.world_size == 2
        assert (output / ".run.lock").is_file()
        assert sorted(path.name for path in attempt.iterdir()) == ["rank-00000", "rank-00001"]
        calls.append("train")

    monkeypatch.setattr(DistributedRuntime, "initialize", initialize)
    monkeypatch.setattr(runtime, "primary", primary)
    monkeypatch.setattr(runtime, "close", lambda: calls.append("close"))
    monkeypatch.setattr(rlm_train, "run", train)
    rlm_train.main()
    assert calls[-2:] == ["train", "close"]
    assert len(list((output / "attempts").iterdir())) == 1


@pytest.mark.parametrize("rank", [0, 1])
def test_main_worker_failure_writes_owned_diagnostics_and_coordinator_status(tmp_path, monkeypatch, rank):
    from nanochat.rlm_distributed import DistributedRuntime
    from filelock import FileLock

    output = tmp_path / "failed-worker"
    arguments(monkeypatch, output)
    attempt = output / "attempts" / "shared-attempt"
    for worker in range(2):
        (attempt / f"rank-{worker:05d}").mkdir(parents=True)
    (output / "result.json").write_text('{"status": "coordinator-owned"}')
    runtime = DistributedRuntime(torch.device("cpu"), rank=rank, world_size=2)
    closed = []
    monkeypatch.setattr(DistributedRuntime, "initialize", lambda device_type: runtime)
    # The shared attempt is selected by rank zero, so neither test invocation
    # needs to touch its lock or recreate its directories.
    monkeypatch.setattr(runtime, "primary", lambda function, phase: str(attempt))
    monkeypatch.setattr(runtime, "close", lambda: closed.append(True))
    monkeypatch.setattr(FileLock, "acquire", lambda *args, **kwargs: pytest.fail("worker acquired shared lock"))

    def fail(args, directory, *, runtime):
        raise torch.cuda.OutOfMemoryError("injected worker OOM")

    monkeypatch.setattr(rlm_train, "run", fail)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="injected worker OOM"):
        rlm_train.main()
    assert closed == [True]
    diagnostic = json.loads((attempt / f"rank-{rank:05d}" / "failure.json").read_text())
    assert diagnostic["world_size"] == 2
    assert diagnostic["failure_kind"] == "cuda_out_of_memory"
    assert not (attempt / f"rank-{1 - rank:05d}" / "failure.json").exists()
    shared = json.loads((output / "result.json").read_text())
    if rank == 0:
        assert shared == diagnostic
        assert json.loads((attempt / "result.json").read_text()) == diagnostic
    else:
        assert shared == {"status": "coordinator-owned"}
        assert not (attempt / "result.json").exists()


@pytest.mark.parametrize("initial_limit,expected_min", [(8, 16), (64, 64)])
def test_compiled_pretraining_raises_recompile_limit_without_shrinking_larger_settings(
    training_environment, tmp_path, monkeypatch, initial_limit, expected_min,
):
    observed = []
    compile_calls = []

    def fake_compile(fn, **kwargs):
        observed.append(torch._dynamo.config.recompile_limit)
        compile_calls.append(kwargs)
        return fn

    monkeypatch.setattr(torch, "compile", fake_compile)
    with torch._dynamo.config.patch(recompile_limit=initial_limit):
        run_attempt(arguments(
            monkeypatch, tmp_path / f"compiled-{initial_limit}",
            "--compile", "--num-iterations", "1",
        ), "compiled")
        assert observed == [expected_min]
        assert torch._dynamo.config.recompile_limit == expected_min
    assert compile_calls == [{"dynamic": False}]

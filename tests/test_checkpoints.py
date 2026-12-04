import json
import os
import threading
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import nanochat.checkpoint_manager as cm
from nanochat.checkpoint_manager import (
    CheckpointPublicationMismatchError,
    checkpoint_is_complete,
    find_last_step,
    load_checkpoint,
    load_optimizer_state,
    prune_old_checkpoints,
    save_checkpoint,
)


def test_interrupted_save_does_not_publish_checkpoint(tmp_path, monkeypatch):
    save_checkpoint(tmp_path, 1, {"x": torch.ones(1)}, {"state": {}}, {"step": 1})
    original = torch.save
    def fail_optimizer(value, path):
        if "optim_" in str(path):
            raise OSError("interrupted optimizer write")
        original(value, path)
    monkeypatch.setattr(torch, "save", fail_optimizer)
    with pytest.raises(RuntimeError, match="not published"):
        save_checkpoint(tmp_path, 2, {"x": torch.zeros(1)}, {"state": {}}, {"step": 2})
    assert find_last_step(tmp_path, load_optimizer=True) == 1
    assert not checkpoint_is_complete(tmp_path, 2)
    with pytest.raises(FileNotFoundError, match="Incomplete"):
        load_checkpoint(tmp_path, 2, "cpu", load_optimizer=True)
    assert not list(tmp_path.glob("*.tmp"))


def test_resume_restores_optimizer_and_schedule_position(tmp_path):
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.AdamW([parameter], lr=0.1)
    def update(p, opt, step):
        opt.param_groups[0]["lr"] = 0.1 * (1 - step / 4)
        p.square().backward()
        opt.step()
        opt.zero_grad()
    for step in range(2):
        update(parameter, optimizer, step)
    save_checkpoint(tmp_path, 2, {"parameter": parameter}, optimizer.state_dict(), {"step": 2, "horizon": 4})
    for step in range(2, 4):
        update(parameter, optimizer, step)
    expected = parameter.detach().clone()
    model, state, meta = load_checkpoint(tmp_path, 2, "cpu", load_optimizer=True)
    restored = torch.nn.Parameter(model["parameter"].detach())
    resumed_optimizer = torch.optim.AdamW([restored], lr=9)
    resumed_optimizer.load_state_dict(state)
    for step in range(meta["step"], meta["horizon"]):
        update(restored, resumed_optimizer, step)
    torch.testing.assert_close(restored, expected, rtol=0, atol=0)


def test_missing_optimizer_and_bad_metadata_are_rejected(tmp_path):
    torch.save({}, tmp_path / "model_000001.pt")
    (tmp_path / "meta_000001.json").write_text(json.dumps({"step": 1}))
    assert checkpoint_is_complete(tmp_path, 1)
    assert not checkpoint_is_complete(tmp_path, 1, load_optimizer=True)
    (tmp_path / "meta_000001.json").write_text("{")
    assert not checkpoint_is_complete(tmp_path, 1)


def test_disk_reserve_failure_retains_previous_checkpoint(tmp_path, monkeypatch):
    from types import SimpleNamespace
    save_checkpoint(tmp_path, 1, {}, {}, {"step": 1})
    monkeypatch.setenv("NANOCHAT_CHECKPOINT_RESERVE_GB", "100")
    monkeypatch.setattr("nanochat.checkpoint_manager.shutil.disk_usage", lambda path: SimpleNamespace(free=99_000_000_000))
    with pytest.raises(RuntimeError, match="reserve"):
        save_checkpoint(tmp_path, 2, {}, {}, {"step": 2})
    assert find_last_step(tmp_path, load_optimizer=True) == 1


def test_save_checkpoint_rejects_nonfinite_metadata(tmp_path):
    with pytest.raises(ValueError):
        save_checkpoint(tmp_path, 1, {"x": torch.ones(1)}, None, {"step": 1, "val_loss": float("nan")})
    assert not (tmp_path / "meta_000001.json").exists()


def _distributed_save_failure_worker(rank, world_size, rendezvous, checkpoint_dir, fail_mode, results_dir):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size)
    try:
        save_checkpoint(checkpoint_dir, 1, {"w": torch.tensor([1.0])}, {"m": torch.tensor([1.0 + rank])}, {"step": 1}, rank=rank)
        original_save = torch.save
        original_atomic_write = cm._atomic_write

        if fail_mode == "worker_shard" and rank == 1:
            def fail_rank1_optim(value, path):
                if "optim_000002_rank1" in str(path):
                    raise OSError("worker 1 shard write failed")
                return original_save(value, path)
            torch.save = fail_rank1_optim
        elif fail_mode == "rank0_meta" and rank == 0:
            def fail_meta_write(path, write):
                if "meta_000002.json" in str(path):
                    raise OSError("rank 0 meta write failed")
                return original_atomic_write(path, write)
            cm._atomic_write = fail_meta_write

        try:
            save_checkpoint(
                checkpoint_dir,
                2,
                {"w": torch.tensor([2.0])},
                {"m": torch.tensor([2.0 + rank])},
                {"step": 2},
                rank=rank,
            )
            outcome = "unexpected_success"
        except RuntimeError as exc:
            outcome = f"RuntimeError: {exc}"
        finally:
            torch.save = original_save
            cm._atomic_write = original_atomic_write

        with open(os.path.join(results_dir, f"rank_{rank}.txt"), "w", encoding="utf-8") as f:
            f.write(outcome)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("fail_mode,expected_msg", [
    ("worker_shard", "worker 1 shard write failed"),
    ("rank0_meta", "rank 0 meta write failed"),
])
def test_distributed_save_failures_abort_all_ranks_without_publishing(tmp_path, fail_mode, expected_msg):
    ckpt_dir = tmp_path / "checkpoints"
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    mp.spawn(
        _distributed_save_failure_worker,
        args=(2, str(tmp_path / "rendezvous"), str(ckpt_dir), fail_mode, str(results_dir)),
        nprocs=2,
        join=True,
    )
    for rank in (0, 1):
        outcome = (results_dir / f"rank_{rank}.txt").read_text(encoding="utf-8")
        assert outcome.startswith("RuntimeError:") and expected_msg in outcome
    assert not checkpoint_is_complete(ckpt_dir, 2, load_optimizer=False, rank=0)
    assert not checkpoint_is_complete(ckpt_dir, 2, load_optimizer=True, rank=0)
    assert find_last_step(ckpt_dir, load_optimizer=True) == 1
    assert not list(ckpt_dir.glob("*.tmp"))


def test_model_only_overwrite_removes_stale_optimizer_and_preserves_legacy_compatibility(tmp_path):
    model_v1 = {"weight": torch.tensor([1.0])}
    save_checkpoint(tmp_path, 1, model_v1, {"momentum": torch.tensor([10.0])}, {"step": 1})
    assert checkpoint_is_complete(tmp_path, 1, load_optimizer=True)
    # Pure state_dict schema check
    assert torch.load(tmp_path / "model_000001.pt", weights_only=True)["weight"].item() == 1.0

    # Overwrite same step with model-only save
    model_v2 = {"weight": torch.tensor([2.0])}
    save_checkpoint(tmp_path, 1, model_v2, None, {"step": 1})
    assert not list(tmp_path.glob("optim_000001_rank*.pt"))
    assert checkpoint_is_complete(tmp_path, 1, load_optimizer=False)
    assert not checkpoint_is_complete(tmp_path, 1, load_optimizer=True)

    # Even if an orphaned stale optimizer file reappears, optimizer_shards metadata rejects it
    torch.save({"stale": torch.tensor([99.0])}, tmp_path / "optim_000001_rank0.pt")
    assert not checkpoint_is_complete(tmp_path, 1, load_optimizer=True)
    with pytest.raises(FileNotFoundError, match="Incomplete checkpoint"):
        load_checkpoint(tmp_path, 1, "cpu", load_optimizer=True)

    # Legacy checkpoint without publication_id or optimizer_shards remains loadable
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    torch.save({"weight": torch.tensor([3.0])}, legacy_dir / "model_000004.pt")
    torch.save({"momentum": torch.tensor([4.0])}, legacy_dir / "optim_000004_rank0.pt")
    (legacy_dir / "meta_000004.json").write_text(json.dumps({"step": 4}), encoding="utf-8")
    assert checkpoint_is_complete(legacy_dir, 4, load_optimizer=True)
    m, o, meta = load_checkpoint(legacy_dir, 4, "cpu", load_optimizer=True)
    assert m["weight"].item() == 3.0 and o["momentum"].item() == 4.0 and meta["step"] == 4


def test_fd_pinned_reader_retries_on_same_step_overwrite_race(tmp_path, monkeypatch):
    save_checkpoint(tmp_path, 1, {"w": torch.tensor([1.0])}, {"m": torch.tensor([1.0])}, {"step": 1, "gen": 1})
    gen1_meta = json.loads((tmp_path / "meta_000001.json").read_text(encoding="utf-8"))

    original_open = cm._open_regular_readonly
    raced = {"done": False}

    def inject_overwrite_between_model_and_optim(path):
        fd, st = original_open(path)
        if not raced["done"] and str(path).endswith("model_000001.pt"):
            raced["done"] = True
            # While reader holds model_fd from gen 1, overwrite step 1 with gen 2!
            save_checkpoint(tmp_path, 1, {"w": torch.tensor([2.0])}, {"m": torch.tensor([2.0])}, {"step": 1, "gen": 2})
        return fd, st

    monkeypatch.setattr(cm, "_open_regular_readonly", inject_overwrite_between_model_and_optim)
    model_data, optim_data, meta_data = load_checkpoint(tmp_path, 1, "cpu", load_optimizer=True)
    assert raced["done"] is True
    assert meta_data["gen"] == 2
    assert meta_data["publication_id"] != gen1_meta["publication_id"]
    assert model_data["w"].item() == 2.0
    assert optim_data["m"].item() == 2.0

    # expected_publication_id rejects stale generation explicitly
    with pytest.raises(CheckpointPublicationMismatchError):
        load_checkpoint(tmp_path, 1, "cpu", load_optimizer=True, expected_publication_id=gen1_meta["publication_id"])

    # load_optimizer_state also uses fd-pinned reader and honors expected_publication_id
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path / "run_root"))
    base_ckpt = tmp_path / "run_root" / "base_checkpoints" / "d2"
    save_checkpoint(base_ckpt, 1, {"w": torch.tensor([5.0])}, {"m": torch.tensor([5.0])}, {"step": 1})
    pub_id = json.loads((base_ckpt / "meta_000001.json").read_text(encoding="utf-8"))["publication_id"]
    loaded_opt = load_optimizer_state("base", "cpu", 0, model_tag="d2", step=1, expected_publication_id=pub_id)
    assert loaded_opt["m"].item() == 5.0
    with pytest.raises(CheckpointPublicationMismatchError):
        load_optimizer_state("base", "cpu", 0, model_tag="d2", step=1, expected_publication_id="wrong-pub")


def _concurrent_writer_worker(ckpt_dir, gen_value, start_barrier, errors):
    try:
        start_barrier.wait(timeout=5)
        for _ in range(3):
            save_checkpoint(
                ckpt_dir,
                1,
                {"w": torch.tensor([float(gen_value)])},
                {"m": torch.tensor([float(gen_value)])},
                {"step": 1, "gen": gen_value},
            )
    except BaseException as exc:
        errors.append(exc)


def test_concurrent_same_step_writers_serialize_under_directory_lock(tmp_path, monkeypatch):
    # Ensure a slow write inside the lock cannot interleave with the other writer
    original_atomic_write = cm._atomic_write

    def slow_model_write(path, write):
        if "model_000001.pt" in str(path):
            time.sleep(0.02)
        return original_atomic_write(path, write)

    monkeypatch.setattr(cm, "_atomic_write", slow_model_write)
    barrier = threading.Barrier(2)
    errors = []
    t1 = threading.Thread(target=_concurrent_writer_worker, args=(tmp_path, 10, barrier, errors))
    t2 = threading.Thread(target=_concurrent_writer_worker, args=(tmp_path, 20, barrier, errors))
    t1.start()
    t2.start()
    t1.join(timeout=15)
    t2.join(timeout=15)
    assert not errors
    model_data, optim_data, meta_data = load_checkpoint(tmp_path, 1, "cpu", load_optimizer=True)
    assert model_data["w"].item() == optim_data["m"].item() == float(meta_data["gen"])
    assert meta_data["gen"] in (10, 20)


def test_prune_old_checkpoints_keeps_newest_and_all_ranks(tmp_path):
    for step in (100, 200, 300, 400, 500):
        for rank in (0, 1):
            save_checkpoint(tmp_path, step, {"w": torch.ones(2)}, {"m": torch.zeros(2)}, {"step": step}, rank=rank)
    (tmp_path / "unrelated.txt").write_text("keep me")

    assert prune_old_checkpoints(tmp_path, 2) == [100, 200, 300]

    remaining = sorted(path.name for path in tmp_path.iterdir())
    assert remaining == sorted([
        "meta_000400.json", "model_000400.pt", "optim_000400_rank0.pt", "optim_000400_rank1.pt",
        "meta_000500.json", "model_000500.pt", "optim_000500_rank0.pt", "optim_000500_rank1.pt",
        "unrelated.txt",
    ])
    assert find_last_step(tmp_path, load_optimizer=True) == 500
    assert prune_old_checkpoints(tmp_path, 2) == []
    with pytest.raises(ValueError):
        prune_old_checkpoints(tmp_path, 0)

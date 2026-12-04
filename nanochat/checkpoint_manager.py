"""
Utilities for saving and loading model/optim/state checkpoints.
"""
import os
import re
import json
import time
import uuid
import fcntl
import stat
import logging
import shutil
import tempfile
from pathlib import Path
import torch

from nanochat.common import get_base_dir
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import get_tokenizer
from nanochat.common import setup_default_logging

# Set up logging
setup_default_logging()
logger = logging.getLogger(__name__)
def log0(message):
    if int(os.environ.get('RANK', 0)) == 0:
        logger.info(message)

def _patch_missing_config_keys(model_config_kwargs):
    """Add default values for new config keys missing in old checkpoints."""
    # Old models were trained with full context (no sliding window)
    if "window_pattern" not in model_config_kwargs:
        model_config_kwargs["window_pattern"] = "L"
        log0(f"Patching missing window_pattern in model config to 'L'")

def _patch_missing_keys(model_data, model_config):
    """Add default values for new parameters that may be missing in old checkpoints."""
    n_layer = model_config.n_layer
    # resid_lambdas defaults to 1.0 (identity scaling)
    if "resid_lambdas" not in model_data:
        model_data["resid_lambdas"] = torch.ones(n_layer)
        log0(f"Patching missing resid_lambdas in model data to 1.0")
    # x0_lambdas defaults to 0.0 (disabled)
    if "x0_lambdas" not in model_data:
        model_data["x0_lambdas"] = torch.zeros(n_layer)
        log0(f"Patching missing x0_lambdas in model data to 0.0")

def _atomic_write(path, write):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(_tensor_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_tensor_bytes(v) for v in value)
    return 0


class CheckpointPublicationMismatchError(FileNotFoundError):
    """Raised when a checkpoint's publication_id does not match the expected publication."""


class _CheckpointGenerationChangedError(RuntimeError):
    """Internal signal that a checkpoint generation changed while pinning descriptors."""


def _open_regular_readonly(path):
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise FileNotFoundError(f"Checkpoint path is not a regular file: {path}")
        return fd, st
    except BaseException:
        os.close(fd)
        raise


def _validate_meta(meta, step, load_optimizer=False, rank=0):
    if not isinstance(meta, dict) or meta.get("step") != step:
        return False
    if load_optimizer and "optimizer_shards" in meta:
        opt_meta = meta["optimizer_shards"]
        if not isinstance(opt_meta, dict) or opt_meta.get("saved") is not True:
            return False
        ranks = opt_meta.get("ranks")
        if not isinstance(ranks, list) or not any(type(r) is int and r == rank for r in ranks):
            return False
    return True


def _read_meta_fd(meta_path):
    meta_fd, meta_stat = _open_regular_readonly(meta_path)
    with os.fdopen(meta_fd, "r", encoding="utf-8") as f:
        meta_data = json.load(f)
    return meta_data, (meta_stat.st_dev, meta_stat.st_ino)


def checkpoint_is_complete(checkpoint_dir, step, load_optimizer=False, rank=0):
    root = Path(checkpoint_dir)
    meta_path = root / f"meta_{step:06d}.json"
    try:
        meta, meta_identity = _read_meta_fd(meta_path)
        if not _validate_meta(meta, step, load_optimizer=load_optimizer, rank=rank):
            return False
        names = [f"model_{step:06d}.pt"]
        if load_optimizer:
            names.append(f"optim_{step:06d}_rank{rank}.pt")
        for name in names:
            target = root / name
            if not target.is_file() or target.stat().st_size <= 0:
                return False
        verify_meta, verify_identity = _read_meta_fd(meta_path)
        return (
            verify_identity == meta_identity
            and verify_meta.get("publication_id") == meta.get("publication_id")
            and _validate_meta(verify_meta, step, load_optimizer=load_optimizer, rank=rank)
        )
    except (OSError, ValueError, KeyError):
        return False


def load_checkpoint_metadata(checkpoint_dir, step, load_optimizer=False, rank=0):
    """Read and validate checkpoint metadata for a complete checkpoint step."""
    if not checkpoint_is_complete(checkpoint_dir, step, load_optimizer=load_optimizer, rank=rank):
        raise FileNotFoundError(f"Incomplete checkpoint at step {step}: {checkpoint_dir}")
    meta_data, _ = _read_meta_fd(Path(checkpoint_dir) / f"meta_{step:06d}.json")
    if not _validate_meta(meta_data, step, load_optimizer=load_optimizer, rank=rank):
        raise FileNotFoundError(f"Incomplete checkpoint at step {step}: {checkpoint_dir}")
    return meta_data


def save_checkpoint(checkpoint_dir, step, model_data, optimizer_data, meta_data, rank=0):
    root = Path(checkpoint_dir)
    meta_path = root / f"meta_{step:06d}.json"
    is_distributed = torch.distributed.is_initialized()
    world_size = torch.distributed.get_world_size() if is_distributed else 1
    dir_fd = None
    try:
        setup_error = None
        if rank == 0:
            try:
                root.mkdir(parents=True, exist_ok=True)
                dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
                fcntl.flock(dir_fd, fcntl.LOCK_EX)
            except Exception as exc:
                setup_error = f"{type(exc).__name__}: {exc}"
        elif not is_distributed:
            root.mkdir(parents=True, exist_ok=True)

        local_bytes = _tensor_bytes(optimizer_data)
        if rank == 0:
            local_bytes += _tensor_bytes(model_data)
        local_info = {
            "rank": rank,
            "has_optimizer": optimizer_data is not None,
            "bytes": local_bytes,
            "setup_error": setup_error,
        }
        if is_distributed:
            gathered = [None] * world_size
            torch.distributed.all_gather_object(gathered, local_info)
        else:
            gathered = [local_info]

        preflight_error = None
        meta_json = None
        if rank == 0:
            setup_err = next((item["setup_error"] for item in gathered if item["setup_error"] is not None), None)
            if setup_err is not None:
                preflight_error = ("runtime", setup_err)
            else:
                optimizer_ranks = sorted(item["rank"] for item in gathered if item["has_optimizer"])
                meta_to_write = dict(meta_data)
                meta_to_write["publication_id"] = uuid.uuid4().hex
                meta_to_write["optimizer_shards"] = {
                    "saved": bool(optimizer_ranks),
                    "ranks": optimizer_ranks,
                }
                try:
                    meta_json = json.dumps(meta_to_write, indent=2, allow_nan=False)
                except (ValueError, TypeError) as exc:
                    preflight_error = ("value", str(exc))
                if preflight_error is None:
                    try:
                        reserve = os.environ.get("NANOCHAT_CHECKPOINT_RESERVE_GB")
                        if reserve is not None:
                            from nanochat.training_runtime import positive_gb
                            required = positive_gb(reserve, "NANOCHAT_CHECKPOINT_RESERVE_GB")
                            required += 1.05 * sum(item["bytes"] for item in gathered)
                            if shutil.disk_usage(root).free < required:
                                raise OSError("Insufficient disk space for checkpoint and configured free-space reserve")
                        # Strict JSON and space checks passed; invalidate prior marker and stale shards.
                        meta_path.unlink(missing_ok=True)
                        keep_names = {f"optim_{step:06d}_rank{r}.pt" for r in optimizer_ranks}
                        for stale in root.glob(f"optim_{step:06d}_rank*.pt"):
                            if stale.name not in keep_names:
                                stale.unlink(missing_ok=True)
                    except Exception as exc:
                        preflight_error = ("runtime", f"{type(exc).__name__}: {exc}")

        if is_distributed:
            preflight_list = [preflight_error]
            torch.distributed.broadcast_object_list(preflight_list, src=0)
            preflight_error = preflight_list[0]
        if preflight_error is not None:
            if preflight_error[0] == "value":
                raise ValueError(preflight_error[1])
            raise RuntimeError(f"Checkpoint {step} was not published: {preflight_error[1]}")

        write_error = None
        try:
            if rank == 0:
                model_path = root / f"model_{step:06d}.pt"
                _atomic_write(model_path, lambda name: torch.save(model_data, name))
            if optimizer_data is not None:
                optimizer_path = root / f"optim_{step:06d}_rank{rank}.pt"
                _atomic_write(optimizer_path, lambda name: torch.save(optimizer_data, name))
        except Exception as exc:
            write_error = f"{type(exc).__name__}: {exc}"

        if is_distributed:
            write_errors = [None] * world_size
            torch.distributed.all_gather_object(write_errors, write_error)
            write_error = next((item for item in write_errors if item is not None), None)
        if write_error is not None:
            raise RuntimeError(f"Checkpoint {step} was not published: {write_error}")

        publish_error = None
        if rank == 0:
            try:
                def write_meta(name):
                    with open(name, "w", encoding="utf-8") as f:
                        f.write(meta_json)
                _atomic_write(meta_path, write_meta)
            except Exception as exc:
                publish_error = f"{type(exc).__name__}: {exc}"

        if is_distributed:
            publish_errors = [None] * world_size
            torch.distributed.all_gather_object(publish_errors, publish_error)
            publish_error = next((item for item in publish_errors if item is not None), None)
        if publish_error is not None:
            raise RuntimeError(f"Checkpoint {step} was not published: {publish_error}")
        if rank == 0:
            logger.info(f"Published complete checkpoint at step {step}: {root}")
    finally:
        if dir_fd is not None:
            try:
                fcntl.flock(dir_fd, fcntl.LOCK_UN)
            finally:
                os.close(dir_fd)


def prune_old_checkpoints(checkpoint_dir, keep_last):
    """Delete all but the newest keep_last published checkpoints; returns removed steps.

    A checkpoint counts as published once its meta_*.json exists. Metadata is
    removed first so a partially deleted set is never mistaken for a complete one.
    Optimizer files of every rank are removed. Call from rank 0 after save_checkpoint
    returns, which already synchronizes all ranks' writes.
    """
    if type(keep_last) is not int or keep_last <= 0:
        raise ValueError("keep_last must be a positive integer")
    root = Path(checkpoint_dir)
    steps = sorted(int(path.stem.split("_")[1]) for path in root.glob("meta_[0-9]*.json"))
    removed = []
    for step in steps[:-keep_last]:
        (root / f"meta_{step:06d}.json").unlink(missing_ok=True)
        for path in list(root.glob(f"model_{step:06d}.pt")) + list(root.glob(f"optim_{step:06d}_rank*.pt")):
            path.unlink(missing_ok=True)
        removed.append(step)
    if removed:
        logger.info(f"Removed {len(removed)} old checkpoint(s), keeping the newest {keep_last}: {root}")
    return removed


def _load_checkpoint_pinned(
    checkpoint_dir,
    step,
    device,
    *,
    load_model=True,
    load_optimizer=False,
    rank=0,
    expected_publication_id=None,
    max_retries=8,
):
    root = Path(checkpoint_dir)
    meta_path = root / f"meta_{step:06d}.json"
    model_path = root / f"model_{step:06d}.pt"
    optim_path = root / f"optim_{step:06d}_rank{rank:d}.pt"

    saw_initial_meta = False
    for attempt in range(max_retries):
        model_fd = None
        optim_fd = None
        try:
            try:
                meta_data, meta_identity = _read_meta_fd(meta_path)
            except (FileNotFoundError, ValueError, OSError) as exc:
                if saw_initial_meta and expected_publication_id is None and attempt + 1 < max_retries:
                    time.sleep(0.01 * (attempt + 1))
                    continue
                if expected_publication_id is not None:
                    raise CheckpointPublicationMismatchError(
                        f"Checkpoint metadata missing or unreadable at step {step}: {checkpoint_dir}"
                    ) from exc
                raise FileNotFoundError(f"Incomplete checkpoint at step {step}: {checkpoint_dir}") from exc

            saw_initial_meta = True
            pub_id = meta_data.get("publication_id")
            if expected_publication_id is not None and pub_id != expected_publication_id:
                raise CheckpointPublicationMismatchError(
                    f"Checkpoint publication mismatch at step {step}: expected {expected_publication_id!r}, found {pub_id!r}"
                )
            if not _validate_meta(meta_data, step, load_optimizer=load_optimizer, rank=rank):
                raise FileNotFoundError(f"Incomplete checkpoint at step {step}: {checkpoint_dir}")

            try:
                if load_model:
                    model_fd, model_stat = _open_regular_readonly(model_path)
                    if model_stat.st_size <= 0:
                        raise FileNotFoundError(f"Incomplete checkpoint at step {step}: {checkpoint_dir}")
                if load_optimizer:
                    optim_fd, optim_stat = _open_regular_readonly(optim_path)
                    if optim_stat.st_size <= 0:
                        raise FileNotFoundError(f"Incomplete checkpoint at step {step}: {checkpoint_dir}")
            except FileNotFoundError as exc:
                try:
                    cur_meta, cur_identity = _read_meta_fd(meta_path)
                except (FileNotFoundError, ValueError, OSError):
                    raise _CheckpointGenerationChangedError("Checkpoint metadata disappeared during load") from exc
                if cur_identity != meta_identity or cur_meta.get("publication_id") != pub_id:
                    raise _CheckpointGenerationChangedError("Checkpoint metadata changed during load") from exc
                raise FileNotFoundError(f"Incomplete checkpoint at step {step}: {checkpoint_dir}") from exc

            # Re-verify meta_{step:06d}.json after opening all tensor descriptors.
            try:
                verify_meta, verify_identity = _read_meta_fd(meta_path)
            except (FileNotFoundError, ValueError, OSError) as exc:
                raise _CheckpointGenerationChangedError("Checkpoint metadata disappeared during verification") from exc

            if (
                verify_identity != meta_identity
                or verify_meta.get("publication_id") != pub_id
                or not _validate_meta(verify_meta, step, load_optimizer=load_optimizer, rank=rank)
            ):
                raise _CheckpointGenerationChangedError("Checkpoint generation changed while pinning descriptors")

            model_data = None
            if model_fd is not None:
                fd = model_fd
                model_fd = None
                with os.fdopen(fd, "rb") as mf:
                    model_data = torch.load(mf, map_location=device)
            optimizer_data = None
            if optim_fd is not None:
                fd = optim_fd
                optim_fd = None
                with os.fdopen(fd, "rb") as of:
                    optimizer_data = torch.load(of, map_location=device)
            return model_data, optimizer_data, meta_data
        except _CheckpointGenerationChangedError as exc:
            if expected_publication_id is not None:
                raise CheckpointPublicationMismatchError(str(exc)) from exc
            if attempt + 1 < max_retries:
                time.sleep(0.01 * (attempt + 1))
                continue
            raise FileNotFoundError(f"Checkpoint at step {step} changed concurrently during load: {checkpoint_dir}") from exc
        finally:
            if model_fd is not None:
                os.close(model_fd)
            if optim_fd is not None:
                os.close(optim_fd)


def load_checkpoint(checkpoint_dir, step, device, load_optimizer=False, rank=0, expected_publication_id=None):
    return _load_checkpoint_pinned(
        checkpoint_dir,
        step,
        device,
        load_model=True,
        load_optimizer=load_optimizer,
        rank=rank,
        expected_publication_id=expected_publication_id,
    )


def build_model_from_state(model_data, meta_data, device, phase):
    """Build a GPT model from already-loaded model_data and meta_data."""
    assert phase in ["train", "eval"], f"Invalid phase: {phase}"
    device_obj = torch.device(device)
    if device_obj.type in {"cpu", "mps"}:
        # Convert bfloat16 tensors to float for CPU inference
        model_data = {
            k: v.float() if v.dtype == torch.bfloat16 else v
            for k, v in model_data.items()
        }
    # Hack: fix torch compile issue, which prepends all keys with _orig_mod.
    model_data = {k.removeprefix("_orig_mod."): v for k, v in model_data.items()}
    model_config_kwargs = dict(meta_data["model_config"])
    _patch_missing_config_keys(model_config_kwargs)
    log0(f"Building model with config: {model_config_kwargs}")
    model_config = GPTConfig(**model_config_kwargs)
    _patch_missing_keys(model_data, model_config)
    with torch.device("meta"):
        model = GPT(model_config)
    # Load the model state
    model.to_empty(device=device)
    model.init_weights() # note: this is dumb, but we need to init the rotary embeddings. TODO: fix model re-init
    model.load_state_dict(model_data, strict=True, assign=True)
    # Put the model in the right training phase / mode
    if phase == "eval":
        model.eval()
    else:
        model.train()
    # Load the Tokenizer
    tokenizer = get_tokenizer()
    # Sanity check: compatibility between model and tokenizer
    assert tokenizer.get_vocab_size() == model_config_kwargs["vocab_size"], f"Tokenizer vocab size {tokenizer.get_vocab_size()} does not match model config vocab size {model_config_kwargs['vocab_size']}"
    return model, tokenizer, meta_data


def build_model(checkpoint_dir, step, device, phase, expected_publication_id=None):
    """
    A bunch of repetitive code to build a model from a given checkpoint.
    Returns:
    - base model - uncompiled, not wrapped in DDP
    - tokenizer
    - meta data saved during base model training
    """
    assert phase in ["train", "eval"], f"Invalid phase: {phase}"
    model_data, _, meta_data = load_checkpoint(
        checkpoint_dir, step, device, load_optimizer=False, expected_publication_id=expected_publication_id
    )
    return build_model_from_state(model_data, meta_data, device, phase)


def find_largest_model(checkpoints_dir):
    # attempt to guess the model tag: take the biggest model available
    model_tags = [f for f in os.listdir(checkpoints_dir) if os.path.isdir(os.path.join(checkpoints_dir, f))]
    if not model_tags:
        raise FileNotFoundError(f"No checkpoints found in {checkpoints_dir}")
    # 1) normally all model tags are of the form d<number>, try that first:
    candidates = []
    for model_tag in model_tags:
        match = re.match(r"d(\d+)", model_tag)
        if match:
            model_depth = int(match.group(1))
            candidates.append((model_depth, model_tag))
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]
    # 2) if that failed, take the most recently updated model:
    model_tags.sort(key=lambda x: os.path.getmtime(os.path.join(checkpoints_dir, x)), reverse=True)
    return model_tags[0]


def find_last_step(checkpoint_dir, load_optimizer=False):
    steps = [int(path.stem.split("_")[-1]) for path in Path(checkpoint_dir).glob("meta_*.json")
             if re.fullmatch(r"meta_\d+", path.stem)]
    complete = [step for step in steps if checkpoint_is_complete(checkpoint_dir, step, load_optimizer)]
    if not complete:
        raise FileNotFoundError(f"No complete checkpoints found in {checkpoint_dir}")
    return max(complete)


# -----------------------------------------------------------------------------
# convenience functions that take into account nanochat's directory structure

def load_model_from_dir(checkpoints_dir, device, phase, model_tag=None, step=None, expected_publication_id=None):
    if model_tag is None:
        # guess the model tag by defaulting to the largest model
        model_tag = find_largest_model(checkpoints_dir)
        log0(f"No model tag provided, guessing model tag: {model_tag}")
    checkpoint_dir = os.path.join(checkpoints_dir, model_tag)
    if step is None:
        # guess the step by defaulting to the last step
        step = find_last_step(checkpoint_dir)
    assert step is not None, f"No checkpoints found in {checkpoint_dir}"
    # build the model
    log0(f"Loading model from {checkpoint_dir} with step {step}")
    model, tokenizer, meta_data = build_model(
        checkpoint_dir, step, device, phase, expected_publication_id=expected_publication_id
    )
    return model, tokenizer, meta_data

def load_model(source, *args, **kwargs):
    model_dir = {
        "base": "base_checkpoints",
        "sft": "chatsft_checkpoints",
        "rl": "chatrl_checkpoints",
    }[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)
    return load_model_from_dir(checkpoints_dir, *args, **kwargs)

def load_optimizer_state(source, device, rank, model_tag=None, step=None, expected_publication_id=None):
    """Load just the optimizer shard for a given rank, without re-loading the model."""
    model_dir = {
        "base": "base_checkpoints",
        "sft": "chatsft_checkpoints",
        "rl": "chatrl_checkpoints",
    }[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)
    if model_tag is None:
        model_tag = find_largest_model(checkpoints_dir)
    checkpoint_dir = os.path.join(checkpoints_dir, model_tag)
    if step is None:
        step = find_last_step(checkpoint_dir)
    if not checkpoint_is_complete(checkpoint_dir, step, load_optimizer=True, rank=rank):
        if expected_publication_id is not None:
            raise CheckpointPublicationMismatchError(
                f"Optimizer checkpoint missing or incomplete at step {step}: {checkpoint_dir}"
            )
        optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
        log0(f"Optimizer checkpoint not found: {optimizer_path}")
        return None
    optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
    log0(f"Loading optimizer state from {optimizer_path}")
    _, optimizer_data, _ = _load_checkpoint_pinned(
        checkpoint_dir,
        step,
        device,
        load_model=False,
        load_optimizer=True,
        rank=rank,
        expected_publication_id=expected_publication_id,
    )
    return optimizer_data

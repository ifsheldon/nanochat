"""Train or measure recurrent latent memory with explicit text-token budgets.

--total-batch-token-size counts real-text target tokens per optimizer update
across every GPU and accumulation step. It excludes additional EOM predictions
and memory/summary positions. Accumulation is derived from this budget, GPU
count, episodes per device batch, cycles per episode, and profile text_length.

NANOCHAT_RUN_NAME selects training_run/<name>; NANOCHAT_BASE_DIR overrides that
artifact root, including its tokenizer. Shared data uses NANOCHAT_DATASETS_DIR.
Training output defaults to <run>/train. See dev/RLM-training/pretrain/PRETRAIN_SETTINGS.md and dev/RLM-training/CHECKPOINTS_AND_RESUME.md for contracts.
"""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from nanochat.paths import configure_runtime_paths, get_run_dir
from nanochat.rlm_policy import InputEmbeddingFreeze

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=get_run_dir() / "train",
                        help="new training/probe directory (default: selected run's train directory)")
    parser.add_argument("--mode", choices=("probe", "capacity-probe", "attention-probe", "train"), default="probe")
    parser.add_argument("--device-type", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--model-profile", type=Path, required=True,
                        help="JSONC architecture profile; required for fresh runs and resume")
    parser.add_argument("--cycles", type=int, default=2,
                        help="recurrent text chunks per episode; memory and gradients span these cycles (default: 2)")
    parser.add_argument("--device-batch-size", type=int, default=16,
                        help="episodes processed together per GPU per accumulation step (default: 16)")
    parser.add_argument("--total-batch-token-size", dest="total_batch_size", metavar="TOKENS", type=int, required=True,
                        help="global real-text target tokens per optimizer update across all GPUs and accumulation steps; "
                             "excludes extra EOM predictions and memory/summary positions; accumulation is calculated automatically")
    parser.add_argument("--num-iterations", type=int, default=None, help="required for training; probe defaults to two updates")
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--warmdown-ratio", type=float, default=0.65)
    parser.add_argument("--final-lr-frac", type=float, default=0.05)
    parser.add_argument("--embedding-lr", type=float, default=0.3)
    parser.add_argument("--unembedding-lr", type=float, default=0.008)
    parser.add_argument("--matrix-lr", type=float, default=0.02)
    parser.add_argument("--scalar-lr", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.28)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--init-embedding-checkpoint-dir", type=Path, help="fresh runs only: checkpoint directory providing transformer.wte.weight")
    parser.add_argument("--init-embedding-step", type=int, help="published source checkpoint step for input embedding initialization")
    parser.add_argument("--init-embedding-tokenizer", type=Path, help="source tokenizer.pkl; must exactly match the training tokenizer")
    parser.add_argument("--init-embedding-bundle", type=Path, help="fresh runs only: verified embedding-only export directory")
    parser.add_argument("--input-embedding-freeze", type=InputEmbeddingFreeze,
                        choices=list(InputEmbeddingFreeze), default=InputEmbeddingFreeze.NONE,
                        help="none, scheduled (first 90%%), or permanent; EOM and summary inputs stay trainable")
    parser.add_argument("--save-every", type=int, help="training only; numbered checkpoint interval (default: 10), plus update 2 and the final/paused update; 0 disables periodic numbered saves")
    parser.add_argument("--keep-checkpoints", type=int, help="training only: numbered checkpoints to retain (default: 10), in addition to rolling latest")
    parser.add_argument("--checkpoint-mode", choices=("sync", "async"), default="async", help="async overlaps checkpoint writing with the next forward/backward; ordinary save errors warn, but a required 90%% checkpoint failure stops training")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume-from-step", type=int, default=None)
    resume.add_argument("--resume-latest", action="store_true", help="resume the complete model/optimizer state in checkpoints/latest.pt")
    parser.add_argument("--stop-after-step", type=int, default=None, help="save and stop at a completed update without changing schedule")
    args = parser.parse_args()
    if args.save_every is None:
        args.save_every = 10 if args.mode == "train" else 0
    if args.keep_checkpoints is None and args.mode == "train":
        args.keep_checkpoints = 10
    if args.num_iterations is None:
        if args.mode == "train":
            parser.error("training requires an explicit --num-iterations budget")
        args.num_iterations = 2
    resuming = args.resume_from_step is not None or args.resume_latest
    if args.mode == "probe" and (args.num_iterations < 2 or resuming
                                  or args.stop_after_step is not None or args.save_every
                                  or args.keep_checkpoints is not None):
        parser.error("probe requires at least two updates, with no resume, early stop, checkpoint saving, or retention")
    if args.mode in ("capacity-probe", "attention-probe"):
        if resuming or args.stop_after_step is not None or args.save_every or args.keep_checkpoints is not None:
            parser.error(f"{args.mode} requires a fresh run without resume, early stop, checkpoint saving, or retention")
        if args.input_embedding_freeze is InputEmbeddingFreeze.SCHEDULED:
            parser.error(f"{args.mode} requires input-embedding-freeze none or permanent")
    if args.save_every < 0:
        parser.error("--save-every cannot be negative")
    if args.keep_checkpoints is not None and args.keep_checkpoints <= 0:
        parser.error("--keep-checkpoints must be positive")
    initialization_args = (
        args.init_embedding_checkpoint_dir, args.init_embedding_step, args.init_embedding_tokenizer,
    )
    if any(value is not None for value in initialization_args):
        if args.init_embedding_bundle is not None:
            parser.error("choose an embedding bundle or source checkpoint, not both")
        if not all(value is not None for value in initialization_args):
            parser.error("embedding initialization requires checkpoint directory, step, and source tokenizer together")
        if args.init_embedding_step < 0:
            parser.error("--init-embedding-step must be nonnegative")
        if resuming:
            parser.error("embedding initialization is fresh-run only; resume restores its saved initialization provenance and trained weights")
    if args.init_embedding_bundle is not None and resuming:
        parser.error("embedding initialization is fresh-run only; resume restores its saved weights")
    if (args.input_embedding_freeze is not InputEmbeddingFreeze.NONE and not resuming
            and args.init_embedding_checkpoint_dir is None and args.init_embedding_bundle is None):
        parser.error("--input-embedding-freeze requires pretrained embedding initialization for a fresh run")
    if args.resume_from_step is not None and args.resume_from_step <= 0:
        parser.error("--resume-from-step must name a completed positive optimizer update")
    if args.stop_after_step is not None and not 0 < args.stop_after_step <= args.num_iterations:
        parser.error("--stop-after-step must be within the configured training horizon")
    return args


def dataset_inventory():
    from nanochat.dataset import list_parquet_files
    entries = []
    paths = [Path(path) for path in list_parquet_files()]
    if len(paths) < 2:
        raise ValueError("RLM training requires at least one training shard and one validation shard")
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Dataset shard is not a regular file: {path}")
        stat = path.stat()
        entries.append({"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    return {"sha256": digest, "files": entries, "identity": "ordered_paths_sizes_and_mtimes"}


def record_checkpoint_retention(checkpoint_dir, step, keep_last, attempt):
    if keep_last is None:
        return
    from nanochat.rlm_checkpoints import prune_checkpoints

    try:
        retention = prune_checkpoints(checkpoint_dir, keep_last, step).to_dict()
        with (attempt / "checkpoint-retention.jsonl").open("a") as stream:
            stream.write(json.dumps({"published_step": step, **retention}) + "\n")
            stream.flush()
    except Exception as exc:
        logger.warning("%s", json.dumps({"checkpoint_warning": {
            "step": step, "phase": "resume_retention", "type": type(exc).__name__,
            "message": str(exc), "training_continues": True,
        }}))
        return
    logger.info("%s", json.dumps({"checkpoint_retention": retention}))


def _validate_resume_contract(requested_config, tokenizer_sha256, metadata):
    """Ensure resume requests the exact saved RLM architecture and tokenizer."""
    saved_config = metadata.get("model_config")
    if not isinstance(saved_config, dict):
        raise ValueError("Resume checkpoint metadata is missing model_config")
    requested = asdict(requested_config)
    requested.pop("activation_checkpointing", None)
    mismatches = []
    for key, value in requested.items():
        saved_value = saved_config.get("window_pattern", "L") if key == "window_pattern" else saved_config.get(key)
        if saved_value != value:
            mismatches.append(f"{key}: requested {value!r} != checkpoint {saved_value!r}")
    if mismatches:
        raise ValueError("Selected model profile differs from checkpoint model_config: " + "; ".join(mismatches))
    if metadata.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError("RLM checkpoint tokenizer fingerprint does not match tokenizer.pkl")


def run(args, attempt, runtime=None):
    import torch
    from nanochat.checkpoint_manager import checkpoint_is_complete, load_checkpoint
    from nanochat.rlm_checkpoints import recover_numbered_checkpoint, save_numbered_checkpoint
    from nanochat.rlm_checkpointing import CheckpointWriter
    from nanochat.common import COMPUTE_DTYPE, get_base_dir
    from nanochat.flash_attention import attention_backend
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
    from nanochat.rlm import RecurrentGPT
    from nanochat.model_profile import CHECKPOINT_PROFILE_NAME, ModelProfileDocument
    from nanochat.rlm_training import (
        TrainingConfig, apply_schedule, build_optimizer, checkpoint_metadata,
        cuda_metrics, file_digest, measured_update, MemoryMonitor,
        require_latest_resume_checkpoint, restore_rng,
        source_manifest, synchronize, write_json,
    )
    from nanochat.tokenizer import get_tokenizer
    from nanochat.training_runtime import check_training_memory
    from nanochat.rlm_latest import LatestCheckpoint, LatestCheckpointError
    from nanochat.rlm_distributed import DistributedRuntime, resume_worker_state
    from nanochat.optim_checkpoint import OptimizerStateLayout

    runtime = DistributedRuntime.initialize(args.device_type) if runtime is None else runtime
    device = runtime.device
    diagnostic_dir = attempt if runtime.world_size == 1 else attempt / f"rank-{runtime.rank:05d}"
    runtime.collective(lambda: diagnostic_dir.mkdir(parents=True, exist_ok=True), "diagnostic directory")
    checkpoint_dir = args.output_dir / "checkpoints"
    resuming = args.resume_from_step is not None or args.resume_latest

    def load_profile():
        saved_profile = checkpoint_dir / CHECKPOINT_PROFILE_NAME
        document = ModelProfileDocument.read(args.model_profile.expanduser())
        if resuming and saved_profile.exists():
            if ModelProfileDocument.read(saved_profile).profile != document.profile:
                raise ValueError("Selected model profile differs from the saved checkpoint profile")
        return document

    profile_document = runtime.primary(load_profile, "model profile")
    profile = profile_document.profile

    def prepare_inputs():
        if COMPUTE_DTYPE not in (torch.bfloat16, torch.float32):
            raise ValueError("RLM training supports BF16 or FP32 compute; FP16 needs a separate scaling policy")
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(args.seed)
        check_training_memory(device, 0, synchronize_workers=False)
        config = TrainingConfig(**{name: getattr(args, name) for name in TrainingConfig.__dataclass_fields__})
        accumulation = config.accumulation_steps(profile.text_length, runtime.world_size)
        tokenizer_path = Path(get_base_dir()) / "tokenizer" / "tokenizer.pkl"
        return config, accumulation, tokenizer_path, file_digest(tokenizer_path), get_tokenizer()

    config, accumulation, tokenizer_path, tokenizer_sha256, tokenizer = runtime.collective(
        prepare_inputs, "training inputs",
    )
    model_config = profile.model_config(
        vocab_size=tokenizer.get_vocab_size(), activation_checkpointing=args.activation_checkpointing,
    )
    endpoint = args.stop_after_step or args.num_iterations
    latest_checkpoint = LatestCheckpoint(checkpoint_dir) if args.mode == "train" else None

    def admit_checkpoint():
        if args.mode == "train":
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        metadata = None
        step = 0
        if resuming:
            if args.resume_latest:
                metadata = latest_checkpoint.metadata()
                step = metadata["step"]
                if metadata.get("model_type") != "rlm":
                    raise ValueError("Resume requires an RLM checkpoint at the requested completed update")
                _validate_resume_contract(model_config, tokenizer_sha256, metadata)
                if step > endpoint:
                    raise ValueError(f"Checkpoint completed update {step} exceeds configured training endpoint {endpoint}")
            else:
                step = args.resume_from_step
                if step > endpoint:
                    raise ValueError(f"Checkpoint completed update {step} exceeds configured training endpoint {endpoint}")
                meta_path = checkpoint_dir / f"meta_{step:06d}.json"
                if meta_path.is_file() and not meta_path.is_symlink():
                    pre_meta = json.loads(meta_path.read_text())
                    if pre_meta.get("model_type") != "rlm" or pre_meta.get("step") != step:
                        raise ValueError("Resume requires an RLM checkpoint at the requested completed update")
                    _validate_resume_contract(model_config, tokenizer_sha256, pre_meta)
            try:
                recover_numbered_checkpoint(checkpoint_dir)
            except Exception as exc:
                logger.warning("%s", json.dumps({"checkpoint_warning": {
                    "step": step, "phase": "resume_publication", "type": type(exc).__name__,
                    "message": str(exc), "training_continues": True,
                }}))
            require_latest_resume_checkpoint(checkpoint_dir, step)
            if metadata is None:
                metadata = json.loads((checkpoint_dir / f"meta_{step:06d}.json").read_text())
            if metadata.get("model_type") != "rlm" or metadata.get("step") != step:
                raise ValueError("Resume requires an RLM checkpoint at the requested completed update")
            _validate_resume_contract(model_config, tokenizer_sha256, metadata)
        return metadata, step

    metadata, step = runtime.primary(admit_checkpoint, "checkpoint admission")
    if resuming:
        saved_training_config = metadata.get("training_config", {})
        restored_hyperparams = {
            name: saved_training_config[name]
            for name in ("embedding_lr", "unembedding_lr", "matrix_lr", "scalar_lr", "weight_decay")
            if name in saved_training_config
        }
        if restored_hyperparams:
            config = replace(config, **restored_hyperparams)

    def prepare_initialization():
        initializer = None
        if resuming:
            initialization = metadata["run_contract"]["initialization"]
            if not isinstance(initialization, dict) or initialization.get("kind") not in (
                "random", "pretrained_input_token_embedding",
            ):
                raise ValueError("The recorded run has invalid initialization provenance")
        elif args.init_embedding_bundle is not None:
            from nanochat.rlm_initialization import TokenEmbeddingInitialization

            initializer = TokenEmbeddingInitialization.from_bundle(args.init_embedding_bundle, tokenizer_path)
            initialization = initializer.contract()
        elif args.init_embedding_checkpoint_dir is not None:
            from nanochat.rlm_initialization import TokenEmbeddingInitialization

            initializer = TokenEmbeddingInitialization.from_checkpoint(
                args.init_embedding_checkpoint_dir, args.init_embedding_step,
                args.init_embedding_tokenizer, tokenizer_path,
            )
            initialization = initializer.contract()
        else:
            initialization = {"kind": "random"}
        if config.input_embedding_freeze is not InputEmbeddingFreeze.NONE and initialization["kind"] != "pretrained_input_token_embedding":
            raise ValueError("Freezing the input embedding requires pretrained initialization provenance")
        return initializer, initialization

    initializer, initialization = runtime.collective(prepare_initialization, "embedding initialization source")

    def inspect_provenance():
        source = source_manifest(Path(__file__).resolve().parents[1])
        inventory = dataset_inventory()
        try:
            triton_version = version("triton")
        except PackageNotFoundError:
            triton_version = None
        milestone_step = config.milestone_step
        if resuming:
            recorded_policy = (metadata.get("run_contract") or {}).get("checkpoint_policy") or {}
            recorded_milestone = recorded_policy.get("milestone_step")
            if metadata.get("milestone_checkpoint", False):
                # Finish the pending or earned boundary at this exact step.
                milestone_step = step
                if latest_checkpoint.milestone_exists():
                    latest_checkpoint.verify_milestone(milestone_step)
            elif type(recorded_milestone) is int and 0 < recorded_milestone <= step:
                # Preserve an already-earned milestone boundary and reject wrong-step files.
                milestone_step = recorded_milestone
                latest_checkpoint.verify_milestone(milestone_step)
            else:
                # No milestone earned yet; compute future planned boundary from resumed config.
                if milestone_step < step:
                    milestone_step = 0
                if latest_checkpoint.milestone_exists():
                    if milestone_step == step:
                        latest_checkpoint.verify_milestone(step)
                    else:
                        raise LatestCheckpointError(
                            f"Unexpected milestone checkpoint found before milestone step {milestone_step or 'none'}"
                        )
        return source, inventory, triton_version, milestone_step

    source, inventory, triton_version, milestone_step = runtime.primary(inspect_provenance, "run provenance")
    contract = {
        "model_config": asdict(model_config), "training_config": asdict(config),
        "initialization": initialization, "world_size": runtime.world_size,
        "checkpoint_policy": {
            "latest_every": 1, "early_step": 2,
            "save_every": args.save_every, "keep_last": args.keep_checkpoints,
            "mode": args.checkpoint_mode, "on_error": "warn",
            "milestone_step": milestone_step or None,
        } if args.mode == "train" else None,
        "source_sha256": source["sha256"], "tokenizer_sha256": tokenizer_sha256,
        "data_inventory_sha256": inventory["sha256"], "compute_dtype": str(COMPUTE_DTYPE),
        "device_type": device.type, "attention_impl": attention_backend().value,
        "runtime": {
            "python": sys.version.split()[0], "torch": torch.__version__,
            "cuda": torch.version.cuda, "triton": triton_version,
        },
    }

    def record_provenance():
        write_json(attempt / "source.json", source)
        write_json(attempt / "data-inventory.json", inventory)
        repo = Path(__file__).resolve().parents[1]
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, text=True, capture_output=True, check=True).stdout.strip()
        diff = subprocess.run(["git", "diff", "HEAD", "--", "nanochat", "scripts/rlm_train.py"], cwd=repo, text=True, capture_output=True, check=True).stdout
        (attempt / "tracked-source.diff").write_text(diff)
        # Capture actual source bytes, including new untracked modules.
        for name in source["files"]:
            target = attempt / "source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((repo / name).read_bytes())
        write_json(attempt / "invocation.json", {
            "argv": sys.argv, "revision": revision, "contract": contract,
            "mode": args.mode, "torch_version": torch.__version__,
            "started_at": datetime.now(timezone.utc).isoformat(),
        })
        return revision

    revision = runtime.primary(record_provenance, "record run provenance")
    if runtime.is_primary:
        logger.info("%s", json.dumps({
            "configuration": contract, "accumulation_steps": accumulation,
            "cycle_lengths": [profile.text_length + profile.eom_tokens + profile.memory_tokens]
            + [profile.sequence_len] * (args.cycles - 2)
            + [profile.text_length + profile.eom_tokens + profile.memory_tokens],
            "prediction_targets_per_update": config.prediction_targets_per_update(profile.text_length),
            "input_embedding_freeze": {
                "frozen_updates": config.input_embedding_frozen_updates,
                "first_trainable_update": (None if config.input_embedding_freeze is InputEmbeddingFreeze.PERMANENT
                                           else config.input_embedding_frozen_updates + 1),
            } if config.input_embedding_freeze is not InputEmbeddingFreeze.NONE else None,
        }))

    if resuming and step == endpoint:
        def terminal_repair():
            with MemoryMonitor(os.environ.get("NANOCHAT_MIN_SYSTEM_AVAILABLE_GB")) as repair_monitor:
                repair_monitor.require_available(step)
                if args.resume_latest:
                    repaired_numbered = False
                    if not checkpoint_is_complete(checkpoint_dir, step, load_optimizer=True):
                        model_data, optimizer_data, loaded_meta = latest_checkpoint.load_cpu_mapped()
                        if loaded_meta != metadata:
                            raise ValueError("Resume checkpoint metadata changed after admission")
                        save_numbered_checkpoint(checkpoint_dir, step, model_data, optimizer_data, metadata)
                        del model_data, optimizer_data
                        write_json(attempt / "checkpoint-repair.json", {"step": step, "source": "latest.pt"})
                        repaired_numbered = True
                    if repaired_numbered or metadata.get("numbered_checkpoint", False):
                        record_checkpoint_retention(checkpoint_dir, step, args.keep_checkpoints, attempt)
                    if milestone_step and step == milestone_step:
                        latest_checkpoint.preserve_milestone(step)
                else:
                    if not checkpoint_is_complete(checkpoint_dir, step, load_optimizer=True):
                        raise FileNotFoundError(f"Numbered checkpoint at step {step} is incomplete: {checkpoint_dir}")
                    if milestone_step and step == milestone_step:
                        model_data, optimizer_data, loaded_meta = load_checkpoint(
                            checkpoint_dir, step, torch.device("cpu"), load_optimizer=True,
                        )
                        if loaded_meta != metadata:
                            raise ValueError("Resume checkpoint metadata changed after admission")
                        latest_checkpoint.preserve_milestone_from_snapshot(
                            step, model_data, optimizer_data, loaded_meta,
                        )
                        del model_data, optimizer_data
                synchronize(device)
                repair_monitor.require_available(step)
                latest_step_on_disk = latest_checkpoint.metadata()["step"] if latest_checkpoint.exists() else None
                return repair_monitor.minimum_observed / 1e9, latest_step_on_disk

        min_sys_gb, latest_step_on_disk = runtime.primary(terminal_repair, "terminal checkpoint repair")
        with torch.device("meta"):
            parameter_counts = RecurrentGPT(model_config).num_scaling_params()
        setup_metrics = runtime.aggregate_metrics(
            runtime.collective(lambda: cuda_metrics(device), "setup memory metrics"),
        )
        checkpoint_status = {
            "mode": args.checkpoint_mode,
            "completed_step": step,
            "latest_path": str(latest_checkpoint.path),
            "latest_step": latest_step_on_disk,
            "latest_lag_completed_updates": None if latest_step_on_disk is None else step - latest_step_on_disk,
            "pending_step": None,
            "numbered_publication_repair_needed": False,
        }
        report = {
            "status": "completed" if step == args.num_iterations else "paused",
            "mode": args.mode, "world_size": runtime.world_size,
            "completed_updates": step, "attempt_updates": 0,
            "parameter_counts": parameter_counts,
            "text_tokens": metadata["text_tokens"],
            "supervised_tokens": metadata["supervised_tokens"],
            "peak_cuda_reserved_gb": setup_metrics["cuda_peak_reserved_gb"],
            "peak_cuda_allocated_gb": setup_metrics["cuda_peak_allocated_gb"],
            "minimum_system_available_gb": min_sys_gb,
            "within_72gb_training_reserve_target": setup_metrics["cuda_peak_reserved_gb"] <= 72 if device.type == "cuda" else None,
            "evaluation_overhead_measured": False,
            "checkpoint_mode": args.checkpoint_mode,
            "checkpoint_status": checkpoint_status,
            "numbered_publication_repair_needed": False,
            "execution_wall_seconds": 0.0,
            "checkpoint_overhead_measured": False,
            "checkpoint_measurements": [],
            "checkpoint_dir": str(checkpoint_dir),
            "setup_memory": setup_metrics, "updates": [],
        }
        report = runtime.aggregate_metrics(report)

        def record_terminal_result():
            write_json(attempt / "result.json", report)
            write_json(args.output_dir / "result.json", report)
            logger.info("%s", json.dumps({"result": str(attempt / "result.json"), "status": report["status"]}))

        runtime.primary(record_terminal_result, "record final result")
        return

    optimizer_data = None
    model_data = None
    if resuming:
        if step >= endpoint:
            raise ValueError("Resume must continue beyond the checkpoint's completed update")

        def load_resume():
            if args.resume_latest:
                loaded = latest_checkpoint.load_cpu_mapped()
            else:
                loaded = load_checkpoint(
                    checkpoint_dir, step, torch.device("cpu"), load_optimizer=True,
                )
            if loaded[2] != metadata:
                raise ValueError("Resume checkpoint metadata changed after admission")
            return loaded[0], loaded[1]

        model_data, optimizer_data = runtime.collective(load_resume, "map resume checkpoint")

        def repair_resume():
            # A stop during the less frequent numbered save must not strand a
            # complete update already published in latest. Repair that exact set.
            if args.resume_latest and metadata.get("numbered_checkpoint", False) and not checkpoint_is_complete(
                checkpoint_dir, step, load_optimizer=True,
            ):
                with MemoryMonitor(os.environ.get("NANOCHAT_MIN_SYSTEM_AVAILABLE_GB")) as monitor:
                    monitor.require_available(step)
                    try:
                        save_numbered_checkpoint(checkpoint_dir, step, model_data, optimizer_data, metadata)
                    except Exception as exc:
                        logger.warning("%s", json.dumps({"checkpoint_warning": {
                            "step": step, "phase": "resume_numbered", "type": type(exc).__name__,
                            "message": str(exc), "training_continues": True,
                        }}))
                    else:
                        write_json(attempt / "checkpoint-repair.json", {"step": step, "source": "latest.pt"})
                    synchronize(device)
                    monitor.require_available(step)
            if args.resume_latest and metadata.get("numbered_checkpoint", False):
                # A stop may also occur after publication but before retirement.
                record_checkpoint_retention(checkpoint_dir, step, args.keep_checkpoints, attempt)

        runtime.primary(repair_resume, "repair resume publications")
    else:
        runtime.primary(lambda: write_json(args.output_dir / "run.json", {
            "contract": contract, "revision": revision, "mode": args.mode,
        }), "record original run")
    if resuming and milestone_step and step == milestone_step:
        # A stop after rolling publication can leave the required durable
        # copy unfinished. Repair it before any trainable-table forward.
        if args.resume_latest:
            runtime.primary(lambda: latest_checkpoint.preserve_milestone(step), "repair milestone")
        else:
            runtime.primary(
                lambda: latest_checkpoint.preserve_milestone_from_snapshot(step, model_data, optimizer_data, metadata),
                "repair milestone",
            )

    def prepare_model():
        with torch.device("meta"):
            model = RecurrentGPT(model_config)
        model.to_empty(device=device)
        model.init_weights()
        initialization_proof = None
        if model_data is not None:
            model.load_state_dict(model_data, strict=True)
        elif initializer is not None:
            initialization_proof = initializer.initialize(model)
        model.train()
        optimizer, decay = build_optimizer(model, config)
        if optimizer_data is not None:
            local_optimizer = OptimizerStateLayout.from_optimizer(optimizer).shard(
                optimizer_data, runtime.rank, runtime.world_size,
            )
            optimizer.load_state_dict(local_optimizer)
            muon_initial_decays = [
                group["initial_weight_decay"]
                for group in optimizer.param_groups
                if group["kind"] == "muon" and "initial_weight_decay" in group
            ]
            if muon_initial_decays:
                decay = muon_initial_decays[0]
            elif (saved_batch := metadata["training_config"].get("total_batch_size")) is not None:
                decay = decay * math.sqrt(saved_batch / config.total_batch_size)
            for group in optimizer.param_groups:
                if group["kind"] == "muon" and "initial_weight_decay" not in group:
                    group["initial_weight_decay"] = decay
        worker_state = None if metadata is None else resume_worker_state(metadata, runtime.rank, runtime.world_size)
        if worker_state is not None:
            restore_rng(worker_state["rng_state"], device)
        if args.compile:
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 16)
            forward_cycle = torch.compile(model.forward_cycle, dynamic=False)
        else:
            forward_cycle = model.forward_cycle
        saved_inv = (metadata.get("run_contract") or {}).get("data_inventory_sha256") if resuming else None
        inventory_matches = bool(resuming and saved_inv is not None and saved_inv == inventory["sha256"])
        loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer, args.device_batch_size, args.cycles * profile.text_length,
            split="train", device=device.type,
            resume_state_dict=None if worker_state is None else worker_state["dataloader_state_dict"],
            inventory_matches=inventory_matches,
        )
        return model, optimizer, decay, initialization_proof, forward_cycle, loader

    model, optimizer, decay, initialization_proof, forward_cycle, loader = runtime.collective(
        prepare_model, "model and optimizer setup",
    )
    del model_data, optimizer_data, initializer
    if initialization_proof is not None:
        runtime.primary(lambda: write_json(attempt / "embedding-initialization.json", initialization_proof),
                        "record embedding initialization")
        if runtime.is_primary:
            logger.info("%s", json.dumps({"embedding_initialization": initialization_proof}))
    parameter_counts = model.num_scaling_params()
    if runtime.is_primary:
        logger.info("%s", json.dumps({"parameter_counts": parameter_counts}))
    if args.mode in ("capacity-probe", "attention-probe"):
        if args.mode == "capacity-probe":
            from nanochat.rlm_capacity import capacity_probe as probe
        else:
            from nanochat.rlm_attention_probe import attention_probe as probe

        report = probe(
            model, forward_cycle, optimizer, loader, config, decay,
            tokenizer.get_bos_token_id(), diagnostic_dir, runtime=runtime,
        )
        report["world_size"] = runtime.world_size

        def record_probe():
            write_json(attempt / "result.json", report)
            write_json(args.output_dir / "result.json", report)
            (attempt / "updates.jsonl").write_text(json.dumps(report["updates"][0], allow_nan=False) + "\n")
            logger.info("%s", json.dumps(report))

        runtime.primary(record_probe, "record probe result")
        return
    setup_metrics = runtime.aggregate_metrics(
        runtime.collective(lambda: cuda_metrics(device), "setup memory metrics"),
    )
    updates = []
    tokens_per_update = {
        "text_tokens": config.total_batch_size,
        "supervised_tokens": config.prediction_targets_per_update(profile.text_length),
        "internal_positions": runtime.world_size * accumulation * config.device_batch_size
        * config.positions_per_episode(profile.text_length, profile.memory_tokens),
    }
    token_counts = {name: 0 if metadata is None else metadata[name] for name in tokens_per_update}

    def make_writer():
        if args.mode == "probe":
            return None
        latest_step = latest_checkpoint.metadata()["step"] if latest_checkpoint.exists() else None
        if runtime.world_size == 1:
            return CheckpointWriter(checkpoint_dir, mode=args.checkpoint_mode,
                                    keep_last=args.keep_checkpoints, latest_step=latest_step)
        from nanochat.rlm_distributed_checkpoint import DistributedCheckpointWriter

        return DistributedCheckpointWriter(
            checkpoint_dir, mode=args.checkpoint_mode, keep_last=args.keep_checkpoints,
            optimizer=optimizer, checkpoint_group=runtime.checkpoint_group,
            control_group=runtime.control_group, latest_step=latest_step,
        )

    writer = runtime.collective(make_writer, "checkpoint writer setup")
    profile_copied = False
    checkpoint_measurements = [] if writer is None else writer.measurements
    endpoint = args.stop_after_step or args.num_iterations
    metrics_path = attempt / "updates.jsonl"
    execution_started = time.monotonic()
    with MemoryMonitor(os.environ.get("NANOCHAT_MIN_SYSTEM_AVAILABLE_GB"), runtime=runtime) as monitor:
        def record_checkpoint_measurements():
            for measurement in checkpoint_measurements:
                if "minimum_system_available_gb" not in measurement:
                    measurement.update({
                        "minimum_system_available_gb": monitor.minimum_observed / 1e9,
                        **cuda_metrics(device),
                    })
            if writer is not None and runtime.is_primary:
                try:
                    write_json(attempt / "checkpoint-measurements.json", checkpoint_measurements)
                except OSError as exc:
                    logger.warning("%s", json.dumps({"checkpoint_warning": {
                        "step": step, "phase": "measurements", "type": type(exc).__name__,
                        "message": str(exc), "training_continues": True,
                    }}))

        def before_optimizer_step():
            writer.wait(completed_step=step)
            record_checkpoint_measurements()

        try:
            while step < endpoint:
                def prepare_update():
                    check_training_memory(device, step, synchronize_workers=False)
                    monitor.require_available(step)
                    return apply_schedule(optimizer, config, step, decay)

                lrm = runtime.collective(prepare_update, "update admission")
                metrics, loader_state = measured_update(
                    model, forward_cycle, optimizer, loader, config, step, tokenizer.get_bos_token_id(),
                    os.environ.get("NANOCHAT_MIN_SYSTEM_AVAILABLE_GB"),
                    failure_path=diagnostic_dir / "failed-update.json", runtime=runtime,
                    before_optimizer_step=before_optimizer_step if writer is not None else None,
                )
                step += 1
                for name, count in tokens_per_update.items():
                    token_counts[name] += count
                metrics["lr_multiplier"] = lrm
                updates.append(metrics)

                def record_update():
                    with metrics_path.open("a") as stream:
                        stream.write(json.dumps(metrics, allow_nan=False) + "\n")
                        stream.flush()
                    logger.info("%s", json.dumps(metrics))
                    logger.info("Update %d/%d: %.2f s", step, args.num_iterations, metrics["duration_seconds"])

                runtime.primary(record_update, "record update metrics")
                if writer is not None:
                    if not profile_copied:
                        runtime.primary(
                            lambda: profile_document.copy_once(checkpoint_dir / CHECKPOINT_PROFILE_NAME),
                            "checkpoint model profile",
                        )
                        profile_copied = True
                    numbered = step == 2 or step == endpoint or bool(args.save_every and step % args.save_every == 0)

                    def prepare_snapshot():
                        synchronize(device)
                        return checkpoint_metadata(model, config, step, loader_state, contract, token_counts)

                    saved_metadata = runtime.collective(prepare_snapshot, "checkpoint metadata")
                    saved_metadata["numbered_checkpoint"] = numbered
                    milestone = step == milestone_step
                    saved_metadata["milestone_checkpoint"] = milestone
                    model_state, optimizer_state = runtime.collective(
                        lambda: (model.state_dict(), optimizer.state_dict()), "checkpoint state references",
                    )
                    writer.submit(model_state, optimizer_state, saved_metadata,
                                  numbered=numbered, milestone=milestone)
                    if milestone:
                        # Unfreezing happens at the start of the next forward,
                        # earlier than the usual pre-optimizer writer barrier.
                        writer.wait(completed_step=step)
                    runtime.collective(record_checkpoint_measurements, "checkpoint measurements")
                    if runtime.is_primary:
                        logger.info("%s", json.dumps({"checkpoint_status": writer.status(step)}))
        except BaseException:
            if writer is not None:
                if hasattr(writer, "abort"):
                    writer.abort()
                else:
                    writer.close(completed_step=step)
                record_checkpoint_measurements()
            raise
        else:
            if writer is not None:
                runtime.collective(lambda: writer.close(completed_step=step), "close checkpoint writer")
                runtime.collective(record_checkpoint_measurements, "final checkpoint measurements")
                if writer.status(step)["latest_step"] != step:
                    last_errors = checkpoint_measurements[-1]["errors"] if checkpoint_measurements else []
                    detail = "; ".join(f"{err.get('phase')}: {err.get('message')}" for err in last_errors)
                    raise RuntimeError(
                        f"Final checkpoint latest.pt publication failed at step {step}"
                        + (f": {detail}" if detail else "")
                    )

        def finish_execution():
            synchronize(device)
            monitor.require_available(step)

        runtime.collective(finish_execution, "final memory check")
        execution_wall_seconds = time.monotonic() - execution_started
    measurements = updates + checkpoint_measurements
    training_peak_reserved = max([setup_metrics["cuda_peak_reserved_gb"]] + [item["cuda_peak_reserved_gb"] for item in updates])
    peak_reserved = max([setup_metrics["cuda_peak_reserved_gb"]] + [item["cuda_peak_reserved_gb"] for item in measurements])
    peak_allocated = max([setup_metrics["cuda_peak_allocated_gb"]] + [item["cuda_peak_allocated_gb"] for item in measurements])
    numbered_repair_needed = bool(
        writer is not None
        and checkpoint_measurements
        and checkpoint_measurements[-1]["step"] == step
        and checkpoint_measurements[-1]["numbered"]
        and not checkpoint_measurements[-1]["numbered_published"]
    )
    checkpoint_status = writer.status(step) if writer is not None else None
    if checkpoint_status is not None:
        checkpoint_status["numbered_publication_repair_needed"] = numbered_repair_needed
    report = {
        "status": "completed" if step == args.num_iterations else "paused",
        "mode": args.mode, "world_size": runtime.world_size,
        "completed_updates": step, "attempt_updates": len(updates),
        "parameter_counts": parameter_counts,
        "text_tokens": token_counts["text_tokens"],
        "supervised_tokens": token_counts["supervised_tokens"],
        "peak_cuda_reserved_gb": peak_reserved, "peak_cuda_allocated_gb": peak_allocated,
        "minimum_system_available_gb": monitor.minimum_observed / 1e9,
        "within_72gb_training_reserve_target": training_peak_reserved <= 72 if device.type == "cuda" else None,
        "evaluation_overhead_measured": False,
        "checkpoint_mode": args.checkpoint_mode if writer is not None else None,
        "checkpoint_status": checkpoint_status,
        "numbered_publication_repair_needed": numbered_repair_needed,
        "execution_wall_seconds": execution_wall_seconds,
        "checkpoint_overhead_measured": bool(checkpoint_measurements),
        "checkpoint_measurements": checkpoint_measurements,
        "checkpoint_dir": str(checkpoint_dir) if args.mode == "train" else None,
        "setup_memory": setup_metrics, "updates": updates,
    }
    report = runtime.aggregate_metrics(report)

    def record_result():
        write_json(attempt / "result.json", report)
        write_json(args.output_dir / "result.json", report)
        logger.info("%s", json.dumps({"result": str(attempt / "result.json"), "status": report["status"]}))

    runtime.primary(record_result, "record final result")


def main():
    args = parse_args()
    configure_runtime_paths()
    os.environ.setdefault("NANOCHAT_ATTENTION_IMPL", "sdpa")
    os.environ.setdefault("NANOCHAT_DTYPE", "bfloat16" if args.device_type == "cuda" else "float32")
    os.environ.setdefault("NANOCHAT_CUDA_MEMORY_LIMIT_GB", "80")
    os.environ.setdefault("NANOCHAT_MIN_SYSTEM_AVAILABLE_GB", "16")
    os.environ.setdefault("NANOCHAT_CHECKPOINT_RESERVE_GB", "100")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    args.output_dir = args.output_dir.expanduser().absolute()
    from filelock import FileLock
    from nanochat.rlm_distributed import DistributedRuntime
    from nanochat.rlm_training import validate_run_directory, write_json

    runtime = DistributedRuntime.initialize(args.device_type)
    lock = None
    attempt = None

    def prepare_attempt():
        nonlocal lock
        if args.output_dir.is_symlink():
            raise ValueError("Run output must be an owned directory, not a symlink")
        if args.resume_from_step is None and not args.resume_latest:
            args.output_dir.mkdir(parents=True, mode=0o700, exist_ok=False)
        elif not (args.output_dir / "run.json").is_file():
            raise ValueError("Resume requires an existing RLM run directory")
        validate_run_directory(args.output_dir)
        lock = FileLock(args.output_dir / ".run.lock", timeout=0)
        lock.acquire()
        directory = args.output_dir / "attempts" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        directory.mkdir(parents=True)
        if runtime.world_size > 1:
            for rank in range(runtime.world_size):
                (directory / f"rank-{rank:05d}").mkdir()
        return str(directory)

    try:
        attempt = Path(runtime.primary(prepare_attempt, "run directory and lock"))
        run(args, attempt, runtime=runtime)
    except BaseException as exc:
        if attempt is not None:
            import torch
            from nanochat.rlm_capacity import is_cuda_out_of_memory
            from nanochat.rlm_training import cuda_metrics

            status = {
                "status": "failed", "world_size": runtime.world_size,
                "error_type": type(exc).__name__, "error": str(exc),
                "failure_kind": "cuda_out_of_memory" if is_cuda_out_of_memory(exc) else "error",
                "memory": cuda_metrics(runtime.device) if runtime.device.type == "cpu" or torch.cuda.is_initialized() else {},
            }
            # Error paths do not start new collectives. Every worker owns a
            # diagnostic file; the coordinator alone publishes shared status.
            diagnostic_dir = attempt if runtime.world_size == 1 else attempt / f"rank-{runtime.rank:05d}"
            write_json(diagnostic_dir / "failure.json", status)
            if runtime.is_primary:
                write_json(attempt / "result.json", status)
                write_json(args.output_dir / "result.json", status)
        raise
    finally:
        if lock is not None:
            lock.release()
        runtime.close()


if __name__ == "__main__":
    main()

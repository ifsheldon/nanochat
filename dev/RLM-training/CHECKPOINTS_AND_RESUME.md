# RLM checkpoints, durability, and resume

This document covers shared RLM checkpoint formats, durable publication, model-profile preservation, 90% freeze milestones, resume validation contracts, and run/attempt diagnostics across [`scripts/rlm_train.py`](../../scripts/rlm_train.py), [`scripts/h100_rlm.py`](../../scripts/h100_rlm.py), and [`scripts/rlm_sft.py`](../../scripts/rlm_sft.py).

## Model profile copies and `--model-profile` on resume

The pretraining trainer reads `--model-profile PATH` once before constructing the model.
Before its first checkpoint save, the coordinator copies that original UTF-8 JSONC document to `OUTPUT/checkpoints/model-profile.jsonc` (`CHECKPOINT_PROFILE_NAME` in [`nanochat/model_profile.py`](../../nanochat/model_profile.py)), preserving comments and line endings.
Later saves retain an existing copy with the same seven architecture fields.
Probe modes (`probe`, `capacity-probe`, `attention-probe`) never save checkpoints or create this file.

The H100 launcher (`scripts/h100_rlm.py`) also copies the selected document to `OUTPUT/model-profile.jsonc` before its first probe and passes that copy to capacity probing, attention benchmarking, and fresh training; its trainer then writes `OUTPUT/train/checkpoints/model-profile.jsonc`.

Resume always requires `--model-profile PATH`:

- Pass `OUTPUT/checkpoints/model-profile.jsonc` (or `OUTPUT/train/checkpoints/model-profile.jsonc` for H100) to use the exact preserved document even if the original source file has been modified or deleted.
- You may instead pass another JSONC file whose seven field values match the saved checkpoint profile; its comments may differ, and the saved copy in `checkpoints/` is left untouched.
- If a legacy checkpoint predates `model-profile.jsonc`, pass a profile matching its architecture and the trainer copies it on the next save.

## Rolling `latest.pt` and pinned CPU staging

In `scripts.rlm_train --mode train`, checkpoints are saved only after a completed optimizer update (when live episode memory has already been discarded and gradients are cleared).
The rolling checkpoint `checkpoints/latest.pt` ([`nanochat/rlm_latest.py`](../../nanochat/rlm_latest.py)) is written after every completed update as one atomic bundle containing `model`, `optimizer`, and `metadata` together, written to a staging file, flushed, fsynced, atomically replaced, and directory-fsynced.

- **`--checkpoint-mode async` (default)**: overlaps serialization and disk publication with the next update's forward and backward passes, then blocks at a pre-optimizer barrier before the next optimizer step can mutate model parameters or optimizer state. One writer handles at most one checkpoint request at a time, including any numbered save and retention for that step.
- **`--checkpoint-mode sync`**: completes rolling/numbered writes and retention before starting the next update's computation.
- **Pinned CPU staging on CUDA** ([`nanochat/rlm_checkpointing.py`](../../nanochat/rlm_checkpointing.py)): uses PyTorch's `DefaultStager` on a private copy stream to copy model and optimizer tensors into reusable pinned CPU buffers while releasing Python's GIL, then serializes from that completed CPU snapshot. Rolling and numbered writes share the same snapshot without repeating the GPU-to-CPU copy. On a d24 model, the retained pinned host staging buffers occupy approximately `9.97 GB` of host RAM.

Metadata and optimizer parameter-group fields are captured before the loader, RNG, or LR schedule advances for the next step.
Owned interrupted rolling staging files (`.latest.*.tmp`) are validated and cleaned up on the next save.

## Numbered checkpoints, journals, and retention

Pretraining also saves numbered checkpoint triplets (`meta_<step>.json`, `model_<step>.pt`, `optim_<step>_rank0.pt`) at update 2, every `--save-every` interval (default `10`; `0` disables periodic saves), and the final or `--stop-after-step` update:

- **Ordered publication** ([`nanochat/rlm_checkpoints.py`](../../nanochat/rlm_checkpoints.py)): numbered tensor and metadata files are written to temporary staging files, flushed, and fsynced; metadata is published last, backed by a `.numbered-publication.json` journal so an interrupted publication can recover safely. If a numbered save fails before installing its publication journal, its uncommitted `.numbered.<token>.*.tmp` staging files are unlinked cleanly.
- **Retention**: `--keep-checkpoints` (default `10` in direct training, `4` in the H100 launcher) retains the newest numbered sets independently of rolling `latest.pt` and the 90% milestone. Publication follows strict ordering: `latest.pt` -> numbered checkpoint -> older numbered retirement. Saving never deletes an older set to make room for a failed save.
- **Durable retirement journal**: `prune_checkpoints` validates every managed checkpoint set before writing `.retention.json`, deletes retired files (metadata first), fsyncs, and removes the journal. If `--keep-checkpoints` changes between an interrupted retirement and a later resume/retry, `prune_checkpoints` finishes the recorded retirement first before evaluating the new `keep_last`.
- **Disk reserve**: `NANOCHAT_CHECKPOINT_RESERVE_GB` (default `100` decimal GB) is enforced in addition to `1.05x` the staged model/optimizer tensor bytes and metadata bytes before writing rolling or numbered checkpoints.

## Mid-run warnings, final-step durability, and terminal repair

- **Mid-run updates**: ordinary checkpoint write or retention failures log structured `WARNING` JSON (`checkpoint_warning`) and training retries on subsequent updates (while keeping `latest_step` and `latest_lag_completed_updates` accurate). Staging copy failures also warn and retry unless CUDA cannot synchronize afterward, in which case training aborts rather than racing with parameter mutation.
- **Final / stop-boundary `latest.pt` durability**: at the final update (or `--stop-after-step`), normal exit drains the writer and verifies `writer.status(step)["latest_step"] == step`. If publishing `latest.pt` fails on that final step, `scripts/rlm_train.py` raises `RuntimeError` and marks the attempt as `failed` instead of falsely reporting `completed` or `paused`.
- **Zero-update terminal repair (`step == endpoint`)**: if `latest.pt` succeeds on the final/stop step but its numbered publication fails, `result.json` records `numbered_publication_repair_needed: true`. Resuming that run with `--resume-latest` (or `runh100_rlm.sh --resume`) when `step == endpoint` performs a zero-update terminal repair (`attempt_updates: 0`), materializing the missing numbered checkpoint from `latest.pt` (recording `attempts/<ts>/checkpoint-repair.json`), running retention, preserving any pending 90% milestone, and publishing a clean terminal `result.json`.

## 90% freeze milestone (`pretrain-90pct.pt`)

Runs initialized with a pretrained input table (`--input-embedding-freeze scheduled` or `permanent`) preserve a dedicated milestone bundle `checkpoints/pretrain-90pct.pt` at `milestone_step = floor(9 * num_iterations / 10)` when that boundary is positive (step `5016` for `5574` updates):

- The coordinator waits for the milestone before starting the next update (critical before update `5017`, when `scheduled` unfreezes `transformer.wte.weight`).
- The writer durably copies the completed snapshot using `renameat2(..., RENAME_NOREPLACE)` so an existing milestone cannot be overwritten, surviving numbered retention.
- Any failure writing or validating a required milestone stops training.
- **Earned/pending vs. future planned boundaries on resume**:
  - When resuming from a checkpoint whose metadata has `milestone_checkpoint: true` or where `recorded_milestone <= step`, that exact boundary is treated as earned/pending and verified (or repaired from `latest.pt`, or from a numbered snapshot when resuming via `--resume-from-step <milestone_step>` even without `latest.pt`).
  - Once saved, the first milestone remains protected even if a later resume changes `--num-iterations`.
  - When no milestone has been earned yet on resume, the future planned boundary is recomputed from the resumed `--num-iterations` (and any unexpected milestone file on disk raises `LatestCheckpointError`).

## Resume validation and continuation contracts

Use `--resume-latest` to resume `checkpoints/latest.pt`, or `--resume-from-step N` to resume a specific numbered checkpoint. They are mutually exclusive, and only the newest published update across rolling and numbered checkpoints can be resumed (rejecting older steps protects newer published history).

On resume in `scripts/rlm_train.py`:

1. **Full architecture and exact tokenizer match**: `_validate_resume_contract` checks every field of `RLMConfig` (except runtime `activation_checkpointing`) against the checkpoint's embedded `model_config` (even when `model-profile.jsonc` is absent) and requires an exact match on `tokenizer_sha256`.
2. **Permitted cross-resume changes**: source revisions (`source.json`), execution settings such as `--activation-checkpointing` or `--checkpoint-mode`, runtime device counts (for single-node multi-GPU H100 runs), and dataset inventories do **not** have to match the previous attempt. Founding `run.json` and older attempt directories stay intact.
3. **Hyperparameter and Muon decay restoration**: saved `embedding_lr`, `unembedding_lr`, `matrix_lr`, `scalar_lr`, and `weight_decay` from `metadata["training_config"]` are restored onto `config` so CLI hyperparameter flags cannot silently diverge from restored optimizer parameter-group `initial_lr` values or skew `attempts/<ts>/invocation.json`. Muon `initial_weight_decay` is restored from parameter-group state (or reconstructed once from legacy checkpoints via `sqrt(saved_total_batch_size / config.total_batch_size)` and persisted back onto Muon groups so multi-resume chains never rescale decay twice).
4. **Optimizer repartitioning across GPU counts**: [`nanochat/optim_checkpoint.py`](../../nanochat/optim_checkpoint.py) shards the portable rank-0 optimizer snapshot onto `world_size` workers at load time and [`nanochat/rlm_distributed_checkpoint.py`](../../nanochat/rlm_distributed_checkpoint.py) gathers worker shards back to coordinator rank 0 before saving.
5. **Data loader cursor resumption**: [`nanochat/dataloader.py`](../../nanochat/dataloader.py) tracks shard/row-group progress (`global_rg_idx` across Parquet files). When `data_inventory_sha256` matches (`inventory_matches=True`) and `world_size` is unchanged, each worker resumes its own saved row-group cursor and RNG state. When the shard inventory changed (`inventory_matches=False`), offsets are automatically rebased into the current shards rather than dropping state silently. When `world_size` changes, workers repartition data from the earliest saved row-group cursor (`resume_worker_state` in [`nanochat/rlm_distributed.py`](../../nanochat/rlm_distributed.py)). Loader resumption remains approximate at row-group granularity rather than claiming bitwise stream replay.
6. **Direct trainer vs. H100 launcher differences**:
   - `scripts.rlm_train` requires explicit `--model-profile`, `--total-batch-token-size`, `--num-iterations`, and checkpoint flags on every resume. It permits changing a compatible global batch budget or `--cycles` while preserving cumulative `text_tokens`, `supervised_tokens`, and `internal_positions` counters, and recomputing LR/freeze progress against `--num-iterations`.
   - `scripts.h100_rlm --resume` requires `--num-gpus`, `--model-profile`, and run selection, restores its saved recipe/attention backend/`--total-batch-token-size`/`--datasets-dir` from `selected-recipe.json` (rejecting any mismatched explicit budget), and omits `--assets`.

## Unified checkpoint selector (`scripts.rlm_sft`, `rlm_eval`, `rlm_chat_eval`, `rlm_sample`)

All downstream single-process RLM entry points load checkpoints through `select_and_load_rlm_checkpoint` ([`nanochat/rlm_checkpoints.py`](../../nanochat/rlm_checkpoints.py)):

- When `--step N` is given, that exact complete numbered step is loaded.
- When `--step` is omitted, both complete numbered checkpoints and read-only `O_NOFOLLOW`-verified `checkpoints/latest.pt` are inspected by `step`, selecting whichever is newer and preferring a complete numbered checkpoint on a tie.
- When `latest.pt` is chosen, it is opened once on CPU via mmap and (when optimizer state is requested by `rlm_sft`) both model weights and optimizer state are extracted from that single bundle read.

[`load_rlm_checkpoint`](../../nanochat/rlm_inference.py) verifies `model_type == "rlm"`, validates `tokenizer_sha256` against `<run>/tokenizer/tokenizer.pkl` and vocab size against `model_config.vocab_size`, promotes BF16/FP16 tensors to FP32 when loading on CPU, and loads with `strict=True, assign=True`.

## Run and attempt directory layout

Every pretraining invocation writes into a new timestamped attempt directory under `OUTPUT/attempts/<UTC timestamp>/`:

- `OUTPUT/run.json`: founding contract, git revision, and mode.
- `OUTPUT/attempts/<ts>/invocation.json`: command argv, git revision, contract, runtime versions.
- `OUTPUT/attempts/<ts>/source.json`, `source/`, `tracked-source.diff`: complete source manifest and exact file copies (including untracked modules) at launch.
- `OUTPUT/attempts/<ts>/data-inventory.json`: ordered Parquet file paths, byte sizes, `mtime_ns`, and inventory SHA-256 digest (file metadata rather than rehashing multi-GB shards).
- `OUTPUT/attempts/<ts>/updates.jsonl`: per-update JSON metrics flushed immediately after every update.
- `OUTPUT/attempts/<ts>/checkpoint-measurements.json`, `checkpoint-retention.jsonl`, `checkpoint-repair.json`: writer staging/serialization/fsync durations, retained/deleted steps, and any repair event.
- `OUTPUT/result.json` & `OUTPUT/attempts/<ts>/result.json`: final summary (`completed`, `paused`, or `failed`), plus `failure.json` and `failed-update.json` (per-rank under `rank-XXXXX/` in distributed runs) on failure.

**Timing interpretation**: `duration_seconds` includes data loading, forward/backward, finite health checks, and `checkpoint_wait_seconds` spent waiting at the pre-optimizer barrier for the previous async save. `execution_wall_seconds` covers the full update loop plus final writer draining, excluding model initialization/loading. In `--checkpoint-mode async`, writer durations overlap update computation and must not be added to `execution_wall_seconds`.

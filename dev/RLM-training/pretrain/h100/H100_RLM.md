# RLM pretraining on 1, 2, or 4 H100 GPUs

The H100 launcher ([`runs/runh100_rlm.sh`](../../../../runs/runh100_rlm.sh) / [`scripts/h100_rlm.py`](../../../../scripts/h100_rlm.py)) prepares the environment and dataset, runs ordered capacity probes and attention benchmarking, and launches distributed RLM pretraining on 1, 2, or 4 visible H100 GPUs on a single host.
Each launch requires `--num-gpus` and `--model-profile`.
Fresh runs also require a verified embedding seed bundle (`--assets`) and `--total-batch-token-size`, the number of real-text targets per optimizer update across all GPUs.
See [Pretraining settings](../PRETRAIN_SETTINGS.md) for the batch equation and worked budgets, and [Checkpoints and resume](../../CHECKPOINTS_AND_RESUME.md) for full durability, milestone, and resume contracts.

## Validation

The model card records completed 5,574-update H100 NVL pretraining runs ([Model card and run artifacts](https://huggingface.co/rlm-exps/nanochat-rlm)).
CPU tests using Gloo exercise optimizer-state repartitioning across one, two, and four workers and checkpoint resume after changing GPU/worker counts ([`tests/test_rlm_distributed_training.py`](../../../../tests/test_rlm_distributed_training.py)).
CUDA smoke runs exercise asynchronous checkpoint publication and pinned staging.
Multi-GPU NCCL execution, capacity, throughput, and physical cross-GPU-count resume on 2 or 4 H100s remain validated by Gloo/mocked distributed coverage rather than a physical multi-H100 hardware signoff.

## Requirements

- Linux x86-64 with at least the requested `1`, `2`, or `4` unpartitioned full H100 GPUs visible on one host (`H100 80 GB` or `H100 NVL 94 GB`).
- An NVIDIA driver compatible with the locked `PyTorch 2.14.1` CUDA `12.6` build (`pyproject.toml` Linux x86-64 marker).
- At least `32 GB` of available host RAM before launch.
- Approximately `160 GB` of free disk space for a new run, plus space for the seed bundle and Python environment.
- Git, Git LFS, `uv`, and Python `3.10` or newer available as `python3`.
- Internet access for dependencies, seed files, and dataset shards.

Each selected GPU must have at least `75 GB` (`75 × 10^9` bytes) of total VRAM; there is no upper limit.
`check_gpu()` probes visible CUDA devices in a short-lived subprocess so the parent launcher process holds no GPU context before workers spawn.
The CUDA allocator budget uses `min(free, total) - 2 GB` across the selected GPUs.
Capacity probes also measure host memory with local checkpoint staging and the coordinator's complete optimizer snapshot resident, so multi-GPU runs can require more than the minimum host RAM.
Use a persistent terminal session (`tmux`, `screen`) or job scheduler so disconnecting SSH does not terminate training.

## Launcher options and fixed recipe

Invoke `bash runs/runh100_rlm.sh` so the locked environment and caches are configured before running `python -m scripts.h100_rlm`.
`runs/runh100_rlm.sh` anchors relative CLI path arguments (`--assets`, `--model-profile`, `--output-dir`, `--datasets-dir`) and `UV_CACHE_DIR` against the caller's working directory (`pwd -P`) before changing into the repository root, and `scripts/h100_rlm.py` disables `argparse` prefix abbreviations (`allow_abbrev=False`).

| Option | Default | Meaning and constraints |
| --- | --- | --- |
| `--num-gpus` | Required | `1`, `2`, or `4` visible full H100 GPUs on one host; required for fresh runs and resume |
| `--model-profile PATH` | Required | Explicit seven-field JSONC architecture profile for fresh runs and resume |
| `--total-batch-token-size TOKENS` | Required for fresh runs | Positive global real-text targets per update across all GPUs; resume restores the saved value when omitted and rejects a different explicit value |
| `--assets PATH` | Required for fresh runs | Verified embedding-only seed bundle (`32,768 × 1,536` input table + tokenizer); omit on `--resume` |
| `--run-name NAME` | `NANOCHAT_RUN_NAME` or `pretrain-1` | Single directory name under repository `training_run/`; mutually exclusive with `--output-dir` |
| `--output-dir PATH` | Selected run directory | Explicit run root (outputs go under `<output-dir>/train/`); overrides `NANOCHAT_BASE_DIR` |
| `--datasets-dir PATH` | Saved path on resume, else `NANOCHAT_DATASETS_DIR` or `datasets/` | Shared dataset root |
| `--resume` | Disabled | Restore the saved recipe, attention backend, budget, and latest checkpoint without downloads, probes, or reinitialization |

Fixed production recipe set by the launcher:

- Four recurrent cycles (`--cycles 4`), `5,574` optimizer updates (`--num-iterations 5574`), activation checkpointing, `torch.compile`, BF16, seed `42`, and `scripts.rlm_train` LR/schedule defaults (`warmup_steps=40`, `warmdown_ratio=0.65`, `final_lr_frac=0.05`, `embedding_lr=0.3`, `unembedding_lr=0.008`, `matrix_lr=0.02`, `scalar_lr=0.5`, `weight_decay=0.28`).
- `NANOCHAT_TRAIN_SHARDS=170` (shards `00000`–`00169` plus validation shard `06542`), `NANOCHAT_MIN_SYSTEM_AVAILABLE_GB=12`, `NANOCHAT_CHECKPOINT_RESERVE_GB=100`, `PYTORCH_ALLOC_CONF=expandable_segments:True`, `OMP_NUM_THREADS=1`, `PYTHONUNBUFFERED=1`.
- Asynchronous checkpointing (`--checkpoint-mode async`), numbered saves at update `2`, every `10` updates (`--save-every 10`), and the final update, retaining the `4` newest numbered checkpoints (`--keep-checkpoints 4`) plus rolling `latest.pt` and `pretrain-90pct.pt` (step `5016`).

## Start pretraining

Initialize Git LFS, clone the branch, download the supplied files, and run the launcher from the repository root:

```bash
git lfs install
git clone --branch rlm https://github.com/ifsheldon/nanochat.git
cd nanochat
git lfs pull
bash runs/runh100_rlm.sh \
    --num-gpus 1 \
    --model-profile model_profiles/rlm-d24-c1023-m512.jsonc \
    --total-batch-token-size 1047552 \
    --assets assets/h100-seed \
    --run-name pretrain-1
```

For an existing checkout, run `git lfs install`, `git fetch origin`, `git switch rlm`, `git pull --ff-only`, and `git lfs pull` before launching.
Use `CUDA_VISIBLE_DEVICES` to select specific physical device indices or GPU UUIDs (the launcher uses the first `--num-gpus` visible devices):

```bash
CUDA_VISIBLE_DEVICES=2,3 bash runs/runh100_rlm.sh \
    --num-gpus 2 \
    --model-profile model_profiles/rlm-d24-c1023-m512.jsonc \
    --total-batch-token-size 1047552 \
    --assets assets/h100-seed \
    --run-name pretrain-2gpu
```

Run the script directly, outside `torchrun` or another distributed worker environment.
The launcher installs the locked environment, verifies the seed bundle, installs its tokenizer into `<run>/tokenizer`, and prepares all `170` training shards plus the validation shard (`~15.7 GB` total).

Fresh H100 runs require an initialization bundle matching the d24 `32,768 × 1,536` input table and tokenizer.
For the compact 2K (`511 × 4`) profiles ([`rlm-d24-c511-m128.jsonc`](../../../../model_profiles/rlm-d24-c511-m128.jsonc) or [`rlm-d24-c511-m256.jsonc`](../../../../model_profiles/rlm-d24-c511-m256.jsonc)), pass `--total-batch-token-size 1046528` and a distinct run name:

```bash
bash runs/runh100_rlm.sh \
    --num-gpus 2 \
    --model-profile model_profiles/rlm-d24-c511-m256.jsonc \
    --total-batch-token-size 1046528 \
    --assets assets/h100-seed \
    --run-name pretrain-c511-m256
```

## Automatic capacity selection

Before GPU launch, a fresh budget must divide evenly by `32 * 4 * text_length * num_gpus` so the primary batch-32 recipe is valid (and the batch-16 fallback is also valid).
The launcher probes the recipes below in order under PyTorch SDPA, running `--mode capacity-probe` (one complete optimizer update with optimizer state and pinned staging resident):

| Priority | Device batch / GPU | Accumulation with 1 / 2 / 4 GPUs (`1023`-tok, `T=1,047,552`) | Accumulation with 1 / 2 / 4 GPUs (`511`-tok, `T=1,046,528`) | Probe embedding policy | Production freeze policy |
| --- | ---: | ---: | ---: | --- | --- |
| 1 | 32 | 8 / 4 / 2 | 16 / 8 / 4 | Trainable (`none`) | Scheduled (`1`–`5016` frozen, `5017`–`5574` trainable) |
| 2 | 32 | 8 / 4 / 2 | 16 / 8 / 4 | Frozen (`permanent`) | Permanent (`1`–`5574` frozen) |
| 3 | 16 | 16 / 8 / 4 | 32 / 16 / 8 | Trainable (`none`) | Scheduled (`1`–`5016` frozen, `5017`–`5574` trainable) |

Only a CUDA out-of-memory failure advances to the next recipe; other errors stop the launcher immediately for diagnosis.
If all three recipes exhaust memory, the launcher warns and exits without starting training.

## Automatic attention selection

For the winning capacity recipe, the launcher benchmarks `--mode attention-probe` with PyTorch `sdpa` and Hugging Face FlashAttention 3 (`fa3`) in separate subprocesses using identical data and training settings:

- Scheduled-freeze recipes benchmark the more demanding trainable-embedding phase; the permanently frozen recipe keeps `permanent`.
- After at most 5 warmup updates, each backend times one compilation-free update with optimizer state and pinned checkpoint staging resident, comparing the slowest worker's update duration.
- A faster successful FA3 probe selects FA3; ties or failed FA3 probes fall back to SDPA; a failed SDPA probe stops the launch.
- Measurements and the winner are stored in `OUTPUT/selected-recipe.json`.

## Monitor the run

`OUTPUT` denotes the selected run directory (default `training_run/pretrain-1`).

| File or directory | What to inspect |
| --- | --- |
| `OUTPUT/logs/TIMESTAMP/` | Dataset preparation, capacity probe, attention probe, and training logs |
| `OUTPUT/logs/TIMESTAMP/invocation.json` | Actual GPU count, global text-token budget, and per-worker accumulation for this launch or resume |
| `OUTPUT/selected-recipe.json` | Schema 4 record: original GPU count, text budget, accumulation, selected recipe, attention probe timings, and training args |
| `OUTPUT/model-profile.jsonc` | Original JSONC profile copied before the first probe |
| `OUTPUT/probes/` | Capacity probe results and any OOM/error reports |
| `OUTPUT/probes/attention-sdpa/`, `attention-fa3/` | Attention probe timings and failures |
| `OUTPUT/train/attempts/` | Per-attempt `updates.jsonl`, source snapshots, `data-inventory.json`, and `checkpoint-measurements.json` |
| `OUTPUT/train/result.json` | Latest attempt summary (`completed`, `paused`, or `failed`), plus `numbered_publication_repair_needed` if applicable |
| `OUTPUT/train/checkpoints/` | `latest.pt`, `pretrain-90pct.pt`, numbered sets, and `model-profile.jsonc` |

Check production until update `2` publishes both `latest.pt` and `model_000002.pt` before leaving a run unattended.
The coordinator gathers CPU-staged worker optimizer shards to rank 0 to publish a single portable snapshot, waiting before the next optimizer step mutates parameters.
On normal completion, final `latest.pt` publication must succeed (otherwise the run fails); if final `latest.pt` succeeded while final numbered publication failed (`numbered_publication_repair_needed: true`), running `--resume` repairs the numbered set cleanly with zero extra updates.

## Resume after interruption

When a complete `latest.pt` exists, resume (including across `1`, `2`, or `4` GPUs) with:

```bash
bash runs/runh100_rlm.sh \
    --num-gpus 4 --resume --run-name pretrain-1 \
    --model-profile training_run/pretrain-1/train/checkpoints/model-profile.jsonc
```

Launcher resume behavior:

- Restores the saved recipe, attention backend, `--total-batch-token-size`, and dataset directory (rejecting `--assets` or a mismatched explicit `--total-batch-token-size`), and skips downloads and probes.
- Validates divisibility of the saved budget by `num_gpus * device_batch_size * 4 * text_length` at the requested `--num-gpus`.
- Requires an explicit `--model-profile` matching both the saved `model-profile.jsonc` (if present) and the checkpoint's embedded `model_config`, plus an exact `tokenizer_sha256` match (`--datasets-dir` may point to another verified copy of the shards).
- Repartitions the rank-0 portable optimizer snapshot across the requested workers; resumes worker row-group cursors (`global_rg_idx`) directly when `world_size` is unchanged and from the earliest saved row-group cursor when `world_size` changes (or rebases safely if shard inventory changed).
- Preserves an earned or pending 90% milestone (`pretrain-90pct.pt`) at step `5016`.

If preparation, probes, or production fails before any complete checkpoint is published, retain the failed run directory for diagnosis and start fresh with a new `--run-name`.

# Recurrent latent memory pretraining on DGX Spark

This operational guide covers running RLM pretraining, memory probes, scheduled input-embedding freezing, resume, and operator profiling on a single DGX Spark (GB10 GPU).
For the model architecture and `<EOM>`/memory contract, see [RLM architecture design](../../../RLM-architecture/RLM_DESIGN.md) and [JSONC model profiles](../../../../model_profiles/README.md).
For CLI option tables, schedules, and worked four-cycle budgets across profiles, see [Pretraining settings](../PRETRAIN_SETTINGS.md).
For full checkpoint durability, milestone, and resume contracts, see [Checkpoints and resume](../../CHECKPOINTS_AND_RESUME.md).
For all dated Spark pilot runs, checkpoint overlap benchmarks, and `<EOM>`/terminal-summary measurements, see [Spark pretraining experiments](SPARK_EXPERIMENTS.md).

## Storage defaults and Spark configuration

New runs write under repository `training_run/<name>/` (`NANOCHAT_RUN_NAME`, default `pretrain-1`):

- Tokenizer: `<run>/tokenizer/`
- Pretraining and probe outputs: `<run>/train/` (`--output-dir` overrides only that command's output directory, without relocating the tokenizer)
- Operator profiles: `<run>/profiles/<UTC timestamp>/`
- Shared datasets: repository `datasets/` (overridden independently via `NANOCHAT_DATASETS_DIR`). Set `NANOCHAT_TRAIN_SHARDS=170` for the Spark RLM recipe (training shards `00000`–`00169` plus validation shard `06542`).

Historically cached Spark artifacts under `~/.cache/nanochat/spark-d24` and `~/.cache/nanochat/spark-rlm` are left in place.
To evaluate, profile, or resume an existing legacy run under `~/.cache/nanochat/spark-d24`, set:

```bash
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat/spark-d24"
export NANOCHAT_DATASETS_DIR="$HOME/.cache/nanochat/spark-d24"
export NANOCHAT_TRAIN_SHARDS=170
```

DGX Spark defaults use BF16 compute, full causal SDPA (`NANOCHAT_ATTENTION_IMPL=sdpa`), an `80` decimal GB CUDA allocator ceiling (`NANOCHAT_CUDA_MEMORY_LIMIT_GB=80`), a `16 GB` minimum system available memory guard (`NANOCHAT_MIN_SYSTEM_AVAILABLE_GB=16`), and a `100 GB` checkpoint disk reserve (`NANOCHAT_CHECKPOINT_RESERVE_GB=100`).
Because the GB10 shares physical unified memory between CPU and GPU, external CUDA allocations and async pinned checkpoint staging buffers (~`9.97 GB` for d24) compete directly with host RAM; Spark runs target a `<= 72 GB` CUDA peak-reserved envelope before checkpoint/eval overhead.

## Spark batch accounting by cycle count

These counts use the Spark d24 reference profile ([`model_profiles/rlm-d24-c1023-m512.jsonc`](../../../../model_profiles/rlm-d24-c1023-m512.jsonc): `text_length = 1023`, `memory_tokens = 512`, `eom_tokens = 1`) at `--device-batch-size 16` (`16` episodes per microbatch regardless of cycle count):

| Configuration | Real-text targets / episode | Transformer input positions / episode | Real-text targets / microbatch | Input positions / microbatch |
| --- | ---: | ---: | ---: | ---: |
| Ordinary 2,048-token GPT | 2,048 | 2,048 | 32,768 | 32,768 |
| RLM, 2 cycles | 2,046 | `1,536 + 1,536 = 3,072` | 32,736 | 49,152 |
| RLM, 3 cycles | 3,069 | `1,536 + 2,048 + 1,536 = 5,120` | 49,104 | 81,920 |
| RLM, 4 cycles | 4,092 | `1,536 + 2,048 + 2,048 + 1,536 = 7,168` | 65,472 | 114,688 |

On one Spark GPU at `--total-batch-token-size 1047552`, 2 cycles accumulate `32` microbatches and 4 cycles accumulate `16` (at device batch 16).
Both make `1,048,576` total supervised predictions (`text + <EOM>`), while 4 cycles process `1,835,008` internal Transformer positions per update versus `1,572,864` for 2 cycles (+`16.67%`).
Three cycles require a different divisible text budget because `1,047,552` is not divisible by `49,104`.

For worked four-cycle budgets across all three bundled profiles (including the `511`-token profiles with `--total-batch-token-size 1046528`), see [Worked four-cycle budgets](../PRETRAIN_SETTINGS.md#worked-four-cycle-budgets-and-2k-nanochat-comparison).

## Memory probes (`--mode probe` / `capacity-probe`)

Prepare the 170 shared shards and install (or train) the matching tokenizer under `<run>/tokenizer/` first:

```bash
uv run --no-sync python -m nanochat.dataset -n 170
```

Pretrained input-table initialization requires the source run's exact matching tokenizer (`tokenizer.pkl`); do not retrain it.
Run a two-update probe cleanly without checkpoint saving:

```bash
NANOCHAT_RUN_NAME=spark-rlm-probe-b16 NANOCHAT_TRAIN_SHARDS=170 \
uv run --no-sync python -m scripts.rlm_train \
    --model-profile model_profiles/rlm-d24-c1023-m512.jsonc \
    --total-batch-token-size 1047552 \
    --mode probe \
    --device-batch-size 16
```

- `--mode probe` completes at least two updates (compilation on update 1, resident optimizer state on update 2) with a background `50 ms` system-memory sampler and finite loss/gradient/state checks.
- `--mode capacity-probe` runs one complete update with optimizer state and pinned CPU staging buffers already resident (accepts only `none` or `permanent` freeze policy).
- If batch `16` runs out of memory, retain its output directory and retry in a fresh `--run-name` / `--output-dir` with `--device-batch-size 8` or `--activation-checkpointing`.

## Bounded training, checkpointing, and resume

Training requires an explicit `--num-iterations` budget and `--total-batch-token-size`:

```bash
NANOCHAT_RUN_NAME=spark-rlm-learning-20 NANOCHAT_TRAIN_SHARDS=170 \
uv run --no-sync python -m scripts.rlm_train \
    --model-profile model_profiles/rlm-d24-c1023-m512.jsonc \
    --total-batch-token-size 1047552 \
    --mode train --num-iterations 20 --warmup-steps 2 \
    --device-batch-size 16 --activation-checkpointing --save-every 10
```

To pause reproducibly at an update boundary, add `--stop-after-step 10`.
To resume, repeat the training and checkpoint policy flags, keep the full `--num-iterations`, pass the checkpoint's preserved `--model-profile` path, pass `--resume-latest` (or `--resume-from-step N`), and omit `--stop-after-step` and initialization options:

```bash
NANOCHAT_RUN_NAME=spark-rlm-learning-20 NANOCHAT_TRAIN_SHARDS=170 \
uv run --no-sync python -m scripts.rlm_train \
    --model-profile training_run/spark-rlm-learning-20/train/checkpoints/model-profile.jsonc \
    --total-batch-token-size 1047552 \
    --mode train --num-iterations 20 --warmup-steps 2 \
    --device-batch-size 16 --activation-checkpointing --save-every 10 \
    --resume-latest
```

To export a compact input-embedding seed bundle (`--init-embedding-bundle`) from an existing Spark base checkpoint or launch with scheduled 90% freezing (`--input-embedding-freeze scheduled`), see [Pretraining settings](../PRETRAIN_SETTINGS.md#initialization-and-input-embedding-freezing).
For full durability guarantees, final-step repair, and resume rules, see [Checkpoints and resume](../../CHECKPOINTS_AND_RESUME.md).

## Operator profiling

Trace one warmed episode and optimizer step from a recorded `<run>/train/run.json` configuration:

```bash
NANOCHAT_RUN_NAME=spark-rlm-probe-b16 NANOCHAT_TRAIN_SHARDS=170 \
uv run --no-sync python -m scripts.rlm_profile \
    --no-record-shapes
```

See [Operator profiling](../PRETRAIN_SETTINGS.md#operator-profiling-scriptsrlm_profile) for exact behavior and artifacts (`trace.json`, `operators-device.txt`, `device-events.json`).

## Evaluation and development checks

- Run memory-ablation evaluation (`scripts.rlm_eval`) or text generation (`scripts.rlm_sample`) against a Spark checkpoint using [Evaluation and generation](../../EVALUATION_AND_GENERATION.md).
- Run the test suite and repository checks documented in [RLM training README](../../README.md#development-checks).

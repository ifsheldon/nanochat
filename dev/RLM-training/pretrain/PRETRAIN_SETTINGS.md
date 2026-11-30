# RLM pretraining settings

This document covers the global text-token budget equation, worked four-cycle budgets across all bundled profiles, direct-trainer (`scripts.rlm_train`) CLI options and schedules, input-embedding transfer and freezing, portable embedding export (`scripts.rlm_export_embedding`), and operator profiling (`scripts.rlm_profile`).
For H100 multi-GPU launching, see the [H100 RLM pretraining guide](h100/H100_RLM.md).
For DGX Spark operational workflows and historical benchmarks, see the [Spark RLM pretraining guide](spark/SPARK_RLM.md).
For checkpoint durability, milestone copies, and resume validation, see [Checkpoints and resume](../CHECKPOINTS_AND_RESUME.md).

The direct trainer ([`scripts/rlm_train.py`](../../../scripts/rlm_train.py)) requires both `--model-profile PATH` and `--total-batch-token-size T` for every mode, including probes and resume.
The pretraining option `--total-batch-size` has been removed without an alias; base GPT and chat entry points keep their own options.

## Global batch budget and accumulation

A **device microbatch** contains `device_batch_size` independent episodes on one GPU (`W` workers total, `1` for a single process).
Each worker completes `accumulation_steps` microbatches before one **optimizer update**, averaging gradients across workers via `ReduceOp.AVG`.
Adding GPUs does not split an episode's recurrent path across devices.

The global text-token budget per optimizer update is:

$$
T = W \times B \times A \times C \times L
$$

| Symbol | Setting | Unit and meaning |
| --- | --- | --- |
| `T` | `--total-batch-token-size` | Real-text prediction targets across all workers per optimizer update |
| `W` | Worker / GPU count | `--num-gpus` on H100; distributed launcher world size for direct training; `1` for single process |
| `B` | `--device-batch-size` | Episodes per worker per accumulation step |
| `A` | Derived accumulation steps | Microbatches per worker per optimizer update (no separate CLI flag) |
| `C` | `--cycles` | Cycles per episode, one per consecutive chunk |
| `L` | Profile `text_length` | Text tokens per cycle |
| `M` | Profile `memory_tokens` | Incoming memory slots and outgoing summary slots where present; outside the text budget |

The trainer calculates `A = T / (W * B * C * L)` and requires a positive integer result.
Choose a compatible budget explicitly; the trainer does not round it or adjust device batch size.

`T` counts ordinary shifted targets for packed text positions, including BOS tokens in the packed text stream.
It excludes learned `<EOM>` inputs, extra `<EOM>` chunk-start predictions, incoming memory, and outgoing summary positions:

| Count per complete update | Formula |
| --- | --- |
| Global episodes | `E = W * B * A = T / (C * L)` |
| Ordinary text targets | `T` |
| Extra `<EOM>` predictions | `E * C = T / L` |
| Total supervised predictions | `E * C * (L + 1) = T + T / L` |
| Transformer input positions | `E * (C * (L + 1) + 2 * (C - 1) * M)` |

The first cycle uses `[EOM][text][summary]` (`L + 1 + M` positions), intermediate cycles use `[memory][EOM][text][summary]` (`L + 1 + 2*M`), and the final training cycle omits its unused summary suffix and uses `[memory][EOM][text]` (`L + 1 + M`).

## Worked four-cycle budgets and 2K NanoChat comparison

These examples use the d24 backbone (`n_layer = 24`, `n_embd = 1536`, `n_head = 12`, `n_kv_head = 12`), four recurrent cycles, and device batch `32` across all three bundled [JSONC model profiles](../../../model_profiles/README.md).
All three four-cycle budgets produce `1,048,576` total supervised predictions per update, matching the [original d24 2K NanoChat](../../spark-training/SPARK_D24.md#configuration) prediction count (`512 × 2048`) with different compression ratios and Transformer input work.

| Setting or count | Original d24 NanoChat (`2048`) | [`rlm-d24-c1023-m512.jsonc`](../../../model_profiles/rlm-d24-c1023-m512.jsonc) | [`rlm-d24-c511-m128.jsonc`](../../../model_profiles/rlm-d24-c511-m128.jsonc) | [`rlm-d24-c511-m256.jsonc`](../../../model_profiles/rlm-d24-c511-m256.jsonc) |
| --- | ---: | ---: | ---: | ---: |
| Text length `L` | 2048 *(1 window)* | 1023 | 511 | 511 |
| Cycles `C` | — | 4 | 4 | 4 |
| Memory slots `M` | None | 512 | 128 | 256 |
| Compression ratio `(M + 1 + L) / M` | — | 3:1 | 5:1 | 3:1 |
| Chosen global text budget `T` | 1,048,576 | 1,047,552 | 1,046,528 | 1,046,528 |
| Real-text targets per episode | 2048 | 4092 | 2044 | 2044 |
| Supervised predictions per episode (incl. `<EOM>`) | 2048 | 4096 | 2048 | 2048 |
| Global episodes per update | 512 | 256 | 512 | 512 |
| Accumulation on 1 / 2 / 4 GPUs (at `B = 32`) | 16 *(1 GPU `B=32`)* | 8 / 4 / 2 | 16 / 8 / 4 | 16 / 8 / 4 |
| Cycle input lengths | 2048 | 1536, 2048, 2048, 1536 | 640, 768, 768, 640 | 768, 1024, 1024, 768 |
| Transformer input positions per episode | 2048 | 7168 | 2816 | 3584 |
| Transformer input positions per update | 1,048,576 | 1,835,008 | 1,441,792 | 1,835,008 |

Key observations across the 2K (`c511 × 4`) comparisons:

- Both `rlm-d24-c511-m128.jsonc` and `rlm-d24-c511-m256.jsonc` span `2,044` real-text targets and `2,048` supervised predictions per episode (`0.195%` fewer real-text targets per update than original NanoChat's `1,048,576`).
- Because `1,047,552` does not divide cleanly into four-cycle `511`-token episodes, pass `--total-batch-token-size 1046528` explicitly for `c511` four-cycle runs.
- `rlm-d24-c511-m256.jsonc` maintains the same `3:1` compression ratio and `1,835,008` Transformer input positions per update as `rlm-d24-c1023-m512.jsonc`, while testing twice as many episodes (`512` of length `2K` vs. `256` of length `4K`) and `1024`-position maximum cycle length.
- These counts describe architecture and batch geometry only, not measured throughput, GPU memory footprint, or model quality.

Example direct-trainer probe and H100 launcher invocations for the compact 2K profiles:

```bash
NANOCHAT_RUN_NAME=rlm-c511-probe NANOCHAT_TRAIN_SHARDS=170 \
uv run --no-sync python -m scripts.rlm_train \
    --model-profile model_profiles/rlm-d24-c511-m256.jsonc \
    --cycles 4 --total-batch-token-size 1046528 \
    --device-batch-size 32 --activation-checkpointing --mode probe

bash runs/runh100_rlm.sh \
    --num-gpus 2 --model-profile model_profiles/rlm-d24-c511-m256.jsonc \
    --total-batch-token-size 1046528 \
    --assets assets/h100-seed --run-name pretrain-c511-m256-2gpu
```

## Direct trainer options (`scripts.rlm_train`)

Run `uv run --no-sync python -m scripts.rlm_train --help` to inspect the current CLI.
Step numbers refer to completed optimizer updates.

### Model, workload, and execution

| Option | Default | Meaning and constraints |
| --- | --- | --- |
| `--model-profile PATH` | Required | Seven-field JSONC architecture document; required for fresh runs and resume |
| `--total-batch-token-size T` | Required | Positive global real-text target budget per update; must satisfy divisibility in every mode and on resume |
| `--cycles C` | `2` | Cycles per episode (`>= 2` so later losses supervise the memory writer) |
| `--device-batch-size B` | `16` | Positive number of episodes per worker per accumulation step |
| `--mode` | `probe` | `probe`, `capacity-probe`, `attention-probe`, or `train` |
| `--num-iterations N` | Required for `train`; `2` otherwise | Positive full schedule horizon; `probe` requires `>= 2` |
| `--device-type` | `cuda` | `cuda` or `cpu` |
| `--seed` | `42` | Random seed for fresh initialization; resume restores saved RNG state |
| `--compile` / `--no-compile` | Enabled | Compile `model.forward_cycle` with `dynamic=False` (`recompile_limit >= 16`); optimizer kernels still compile with `--no-compile` |
| `--activation-checkpointing` | Disabled | Recompute block activations during backward while preserving recurrent memory gradients |
| `--output-dir PATH` | `<run>/train` | Fresh output directory, or existing directory when resuming; does not relocate the tokenizer |

Execution mode behavior:

- `probe`: runs `--num-iterations` updates (`>= 2`), including compilation on update 1 and resident optimizer state on update 2, without saving checkpoints.
- `capacity-probe`: executes 1 complete update with optimizer state and (on CUDA) pinned checkpoint staging allocations pre-allocated before forward; rejects `scheduled` freezing, early stop, resume, and checkpoint saving.
- `attention-probe`: runs at most 5 warmup updates until no new graphs compile, then times 1 compilation-free update with optimizer state and staging resident (used by `scripts.h100_rlm` to compare SDPA vs. FA3).
- When `probe` / `capacity-probe` / `attention-probe` inspect a target production schedule, pass the production `--num-iterations` so LR/Muon decay schedules match.
- On completion of each `train` update, `scripts.rlm_train` logs `Update <step>/<N>: <seconds> s` and writes JSON to `attempts/<ts>/updates.jsonl` containing `loss`, `last_batch_loss` (final accumulation microbatch across all cycles), `cycle_1_loss..cycle_C_loss`, `cycle_losses`, `lr_multiplier`, `duration_seconds`, compiler counters, document-continuation stats, and CUDA peaks.

### Learning rates and schedule

| Option | Default | Meaning and constraints |
| --- | ---: | --- |
| `--warmup-steps` | `40` | Nonnegative linear warmup updates (`0` disables warmup) |
| `--warmdown-ratio` | `0.65` | Fraction of full horizon reserved for linear LR decay (`0`–`1`) |
| `--final-lr-frac` | `0.05` | End-of-horizon LR multiplier (`0`–`1`) |
| `--embedding-lr` | `0.3` | Base LR for `transformer.wte`, `value_embeds`, `eom_embedding`, and `summary_embedding` |
| `--unembedding-lr` | `0.008` | Base LR for untied `lm_head` |
| `--matrix-lr` | `0.02` | Base Muon LR for Transformer matrices |
| `--scalar-lr` | `0.5` | Base LR for `x0_lambdas` and residual scalars |
| `--weight-decay` | `0.28` | Base Muon matrix decay coefficient (AdamW groups retain their own coefficients) |

Optimizer scaling ([`nanochat/rlm_training.py`](../../../nanochat/rlm_training.py)):

- Fresh optimizer construction scales all four CLI learning rates by `sqrt(T / 524288)`.
- `wte`, `lm_head`, `eom_embedding`, and `summary_embedding` additionally scale by `(n_embd / 768)^(-1/2)`; `value_embeds` use half the scaled embedding rate; `resid_lambdas` use `0.01 * scalar_lr`; `x0_lambdas` use `scalar_lr`; `smear_params` (`smear_gate`, `smear_lambda`, `backout_lambda`) use their fixed base rate `0.2`.
- LR warmup runs for `warmup_steps` updates (`(step + 1) / warmup_steps`); linear warmdown spans `round(warmdown_ratio * num_iterations)` updates toward `final_lr_frac`.
- Muon initial weight decay is `weight_decay * sqrt(T / 524288) * (ref_d12_params / scaling_params)` and decays with cosine schedule `0.5 * (1 + cos(pi * step / num_iterations))`; Muon momentum warms up from `0.85` to `0.97` over the first 400 steps and cools to `0.90` during warmdown.

### Initialization and input-embedding freezing

| Option | Default | Meaning and constraints |
| --- | --- | --- |
| `--init-embedding-checkpoint-dir PATH` | None | Fresh-run source of `transformer.wte.weight`; supply with `--init-embedding-step` and `--init-embedding-tokenizer` |
| `--init-embedding-step` | None | Nonnegative published source step |
| `--init-embedding-tokenizer PATH` | None | Source `tokenizer.pkl`; must match training tokenizer SHA-256 exactly |
| `--init-embedding-bundle PATH` | None | Verified embedding-only export directory; mutually exclusive with the three options above |
| `--input-embedding-freeze` | `none` | `none`, `scheduled`, or `permanent`; `scheduled` and `permanent` require pretrained embedding init or saved provenance |

Only `transformer.wte.weight` is transferred (`value_embeds`, `lm_head`, `eom_embedding`, `summary_embedding`, and Transformer blocks initialize fresh and stay trainable).
- `scheduled`: freezes `transformer.wte.weight` (`requires_grad_(False)`, zero Adam state) for updates `0 .. floor(9 * N / 10) - 1` (`1`–`5016` one-based for `N = 5574`), then enables gradients at `floor(9 * N / 10)` (`5017`), creating its Adam state at the scheduled LR.
- `permanent`: keeps `transformer.wte.weight` unconditionally frozen across all updates (`requires_grad=False` regardless of step).
- Initialization flags are rejected on resume because weights and initialization provenance come from the checkpoint.

### Checkpoints, stopping, and resume flags

| Option | Default | Meaning and constraints |
| --- | --- | --- |
| `--save-every` | `10` in `train` (`0` in probes) | Periodic numbered checkpoint interval (`0` disables periodic saves while keeping update 2 and final/paused saves) |
| `--keep-checkpoints` | `10` in `train` | Positive number of newest numbered checkpoints retained in addition to rolling `latest.pt` and `pretrain-90pct.pt` |
| `--checkpoint-mode` | `async` | `async` or `sync` |
| `--resume-latest` | Disabled | Resume `checkpoints/latest.pt`; mutually exclusive with `--resume-from-step` |
| `--resume-from-step N` | None | Resume newest complete numbered step `N` |
| `--stop-after-step N` | None | Pause and save cleanly after completed update `N` (`<= num_iterations`, `> resumed step`) without altering horizon schedules |

See [Checkpoints and resume](../CHECKPOINTS_AND_RESUME.md) for full durability, 90% milestone, terminal repair, and resume rules.

## Portable input-embedding export (`scripts.rlm_export_embedding`)

The initialization loader accepts either full checkpoints or compact bundles containing only `transformer.wte.weight` ([`scripts/rlm_export_embedding.py`](../../../scripts/rlm_export_embedding.py)):

```bash
CUDA_VISIBLE_DEVICES='' uv run --no-sync python -m scripts.rlm_export_embedding \
    --checkpoint-dir /path/to/base_checkpoints/spark-d24-bf16 \
    --step 5568 \
    --tokenizer-dir /path/to/tokenizer \
    --output-dir /path/to/embedding-seed
```

The output directory must be new inside an existing parent directory.
The export writes `model_005568.pt`, `meta_005568.json`, `tokenizer.pkl`, `token_bytes.pt`, and `manifest.json` with SHA-256 checksums and provenance.
Copy the bundle to the target host and pass it via `--init-embedding-bundle PATH` (direct trainer) or `--assets PATH` (H100 launcher).

## Operator profiling (`scripts.rlm_profile`)

Profile a recorded pretraining configuration (`<run>/train/run.json` by default) on real training data using a fresh model (`scripts.rlm_profile` in [`scripts/rlm_profile.py`](../../../scripts/rlm_profile.py)):

```bash
NANOCHAT_RUN_NAME=spark-rlm-probe-b16 NANOCHAT_TRAIN_SHARDS=170 \
uv run --no-sync python -m scripts.rlm_profile \
    --no-record-shapes
```

- **Attention backend resolution**: honors the recorded `attention_impl` in `run.json` (or an explicit `NANOCHAT_ATTENTION_IMPL` override) instead of forcing SDPA; explicit `fa3` is rejected when `--device cpu`.
- **World size and freeze alignment**: computes per-rank backward scaling from `contract["world_size"]` (`per_rank_accumulation = config.accumulation_steps(text_length, world_size)`) and aligns warmup (`--warmup-episodes`, `>= 2`) and the traced step to `reference_step = min(1, config.num_iterations - 1)` so `scheduled` / `permanent` freezing behaves consistently.
- **Scope**: each diagnostic step runs one local episode and one optimizer step (unlike production, which amortizes optimizer work over all accumulation microbatches), so use ordinary multi-update `probe` runs for end-to-end throughput benchmarks.
- Validates matching tokenizer SHA-256 and `data_inventory_sha256`, captures `trace.json`, `operators-cpu.txt`, `operators-device.txt`, `operators.json`, `device-events.json`, `device-annotations.json`, and fails explicitly on CUDA if no device events are captured.

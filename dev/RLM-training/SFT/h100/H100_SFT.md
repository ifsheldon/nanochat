# RLM SFT on H100

Unlike distributed multi-GPU pretraining ([H100 pretraining](../../pretrain/h100/H100_RLM.md)), [`scripts/rlm_sft.py`](../../../../scripts/rlm_sft.py) executes in a **single process** (`WORLD_SIZE=1`).
Select one physical H100 GPU with `CUDA_VISIBLE_DEVICES`, point `--checkpoint-dir` to `<run>/train/checkpoints`, and configure `--episode-mix` and `--loss-weighting` per [SFT settings](../SFT_SETTINGS.md).
Run the [Plus data check](../SFT_SETTINGS.md#plus-data-preflight) before using the [#49 training commands](https://github.com/ifsheldon/nanochat/issues/49).
The mixed example below uses the current Plus loader, while the completed baselines used the original datasets.

## Running H100 SFT

```bash
CUDA_VISIBLE_DEVICES=0 NANOCHAT_RUN_NAME=pretrain-1023-c4 \
uv run --no-sync python -m scripts.rlm_sft \
    --checkpoint-dir training_run/pretrain-1023-c4/train/checkpoints \
    --output-dir training_run/pretrain-1023-c4/sft-global-token \
    --episode-mix 4x8:29,12x2:2,24x1:2 \
    --loss-weighting global-token \
    --warmup-ratio 0.05 \
    --eval-batches 33
```

Runtime notes on H100:

- `scripts/rlm_sft.py` defaults `NANOCHAT_ATTENTION_IMPL` to `sdpa` if unset; export `NANOCHAT_ATTENTION_IMPL=fa3` explicitly to run FlashAttention 3 on Hopper GPUs when `fa3` is available.
- Setting `WORLD_SIZE != 1` (such as launching via `torchrun`) is rejected explicitly by `parse_args()`.
- Single-pass epoch planning (`plan_sft_epoch`) stages microbatch index plans on CPU and transfers one microbatch to GPU at a time during backward.

## Completed H100 SFT baselines (`PyTorch 2.14.1+cu126`)

Three one-epoch SFT runs on `SmolTalk + MMLU×3 + GSM8K×4` (`789,759` mixture entries, `seed=42`, `sdpa`, `bfloat16`, activation checkpointing) completed on a single H100 NVL (`94 GB` VRAM) before the Nov 29–30 SFT planner and `--loss-weighting global-token` updates:

| Run | Profile (`text/mem`) | SFT Loader / Mix / Objective | Completed updates | U1 time (incl. compile) | Steady mean / update | Total training time | Peak CUDA alloc / reserved | Final val loss |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pretrain-2` (Nov 4) | `1023 / 512` | Fixed `4x8:32`, uncropped packer, `microbatch` | 504 | 422.67 s | 102.70 s | 52,082 s (`14.47 h`) | 34.46 / 34.76 GB | 0.8671 *(4c)* |
| `pretrain-1023-c4` (Nov 23) | `1023 / 512` | `4x8:29,12x2:2,24x1:2`, streaming mixed, `microbatch` | 498 | 730.36 s | 35.64 s | 18,442 s (`5.12 h`) | 34.46 / 34.76 GB | 0.9314 *(mixed)* |
| `pretrain-c511-m128` (Nov 23) | `511 / 128` | `4x16:29,12x4:2,24x2:2`, streaming mixed, `microbatch` | 483 | 794.63 s | 26.13 s | 13,391 s (`3.72 h`) | 31.18 / 31.65 GB | 1.1609 *(mixed)* |

Key H100 hardware observations from these runs:

- **VRAM headroom**: mixed `4/12/24`-cycle episodes kept peak CUDA reserved memory at `34.76 GB` on `1023/512` (matching fixed `4x8:32`) and `31.65 GB` on `511/128`, well below both `80 GB` and `94 GB` H100 capacities.
- **Unmeasured per-shape ratios on H100**: unlike the Spark GB10 benchmark in [Spark SFT](../../SFT/spark/SPARK_SFT.md), isolated single-shape `4x8` vs. `12x2` vs. `24x1` forward+backward timings have not yet been measured separately on H100.
- For quality findings and stabilization next steps on these runs, see [SFT loss weighting](../LOSS_WEIGHTING.md), [SFT audit and instability analysis](../SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md), and [SFT experiments TODO](../EXPERIMENTS_TODO.md).

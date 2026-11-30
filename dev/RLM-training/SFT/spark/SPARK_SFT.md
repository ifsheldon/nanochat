# RLM SFT on DGX Spark

Running [`scripts/rlm_sft.py`](../../../../scripts/rlm_sft.py) on DGX Spark (single GB10 GPU) uses BF16 compute, full causal SDPA (`NANOCHAT_ATTENTION_IMPL=sdpa`), an `80` decimal GB CUDA allocator ceiling (`NANOCHAT_CUDA_MEMORY_LIMIT_GB=80`), and a `16 GB` host memory guard (`NANOCHAT_MIN_SYSTEM_AVAILABLE_GB=16`).
For CLI options, single-pass epoch planning (`plan_sft_epoch`), and recommended `--loss-weighting global-token` settings, see [SFT settings](../SFT_SETTINGS.md).
For a detailed ChatCORE answer-level comparison between Spark Base `d24` and RLM `1023/512` SFT, see [Side-by-side `ARC-Easy` and `HumanEval` failure analysis](ARC_EASY_HUMANEVAL_ANALYSIS.md).

## Speed and memory of mixed-episode SFT on GB10

*(Measured November 14, 2026 on one DGX Spark GB10 GPU using the published `pretrain-2` `1023/512` step-504 SFT checkpoint, real SFT conversations, BF16, activation checkpointing, PyTorch `2.14.1`, three warmup and five timed forward+backward repetitions per shape without the optimizer step.)*

| Microbatch | Text tokens | Transformer positions | Seconds | Text tokens/s | Cost / token vs. `8 × 4` | Peak CUDA allocated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 episodes × 4 cycles | 32,736 | 57,344 | 6.72 s | 4,868 | 1.00 | 24.5 GB |
| 2 episodes × 12 cycles | 24,552 | 47,104 | 6.68 s | 3,674 | 1.33 | 18.1 GB |
| 1 episode × 24 cycles | 24,552 | 48,128 | 8.51 s | 2,885 | 1.73 | 19.5 GB |

Longer episodes cost more per token because more cycles carry both incoming memory and outgoing summary positions and because batch size `1` or `2` utilizes the GPU less efficiently than batch size `8`, while using **less** peak CUDA memory than `8 × 4`.

For one nominal optimizer update of `1,024` chunks (`1,047,552` text positions):

| Measurement | Fixed `4x8:32` (`32` microbatches) | Mixed `4x8:29,12x2:2,24x1:2` (`33` microbatches) | Change |
| --- | ---: | ---: | ---: |
| Forward and backward time, in `8 × 4` units | 32.0 | 33.6 | +4.9% |
| CPU loader time per update (historical streaming replay) | 0.41 s | 0.49 s | +0.08 s |

### Recompile-limit requirement

On the GB10 benchmark above, the three mixed-episode shapes (`4`, `12`, `24` cycles) compiled **9 graphs**, exceeding PyTorch's default `torch._dynamo.config.recompile_limit = 8`.
With the default limit, the 24-cycle shape silently fell back to eager execution (`9.70 s` instead of `8.51 s`) because the first memory handoff can have a different backing stride from later handoffs, producing distinct guards for initial, first recurrent, later recurrent, and final cycles.
[`scripts/rlm_sft.py`](../../../../scripts/rlm_sft.py#L180) automatically raises `torch._dynamo.config.recompile_limit` to at least `8 * len(episode_mix)` (preserving larger user settings) across training and validation.

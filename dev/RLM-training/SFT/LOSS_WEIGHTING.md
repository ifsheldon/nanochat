# RLM SFT loss weighting: design discussion

Recorded on November 16, 2026; empirical follow-up added November 29, 2026; updated November 30, 2026 for SFT epoch planning and current CLI/code links.
Status: all three loss-weighting methods (`global-token`, `group-token`, `microbatch`) and single-pass uniformly interleaved mixed-episode training (`plan_sft_epoch`) are implemented, alongside a completed data investigation and two completed Nov 23 streaming mixed-episode SFT runs (`pretrain-1023-c4` step `498` and `pretrain-c511-m128` step `483`).
[`scripts/rlm_sft.py`](../../../scripts/rlm_sft.py) requires an explicit choice through `--loss-weighting {global-token,group-token,microbatch}` (with `global-token` as the recommended default) and a required `--episode-mix`.
Both Nov 23 mixed-episode runs used `--loss-weighting microbatch`; their measured training variance and benchmark regressions supersede the November 16 baseline recommendation, so `microbatch` is no longer recommended for mixed-episode SFT (see the [November 29 empirical follow-up](#empirical-follow-up-november-29-2026-mixed-episode-runs-and-revised-recommendation)).

## Question and current position

How should one optimizer update combine assistant-only losses from microbatches with different episode lengths and different numbers of supervised targets?
The aim is to preserve ordinary chat quality while giving useful training emphasis to answers that follow long inputs.
The [mixed-episode packing discussion](LONG_CONVERSATIONS.md) establishes the data layout; this document considers the loss weighting applied to those batches.

The `microbatch` method averages microbatch mean losses equally.
The `group-token` method uses explicit weights for each episode-length group and normalizes by the total number of supervised targets within each group.
Its initial suggested weights were 88% for four cycles, 6% for twelve cycles, and 6% for twenty-four cycles.
Those weights approximately preserve the example mix's equal-microbatch allocation between groups, but they do not preserve how individual examples are weighted within a group.

The initial preference for `group-token` over `microbatch` was based on making the objective independent of microbatch partitioning.
The November 16 investigation showed a substantial tradeoff: for the measured packing, shifting from `microbatch` to `group-token` (88/6/6) reduces the combined objective coefficient of delayed answers from 2.79% to 1.98%, a relative reduction of about 29%.
Short filler conversations and long multi-turn chats account for most supervised targets in the longer episode groups.
Unusually long individual answers are not the main explanation.

As of November 16, the initial recommendation was to retain equal-microbatch averaging as the comparison baseline and evaluate `group-token` before choosing a replacement.
In the [November 29 empirical follow-up](#empirical-follow-up-november-29-2026-mixed-episode-runs-and-revised-recommendation), measured training logs and `ChatCORE` evaluations of the first two mixed-episode SFT runs (both run with `--loss-weighting microbatch`) show that sparse-microbatch target skew (`94`–`426` vs. `20,090` targets) produces up to `213.7×` per-token gradient amplification through 24 cycles, higher late-training variance, and regressions in ordinary chat, `ARC-Challenge`, and `GSM8K` formatting despite improving delayed-answer cycle-13 validation loss (`-0.312` nats). The revised recommendation is therefore to move away from `--loss-weighting microbatch`: in the short term, compare `--loss-weighting group-token` with gentler long-group weights (e.g., `4:0.94,12:0.03,24:0.03`) against pure global token-mean weighting (`global-token`); in the longer term, use pure `--loss-weighting global-token` ($L_{\mathrm{global}} = \sum_j S_j / \sum_j N_j$) and control delayed-answer emphasis through dataset repetition.

## Terms and example mix

A conversation contains user and assistant turns.
An episode is one packed loader row and may contain several conversations.
A microbatch contains one or more episodes of the same cycle count.
An optimizer update accumulates several microbatches before applying the optimizer.
An episode-length group contains all microbatches of one cycle count within that update.

For microbatch $j$, let $S_j$ be the sum of supervised losses and $N_j$ the number of supervised prediction targets.
Let $A$ be the number of accumulated microbatches and $G_c$ the set of microbatches with $c$ cycles.
All denominators below count supervised targets, not all input positions.

In the recurrent trainer, these targets include assistant text and eligible `<EOM>` readouts.
The rendering mask includes the assistant-end token and Python-call delimiters, but excludes user text, padding, assistant-start tokens, and Python tool outputs.
An internal chunk boundary inside an assistant answer contributes both the preceding text prediction and the next cycle's `<EOM>` prediction of that token.
These are two supervised predictions and both enter $S_j$ and $N_j$.
See [`render_conversation`](../../../nanochat/tokenizer.py#L140) and [`sft_episode_loss` / `eom_supervision`](../../../nanochat/rlm_sft.py#L14-L62).

The discussion uses `4x8:29,12x2:2,24x1:2`:

| Cycles per episode | Episodes per microbatch | Microbatches per update | Chunks per update | Equal-microbatch group coefficient |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 8 | 29 | 928 | 29/33 = 87.88% |
| 12 | 2 | 2 | 48 | 2/33 = 6.06% |
| 24 | 1 | 2 | 48 | 2/33 = 6.06% |
| Total | | 33 | 1,024 | 100% |

With `text_length = 1023`, this is 1,047,552 text positions per nominal update on one worker.
The 6.06% coefficient of a long episode group is shared by every supervised prediction in that group, including shorter conversations packed into its episodes.
It is not reserved for answers belonging to conversations that require that episode length.
The mixed-schedule coefficients in the November 16 investigation below were calculated from a streaming packing replay using the two reductions; they are not measurements from a completed training run.

## Microbatch method: average microbatch means

With `--loss-weighting microbatch`, [`sft_update`](../../../nanochat/rlm_sft.py#L105) backpropagates:

$$
L_{\mathrm{micro}} = \frac{1}{A}\sum_{j=1}^{A}\frac{S_j}{N_j}.
$$

Each microbatch gets the same coefficient, regardless of its supervised-target count.
Within microbatch $j$, each supervised prediction has coefficient $1/(A N_j)$.
Consequently, a target in a sparsely supervised microbatch receives more weight than a target in a densely supervised microbatch.
This is equal weighting of microbatch means, not equal weighting of conversations, episodes, or answers.

Before mixed-episode integration, the imported trainer's logged training loss used a different aggregation:

$$
L_{\mathrm{logged}} = \frac{\sum_j S_j}{\sum_j N_j}.
$$

That historical `loss` field reported the global target-weighted mean across the update.
The trainer now logs the actual optimized objective as `loss` and the global target-weighted mean separately as `token_loss`.
Recurrent validation continues to use total supervised loss divided by total supervised-target count under every training objective.

### Why the original code uses this pattern

The original NanoChat loop in [`scripts/chat_sft.py`](../../../scripts/chat_sft.py) computes a mean loss for each microbatch, divides it by the accumulation count, and immediately backpropagates.
The recurrent trainer's `microbatch` mode follows that pattern while adding recurrent memory and eligible `<EOM>` supervision.
The base model's mean reduction is defined in [`nanochat/gpt.py`](../../../nanochat/gpt.py).

Equal-microbatch averaging is equivalent to a global token mean when every microbatch contains the same number of supervised targets, as in a fully supervised fixed-size batch with no ignored targets.
Assistant-only SFT breaks that assumption: equal input lengths can have different amounts of user text, assistant text, tool output, and padding.
The original chat trainer also logs a smoothed last-microbatch loss, whereas the imported recurrent trainer historically reported the target-weighted update aggregate above.

## Group-token method: explicit group weights and token normalization

For each episode-length group, define:

$$
L_c = \frac{\sum_{j\in G_c} S_j}{\sum_{j\in G_c} N_j}.
$$

With `--loss-weighting group-token`, the objective is:

$$
L_{\mathrm{group}} = \sum_c \alpha_c L_c,
\qquad
\alpha_c \geq 0,
\qquad
\sum_c \alpha_c = 1
$$

(renormalized across present groups if a remainder update omits one group).
The initial suggested starting point on November 16 was:

$$
L_{\mathrm{group}} = 0.88 L_4 + 0.06 L_{12} + 0.06 L_{24}.
$$

These example weights are a proposal, not an empirically determined optimum or a trainer default.
They approximate the 29/33, 2/33, and 2/33 coefficients of the example mix.
The CLI requires explicit `--group-loss-weights`, for example `4:0.94,12:0.03,24:0.03`.

The main rationale is to separate desired training emphasis from the microbatch sizes used to fit GPU memory.
For the same examples, same episode assignments, and fixed group weights, repartitioning a group into different microbatches preserves the mathematical objective.
This does not imply that changing the packing, examples, episode lengths, or update boundaries leaves the objective unchanged.

The implementation stages a planned update's CPU input and target tensors and counts each group's targets before scaling its backward passes.
It transfers and backpropagates one microbatch at a time, retaining only that microbatch's recurrent graph on the GPU.
With $N_c=\sum_{j\in G_c}N_j$ counted from the masks and EOM eligibility, each microbatch backpropagates $(\alpha_c / \text{weight\_norm}) S_j / N_c$ immediately.

### Why this differs from the microbatch method

Both expressions contain a loss sum divided by a target count, but those quantities cover different sets of predictions.
For two microbatches in one group, the equal-microbatch within-group average is:

$$
\frac{1}{2}\left(\frac{S_1}{N_1}+\frac{S_2}{N_2}\right),
$$

while group-token normalization uses:

$$
\frac{S_1+S_2}{N_1+N_2}.
$$

For a microbatch with 100 targets and mean loss 2, and another with 900 targets and mean loss 4, the equal-microbatch within-group average is 3 and the group-token mean is 3.8.
The first gives each microbatch equal weight; the second gives each target equal weight within the group.

Changing microbatch sizes exposes a separate difference:

| Mix, with the same 1,024 chunks per update | Microbatch coefficients for 4 / 12 / 24 cycles | Example group-token coefficients (`88/6/6`) |
| --- | --- | --- |
| `4x8:29,12x2:2,24x1:2` | 87.88% / 6.06% / 6.06% | 88% / 6% / 6% |
| `4x4:58,12x2:2,24x1:2` | 93.55% / 3.23% / 3.23% | 88% / 6% / 6% |

Under the `microbatch` method, splitting 4-cycle episodes into smaller microbatches increases that group's coefficient even though no additional short examples were processed.

### Comparison of alternatives

| Consideration | Equal microbatch means (`microbatch`) | Explicit group weights (`group-token`) | One global token mean (`global-token`) |
| --- | --- | --- | --- |
| Equal unit | Microbatch mean | Supervised target within a group | Supervised target across the update |
| Group allocation | Determined by microbatch counts | Explicit $\alpha_c$ | Determined by supervised-target counts |
| Repartition the same examples into microbatches | Can change the objective | Preserves it within fixed groups | Preserves it |
| Sparse microbatch | Same coefficient as a dense microbatch | Smaller contribution within its group | Smaller contribution across the update |
| Packing effects | Affect both target weights and which examples share a mean | Affect group membership and which conversations supply its targets | Affect examples included, without a group quota |
| Backward bookkeeping | Stream or stage one microbatch at a time | Need group target totals | Need update target total |
| Main advantage | Simple and gives sparse microbatches extra emphasis | Deliberate group allocation independent of microbatch sizes | Uniform `1.0×` per-target weight with zero amplification spikes |
| Main concern here | Extreme gradient spikes (`up to 214×`) + batching dependence | Fillers and multi-turn chats share the long-group allocation | Sparse delayed answers stay at natural mixture share (`0.218%`) unless repeated in data |

The global alternative is $L_{\mathrm{global}}=\sum_j S_j/\sum_j N_j$, the same form as the recurrent trainer's `token_loss` and validation metric, implemented as `--loss-weighting global-token` (the recommended default selector).

## Investigation on the actual SFT mixture (November 16, 2026)

The investigation tested the concern that long answers and shorter fillers could dominate sparse answers within an episode-length group.
It measured both source conversations and packed batches from the earlier Nov 16 streaming `sft_mixed_episode_loader` replay.

### Data and procedure

| Source | Unique conversations | Repetitions in the mixture | Mixture entries |
| --- | ---: | ---: | ---: |
| SmolTalk train | 460,341 | 1 | 460,341 |
| MMLU auxiliary train | 99,842 | 3 | 299,526 |
| GSM8K train | 7,473 | 4 | 29,892 |
| Total | 567,656 | | 789,759 |

Every unique conversation was tokenized with the `pretrain-2` SFT run's tokenizer; this was not a sample.
The replay used one worker, 1,023-token chunks, the 100-conversation short buffer, and `4x8:29,12x2:2,24x1:2`.
The streaming loader completed 498 whole updates and stopped at 790,771 consumed entries, reaching `2,841` of `2,852` unique `5–12c` conversations and `994` of `1,145` `13–24c` conversations. (Note: the later single-pass [`plan_sft_epoch`](LONG_CONVERSATIONS.md#current-implementation-plan_sft_epoch--render_sft_planned_updates) eliminates that epoch-boundary spillover and covers all `789,738` eligible mixture entries exactly once in `499` updates.)

For classification, a short conversation fits the four-cycle rendered row capacity of 4,093 tokens (including shifted target). A delayed-answer conversation has one assistant turn and no supervised target inside that four-cycle window.

### Answer-length distributions

Lengths below are supervised targets per assistant turn, including `<|assistant_end|>` and GSM8K Python-call delimiters (excluding `<EOM>` readouts).

| Conversation group | Unique conversations | Assistant turns | Median | 90th percentile | 99th percentile |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolTalk fitting 4 cycles | 456,322 | 1,022,960 | 289 | 446 | 596 |
| Delayed answer requiring 12 cycles | 2,395 | 2,395 | 183 | 291 | 368 |
| Delayed answer requiring 24 cycles | 1,145 | 1,145 | 195 | 314 | 449 |
| Long multi-turn chat requiring 12 cycles | 449 | 5,336 | 366 | 463 | 650 |
| Other single-answer conversation requiring 12 cycles | 8 | 8 | 2,257 | 3,214 | 4,313 |
| Conversation longer than 24 cycles | 22 | 22 | 227 | 355 | 421 |
| MMLU | 99,842 | 99,842 | 2 | 2 | 2 |
| GSM8K | 7,473 | 7,473 | 92 | 161 | 235 |

A typical long multi-turn conversation contains 12 answers and 4,316 supervised targets in total, compared with a single delayed answer of roughly 180 to 200 targets.
Of the 22 conversations beyond 24 cycles, cropping leaves a partial answer with 190 targets in one and no supervised answer in the other 21.

### Supervision after packing

Summed across the 498-update streaming replay (including `<EOM>` readouts):

| Source of supervised targets | 12-cycle episode group | 24-cycle episode group |
| --- | ---: | ---: |
| Short conversations, all sources | 73.96% | 51.46% |
| Long multi-turn conversations requiring 12 cycles | 17.09% | 38.90% |
| Delayed answers requiring 12 cycles | 8.91% | 3.01% |
| Delayed answers requiring 24 cycles | 0% | 6.18% |
| Other single-answer conversations and cropped overflow | 0.04% | 0.45% |

Short conversations supply `73.96%` of targets in 12-cycle episodes (`82.20%` even restricting to episodes containing a delayed answer) and `51.46%` in 24-cycle episodes.

| Microbatch shape | Mean targets | 10th percentile | Median | 90th percentile |
| --- | ---: | ---: | ---: | ---: |
| 8 episodes × 4 cycles | 20,090 | 17,644 | 20,128 | 22,492 |
| 2 episodes × 12 cycles | 3,954 | 1,171 | 3,064 | 8,019 |
| 1 episode × 24 cycles | 3,256 | 426 | 2,067 | 7,626 |

![Answer lengths and supervision sources in mixed SFT episodes](assets/rlm-sft-loss-weighting.svg)

### Effect on objective coefficients

For conversation class $q$ with $N_{q,j}$ targets in microbatch $j$, total coefficient $w_{\mathrm{micro},q} = \frac{1}{A}\sum_j \frac{N_{q,j}}{N_j}$ vs. $w_{\mathrm{group},q} = \sum_c \alpha_c\frac{\sum_{j\in G_c}N_{q,j}}{\sum_{j\in G_c}N_j}$ averaged over the 498 replay updates:

| Conversation class | Equal microbatch means | Proposed 88% / 6% / 6% |
| --- | ---: | ---: |
| Delayed answers requiring 12 cycles | 1.787% | 1.282% |
| Delayed answers requiring 24 cycles | 1.000% | 0.698% |
| Both delayed-answer groups combined | **2.787%** | **1.980%** |

Exact 29/33, 2/33, and 2/33 group weights with within-group token normalization give 2.000%, showing the reduction comes from within-group target normalization rather than weight rounding. The long multi-turn class's coefficient rises from 1.473% to 2.084%.

## Implemented integration

[`scripts/rlm_sft.py`](../../../scripts/rlm_sft.py) uses single-pass uniformly interleaved epoch planning (`plan_sft_epoch` and `render_sft_planned_updates` in [`nanochat/sft_dataloader.py`](../../../nanochat/sft_dataloader.py)) in one process, with required `--episode-mix` and `--loss-weighting {global-token,group-token,microbatch}` options:

- `--loss-weighting` is required on the CLI (`global-token` listed first as the recommended default).
- `--group-loss-weights` is required for `group-token` and rejected for `global-token` and `microbatch`. Weights must be finite, nonnegative, sum to `1`, and match `--episode-mix` cycle keys; any planned update where present groups have zero total weight is skipped from `active_updates`, and present-group weights renormalize when a remainder update omits one group.
- Planned 1-cycle-only updates temporarily freeze `summary_embedding` without disturbing Adam moments.
- Optional `--total-batch-size` inherits from pretraining when omitted and must equal `sum(cycles * batch_size * microbatches) * text_length`; it serves as the target allocated-position budget around which uniform interleaving plans the epoch.
- `updates.jsonl` logs the optimized scalar as `loss`, the global supervised-target mean as `token_loss`, and `episode_groups[cycles]` with group token-mean `loss`, `supervised_targets`, `cycle_losses`, and `cycle_supervised_targets` (emitting JSON `null` whenever a group or cycle has `0` supervised targets).
- Validation uses single-cursor non-wrapping `sft_mixed_episode_loader(..., allow_wrap=False)` (or skips validation dataset construction and all eval when `--eval-every -1`), always computing a global supervised-target mean.
- Base LRs (`--embedding-lr`, etc.) are passed **unscaled** (matching `scripts/chat_sft.py`, without pretraining's `sqrt(total_batch_size / 524_288)` factor).
- `run.json` records `sft_config` and `epoch_plan`; checkpoint `memory_contract.gradient_horizons` stores all selected cycle counts. See [SFT settings](SFT_SETTINGS.md) for complete contract details.

## Empirical follow-up (November 29, 2026): mixed-episode runs and revised recommendation

### Actual objective used and measured per-token amplification

Both mixed-episode SFT checkpoints published after the November 16 analysis ran on Nov 23 with `--loss-weighting microbatch` (`group_loss_weights: null`):

- **`pretrain-1023-c4`** (`1023` text / `512` memory, `498` updates): `--episode-mix 4x8:29,12x2:2,24x1:2`, `--loss-weighting microbatch`.
- **`pretrain-c511-m128`** (`511` text / `128` memory, `483` updates): `--episode-mix 4x16:29,12x4:2,24x2:2`, `--loss-weighting microbatch`.

For comparison, the earlier **Old RLM `1023/512`** run (step `504`, pre-`--loss-weighting`, fixed `4x8:32`) also averaged microbatch means `(loss / 32)`, but over homogeneous 4-cycle microbatches (~`18K`–`20K` supervised targets each).

Under `--loss-weighting microbatch`, each supervised prediction in microbatch $j$ receives coefficient $1 / (A \cdot N_j)$. Across the `498`-update `4x8:29,12x2:2,24x1:2` replay (`packed.json`) and the actual `pretrain-1023-c4` updates log (`4c` mean update targets `582,614`; `24c` per-update targets `min = 486`, `p10 = 1,349`, `median = 5,936`, `mean = 6,513`; `24x1` per-microbatch targets `min = 94`, `p10 = 426`, `median = 2,067`, `mean = 3,256`), target-count skew produces large per-token gradient-weight spikes relative to an average 4-cycle token:

| Weighting rule | `24c / 4c` token weight (median) | `24c / 4c` token weight (p10) | Worst-case `24c / 4c` token weight | Delayed-answer coeff (12c + 24c) |
| --- | ---: | ---: | ---: | ---: |
| `--loss-weighting microbatch` (`A = 33`) | `9.7×` | `47.2×` | **`213.7×`** (`94`-target `24x1`; `12x2` min `99` gives `202.9×`) | `2.787%` |
| `--loss-weighting group-token` (`4:0.88,12:0.06,24:0.06`) | `6.7×` | `29.4×` | **`81.7×`** (update with `486` total `24c` targets) | `1.980%` |
| `--loss-weighting group-token` (`4:0.94,12:0.03,24:0.03`) | `3.1×` | `13.8×` | **`38.3×`** (update with `486` total `24c` targets) | `0.990%` |
| Global token mean (`--loss-weighting global-token`) | **`1.0×`** | **`1.0×`** | **`1.0×`** (`4c/12c/24c` pooled target shares: `97.58% / 1.33% / 1.09%`) | `0.218%` |

The amplification from `--loss-weighting microbatch` is directly visible in `pretrain-1023-c4/sft/updates.jsonl` throughout training, including late in LR warmdown:

- Update `221`: optimized `loss = 1.1342` vs. global `token_loss = 1.0312` (`+0.1031` gap; Group `24c = 2.399` across `810` targets).
- Update `400`: `loss = 1.0391` vs. `token_loss = 0.9666` (`24c = 1.830` across `824` targets).
- Update `407`: `loss = 1.0403` vs. `token_loss = 0.9513` (`24c = 2.037` across `842` targets).
- Update `491`: `loss = 1.0147` vs. `token_loss = 0.9257` (`+0.0889` gap; `24c = 1.590` across `1,682` targets).
- Over the final 50 updates, the standard deviation of `loss` nearly doubled relative to Old fixed-4c SFT (`0.0273` vs. `0.0156`).

In `pretrain-c511-m128/sft/updates.jsonl`, sparse `24c` gradients compounded with several other SFT instabilities: Update `1` hit five `17.2`–`18.2` nat cycles in Group `24c`, and on Update `2` the overall loss jumped from `1.609` to `5.147` strictly on recurrent cycles $c \geq 2$ while Cycle `1` remained flat. See [SFT code audit and instability analysis](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md) for the full causal trace.

### Evaluation evidence: delayed-answer gains vs. ordinary-chat and format regressions

Comparing **Old RLM `1023/512`** (`step 504`) against **New `pretrain-1023-c4`** (`step 498`):

- **Identical 33-batch mixed SFT validation (`4x8:29,12x2:2,24x1:2`)**: Old scored `0.8814` overall (`4c = 0.8756`, `12c = 1.0395`, `24c = 0.9066`, cycle `13 = 1.615`), whereas New scored `0.9315` overall (`4c = 0.9263`, `12c = 1.0784`, `24c = 0.9447`, **cycle `13 = 1.303`**): `-0.312` nats better on delayed-answer cycle 13, `+0.050` nats worse on ordinary 4-cycle turns.
- **Per-source 4-cycle validation**: New regressed on `SmolTalk_test` (`0.9258` vs. `0.8759`), while beating Old on `MMLU_test` (`0.6910` vs. `0.7212`) and `GSM8K_test` (`0.8001` vs. `0.9105`).
- **Full 5-task `ChatCORE`**:

| Task | Old RLM `1023/512` (`step 504`) | New `pretrain-1023-c4` (`step 498`) | New − Old |
| --- | ---: | ---: | ---: |
| `ARC-Easy` (`2,376`) | `59.05%` (`1,403`) | `58.46%` (`1,389`) | `-0.59 pp` |
| `ARC-Challenge` (`1,172`) | `47.87%` (`561`) | `42.83%` (`502`) | `-5.03 pp` |
| `MMLU` (`14,042`) | `35.59%` (`4,997`) | `36.48%` (`5,122`) | `+0.89 pp` |
| `GSM8K` (`1,319`) | `12.05%` (`159`) | `6.75%` (`89`) | `-5.31 pp` |
| `HumanEval` (`164`) | `9.76%` (`16`) | `10.98%` (`18`) | `+1.22 pp` |
| **`ChatCORE` (centered)** | **`0.2236`** | **`0.2028`** | **`-0.0208`** |

On `GSM8K` greedy free-form generation (`N = 300`, `seed = 42`), New drifted into `SmolTalk`-style prose openers `31.3%` of the time vs. `10.0%` for Old, omitting `<|python_start|>` on `39.3%` (`118/300`) vs. `18.3%` (`55/300`). Conditioned on invoking `<|python_start|>`, New outperformed Old (`20/182 = 10.99%` vs. `25/245 = 10.20%`); without the calculator, accuracy collapsed to `1/118 = 0.85%`. On `ARC-Challenge` (`1,172` items, all within Cycle 1), New's choice distributions flattened (`mean_p_pred = 0.5995` vs. `0.6673`), ranking the gold choice second on `131` of `203` Old-only misses. (Pre-SFT `pretrain-2` vs. `pretrain-1023-c4` `ARC-Challenge` baselines remain open.)

### Rationale and revised recommendation

- Stop using `--loss-weighting microbatch` for mixed-episode SFT.
- Code fixes already landed on branch `rlm`: `--loss-weighting global-token` is implemented and set as the recommended default selector; `batch_scale` has been removed in `scripts/rlm_sft.py` (matching `scripts/chat_sft.py`); and `plan_sft_epoch` + FIFO `pop_long_fifo` eliminate queue starvation and epoch-end stranding ([SFT Audit Section 3](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#3-detailed-walkthrough-and-resolution-status-of-the-four-audited-codebase-bugs)).
- Remaining experimental comparisons (see [SFT experiments TODO](EXPERIMENTS_TODO.md)): compare `--loss-weighting group-token` (`4:0.94,12:0.03,24:0.03`) vs. pure `--loss-weighting global-token` (with optional `--warmup-ratio 0.05`, SFT gradient clipping, and delayed-answer dataset repetition inside `TaskMixture`, analogous to `MMLU ×3` and `GSM8K ×4` in [`scripts/chat_sft.py`](../../../scripts/chat_sft.py#L306-L310) and [`scripts/rlm_sft.py`](../../../scripts/rlm_sft.py#L185-L189)).

## Evidence and local artifacts

The November 16 measurement records source revision `e2278df6b42e0dde8998ff276ddb9c1267d9f1bc` and tokenizer SHA-256 `387cfc082b0bee45467774fd6f1310a922ad170886a58ccddcb468f275e06a6c`. Local ignored artifacts sit under `training_run/sft-answer-analysis-20261116/` (`analyze.py`, `raw.json`, `packed.json`, `microbatches.npz`, `verification.log`, `plot.py`) and `training_run/nanochat-rlm/` (`sft/`, `pretrain-1023-c4/sft/`, `pretrain-c511-m128/sft/`). See also [GitHub Issue #1 comment](https://github.com/ifsheldon/nanochat/issues/1#issuecomment-7254562247).

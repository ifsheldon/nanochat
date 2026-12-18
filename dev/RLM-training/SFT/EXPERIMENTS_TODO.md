# RLM SFT Experiments TODO

Recorded on November 29, 2026; updated November 30, 2026 to reflect completed `global-token` / `plan_sft_epoch` (`#14`) / `--eval-every -1` (`#26`) / nullable cycle metrics (`#25`) code changes.
On December 16, 2026, the [#41](https://github.com/ifsheldon/nanochat/issues/41) review identified one fresh Base pretraining run (4G.0) and three SFT runs (4G.1, 4H.1 and 4H.2).
The December 18 [evening update](../../meeting-notes/2026-12-18.md#evening-update) moved all three SFT runs to the same Plus release.
For the H100 runs, start at [Plus data preflight](#plus-data-preflight) and use the commands immediately below it.
The commands for retired experiments below document historical settings.
Living experiment checklist accompanying [`SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md`](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md) and [`LOSS_WEIGHTING.md`](LOSS_WEIGHTING.md).

## Current Baseline Reference

All completed SFT baselines start from step `5574` pretraining checkpoints on the `789,759`-conversation mixture (`SmolTalk train + MMLU auxiliary_train x3 + GSM8K train x4`), evaluated on `ChatCORE` (`bfloat16`, `sdpa`, categorical `--batch-size 32`, greedy `temperature=0.0`, `max_new_tokens=512`, `seed=42`):

| Run | Profile (`text / mem`) | SFT Mix & Loss Weighting | Val Loss | `ARC-E` | `ARC-C` | `MMLU` | `GSM8K` | `HumanEval` | `ChatCORE` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Old RLM `1023/512`** (`step 504`) | `1023 / 512` | Fixed `4x8:32`, `microbatch` | `0.867` *(4c)* | `59.05%` | `47.87%` | `35.59%` | `12.05%` | `9.76%` | `0.2236` |
| **New `pretrain-1023-c4`** (`step 498`) | `1023 / 512` | `4x8:29,12x2:2,24x1:2`, `microbatch` | `0.931` *(mixed)* | `58.46%` | `42.83%` | `36.48%` | `6.75%` | `10.98%` | `0.2028` |
| **New `pretrain-c511-m128`** (`step 483`) | `511 / 128` | `4x16:29,12x4:2,24x2:2`, `microbatch` | `1.161` *(mixed)* | `36.87%` | `32.51%` | `30.62%` | `1.52%` | `6.10%` | `0.0819` |

*(Note: under the current [`plan_sft_epoch`](../../../nanochat/sft_dataloader.py#L496) single-pass planner, a full epoch on the `789,738` eligible entries plans **`499` updates** for `1023-c4` and **`483` updates** for `c511-m128` with zero long-conversation stranding.)*

## Overview Checklist

| ID | Status | Related Audit Section | Key Change | Prerequisite | Primary Question |
| --- | --- | --- | --- | --- | --- |
| **Exp 1A** | `[ ]` | [Audit Section 1](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#1-extreme-gradient-weight-imbalance-under---loss-weighting-microbatch) | `--loss-weighting group-token --group-loss-weights 4:0.94,12:0.03,24:0.03` | Check delayed answers on the stabilized runs first. | Does removing `214×` sparse-microbatch spikes recover `GSM8K`/`ARC-C` while keeping delayed-answer cycle-13 retention (`-0.312` nats)? |
| **Exp 1B** | [1B-i completed](https://github.com/ifsheldon/nanochat/issues/4#issuecomment-7771262317) · 1B-ii pending | [Audit Section 1](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#1-extreme-gradient-weight-imbalance-under---loss-weighting-microbatch) | `--loss-weighting global-token` (`1B-i` raw mix; `1B-ii` + delayed-answer repetition) | Check delayed answers before repeating training examples. | Can pure uniform per-token loss (`1.0×`) + dataset repetition match or beat group weighting without gradient amplification? |
| **Exp 2A** | [511/128 completed](https://github.com/ifsheldon/nanochat/issues/5#issuecomment-7771263487) · [1023/512 retired](https://github.com/ifsheldon/nanochat/issues/5#issuecomment-7771113970) | [Audit Section 2](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#2-sft-updates-498-vs-504-vs-574-warm-started-adamw-and-original-nanochat-sft) & [Section 4](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#4-why-pretrain-c511-m128-blew-up-on-sft-step-2-1609--5147) | Unscaled SFT LRs (`batch_scale` removed in [`scripts/rlm_sft.py`](../../../scripts/rlm_sft.py#L159-L175), `--warmup-ratio 0.0`) | Unscaled rates with no warmup | Does matching `chat_sft.py` unscaled LRs alone prevent early recurrent spikes (`c511-m128`) and calm special-token norm growth? |
| **Exp 2B** | [Completed](https://github.com/ifsheldon/nanochat/issues/5#issuecomment-7771264054) | [Audit Section 2](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#what-warm-started-adamw-load_optimizer1-warmup_ratio00-init_lr_frac08-historical-batch_scalesqrt2-did) & [Section 4](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#4-why-pretrain-c511-m128-blew-up-on-sft-step-2-1609--5147) | Unscaled SFT LRs + `--warmup-ratio 0.05` in CLI | Both models ran. The 1023/512 run diverged. | Does seeding AdamW (`beta2=0.995`) with a ~25-step warmup prevent `summary_embedding` / `smear_params` / special-token overshoot while keeping `--load-optimizer 1`? |
| **Exp 4A** | [Retired](https://github.com/ifsheldon/nanochat/issues/6#issuecomment-7771115154) | [Audit Section 4](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#4-why-pretrain-c511-m128-blew-up-on-sft-step-2-1609--5147) | 10-step smoke test: `c511-m128` + `global-token` + `plan_sft_epoch` FIFO + explicit `1.413×` LR flags (`--warmup-ratio 0.0`) | The old LR multiplier was removed. | Does cutting `microbatch`'s `5.4×` Update-1 `g24` weight alone stop the Step-2 blowup? |
| **Exp 4B** | [Retired](https://github.com/ifsheldon/nanochat/issues/6#issuecomment-7771115539) | [Audit Section 4](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#causal-chain) | 10-step smoke test: default unscaled SFT LRs (`--warmup-ratio 0.0`, preview of `Exp 2A`) | Covered by 511/128 2A. | Does dropping `batch_scale` stop Cycles $\geq 2$ oscillation on Updates `1–10` without warmup? |
| **Exp 4C** | [Retired](https://github.com/ifsheldon/nanochat/issues/6#issuecomment-7771115929) | [Audit Section 4](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#causal-chain) | 40-step smoke test: default unscaled SFT LRs + `--warmup-ratio 0.625 --warmdown-ratio 0.0` (preview of `Exp 2B`) | Covered by 511/128 2B. | Does a real 25-step warmup eliminate Update `1–40` spikes across `summary_embedding`, `smear_params`, and special tokens? |
| **Exp 4D** | [Completed](https://github.com/ifsheldon/nanochat/issues/6#issuecomment-7771265143) | [Audit Section 4](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#exact-empirical-signature-in-training_runnanochat-rlmpretrain-c511-m128sftupdatesjsonl) | Full epoch (`--num-iterations -1`) on `c511-m128` (`4x16:29,12x4:2,24x2:2`) with Stage-1 winner | Full mixed run with the 4F stabilizers | Does late warmdown drift (`u421 → u483`) disappear, and how far does `ChatCORE` recover above `0.0819`? |
| **Exp 4E** | [Moved to 4H.1](https://github.com/ifsheldon/nanochat/issues/6#issuecomment-7771116386) | [Audit Section 4](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#causal-chain) | Full epoch fixed-4c `c511-m128` baseline (`--episode-mix 4x16:32`, `global-token`, unscaled + `--warmup-ratio 0.05`, also tracked in [`#45`](https://github.com/ifsheldon/nanochat/issues/45)) | Run once under [#45](https://github.com/ifsheldon/nanochat/issues/45). | What is the healthy `511/128` `ChatCORE` ceiling without `4c -> 24c` mixed-episode unrolling? |
| **Exp 4F** | [Completed](https://github.com/ifsheldon/nanochat/issues/6#issuecomment-7771265498) | [Audit Section 4](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#causal-chain) & [Section 5](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#5-safeguard-gaps-audited-on-nov-29--resolution-status) | `--load-optimizer 1 --max-grad-norm 1.0 --init-lr-frac 0.4 --shuffle-rows` | Implemented in `2f625df` ([#47](https://github.com/ifsheldon/nanochat/issues/47)) | Stabilized `1023/512` (`0.916`), `511/256` (`0.916`), and `511/128` (`0.946`) mixed SFT |
| **4G · Base ~2K** | `[ ]` | [#44](https://github.com/ifsheldon/nanochat/issues/44) | Pretrain d24 from scratch, then run cropped Base SFT at `--init-lr-frac 0.4 --warmup-ratio 0.05` | Shared tokenizer and ClimbMix data | Establish the 2,048-token Base control for 4H. |
| **4H · RLM ~2K** | `[ ]` | [#45](https://github.com/ifsheldon/nanochat/issues/45) | Fixed four-cycle `511/128` and `511/256` SFT with the 4G schedule, shuffled rows and clipping at 1.0 | Both pretrained in [#42](https://github.com/ifsheldon/nanochat/issues/42), use complete checkpoints with optimizer state | Compare memory widths at fixed length and each model against its mixed run. |

## Shared Measurement Protocol

For RLM comparisons against Old `step 504`, New `step 498`, and New `step 483`, hold the corresponding pretraining checkpoint (`step 5574`), tokenizer, `seed=42`, `--total-batch-size`, `--num-iterations -1` and `ChatCORE` settings fixed.
Record the following four measurements for each RLM run.
For Base, use the 4G.0 checkpoint and report the measurements specified in [#44](https://github.com/ifsheldon/nanochat/issues/44).

1. **Training logs (`updates.jsonl`) & checkpoint weights**:
   - Early updates `1–10` per-group and per-cycle losses (note: cycles/groups with zero supervised targets now serialize `null` rather than `0.0`, alongside `cycle_supervised_targets`, `allocated_text_positions`, and `non_padding_text_positions`).
   - Late-run volatility: standard deviation of `loss` over the final `50` updates (`0.0156` Old vs. `0.0273` New `1023-c4`) and spikes in `loss − token_loss`.
   - Final checkpoint norms: `value_embeds.1.weight` and `transformer.wte.weight` special tokens `32760–32767`, `smear_gate.weight`, and `x0_lambdas`.
2. **Controlled validation**:
   - Identical 33-batch mixed validation (`4c`, `12c`, `24c`, and delayed-answer cycle `13`, compared against Old `1.615` / New `1.303`). *(Note: Stage-1 smoke tests with `--eval-every -1` skip validation dataset construction and final eval.)*
   - Per-source 4-cycle validation (`SmolTalk_test`, `MMLU_test`, `GSM8K_test`).
3. **Full 5-task `ChatCORE` + generation diagnostics**:
   - `ARC-Easy`, `ARC-Challenge` (including `mean_p_pred` and `mean_ent`), `MMLU`, `GSM8K` (including `<|python_start|>` invocation rate and `####` compliance), and `HumanEval` (including AST validity).
4. **Held-out long-conversation memory ablation** *(once held-out evaluation set is constructed)*:
   - Intact vs. shuffled/reset recurrent memory on delayed-answer conversations to confirm learned memory usage rather than filler packing effects.

---

## 1. Issue 1: SFT Loss Weighting Experiments

**Related audit sections**:
- [Section 1: Extreme Gradient-Weight Imbalance Under `--loss-weighting microbatch`](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#1-extreme-gradient-weight-imbalance-under---loss-weighting-microbatch)
- [Measured Target-Count Skew in `4x8:29,12x2:2,24x1:2`](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#measured-target-count-skew-in-4x82912x2224x12)
- [Visible Impact in `pretrain-1023-c4` Logs and Evaluations](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#visible-impact-in-pretrain-1023-c4-logs-and-evaluations)
- [`LOSS_WEIGHTING.md` — Rationale and revised recommendation](LOSS_WEIGHTING.md#rationale-and-revised-recommendation)

### TODO 1A — Immediate Path: `--loss-weighting group-token` with Gentler Long-Group Weights

- `[ ]` Re-run SFT on `pretrain-1023-c4` (`4x8:29,12x2:2,24x1:2`) and `pretrain-c511-m128` (`4x16:29,12x4:2,24x2:2`) using `--loss-weighting group-token --group-loss-weights 4:0.94,12:0.03,24:0.03`.
- `[ ]` *(Optional secondary point if needed)* Compare `4:0.88,12:0.06,24:0.06` against `4:0.94,12:0.03,24:0.03` to separate group-normalization vs. `6%` vs. `3%` long-group allocation.

**Rationale**: Under `microbatch`, a single sparse `94`-target `24x1` batch receives `213.7×` higher per-token gradient weight than an average `4x8` token (`20,090` targets). Pooling targets within each cycle group via `group-token` eliminates intra-group microbatch sparsity variance, while `4:0.94,12:0.03,24:0.03` keeps `94%` of gradient mass on `4c` (protecting ordinary `SmolTalk`, `MMLU`, and `GSM8K`), cuts worst-case `24c/4c` per-token ratio from `81.7×` (under `88/6/6`) to `38.3×` (`3.1×` median), and retains a `0.990%` delayed-answer coefficient (vs. `0.218%` raw token share).

```bash
# Example for pretrain-1023-c4 (uniformly interleaved 499-update epoch)
NANOCHAT_RUN_NAME=nanochat-rlm uv run --no-sync python -m scripts.rlm_sft \
    --checkpoint-dir training_run/nanochat-rlm/pretrain-1023-c4/train/checkpoints \
    --output-dir training_run/nanochat-rlm/pretrain-1023-c4/sft-group-94-3-3 \
    --episode-mix 4x8:29,12x2:2,24x1:2 \
    --loss-weighting group-token \
    --group-loss-weights 4:0.94,12:0.03,24:0.03 \
    --eval-batches 33
```

### TODO 1B — Cleaner Long-Term Solution: `--loss-weighting global-token` (+ Dataset Repetition)

- `[x]` **1B-i (Pure global token-mean baseline on existing mixture)**: Run `--loss-weighting global-token` on `pretrain-1023-c4` (`4x8:29,12x2:2,24x1:2`) and `pretrain-c511-m128` (`4x16:29,12x4:2,24x2:2`) to establish the zero-amplification baseline (`1.0×` weight per supervised prediction across all groups: `97.58%` / `1.33%` / `1.09%`, delayed answers `0.218%`). [Completed](https://github.com/ifsheldon/nanochat/issues/4#issuecomment-7771262317)
  *(Status: `--loss-weighting global-token` and single-pass `plan_sft_epoch` uniform interleaving are implemented and tested. If isolating loss weighting at the Nov 23 runs' old `batch_scale` LRs rather than the current unscaled SFT default, add the explicit scaled LR flags documented in [Section 2](#reproducing-the-old-batch_scale-lrs-via-cli).)*
- `[ ]` **1B-ii (Global token mean + delayed-answer dataset repetition)**: Repeat the `3,540` fully-fitting delayed-answer conversations (`4×`–`8×` in `TaskMixture`, analogous to `MMLU ×3` and `GSM8K ×4` in [`scripts/chat_sft.py`](../../../scripts/chat_sft.py#L306-L310)) while optimizing pure `--loss-weighting global-token`; uniform full-budget interleaving in [`plan_sft_epoch`](../../../nanochat/sft_dataloader.py#L496) automatically absorbs all repeated long rows across the epoch without stranding them at the end.

**Rationale**: Decouples delayed-answer training emphasis from per-batch loss scaling. Every supervised token contributes weight $1 / \sum_j N_j$ with zero sparse-batch variance spikes, and any extra emphasis on multi-cycle delayed answers comes cleanly from higher example frequency rather than amplified per-token gradients.

```bash
# Example for Exp 1B-i (unmodified mixture, default unscaled SFT LRs)
NANOCHAT_RUN_NAME=nanochat-rlm uv run --no-sync python -m scripts.rlm_sft \
    --checkpoint-dir training_run/nanochat-rlm/pretrain-1023-c4/train/checkpoints \
    --output-dir training_run/nanochat-rlm/pretrain-1023-c4/sft-global-token \
    --episode-mix 4x8:29,12x2:2,24x1:2 \
    --loss-weighting global-token \
    --eval-batches 33
```

---

## 2. Issue 2: SFT LR Scaling & Warmup Experiments

**Related audit sections**:
- [Section 2: SFT Updates (`498` vs. `504` vs. `574`), Warm-Started AdamW, and Original NanoChat SFT](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#2-sft-updates-498-vs-504-vs-574-warm-started-adamw-and-original-nanochat-sft)
- [What Warm-Started AdamW (`load_optimizer=1`, `warmup_ratio=0.0`, `init_lr_frac=0.8`, historical `batch_scale=sqrt(2)`) Did](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#what-warm-started-adamw-load_optimizer1-warmup_ratio00-init_lr_frac08-historical-batch_scalesqrt2-did)
- [Comparison Against Original NanoChat SFT (`scripts/chat_sft.py`)](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#comparison-against-original-nanochat-sft-scriptschat_sftpy)
- [Section 4: Why `pretrain-c511-m128` Blew Up on SFT Step 2 (`1.609 → 5.147`)](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#4-why-pretrain-c511-m128-blew-up-on-sft-step-2-1609--5147)

**Implemented code baseline (`batch_scale` removed in SFT)**: [`scripts/rlm_sft.py`](../../../scripts/rlm_sft.py#L159-L175) passes unscaled base LRs (`embedding_lr`, `unembedding_lr`, `matrix_lr`, `scalar_lr`) directly to `model.setup_optimizer`, matching [`scripts/chat_sft.py`](../../../scripts/chat_sft.py#L271) while keeping `batch_scale` in pretraining [`nanochat/rlm_training.py`](../../../nanochat/rlm_training.py#L136-L144). `--warmup-ratio` remains `0.0` by default in code so `Exp 2A` vs. `Exp 2B` differ by one CLI flag.

### Reproducing the Old `batch_scale` LRs via CLI

Because `scripts/rlm_sft.py` uses unscaled LRs by default, any experiment intentionally keeping the old `batch_scale = sqrt(total_batch_size / 524_288)` multiplier (such as **`Exp 4A`**, or a `batch_scale`-matched `Exp 1A`/`1B`) must pass the scaled LRs explicitly:

| Run (`total_batch_size`, `batch_scale`) | Explicit CLI flags to match old `batch_scale` LRs |
| --- | --- |
| **`pretrain-1023-c4`** (`1,047,552`, `1.413523×`) | `--embedding-lr 0.424057 --unembedding-lr 0.011308 --matrix-lr 0.028270 --scalar-lr 0.706761` |
| **`pretrain-c511-m128`** (`1,046,528`, `1.412832×`) | `--embedding-lr 0.423850 --unembedding-lr 0.011303 --matrix-lr 0.028257 --scalar-lr 0.706416` |

### TODO 2A — Drop `batch_scale` Only in SFT (`--warmup-ratio 0.0`, `--load-optimizer 1`)

- `[x]` Run ~~`pretrain-1023-c4` and~~ `pretrain-c511-m128` using the default unscaled LRs in [`scripts/rlm_sft.py`](../../../scripts/rlm_sft.py#L159-L175), a clean loss weighting (`global-token` or `group-token 94/3/3`), and `--warmup-ratio 0.0`, `--init-lr-frac 0.8`, `--load-optimizer 1`. [Completed 511/128](https://github.com/ifsheldon/nanochat/issues/5#issuecomment-7771263487) · [Retired 1023/512](https://github.com/ifsheldon/nanochat/issues/5#issuecomment-7771113970)

**Rationale & what it isolates**: Reduces Step-1 LRs on embeddings, unembedding, matrices, and `x0_lambdas` by `~29%` (`1 / sqrt(2)`). However, hardcoded `smear_params` (`lr=0.2` in [`nanochat/gpt.py`](../../../nanochat/gpt.py#L454)) is unaffected by `batch_scale`, and Step 1 still jumps `16×` (`0.05 → 0.8`) into `24`-cycle BPTT with stale `beta2=0.995` moments on `summary_embedding` and zero moments on unseen special tokens (`32760–32767`). Comparing `2A` on `pretrain-c511-m128` tests whether dropping `batch_scale` (plus moving off `microbatch`) suffices to prevent the Update-2 recurrent explosion.

### TODO 2B — Drop `batch_scale` in SFT + Pass `--warmup-ratio 0.05` (`--load-optimizer 1`)

- `[x]` Run the same setup as `2A` while adding `--warmup-ratio 0.05` (`~25` updates over a `483`–`499`-update epoch) on the CLI and keeping `--load-optimizer 1` and `--init-lr-frac 0.8`. [Completed](https://github.com/ifsheldon/nanochat/issues/5#issuecomment-7771264054)

**Rationale & what it isolates**: In [`sft_lr_multiplier`](../../../nanochat/sft_training.py#L112-L113), Update `1` (`progress = 0.0`) runs at `1e-8 / 0.05 = 2e-7`, letting Update 1 populate `exp_avg` and `exp_avg_sq` with real `24`-cycle SFT gradients before parameters move meaningfully, then ramping linearly over `~25` steps. This protects `summary_embedding`, hardcoded `smear_params`, `x0_lambdas`, and unseen special tokens (`32760–32767`) while keeping `--load-optimizer 1` trunk curvature.

```bash
# Exp 2A (default unscaled SFT LRs, warmup_ratio=0.0):
NANOCHAT_RUN_NAME=nanochat-rlm uv run --no-sync python -m scripts.rlm_sft \
    --checkpoint-dir training_run/nanochat-rlm/pretrain-c511-m128/train/checkpoints \
    --output-dir training_run/nanochat-rlm/pretrain-c511-m128/sft-exp2a \
    --episode-mix 4x16:29,12x4:2,24x2:2 \
    --loss-weighting global-token

# Exp 2B (default unscaled SFT LRs + --warmup-ratio 0.05; adapt paths/mix for 1023-c4):
NANOCHAT_RUN_NAME=nanochat-rlm uv run --no-sync python -m scripts.rlm_sft \
    --checkpoint-dir training_run/nanochat-rlm/pretrain-c511-m128/train/checkpoints \
    --output-dir training_run/nanochat-rlm/pretrain-c511-m128/sft-exp2b \
    --episode-mix 4x16:29,12x4:2,24x2:2 \
    --loss-weighting global-token \
    --warmup-ratio 0.05
```

---

## 3. Issue 4: `pretrain-c511-m128` Instability & Recovery Experiments

**Related audit sections**:
- [Section 4: Why `pretrain-c511-m128` Blew Up on SFT Step 2 (`1.609 → 5.147`)](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#4-why-pretrain-c511-m128-blew-up-on-sft-step-2-1609--5147)
- [Exact Empirical Signature in `training_run/nanochat-rlm/pretrain-c511-m128/sft/updates.jsonl`](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#exact-empirical-signature-in-training_runnanochat-rlmpretrain-c511-m128sftupdatesjsonl)
- [Causal Chain](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#causal-chain)
- [Bug 3 (FIFO queue + `plan_sft_epoch`)](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#bug-3-high-active-in-nov-23-mixed-sft-runs--fixed-sft_mixed_episode_loaderbuild_row-turned-long-buckets-into-max-length-priority-queues-instead-of-fifo)

Structured as a 3-stage ladder so early recurrent spikes are isolated in minutes before spending hours per full epoch, and `511/128` gets a healthy fixed-4c baseline for comparison.

### Stage 1 — Fast Early-Instability Smoke Tests (minutes each; FIFO & `plan_sft_epoch` active)

In the original Nov 23 `pretrain-c511-m128` run, Update `1` hit five `17.2–18.2` nat cycles in Group `24c`, Update `2` exploded `1.609 → 5.147` strictly on Cycles $\geq 2$ while Cycle `1` stayed flat (`1.626 → 1.645`), and Updates `4–10` climbed through `1.88–2.07`. Note that under `plan_sft_epoch`, each planned epoch plans `483` uniformly interleaved updates (and with `--eval-every -1`, smoke tests skip validation dataset loading and final eval cleanly):

- ~~**TODO 4A — `--loss-weighting global-token` + `plan_sft_epoch` FIFO at old `batch_scale` (`--num-iterations 10`)**: Pass the explicit scaled LR flags (`1.412832×` for `c511-m128`'s `1,046,528` batch) and keep `--warmup-ratio 0.0`. Tests whether eliminating `microbatch`'s Update-1 `g24` amplification (and max-length cherry-picking in `waiting[2]`) stops the Step-2 blowup on its own.~~ [Retired](https://github.com/ifsheldon/nanochat/issues/6#issuecomment-7771115154)
- ~~**TODO 4B — Default unscaled SFT LRs (`--num-iterations 10`, `--warmup-ratio 0.0`)** *(fast preview of `Exp 2A` on `c511-m128`)*: Same command as `4A` omitting the LR override flags so [`scripts/rlm_sft.py`](../../../scripts/rlm_sft.py#L159-L175) uses the unscaled base LRs.~~ [Retired](https://github.com/ifsheldon/nanochat/issues/6#issuecomment-7771115539)
- ~~**TODO 4C — Default unscaled SFT LRs + real 25-step warmup reaching peak plateau (`--num-iterations 40 --warmup-ratio 0.625 --warmdown-ratio 0.0`)** *(fast preview of `Exp 2B` on `c511-m128`)*: Because `--warmup-ratio` is a fraction of `--num-iterations`, `40` steps with `--warmup-ratio 0.625 --warmdown-ratio 0.0` reproduces the `25`-step linear warmup (`0.05 × 483`) followed by `15` full-LR plateau updates (`lrm = 1.0`).~~ [Retired](https://github.com/ifsheldon/nanochat/issues/6#issuecomment-7771115929)

```bash
# TODO 4A (explicitly reproduces old batch_scale=1.412832x LRs on c511-m128):
NANOCHAT_RUN_NAME=nanochat-rlm uv run --no-sync python -m scripts.rlm_sft \
    --checkpoint-dir training_run/nanochat-rlm/pretrain-c511-m128/train/checkpoints \
    --output-dir training_run/nanochat-rlm/pretrain-c511-m128/sft-smoke-4a \
    --episode-mix 4x16:29,12x4:2,24x2:2 \
    --loss-weighting global-token \
    --embedding-lr 0.423850 --unembedding-lr 0.011303 --matrix-lr 0.028257 --scalar-lr 0.706416 \
    --num-iterations 10 --eval-every -1 --save-every -1

# TODO 4B (uses unscaled SFT default LRs, warmup_ratio=0.0):
NANOCHAT_RUN_NAME=nanochat-rlm uv run --no-sync python -m scripts.rlm_sft \
    --checkpoint-dir training_run/nanochat-rlm/pretrain-c511-m128/train/checkpoints \
    --output-dir training_run/nanochat-rlm/pretrain-c511-m128/sft-smoke-4b \
    --episode-mix 4x16:29,12x4:2,24x2:2 \
    --loss-weighting global-token \
    --num-iterations 10 --eval-every -1 --save-every -1

# TODO 4C (unscaled SFT LRs + real 25-step warmup + 15 peak-LR plateau steps):
NANOCHAT_RUN_NAME=nanochat-rlm uv run --no-sync python -m scripts.rlm_sft \
    --checkpoint-dir training_run/nanochat-rlm/pretrain-c511-m128/train/checkpoints \
    --output-dir training_run/nanochat-rlm/pretrain-c511-m128/sft-smoke-4c \
    --episode-mix 4x16:29,12x4:2,24x2:2 \
    --loss-weighting global-token \
    --num-iterations 40 --warmup-ratio 0.625 --warmdown-ratio 0.0 \
    --eval-every -1 --save-every -1
```

### Stage 2 — Full-Epoch Stability & `ChatCORE` Recovery

- `[x]` **TODO 4D — Full epoch (`--num-iterations -1`, `483` planned updates) with the Stage-1 winner**: Expected configuration is `--loss-weighting global-token` + `plan_sft_epoch` + unscaled SFT LRs + `--warmup-ratio 0.05` on `4x16:29,12x4:2,24x2:2`. The [full recovery run](https://github.com/ifsheldon/nanochat/issues/6#issuecomment-7771265143) answered the following questions.
  1. Whether late-run warmdown degradation (`u421: 0.994 → u483: 1.143`) disappears and `smear_gate.weight` (`2.694`), `x0_lambdas` (`39.97`), and special-token `value_embeds.1` (`75.6–99.2`) stay bounded.
  2. How far `ChatCORE` recovers above `0.0819` (especially `GSM8K`, which crosses the `511`-token boundary into Cycle 2).

### Stage 3 — `511/128` Ceiling Baseline & Conditional Stabilizers

- ~~**TODO 4E — Fixed-4c `c511-m128` baseline (`--episode-mix 4x16:32`)**: Run full-epoch `c511-m128` SFT with `--episode-mix 4x16:32`, `--loss-weighting global-token`, unscaled SFT LRs, and `--warmup-ratio 0.05` to separate the cost of `4c -> 24c` mixed unrolling from intrinsic `511/128` capacity.~~ [Moved to 4H.1](https://github.com/ifsheldon/nanochat/issues/6#issuecomment-7771116386)
- `[x]` **TODO 4F — Conditional stabilizers *(run ONLY if Stage 1/2 still spikes mid-run or drifts in warmdown)*** · [Completed](https://github.com/ifsheldon/nanochat/issues/6#issuecomment-7771265498)
  - ~~Test `--load-optimizer 0` (fresh AdamW/Muon moments, eliminating stale `beta2=0.995` statistics).~~ [Retired](https://github.com/ifsheldon/nanochat/issues/6#issuecomment-7771116801)
  - The stabilized run used `--max-grad-norm 1.0 --init-lr-frac 0.4 --shuffle-rows` and retained the optimizer state.

---

## 4. ~2K Apples-to-Apples SFT Controls (`#44` & `#45`)

Pretrain Base from scratch in **4G.0** before running **4G.1**.
Both RLM pretraining checkpoints are available, so **4H.1 and 4H.2** can proceed independently.
All three SFT runs use `--init-lr-frac 0.4 --warmup-ratio 0.05`, one epoch of the same Plus mixture and the matching pretraining optimizer.
Use the same evaluator revision and prompts across the three models.
The historical Base and mixed RLM runs used different training data and benchmarks.
Comparisons to those runs also change the data, so they cannot isolate the effect of cropping, episode length or memory.
Keep the additional [format diagnostics](https://github.com/ifsheldon/nanochat/issues/43#issuecomment-7768310405) separate from the primary comparison.
The zero-warmup controls are optional and change only `--warmup-ratio` to `0.0` and the output suffix to `-w0`.

### Plus data preflight

Use one Git commit for 4G.1, 4H.1, 4H.2 and their evaluations.
Record `git rev-parse HEAD` before starting.
Run each command as one process on a single H100, selecting the GPU with `CUDA_VISIBLE_DEVICES` if needed.
Start in a shell without an exported `NANOCHAT_BASE_DIR` because that variable overrides the RLM run name.
Run the following from the repository root on the H100 host with network access, then keep the same `NANOCHAT_DATASETS_DIR` for training and evaluation.
The default cache is `datasets/task_data/hub/`.
The [shared loader](../../../tasks/sft.py) reads the [pinned revisions](../../../tasks/releases.py) directly from Hugging Face.

| Source | Revision | Use |
| --- | --- | --- |
| [SmolTalk Small Plus](https://huggingface.co/datasets/mapleL/SmolTalkSmallPlus/tree/9ba3e4a1f9960d7f50c27d10258f98a398824873) | `9ba3e4a1` | 460,341 conversations once, including the reviewed math rows |
| [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) | `c30699e8` | 99,842 auxiliary training questions three times |
| [GSM8K++ v1.1.0](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/tree/87f1d5415c28fe907aad9738d60cdb4c581b386a) | `87f1d541` | 7,473 questions with [A, B, C and D](../../SFT_DATA_PLAN.md#frozen-instructions) once each |
| [HumanEval++](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus/tree/f2d29596b0a8b543ba5b85f89bd191be179b8dfa) | `f2d29596` | 164 test problems, zero training examples |

```bash
uv sync --locked --extra gpu
uv run --no-sync python - <<'PY'
from collections import Counter
from tasks.chatcore import build_task
from tasks.sft import build_sft_datasets, training_revisions

train, val = build_sft_datasets(3, 4, validate=True)
assert train.lengths == [460341, 99842, 99842, 99842, 29892]
assert val.lengths == [24229, 5200, 420]
variants = Counter(train.tasks[-1].ds.table["version"].to_pylist())
assert variants == {v: 7473 for v in "ABCD"}
assert len(build_task("GSM8K++")) == 1319
assert len(build_task("HumanEval++")) == 164
print(training_revisions(3, 4))
print(len(train), len(val), variants)
PY
```

Expect 789,759 training and 29,849 validation conversations.
The original recipe also had 789,759 training conversations, so check the variant counts and the three training revisions in the launch log.
Base saves `user_config.training_revisions` in its SFT checkpoint metadata and RLM saves `sft_config.training_revisions` in `run.json`.
Keep the separate Python completion draft out of all three runs, even if a newer release appears between runs.
Only a future experiment will add the verified HumanEval++ training split.

### TODO 4G · Fresh Base pretraining and cropped SFT ([#44](https://github.com/ifsheldon/nanochat/issues/44))

- `[ ]` **4G.0** Pretrain d24 Base from random weights for 5,568 updates. Save the model, optimizer, metadata, validation BPB and training log.
- `[ ]` **4G.1** Train `base-cropped-w005` from the new 4G.0 checkpoint and optimizer. Record revision, hardware, update count, validation BPB, final parameter norms and checkpoint.
- `[ ]` **4G.2** Evaluate all five ChatCORE tasks with the same settings as 4H.3.
- `[ ]` **4G.3** Compare against both fixed four-cycle models and report results in #44, #1 and #41. Historical Base step 574 also differs in packing, Muon weight decay handling and learning rate schedule.
- `[ ]` **4G.4** Run `base-cropped-w0` from the same 4G.0 checkpoint and optimizer in a separate run directory only if testing warmup sensitivity, then repeat the measurements.

#### 4G.0 · Base pretraining

The old Spark weights reflect the [packing bug](https://github.com/ifsheldon/nanochat/issues/2) during pretraining as well as SFT, as documented in [#1](https://github.com/ifsheldon/nanochat/issues/1).
Start with an empty `training_run/base-d24-4g/` on the H100.
Copy only `tokenizer.pkl` and `token_bytes.pt` from the shared RLM tokenizer into `training_run/base-d24-4g/tokenizer/`.
Their hashes should match the [seed manifest](../../../assets/h100-seed/manifest.json).
Use the first 170 ClimbMix training shards and validation shard 06542.
If needed, fetch them with `uv run --no-sync python -m nanochat.dataset -n 170`.

The [pretraining loader](../../../nanochat/dataloader.py) crops long documents by default.
Train from step 0 with random weights and a fresh optimizer.
The **5,568** updates preserve the historical d24 budget of 5,838,471,168 text positions, about 0.09% above the 5,833,347,072 positions per RLM run in #45.

```bash
NANOCHAT_BASE_DIR=training_run/base-d24-4g NANOCHAT_TRAIN_SHARDS=170 \
NANOCHAT_DTYPE=bfloat16 NANOCHAT_ATTENTION_IMPL=sdpa \
uv run --no-sync python -m scripts.base_train \
    --device-type cuda --model-tag base-d24-4g \
    --depth 24 --aspect-ratio 64 --head-dim 128 --window-pattern L \
    --max-seq-len 2048 --device-batch-size 16 --total-batch-size 1048576 \
    --num-iterations 5568 --target-param-data-ratio 8 \
    --warmup-steps 40 --warmdown-ratio 0.65 --final-lr-frac 0.05 \
    --eval-every 100 --eval-tokens 1048576 \
    --core-metric-every -1 --sample-every -1 \
    --save-every 100 --keep-checkpoints 2
```

#### 4G.1 · Cropped Base SFT

Use the newly saved step 5,568 weights and optimizer under `base_checkpoints/base-d24-4g/` in the same run directory.
The SFT trainer writes to `chatsft_checkpoints/base-d24-4g/`.
Gradient clipping and packed-row shuffling are RLM options.
Both 511 RLM runs used pretrained Spark input embeddings and froze them for part of pretraining, whereas Base starts with random embeddings.
The comparison measures the full training recipes and cannot isolate the effect of recurrence.

```bash
NANOCHAT_BASE_DIR=training_run/base-d24-4g \
NANOCHAT_DTYPE=bfloat16 NANOCHAT_ATTENTION_IMPL=sdpa \
uv run --no-sync python -m scripts.chat_sft \
    --model-tag base-d24-4g --model-step 5568 --load-optimizer 1 \
    --mmlu-epochs 3 --gsm8k-epochs 4 \
    --crop-long-conversations --max-seq-len 2048 \
    --device-batch-size 16 --total-batch-size 1048576 \
    --num-iterations -1 --init-lr-frac 0.4 --warmup-ratio 0.05 \
    --warmdown-ratio 0.5 --final-lr-frac 0.0 \
    --eval-every 100 --eval-tokens 1048576 --chatcore-every -1
```

### TODO 4H · Fixed four-cycle RLM SFT ([#45](https://github.com/ifsheldon/nanochat/issues/45))

- `[ ]` **4H.1** Train `511-128-4c-w005` once for this comparison and Exp 4E. Compare with the mixed run's 22 clipped updates and peak pre-clip norm of 169.05. [Transferred from #6](https://github.com/ifsheldon/nanochat/issues/6#issuecomment-7771116386)
- `[ ]` **4H.2** Train `511-256-4c-w005` with the same settings and its own step 5,574 checkpoint. [Pretraining result](https://github.com/ifsheldon/nanochat/issues/42#issuecomment-7771267135)
- `[ ]` **4H.3** Measure stability, clipping rate, retained supervision, per-cycle held-out loss and memory ablations. Run the [shared ChatCORE evaluation](#shared-measurement-protocol) on both checkpoints.
- `[ ]` **4H.4** Compare both models with 4G.1 and with their respective stabilized mixed runs. Link results in #45, #1 and #41. Fixed four-cycle SFT also crops long conversations, so changes in supervision can affect this comparison.
- `[ ]` **4H.5** Run `511-128-4c-w0` only if testing warmup sensitivity.
- `[ ]` **4H.6** Run `511-256-4c-w0` for the same follow-up. [Pretraining result](https://github.com/ifsheldon/nanochat/issues/42#issuecomment-7771267135)

Use `memory=128` for 4H.1 and `memory=256` for 4H.2.
The command assumes the shared tokenizer and full numbered checkpoints, including `optim_005574_rank0.pt`.
Use the original training host or restore matching optimizer files if only weights and metadata are available.
The [gradient and shuffling changes](https://github.com/ifsheldon/nanochat/commit/2f625df85b0db9a0178193c7e5be2ded18beb163) leave clipping and row shuffling off by default.
If device memory requires `4x8:64`, keep the same token budget and record the actual shape.

```bash
memory=128
NANOCHAT_RUN_NAME=nanochat-rlm \
NANOCHAT_DTYPE=bfloat16 NANOCHAT_ATTENTION_IMPL=sdpa \
uv run --no-sync python -m scripts.rlm_sft \
    --checkpoint-dir "training_run/nanochat-rlm/pretrain-c511-m${memory}/train/checkpoints" \
    --step 5574 --load-optimizer 1 \
    --output-dir "training_run/nanochat-rlm/pretrain-c511-m${memory}/sft-4c-w005" \
    --mmlu-epochs 3 --gsm8k-epochs 4 \
    --episode-mix 4x16:32 --total-batch-size 1046528 \
    --loss-weighting global-token --shuffle-rows --seed 42 \
    --max-grad-norm 1.0 --init-lr-frac 0.4 --warmup-ratio 0.05 \
    --warmdown-ratio 0.5 --final-lr-frac 0.0 \
    --num-iterations -1 --eval-every 50 --save-every 200
```

### 4G.2 and 4H.3 · Evaluate the final checkpoints

Use the final checkpoint from each completed run and save each command's log.
The defaults select ARC-Easy, ARC-Challenge, MMLU, GSM8K++ with instruction B and HumanEval++ with the #43 completion instruction.
Run the RLM command once for each memory size.

```bash
NANOCHAT_BASE_DIR=training_run/base-d24-4g \
NANOCHAT_DTYPE=bfloat16 NANOCHAT_ATTENTION_IMPL=sdpa \
uv run --no-sync python -m scripts.chat_eval -i sft --model-tag base-d24-4g \
    -b 32 -t 0 -n 1 -m 512

memory=128
run="training_run/nanochat-rlm/pretrain-c511-m${memory}/sft-4c-w005"
NANOCHAT_RUN_NAME=nanochat-rlm \
NANOCHAT_DTYPE=bfloat16 NANOCHAT_ATTENTION_IMPL=sdpa \
uv run --no-sync python -m scripts.rlm_chat_eval --checkpoint-dir "$run/checkpoints" \
    -b 32 -t 0 -n 1 -m 512 --seed 42 --output "$run/chatcore-plus.json"
```

Report the five task scores and the Plus aggregate together with the checkpoint step, Git revision and training revisions.
Use [separate runs for the original benchmarks](../EVALUATION_AND_GENERATION.md#generative-prompts-for-base-and-rlm) and label the prompt version.

---

## 5. Related Diagnostics Pending Evaluation (Code Fixes Already Landed)

- **Pre-SFT baseline diagnostic**: run `ARC-Challenge` on the `step 5574` pretraining checkpoints (`pretrain-2` vs. `pretrain-1023-c4`) to separate pretraining vs. SFT contributions to the `-5.03 pp` `ARC-Challenge` gap.
- **Resolved codebase items**: Bugs 1–4 and all Section 5 safeguards ([Audit Section 3](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#3-detailed-walkthrough-and-resolution-status-of-the-four-audited-codebase-bugs), [Section 5](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#5-safeguard-gaps-audited-on-nov-29--resolution-status)) are fixed and covered by tests in `tests/`.

# RLM SFT Experiments TODO

Recorded on November 29, 2026. Living experiment checklist accompanying [`RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md`](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md) and [`RLM_SFT_LOSS_WEIGHTING.md`](RLM_SFT_LOSS_WEIGHTING.md).

## Current Baseline Reference

All completed SFT baselines start from step `5574` pretraining checkpoints on the `789,759`-conversation mixture (`SmolTalk train + MMLU auxiliary_train x3 + GSM8K train x4`), evaluated on `ChatCORE` (`bfloat16`, `sdpa`, categorical `--batch-size 32`, greedy `temperature=0.0`, `max_new_tokens=512`, `seed=42`):

| Run | Profile (`text / mem`) | SFT Mix & Loss Weighting | Val Loss | `ARC-E` | `ARC-C` | `MMLU` | `GSM8K` | `HumanEval` | `ChatCORE` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Old RLM `1023/512`** (`step 504`) | `1023 / 512` | Fixed `4x8:32`, `microbatch` | `0.867` *(4c)* | `59.05%` | `47.87%` | `35.59%` | `12.05%` | `9.76%` | `0.2236` |
| **New `pretrain-1023-c4`** (`step 498`) | `1023 / 512` | `4x8:29,12x2:2,24x1:2`, `microbatch` | `0.931` *(mixed)* | `58.46%` | `42.83%` | `36.48%` | `6.75%` | `10.98%` | `0.2028` |
| **New `pretrain-c511-m128`** (`step 483`) | `511 / 128` | `4x16:29,12x4:2,24x2:2`, `microbatch` | `1.161` *(mixed)* | `36.87%` | `32.51%` | `30.62%` | `1.52%` | `6.10%` | `0.0819` |

## Overview Checklist

| ID | Status | Related Audit Section | Key Change | Prerequisite | Primary Question |
| --- | --- | --- | --- | --- | --- |
| **Exp 1A** | `[ ]` | [Audit Section 1](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#1-extreme-gradient-weight-imbalance-under---loss-weighting-microbatch) | `--loss-weighting group-token --group-loss-weights 4:0.94,12:0.03,24:0.03` | None (CLI ready; pass scaled LR flags if matching Nov 23 `batch_scale`) | Does removing `214×` sparse-microbatch spikes recover `GSM8K`/`ARC-C` while keeping delayed-answer cycle-13 retention (`-0.312` nats)? |
| **Exp 1B** | `[ ]` | [Audit Section 1](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#1-extreme-gradient-weight-imbalance-under---loss-weighting-microbatch) | `--loss-weighting global-token` (1B-i raw mix; 1B-ii + delayed-answer repetition) | Ready for 1B-i (`global-token` + [Bug 3](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#bug-3-high--active-in-mixed-sft-runs-sft_mixed_episode_loaderbuild_row-turns-long-buckets-into-max-length-priority-queues-instead-of-fifo) implemented); dataset repetition design for 1B-ii | Can pure uniform per-token loss (`1.0×`) + dataset repetition match or beat group weighting without gradient amplification? |
| **Exp 2A** | `[ ]` | [Audit Section 2](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#2-sft-updates-498-vs-504-vs-574-warm-started-adamw-and-original-nanochat-sft) & [Section 4](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#4-why-pretrain-c511-m128-blew-up-on-sft-step-2-1609--5147) | Unscaled SFT LRs (`batch_scale` removed in [`scripts/rlm_sft.py`](../../scripts/rlm_sft.py#L123-L127), `--warmup-ratio 0.0`) | Ready (implemented) | Does matching `chat_sft.py` unscaled LRs alone prevent early recurrent spikes (`c511-m128`) and calm special-token norm growth? |
| **Exp 2B** | `[ ]` | [Audit Section 2](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#what-warm-started-adamw-load_optimizer1-warmup_ratio00-init_lr_frac08-batch_scalesqrt2-does) & [Section 4](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#4-why-pretrain-c511-m128-blew-up-on-sft-step-2-1609--5147) | Unscaled SFT LRs + `--warmup-ratio 0.05` in CLI | Ready (implemented) | Does seeding AdamW (`beta2=0.995`) with a ~25-step warmup prevent `summary_embedding` / `smear_params` / special-token overshoot while keeping `--load-optimizer 1`? |
| **Exp 4A** | `[ ]` | [Audit Section 4](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#4-why-pretrain-c511-m128-blew-up-on-sft-step-2-1609--5147) | 10-step smoke test: `c511-m128` + `global-token` + Bug 3 FIFO + explicit `1.413×` LR flags (`--warmup-ratio 0.0`) | Ready (`global-token` + Bug 3 fixed) | Does cutting `microbatch`'s `5.4×` Update-1 `g24` weight alone stop the Step-2 blowup? |
| **Exp 4B** | `[ ]` | [Audit Section 4](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#causal-chain) | 10-step smoke test: default unscaled SFT LRs (`--warmup-ratio 0.0`, preview of Exp 2A) | Ready (`batch_scale` removed) | Does dropping `batch_scale` stop Cycles $\geq 2$ oscillation on Updates `1–10` without warmup? |
| **Exp 4C** | `[ ]` | [Audit Section 4](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#causal-chain) | 40-step smoke test: default unscaled SFT LRs + `--warmup-ratio 0.625 --warmdown-ratio 0.0` (preview of Exp 2B) | Ready (`batch_scale` removed) | Does a real 25-step warmup eliminate Update `1–40` spikes across `summary_embedding`, `smear_params`, and special tokens? |
| **Exp 4D** | `[ ]` | [Audit Section 4](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#exact-empirical-signature-in-pretrain-c511-m128sftupdatesjsonl) | Full epoch (`--num-iterations -1`) on `c511-m128` (`4x16:29,12x4:2,24x2:2`) with Stage-1 winner | Stage-1 smoke tests (`4A–4C`) | Does late warmdown drift (`u421 → u483`) disappear, and how far does `ChatCORE` recover above `0.0819`? |
| **Exp 4E** | `[ ]` | [Audit Section 4](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#causal-chain) | Full epoch fixed-4c `c511-m128` baseline (`--episode-mix 4x16:32`, `global-token`, unscaled + `--warmup-ratio 0.05`) | Ready (`batch_scale` removed) | What is the healthy `511/128` `ChatCORE` ceiling without `4c -> 24c` mixed-episode unrolling? |
| **Exp 4F** | `[ ]` | [Audit Section 4](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#causal-chain) & [Section 5](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#5-minor-risks--safeguard-gaps) | *(Conditional if 4D spikes/drifts)* `--load-optimizer 0`, SFT grad clipping (`max_norm=1.0`), or lower `--init-lr-frac` | Only run if Exp 4D still destabilizes | Are AdamW fresh moments or grad clipping needed for 24c BPTT through `128` memory slots? |

## Shared Measurement Protocol

To keep comparisons controlled against Old `step 504`, New `step 498`, and New `step 483`, hold the pretraining checkpoint (`step 5574`), tokenizer, `seed=42`, `--total-batch-size`, `--num-iterations -1`, and `ChatCORE` settings fixed, and record four measurements for every run:

1. **Training logs (`updates.jsonl`) & checkpoint weights**:
   - Early updates `1–10` per-group and per-cycle losses (specifically whether `c511-m128` Cycles $\geq 2$ remain stable relative to Cycle `1`).
   - Late-run volatility: standard deviation of `loss` over the final `50` updates (`0.0156` Old vs. `0.0273` New `1023-c4`) and spikes in `loss − token_loss`.
   - Final checkpoint norms: `value_embeds.1.weight` and `transformer.wte.weight` special tokens `32760–32767`, `smear_gate.weight`, and `x0_lambdas`.
2. **Controlled validation**:
   - Identical 33-batch mixed validation (`4c`, `12c`, `24c`, and delayed-answer cycle `13`, compared against Old `1.615` / New `1.303`).
   - Per-source 4-cycle validation (`SmolTalk_test`, `MMLU_test`, `GSM8K_test`).
3. **Full 5-task `ChatCORE` + generation diagnostics**:
   - `ARC-Easy`, `ARC-Challenge` (including `mean_p_pred` and `mean_ent`), `MMLU`, `GSM8K` (including `<|python_start|>` invocation rate and `####` compliance), and `HumanEval` (including AST validity).
4. **Held-out long-conversation memory ablation** *(once held-out evaluation set is constructed)*:
   - Intact vs. shuffled/reset recurrent memory on delayed-answer conversations to confirm learned memory usage rather than filler packing effects.

---

## 1. Issue 1: SFT Loss Weighting Experiments

**Related audit sections**:
- [Section 1: Extreme Gradient-Weight Imbalance Under `--loss-weighting microbatch`](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#1-extreme-gradient-weight-imbalance-under---loss-weighting-microbatch)
- [Measured Target-Count Skew in `4x8:29,12x2:2,24x1:2`](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#measured-target-count-skew-in-4x82912x2224x12)
- [Visible Impact in `pretrain-1023-c4` Logs and Evaluations](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#visible-impact-in-pretrain-1023-c4-logs-and-evaluations)
- [`RLM_SFT_LOSS_WEIGHTING.md` — Rationale and revised recommendation](RLM_SFT_LOSS_WEIGHTING.md#rationale-and-revised-recommendation)

### TODO 1A — Immediate Path: `--loss-weighting group-token` with Gentler Long-Group Weights

- `[ ]` Re-run SFT on `pretrain-1023-c4` (`4x8:29,12x2:2,24x1:2`) and `pretrain-c511-m128` (`4x16:29,12x4:2,24x2:2`) using `--loss-weighting group-token --group-loss-weights 4:0.94,12:0.03,24:0.03`.
- `[ ]` *(Optional secondary point if needed)* Compare `4:0.88,12:0.06,24:0.06` against `4:0.94,12:0.03,24:0.03` to separate group-normalization vs. `6%` vs. `3%` long-group allocation.

**Rationale**: Under `microbatch`, a single sparse `94`-target `24x1` batch receives `213.7×` higher per-token gradient weight than an average `4x8` token (`20,090` targets). Pooling targets within each cycle group via `group-token` eliminates intra-group microbatch sparsity variance, while `4:0.94,12:0.03,24:0.03` keeps `94%` of gradient mass on `4c` (protecting ordinary `SmolTalk`, `MMLU`, and `GSM8K`), cuts worst-case `24c/4c` per-token ratio from `81.7×` (under `88/6/6`) to `38.3×` (`3.1×` median), and retains a `0.990%` delayed-answer coefficient (vs. `0.218%` raw token share).

```bash
# Example for pretrain-1023-c4 (requires no extra code changes beyond current CLI)
NANOCHAT_RUN_NAME=nanochat-rlm uv run --no-sync python -m scripts.rlm_sft \
    --checkpoint-dir training_run/nanochat-rlm/pretrain-1023-c4/train/checkpoints \
    --output-dir training_run/nanochat-rlm/pretrain-1023-c4/sft-group-94-3-3 \
    --episode-mix 4x8:29,12x2:2,24x1:2 \
    --loss-weighting group-token \
    --group-loss-weights 4:0.94,12:0.03,24:0.03 \
    --eval-batches 33
```

### TODO 1B — Cleaner Long-Term Solution: `--loss-weighting global-token` (+ Dataset Repetition)

- `[ ]` **1B-i (Pure global token-mean baseline on existing mixture)**: Run `--loss-weighting global-token` on `pretrain-1023-c4` (`4x8:29,12x2:2,24x1:2`) and `pretrain-c511-m128` (`4x16:29,12x4:2,24x2:2`) to establish the zero-amplification baseline (`1.0×` weight per supervised prediction across all groups: `97.58%` / `1.33%` / `1.09%`, delayed answers `0.218%`).
  *(Status: `--loss-weighting global-token` is implemented and benchmarked on GB10 with zero speed/memory regression. Note: if you want `Exp 1A` or `1B-i` to isolate loss weighting at the Nov 23 runs' old `batch_scale` LRs rather than the new unscaled SFT default, add the explicit scaled LR flags documented in [Section 2](#reproducing-the-old-batch_scale-lrs-via-cli).)*
- `[ ]` **1B-ii (Global token mean + delayed-answer dataset repetition)**: Repeat the `3,540` fully-fitting delayed-answer conversations (`4×`–`8×` in `TaskMixture`, analogous to `MMLU ×3` and `GSM8K ×4` in [`scripts/chat_sft.py`](../../scripts/chat_sft.py#L175-L180)) while optimizing pure `--loss-weighting global-token`, paired with an episode mix whose `12c`/`24c` slots drain the repeated queue cleanly without epoch-end backlog.
  *(Dependency: requires designing/approving delayed-answer dataset repetition; [Bug 3](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#bug-3-high--active-in-mixed-sft-runs-sft_mixed_episode_loaderbuild_row-turns-long-buckets-into-max-length-priority-queues-instead-of-fifo) FIFO popping is now fixed and covered by regression tests in [`tests/test_sft_dataloader.py`](../../tests/test_sft_dataloader.py).)*

**Rationale**: Decouples delayed-answer training emphasis from per-batch loss scaling. Every supervised token contributes weight $1 / \sum_j N_j$ with zero sparse-batch variance spikes, and any extra emphasis on multi-cycle delayed answers comes cleanly from higher example frequency rather than amplified per-token gradients.

```bash
# Example for Exp 1B-i (unmodified mixture, once global-token subagent completes)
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
- [Section 2: SFT Updates (`498` vs. `504` vs. `574`), Warm-Started AdamW, and Original NanoChat SFT](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#2-sft-updates-498-vs-504-vs-574-warm-started-adamw-and-original-nanochat-sft)
- [What Warm-Started AdamW (`load_optimizer=1`, `warmup_ratio=0.0`, `init_lr_frac=0.8`, `batch_scale=sqrt(2)`) Does](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#what-warm-started-adamw-load_optimizer1-warmup_ratio00-init_lr_frac08-batch_scalesqrt2-does)
- [What Original NanoChat SFT (`scripts/chat_sft.py`) Did](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#what-original-nanochat-sft-scriptschat_sftpy-did)
- [Section 4: Why `pretrain-c511-m128` Blew Up on SFT Step 2 (`1.609 → 5.147`)](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#4-why-pretrain-c511-m128-blew-up-on-sft-step-2-1609--5147)

**Implemented code baseline (`batch_scale` removed in SFT)**: [`scripts/rlm_sft.py`](../../scripts/rlm_sft.py#L123-L127) now passes the unscaled base LRs (`embedding_lr`, `unembedding_lr`, `matrix_lr`, `scalar_lr`) directly to `model.setup_optimizer`, matching [`scripts/chat_sft.py`](../../scripts/chat_sft.py#L145) while keeping `batch_scale` in pretraining [`nanochat/rlm_training.py`](../../nanochat/rlm_training.py#L136-L144). Because assistant-only SFT averages `~597K` supervised targets per `1.05M`-position update (`≈ B_REF = 524,288`), removing `batch_scale` drops SFT LRs from the Nov 23 `~1.414×` inflation back to the base values. `--warmup-ratio` stays `0.0` by default in code so `Exp 2A` vs. `Exp 2B` differ by one CLI flag.

### Reproducing the Old `batch_scale` LRs via CLI

Because `scripts/rlm_sft.py` now uses unscaled LRs by default, any experiment that intentionally keeps the old `batch_scale = sqrt(total_batch_size / 524_288)` multiplier (such as **`Exp 4A`**, or an optional `batch_scale`-matched run of `Exp 1A`/`1B`) must pass the scaled LRs explicitly on the CLI:

| Run (`total_batch_size`, `batch_scale`) | Explicit CLI flags to match old `batch_scale` LRs |
| --- | --- |
| **`pretrain-1023-c4`** (`1,047,552`, `1.413523×`) | `--embedding-lr 0.424057 --unembedding-lr 0.011308 --matrix-lr 0.028270 --scalar-lr 0.706761` |
| **`pretrain-c511-m128`** (`1,046,528`, `1.412832×`) | `--embedding-lr 0.423850 --unembedding-lr 0.011303 --matrix-lr 0.028257 --scalar-lr 0.706416` |

### TODO 2A — Drop `batch_scale` Only in SFT (`--warmup-ratio 0.0`, `--load-optimizer 1`)

- `[ ]` Run `pretrain-1023-c4` and `pretrain-c511-m128` using the default unscaled LRs in [`scripts/rlm_sft.py`](../../scripts/rlm_sft.py#L123-L127), a fixed clean loss weighting (`global-token` or `group-token 94/3/3`), and `--warmup-ratio 0.0`, `--init-lr-frac 0.8`, `--load-optimizer 1`.

**Rationale & what it isolates**: Reduces Step-1 LRs on embeddings, unembedding, matrices, and `x0_lambdas` by `~29%` (`1 / sqrt(2)`). However, hardcoded `smear_params` (`lr=0.2` in [`nanochat/gpt.py`](../../nanochat/gpt.py#L454)) is unaffected by `batch_scale`, and Step 1 still jumps `16×` (`0.05 → 0.8`) into `24`-cycle BPTT with stale `beta2=0.995` moments on `summary_embedding` and zero moments on unseen special tokens (`32760–32767`). Comparing `2A` on `pretrain-c511-m128` specifically tests whether dropping `batch_scale` (plus moving off `microbatch`) is already enough to prevent the Update-2 recurrent explosion, or whether `beta2=0.995` + hardcoded `smear_params` still overshoot on Updates `1–10`.

### TODO 2B — Drop `batch_scale` in SFT + Pass `--warmup-ratio 0.05` in Run Commands (`--load-optimizer 1`)

- `[ ]` Run the exact same setup as `2A` while adding `--warmup-ratio 0.05` (~25 updates over a ~498-update epoch) on the CLI and keeping `--load-optimizer 1` and `--init-lr-frac 0.8`.

**Rationale & what it isolates**: In [`sft_lr_multiplier`](../../nanochat/sft_training.py#L99-L100), Update `1` (`progress = 0.0`) runs at `1e-8 / 0.05 = 2e-7`, letting the first update populate AdamW's `exp_avg` and `exp_avg_sq` with real `24`-cycle SFT gradients before parameters move meaningfully, then ramping linearly over ~25 steps. This simultaneously protects `summary_embedding`, hardcoded `smear_params`, `x0_lambdas`, and unseen special tokens (`32760–32767`, reducing effective Step-1–5 bias-mismatch overshoot by `5×`–`25×`) while preserving `--load-optimizer 1` trunk curvature. Comparing `2B` directly against `2A` tests whether short warmup eliminates early recurrent spikes and special-token norm inflation without sacrificing peak-LR convergence speed.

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
- [Section 4: Why `pretrain-c511-m128` Blew Up on SFT Step 2 (`1.609 → 5.147`)](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#4-why-pretrain-c511-m128-blew-up-on-sft-step-2-1609--5147)
- [Exact Empirical Signature in `pretrain-c511-m128/sft/updates.jsonl`](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#exact-empirical-signature-in-pretrain-c511-m128sftupdatesjsonl)
- [Causal Chain](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#causal-chain)
- [Bug 3 (max-length vs. FIFO queue in `sft_mixed_episode_loader.build_row`)](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#bug-3-high--active-in-mixed-sft-runs-sft_mixed_episode_loaderbuild_row-turns-long-buckets-into-max-length-priority-queues-instead-of-fifo)

Structured as a 3-stage ladder so early recurrent spikes are isolated in minutes before spending ~3.5–4 h per full epoch, and `511/128` gets a healthy non-mixed baseline for comparison.

### Stage 1 — Fast Early-Instability Smoke Tests (minutes each; Bug 3 FIFO fixed)

In the original `pretrain-c511-m128` run, Update `1` hit five `17.2–18.2` nat cycles in Group `24c`, Update `2` exploded from `1.609 → 5.147` strictly on Cycles $\geq 2$ while Cycle `1` stayed flat (`1.626 → 1.645`), and Updates `4–10` climbed through `1.88–2.07`. Short runs isolate which fix eliminates that onset:

- `[ ]` **TODO 4A — `--loss-weighting global-token` + Bug 3 FIFO only at old `batch_scale` (`--num-iterations 10`)**: Pass the scaled LR flags explicitly (`1.412832×` for `c511-m128`'s `1,046,528` batch) and keep `--warmup-ratio 0.0`. Tests whether simply removing `microbatch`'s `5.4×` Update-1 `g24` amplification (and restoring FIFO order in `waiting[2]`) stops the Step-2 blowup on its own.
- `[ ]` **TODO 4B — Default unscaled SFT LRs (`--num-iterations 10`, `--warmup-ratio 0.0`)** *(fast preview of Exp 2A on `c511-m128`)*: Same command as `4A`, **omitting** the LR override flags so [`scripts/rlm_sft.py`](../../scripts/rlm_sft.py#L123-L127) uses the new unscaled base LRs. Tests whether lower base LRs stop Cycles $\geq 2$ oscillation despite hardcoded `smear_params` (`lr=0.2`) and stale `beta2=0.995` moments on `summary_embedding`.
- `[ ]` **TODO 4C — Default unscaled SFT LRs + real 25-step warmup reaching peak plateau (`--num-iterations 40 --warmup-ratio 0.625 --warmdown-ratio 0.0`)** *(fast preview of Exp 2B on `c511-m128`)*: Because `--warmup-ratio` is a fraction of `--num-iterations`, passing `0.05` on a 10-step test would only warm up for `0.5` steps. Running `40` steps with `--warmup-ratio 0.625 --warmdown-ratio 0.0` reproduces the exact ~25-step linear warmup (`0.05 × 483`) and then tests `15` full-LR plateau updates (`lrm = 1.0`).

```bash
# TODO 4A (explicitly reproduces old batch_scale=1.412832x LRs on c511-m128):
NANOCHAT_RUN_NAME=nanochat-rlm uv run --no-sync python -m scripts.rlm_sft \
    --checkpoint-dir training_run/nanochat-rlm/pretrain-c511-m128/train/checkpoints \
    --output-dir training_run/nanochat-rlm/pretrain-c511-m128/sft-smoke-4a \
    --episode-mix 4x16:29,12x4:2,24x2:2 \
    --loss-weighting global-token \
    --embedding-lr 0.423850 --unembedding-lr 0.011303 --matrix-lr 0.028257 --scalar-lr 0.706416 \
    --num-iterations 10 --eval-every -1 --save-every -1

# TODO 4B (uses new unscaled SFT default LRs, warmup_ratio=0.0):
NANOCHAT_RUN_NAME=nanochat-rlm uv run --no-sync python -m scripts.rlm_sft \
    --checkpoint-dir training_run/nanochat-rlm/pretrain-c511-m128/train/checkpoints \
    --output-dir training_run/nanochat-rlm/pretrain-c511-m128/sft-smoke-4b \
    --episode-mix 4x16:29,12x4:2,24x2:2 \
    --loss-weighting global-token \
    --num-iterations 10 --eval-every -1 --save-every -1

# TODO 4C (default unscaled SFT LRs + real 25-step warmup + 15 peak-LR plateau steps):
NANOCHAT_RUN_NAME=nanochat-rlm uv run --no-sync python -m scripts.rlm_sft \
    --checkpoint-dir training_run/nanochat-rlm/pretrain-c511-m128/train/checkpoints \
    --output-dir training_run/nanochat-rlm/pretrain-c511-m128/sft-smoke-4c \
    --episode-mix 4x16:29,12x4:2,24x2:2 \
    --loss-weighting global-token \
    --num-iterations 40 --warmup-ratio 0.625 --warmdown-ratio 0.0 \
    --eval-every -1 --save-every -1
```

### Stage 2 — Full-Epoch Stability & `ChatCORE` Recovery

- `[ ]` **TODO 4D — Full epoch (`--num-iterations -1`) with the Stage-1 winner**: Expected configuration is `--loss-weighting global-token` + Bug 3 FIFO + drop `batch_scale` + `--warmup-ratio 0.05` on `4x16:29,12x4:2,24x2:2`. Verify:
  1. Whether the late-run warmdown degradation (`u421: 0.994 → u483: 1.143`) disappears and whether `smear_gate.weight` (`2.694`), `x0_lambdas` (`39.97`), and special-token `value_embeds.1` (`75.6–99.2`) stay inside normal bounds.
  2. How far `ChatCORE` recovers above `0.0819` (especially `GSM8K`, whose prompt + completion crosses the `511`-token chunk boundary into Cycle 2 memory).

### Stage 3 — `511/128` Ceiling Baseline & Conditional Stabilizers

- `[ ]` **TODO 4E — Fixed-4c `c511-m128` baseline (`--episode-mix 4x16:32`)**: Run full-epoch `c511-m128` SFT with `--episode-mix 4x16:32`, `--loss-weighting global-token`, unscaled SFT LRs, and `--warmup-ratio 0.05`. Unlike `1023/512` (which has Old `step 504 = 0.2236`), `511/128` has no healthy non-mixed SFT baseline; this cleanly separates the cost of `4c -> 24c` mixed-episode unrolling from intrinsic `511/128` capacity and Cycle-2 `GSM8K` rollover limits.
- `[ ]` **TODO 4F — Conditional stabilizers *(run ONLY if Stage 1/2 still spikes mid-run or drifts in warmdown)***:
  - Test `--load-optimizer 0` (fresh AdamW/Muon moments, eliminating stale `beta2=0.995` statistics).
  - If an outlier 24-cycle microbatch still spikes AdamW groups (`summary_embedding`, `x0_lambdas`, `smear_params`, which Muon does not norm-normalize), test adding SFT gradient-norm clipping (e.g. `max_norm = 1.0`) or lowering `--init-lr-frac` (e.g. `0.5`).

---

## 4. Related Follow-Ups Pending Discussion (Not Yet Scheduled)

- **Pre-SFT baseline diagnostic**: Run `ARC-Challenge` on the `step 5574` pretraining checkpoints (`pretrain-2` vs. `pretrain-1023-c4`) to separate pretraining vs. SFT contributions to the `-5.03 pp` `ARC-Challenge` gap.
- **Confirmed codebase bugs status** ([Audit Section 3](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#3-detailed-walkthrough-of-the-four-confirmed-codebase-bugs)): Bugs 1–4 (`rlm_train.py` resume decay/metadata, `sft_dataloader.py` sparse-short refill & FIFO long-bucket ordering, and `tokenizer.py` >2048 completion truncation) are fixed with regression tests in the working tree.
- **Section 5 safeguards status** ([Audit Section 5](RLM_TRAINING_AUDIT_AND_SFT_ANALYSIS.md#5-minor-risks--safeguard-gaps)): All 8 items (`require_finite_state` in `sft_update`, `allow_nan=False` in `save_checkpoint`, rejecting 1-cycle-only and duplicate `--episode-mix` shapes, `--eval-batches` defaulting to one full pattern, fresh/non-stale checkpoint `val_loss`, SFT env defaults, pretraining `recompile_limit >= 16`, Cycle-0 `decode_token` capacity, `dataloader` CUDA `pin_memory` check, and `prune_checkpoints` handling changed `keep_last`) are fixed and verified; hardcoded `smear_params` `lr=0.2` in [`nanochat/gpt.py`](../../nanochat/gpt.py#L454) matches upstream `karpathy/nanochat` and was intentionally left unchanged.

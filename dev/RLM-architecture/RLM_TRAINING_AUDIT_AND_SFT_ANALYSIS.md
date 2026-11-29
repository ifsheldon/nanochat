# RLM Training Code Audit & SFT Instability / Loss-Weighting Analysis

Recorded on November 29, 2026, from a line-by-line audit of branch `rlm` (`4e4dbdc`) and diagnostics across three RLM runs:
- **Old RLM `1023/512`** (`training_run/nanochat-rlm/sft/`, step `504`, fixed 4-cycle SFT, pre-Issue-#2 packer)
- **New `pretrain-1023-c4`** (`training_run/nanochat-rlm/pretrain-1023-c4/sft/`, step `498`, mixed-episode `4/12/24` SFT)
- **New `pretrain-c511-m128`** (`training_run/nanochat-rlm/pretrain-c511-m128/sft/`, step `483`, mixed-episode `4/12/24` SFT)

---

## 1. Extreme Gradient-Weight Imbalance Under `--loss-weighting microbatch`

### How `--loss-weighting microbatch` Works in Code

In [`sft_episode_loss`](../../nanochat/rlm_sft.py#L31-L58) and [`sft_update`](../../nanochat/rlm_sft.py#L69-L139), each microbatch $j \in \{1, \dots, A\}$ computes its own mean cross-entropy loss over supervised assistant text tokens and eligible `<EOM>` readouts:

$$
L_j = \frac{S_j}{N_j},
$$

where $S_j$ is the sum of per-token losses in microbatch $j$ and $N_j$ is its count of supervised prediction targets. With `--loss-weighting microbatch` ([`nanochat/rlm_sft.py`](../../nanochat/rlm_sft.py#L108-L112)), every microbatch receives the identical multiplier `scale = 1.0 / accumulation`, so one optimizer update minimizes:

$$
L_{\mathrm{micro}} = \frac{1}{A} \sum_{j=1}^{A} \frac{S_j}{N_j}.
$$

Consequently, **every single supervised prediction inside microbatch $j$ enters the gradient with effective coefficient**:

$$
w_{j,\mathrm{tok}} = \frac{1}{A \cdot N_j}.
$$

When every microbatch has roughly the same $N_j$ (as in fixed 4-cycle SFT), every token receives nearly the same weight. When microbatches mix 4-, 12-, and 24-cycle episodes with very different conversation densities and answer lengths, $N_j$ varies by more than two orders of magnitude.

### Measured Target-Count Skew in `4x8:29,12x2:2,24x1:2`

From the full-mixture replay in [`training_run/sft-answer-analysis-20261116/packed.json`](../../training_run/sft-answer-analysis-20261116/packed.json) (`498` updates, `A = 33` microbatches per update):

| Microbatch shape | Microbatches / update | Group grad share ($1/33$ each) | Mean $N_j$ | Median $N_j$ | p10 $N_j$ | Min $N_j$ | Max $N_j$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4x8` (4 cycles × 8 eps) | 29 | `87.88%` | `20,090` | `20,128` | `17,644` | `10,971` | `26,651` |
| `12x2` (12 cycles × 2 eps) | 2 | `6.06%` | `3,954` | `3,064` | `1,171` | **`99`** | `22,640` |
| `24x1` (24 cycles × 1 ep) | 2 | `6.06%` | `3,256` | `2,067` | `426` | **`94`** | `11,506` |

- **Up to `214×` per-token gradient amplification**: Comparing a typical `4x8` microbatch (`20,090` targets) against the sparsest `24x1` microbatch (`94` targets), each token in that `24x1` microbatch gets:
  $$\frac{20{,}090}{94} \approx 213.7\times$$
  the gradient weight of an ordinary `4x8` token (and even at the 10th percentile of `24x1`, `426` targets, each token gets ~`47×` weight) — all backpropagated through **24 unclipped recurrent cycles** (6× deeper than pretraining's 4 cycles).
- **Reduced gradient share on ordinary 4-cycle chat/reasoning**: `4x8` episodes (which carry ~`98.5%` of all `GSM8K` and `MMLU` targets across the update) drop from `100%` of the update gradient in old fixed `4x8:32` SFT to `87.88%` (`29/33`).

### Visible Impact in `pretrain-1023-c4` Logs and Evaluations

In [`training_run/nanochat-rlm/pretrain-1023-c4/sft/updates.jsonl`](../../training_run/nanochat-rlm/pretrain-1023-c4/sft/updates.jsonl), sparse 24-cycle batches repeatedly drive large spikes in the optimized `loss` relative to the global token-weighted `token_loss`:

| Update | Optimized `loss` | Global `token_loss` | Gap (`loss − token_loss`) | Group `4c` (`loss`, targets) | Group `12c` (`loss`, targets) | Group `24c` (`loss`, targets) |
| ---: | ---: | ---: | ---: | --- | --- | --- |
| 3 | `1.6555` | `1.5593` | `+0.0962` | `1.556` (`581,783`) | `1.552` (`14,776`) | `1.952` (`5,298`) |
| 221 | `1.1342` | `1.0312` | `+0.1031` | `1.028` (`585,823`) | `1.587` (`1,548`) | **`2.399`** (`810`) |
| 400 | `1.0391` | `0.9666` | `+0.0725` | `0.964` (`580,712`) | `1.223` (`3,195`) | **`1.830`** (`824`) |
| 407 | `1.0403` | `0.9513` | `+0.0890` | `0.946` (`571,519`) | `1.386` (`4,864`) | **`2.037`** (`842`) |
| 491 | `1.0147` | `0.9257` | `+0.0889` | `0.920` (`587,312`) | `1.463` (`4,226`) | **`1.590`** (`1,682`) |

- **Higher late-training volatility**: Across the last 50 updates, `loss` standard deviation nearly doubled compared to Old fixed-4c SFT (`0.0273` vs. `0.0156`).
- **Behavioral tradeoff**: On identical 33 mixed validation batches, New `pretrain-1023-c4` cut delayed-answer cycle-13 loss by `-0.312` nats (`1.303` vs. `1.615`), and on 4-cycle per-source validation it beat Old on `MMLU_test` (`0.6910` vs. `0.7212`) and `GSM8K_test` (`0.8001` vs. `0.9105`). Yet it regressed by `+0.050` nats on `SmolTalk_test` (`0.9258` vs. `0.8759`), lost calibration on `ARC-Challenge` (`42.83%` vs. `47.87%`), and drifted into chatty `SmolTalk` prose without `<|python_start|>` or `####` on `GSM8K` (`6.75%` vs. `12.05%`).

**Contrast with `--loss-weighting group-token`**: [`nanochat/rlm_sft.py`](../../nanochat/rlm_sft.py#L111) scales by `group_weights[cycles] * count / group_targets[cycles]`, pooling all supervised targets within a cycle group ($N_c = \sum_{j \in G_c} N_j$) so a single `94`-target microbatch cannot blow up its token weight by `214×`. As documented in [`RLM_SFT_LOSS_WEIGHTING.md`](RLM_SFT_LOSS_WEIGHTING.md), the tradeoff is that short filler conversations inside 12/24-cycle episodes also dilute delayed-answer coefficients (e.g., from `2.79%` to `1.98%` under `4:0.88,12:0.06,24:0.06`).

---

## 2. SFT Updates (`498` vs. `504` vs. `574`), Warm-Started AdamW, and Original NanoChat SFT

### Why the Update Count Differs (`574` vs. `504` vs. `498` vs. `483`)

All runs set `--num-iterations -1` (stop after one epoch when `consumed >= 789,759` conversations in `SmolTalk + MMLU x3 + GSM8K x4`):
- **Original Base `spark-d24` (`574` updates)**: `2,048`-token rows with the pre-#2 uncropped buffer clogged earliest and had the most row-end padding, requiring more updates to consume `789,759` conversations.
- **Old RLM `1023/512` (`504` updates)**: `4,092`-token rows clogged around update `95` (`9.05%` padding overall), finishing the epoch in `504` updates (`790,367` consumed).
- **New `pretrain-1023-c4` (`498` updates)**: Mixed `4/12/24` packing cut padding to `0.25%` (`790,771` consumed).
- **New `pretrain-c511-m128` (`483` updates)**: Mixed `4/12/24` packing with `511`-token chunks (`483` updates, `791,210` consumed).

### What Warm-Started AdamW (`load_optimizer=1`, `warmup_ratio=0.0`, `init_lr_frac=0.8`, `batch_scale=sqrt(2)`) Does

In [`scripts/rlm_sft.py`](../../scripts/rlm_sft.py#L120-L139) and [`adamw_step_fused`](../../nanochat/optim.py#L44-L63):

1. **Batch-size LR scaling (`1.414×`)**: Line `120` sets `batch_scale = math.sqrt(args.total_batch_size / 524_288)` (`1.4135` for `1,047,552`; `1.4128` for `1,046,528`), multiplying all four base LRs (`embedding_lr=0.3`, `unembedding_lr=0.008`, `matrix_lr=0.02`, `scalar_lr=0.5`) by `~1.414`.
2. **Immediate `16×` LR jump with zero warmup**: Pretraining decays LR down to `final_lr_frac = 0.05` (`5%` of base). With `warmup_ratio = 0.0` and `init_lr_frac = 0.8`, SFT Step 1 jumps immediately to `80%` of the batch-scaled base LR — a **`16×` step-change** on Step 1.
3. **Inherited saturated AdamW step counter (`step = 5574`)**: Loading `optim_005574_rank0.pt` (`--load-optimizer 1`) restores `exp_avg`, `exp_avg_sq`, and `step = 5574` (`558` for scheduled-frozen `wte`). In [`adamw_step_fused`](../../nanochat/optim.py#L54-L59):
   ```python
   bias1 = 1 - beta1_t ** step_t
   bias2 = 1 - beta2_t ** step_t
   denom = (exp_avg_sq32 / bias2).sqrt() + eps_t
   step_size = lr_t / bias1
   ```
   Because `step = 5574`, `bias1 ≈ 1.0` and `bias2 ≈ 1.0` are already saturated.
4. **Effect on unseen SFT special tokens (IDs `32760–32767`)**: `<|user_start|>`, `<|user_end|>`, `<|assistant_start|>`, `<|assistant_end|>`, `<|python_start|>`, `<|python_end|>`, `<|output_start|>`, and `<|output_end|>` never appeared during ClimbMix pretraining, so their rows in `transformer.wte` and `value_embeds.*` start SFT with `exp_avg == 0` and `exp_avg_sq == 0`. On SFT step $t$, `exp_avg` warms at rate $1 - \beta_1^t$ (`beta1 = 0.8`), while `exp_avg_sq` warms at rate $1 - \beta_2^t$ (`beta2 = 0.995`) — **without `bias2` normalizing `exp_avg_sq`**. Under a steady gradient $g$, the actual AdamW step relative to properly bias-corrected AdamW is:
   $$\frac{\text{actual step}}{\text{corrected step}} = \frac{1 - \beta_1^t}{\sqrt{1 - \beta_2^t}},$$
   which is **`2.83×` on Step 1** ($0.2 / \sqrt{0.005}$) and peaks at **`4.27×` on Step 5**!
   Verified directly in **both** the original `spark-d24` SFT checkpoint (`model_000574.pt`, unscaled LRs) and the three RLM SFT checkpoints (`model_000504.pt`, `model_000498.pt`, `model_000483.pt`, `~1.414×` scaled LRs): in ~500–574 SFT steps, `value_embeds.1.weight` row norms for those 8 unseen special tokens grew from initialization (`~1.0`) to overtake or rival ordinary tokens trained for all ~5,570 pretraining steps — with RLM SFT `~1.3–1.4×` larger on `wte` than `spark-d24` due to `batch_scale = sqrt(2)`:

   | Token (`id`) | Base `spark-d24` (`574`, no `batch_scale`) `wte` / `ve1` | Old `1023/512` (`504`) `wte` / `ve1` | New `1023-c4` (`498`) `wte` / `ve1` | New `c511-m128` (`483`) `wte` / `ve1` |
   | --- | ---: | ---: | ---: | ---: |
   | Ordinary vocab median | `359.0` / `64.0` | `360.1` / `61.5` | `368.1` / `66.7` | `368.5` / `70.8` |
   | `<\|user_start\|>` (`32760`) | `99.8` / `59.2` | `130.9` / `64.2` | `136.2` / `89.4` | `133.6` / `75.6` |
   | `<\|user_end\|>` (`32761`) | `102.1` / `48.4` | `133.0` / `59.1` | `137.8` / `78.4` | `145.6` / **`99.2`** |
   | `<\|assistant_end\|>` (`32763`) | `109.5` / `56.8` | `137.4` / `76.0` | `144.2` / `94.1` | `146.6` / `87.5` |
   | `<\|output_start\|>` (`32766`) | `109.1` / `72.7` | `133.0` / `84.0` | `147.1` / **`97.4`** | `155.4` / `96.9` |
   | `<\|output_end\|>` (`32767`) | `116.0` / **`86.7`** | `135.2` / **`94.7`** | `150.2` / `89.9` | `140.4` / `96.8` |

5. **Effect on dense `summary_embedding` & `eom_embedding`**: In [`GPT.setup_optimizer`](../../nanochat/gpt.py#L456-L460), these two single-vector parameters sit in an AdamW group using sparse-embedding hyperparameters (`betas=(0.8, 0.995)`, `lr = embedding_lr * dmodel_lr_scale`). With `batch_scale = sqrt(2)` and `init_lr_frac = 0.8`, their Step-1 LR is `0.3 * (1536/768)^(-0.5) * sqrt(2) * 0.8 = 0.24`. When a deeper 24-cycle SFT gradient exceeds pretraining's `sqrt(exp_avg_sq)`, `beta2 = 0.995` updates `exp_avg_sq` by only `0.5%` while `beta1 = 0.8` updates `exp_avg` by `20%`, producing large initial coordinate overshoots.

### What Original NanoChat SFT (`scripts/chat_sft.py`) Did

To make the comparison across the 5 mechanisms above unambiguous: **Items 2, 3, and 4 exist in both [`scripts/chat_sft.py`](../../scripts/chat_sft.py) and historical [`scripts/rlm_sft.py`](../../scripts/rlm_sft.py), whereas Items 1 (`batch_scale`) and 5 (`summary_embedding`/`eom_embedding`) are RLM-only:**

| Item above | In `scripts/chat_sft.py`? | In Nov 15–23 `scripts/rlm_sft.py`? | Detail |
| --- | :---: | :---: | --- |
| **1. `batch_scale = sqrt(total_batch / 524_288) ≈ 1.414×`** | **No** | **Yes** | Even though `spark-d24` SFT inherited `meta["total_batch_size"] = 1,048,576` (`meta_005568.json`), [`scripts/chat_sft.py`](../../scripts/chat_sft.py#L145) passes raw `embedding_lr=0.3`, `unembedding_lr=0.008`, `matrix_lr=0.02`, `scalar_lr=0.5`. |
| **2. `16×` Step-1 LR jump (`warmup=0.0, init_lr_frac=0.8`)** | **Yes** | **Yes** | Both jump from pretraining's `0.05` final LR directly to `0.8`. |
| **3. Warm-started AdamW (`load_optimizer=1, step≈5570`)** | **Yes** | **Yes** | Both restore pretraining `exp_avg`, `exp_avg_sq`, and saturated `step`. |
| **4. Unseen special-token (`32760–32767`) overshoot** | **Yes** | **Yes** | Measured directly in `spark-d24` `model_000574.pt` (`value_embeds.1` up to `86.7` on `<\|output_end\|>`, `~1.3–1.4×` smaller on `wte` than RLM SFT). |
| **5. `summary_embedding` & `eom_embedding` in `beta2=0.995`** | **No** | **Yes** | Standard `GPT` has no `_extra_embedding_parameters()` ([`nanochat/gpt.py`](../../nanochat/gpt.py#L425-L460)). |

Comparing [`scripts/chat_sft.py`](../../scripts/chat_sft.py) against Old RLM SFT (`8ef7d19`) and New Mixed RLM SFT (`HEAD` pre-fix, Nov 23):

| Setting / Behavior | Original `scripts/chat_sft.py` | Old RLM SFT (`8ef7d19`, step `504`) | New Mixed RLM SFT (Nov 23, steps `498` / `483`) |
| --- | --- | --- | --- |
| Warm-start & LR schedule | `load_optimizer=1`, `init_lr_frac=0.8`, `warmup_ratio=0.0`, `warmdown_ratio=0.5`, `final_lr_frac=0.0`, `weight_decay=0.0` | Same | Same |
| **Batch-size LR scaling (`batch_scale`)** | **None** ([line 145](../../scripts/chat_sft.py#L145) passes raw unscaled LRs even at `total_batch_size = 1,048,576`) | **`sqrt(total_batch_size / 524_288) ≈ 1.414×`** (`1.414×` higher LRs than `chat_sft.py`) | **`sqrt(total_batch_size / 524_288) ≈ 1.414×`** |
| **Recurrent / special params** | None (`wte` + `value_embeds` special tokens only) | Adds `summary_embedding` + `eom_embedding` (`betas=(0.8, 0.995)`) | Same |
| **Microbatch structure** | Homogeneous `2,048`-token rows, `loss / grad_accum_steps` | Homogeneous `4c × 1,023` (`4x8:32`), `loss / accumulation` | Mixed `4c / 12c / 24c` (`4x8:29,12x2:2,24x1:2`), `loss / accumulation` (`94`–`26,651` targets) |
| **BPTT depth jump at SFT** | None (single forward pass) | None (`4c` pretrain → `4c` SFT) | **`4c` pretrain → up to `24c` SFT (`6×` deeper)** |

Original `chat_sft.py` absorbed Items 2–4 without destabilizing ("worked cleanly" in the sense of staying numerically stable, even though special-token norms still grew as shown above) for three reasons: (a) every LR ran `~29%` cooler without `batch_scale`, (b) special-token updates affect single embedding rows that are immediately RMS-normalized in [`_forward_embeddings`](../../nanochat/gpt.py#L478) without multi-cycle amplification, and (c) standard `GPT` has no dense recurrent memory writer (`summary_embedding`), no `4 → 24` cycle BPTT jump, and no `214×` sparse-microbatch spikes. *(For the same reason, Old fixed-4c RLM SFT `step 504` also survived `batch_scale`: it stayed at `4` cycles on homogeneous `4x8` batches.)*

### Why `batch_scale` Existed in RLM SFT and Why It Was Removed

1. **Pretraining origin**: In [`scripts/base_train.py`](../../scripts/base_train.py#L292-L322) and [`nanochat/rlm_training.py`](../../nanochat/rlm_training.py#L136-L144), NanoChat's default base LRs (`embedding_lr=0.3`, `unembedding_lr=0.004`/`0.008`, `matrix_lr=0.02`, `scalar_lr=0.5`) were tuned at a reference batch size of `B_REF = 524,288` (`d12`). Pretraining scales all four LRs by $\sqrt{B / B_{\mathrm{ref}}} \approx 1.414\times$ when $B \approx 1{,}048{,}576$ because every text token is supervised (`~2 × B_REF` supervised targets per update).
2. **How it entered `scripts/rlm_sft.py`**: When RLM SFT was introduced in commit `8ef7d19`, the author wrote `# Match pretraining's batch-scaled learning rates` because `pretrain_metadata["training_config"]` stores unscaled CLI LRs, intending `--init-lr-frac 0.8` to mean `80%` of pretraining's effective peak LR. Upstream [`scripts/chat_sft.py`](../../scripts/chat_sft.py#L145) never did this.
3. **Why it over-scales assistant-only SFT**: Unlike pretraining, assistant-only SFT masks out user prompts, padding, and tool outputs (`-1`). In our `4x8:29,12x2:2,24x1:2` replay ([`RLM_SFT_LOSS_WEIGHTING.md`](RLM_SFT_LOSS_WEIGHTING.md#L269)), an update of `1,047,552` input text positions averages only **`597,036` supervised predictions** (`1.14 × B_REF`, virtually identical to `B_REF = 524,288`). Scaling SFT LRs up by `sqrt(1,047,552 / 524,288) ≈ 1.414×` therefore inflates LRs relative to the actual supervised batch size.

### Decision and Follow-Up Rationale (Drop `batch_scale` + Short Warmup vs. Keep `--load-optimizer 1`)

- **Implemented (`batch_scale` removed in SFT only)**: [`scripts/rlm_sft.py`](../../scripts/rlm_sft.py#L124-L127) now passes unscaled base LRs to `model.setup_optimizer(...)`, matching [`scripts/chat_sft.py`](../../scripts/chat_sft.py#L145), while pretraining [`nanochat/rlm_training.py`](../../nanochat/rlm_training.py#L136-L144) keeps `batch_scale`. Any experiment intentionally comparing against the old `batch_scale` LRs (`Exp 4A` on `c511-m128`, or optional scaled-LR baselines) can pass them via explicit CLI flags documented in [`RLM_SFT_EXPERIMENTS_TODO.md`](RLM_SFT_EXPERIMENTS_TODO.md#reproducing-the-old-batch_scale-lrs-via-cli).
- **Why dropping `batch_scale` alone still leaves a gap on `4 → 24` cycle runs**:
  1. Hardcoded `smear_params` (`lr=0.2` in [`nanochat/gpt.py`](../../nanochat/gpt.py#L454), verified still hardcoded upstream in `karpathy/nanochat` commit `92d63d4` with `0` upstream issues/PRs) ignores `batch_scale` completely (`0.16` on Step 1 either way).
  2. With `warmup_ratio=0.0`, Step 1 still jumps `16×` (`0.05 → 0.8`) into `24`-cycle BPTT with stale `beta2=0.995` moments on `summary_embedding` and zero moments on unseen special tokens.
- **Why pairing unscaled SFT LRs with `--warmup-ratio 0.05` (~25 updates) is preferred over changing optimizer state defaults**:
  - In [`sft_lr_multiplier`](../../nanochat/sft_training.py#L99-L100), Update `1` (`progress = 0.0`) executes at `1e-8 / 0.05 = 2e-7`, letting the first update safely seed `exp_avg` and `exp_avg_sq` with real `24`-cycle SFT gradients before parameters move appreciably, then ramps linearly over ~25 updates.
  - This single CLI option protects `summary_embedding`, hardcoded `smear_params`, `x0_lambdas`, and unseen special tokens (`0.04 × 2.83 = 0.11×` effective Step-1 multiplier, `0.20 × 4.27 = 0.85×` at Step 5) while retaining `--load-optimizer 1` trunk curvature (avoiding the fresh-moment degradation noted in [`scripts/chat_sft.py`](../../scripts/chat_sft.py#L162)).
- **Controlled testing plan**: `--warmup-ratio` stays `0.0` by default in code, `--load-optimizer 1` stays default, and SFT gradient clipping / `gpt.py` LR changes remain deferred; `Exp 2A` / `4B` (unscaled LRs alone) vs. `Exp 2B` / `4C` (unscaled LRs + warmup) isolate each effect directly in [`RLM_SFT_EXPERIMENTS_TODO.md`](RLM_SFT_EXPERIMENTS_TODO.md#2-issue-2-sft-lr-scaling--warmup-experiments).

---

## 3. Detailed Walkthrough of the Four Confirmed Codebase Bugs

*(Code audit on branch `rlm` @ `4e4dbdc`; all four bugs were verified with read-only reproductions, and no repository code has been modified.)*

### Bug 1 [High]: Pretraining Resume Mixes Old Saved `initial_lr` with New CLI Muon `decay` and Logs Mismatched Metadata

- **Location**: [`scripts/rlm_train.py`](../../scripts/rlm_train.py#L408-L413) and [`nanochat/rlm_training.py`](../../nanochat/rlm_training.py#L125-L157)
- **Mechanism**:
  ```python
  optimizer, decay = build_optimizer(model, config)  # line 408: computes new initial_lr & decay from CLI
  if optimizer_data is not None:
      local_optimizer = OptimizerStateLayout.from_optimizer(optimizer).shard(
          optimizer_data, runtime.rank, runtime.world_size,
      )
      optimizer.load_state_dict(local_optimizer)     # line 413: overwrites param_groups (including initial_lr!)
  ```
  While [`RLM_TRAINING_SETTINGS.md`](../RLM_TRAINING_SETTINGS.md#checkpoints-stopping-and-resume) documents that saved optimizer base learning rates are preserved on resume, two real inconsistencies occur:
  1. `decay` returned by `build_optimizer` on line `408` is **not** overwritten by `load_state_dict`, so `apply_schedule` ([`nanochat/rlm_training.py`](../../nanochat/rlm_training.py#L154-L156)) applies the **new** CLI `--weight-decay` / `--total-batch-token-size` `decay` to Muon groups while scaling the **old** saved `initial_lr`!
  2. Resumed `attempts/<ts>/run.json` and subsequent `meta_*.json["training_config"]` record the **new** CLI `--embedding-lr`, `--matrix-lr`, etc., even though training silently uses the old saved `initial_lr`.
  *(Contrast [`scripts/rlm_sft.py`](../../scripts/rlm_sft.py#L125-L137) and [`scripts/chat_sft.py`](../../scripts/chat_sft.py#L155-L159), which snapshot `base_lrs` before `load_state_dict` and explicitly reapply them.)*
- **Impact**: Unaffected on `pretrain-1023-c4` and `pretrain-c511-m128` (no LR changes on resume), but silently produces mixed LR/decay state and misleading metadata on any direct `rlm_train.py` resume that passes different LRs or `--total-batch-token-size`.
- **Clean fix direction**: Either reject mismatched CLI LRs/`--weight-decay` on resume (like `h100_rlm.py` does for budget) or consistently save/restore `initial_decay` alongside `initial_lr`.

### Bug 2 [High]: `sft_mixed_episode_loader.refill_buffer()` Loops Multiple Epochs & Duplicates Long Items When `0 < num_short < buffer_size`

- **Location**: [`nanochat/sft_dataloader.py`](../../nanochat/sft_dataloader.py#L203-L227)
- **Mechanism**:
  ```python
  while len(waiting[0]) < buffer_size and reads_without_short < cycle_length:  # line 207
      ...
      level = next(i for i, capacity in enumerate(capacities) if len(ids) <= capacity)
      waiting[level].append((ids, mask))
      reads_without_short = 0 if level == 0 else reads_without_short + 1       # line 227
  ```
  Resetting `reads_without_short = 0` on every `level == 0` conversation means `reads_without_short` **never reaches `cycle_length`** whenever a dataset (or rank shard) contains between `1` and `buffer_size - 1` short conversations. To fill `len(waiting[0]) == 100`, `refill_buffer()` wraps around the entire dataset $\lceil \text{buffer\_size} / k \rceil$ times on the **very first call**.
- **Concrete repro**: `1` short + `99` long conversations with `buffer_size = 100` jumps to `epoch = 101, consumed = 1` and queues **`9,900` duplicate long conversations** in `waiting[1:]` before yielding the first batch, causing memory bloat and $O(N^2)$ scans in `build_row`.
- **Impact**: Did not trigger on the full SFT mixture (~`785K` short items $\gg 100$), but will break small/long-heavy held-out datasets or multi-rank shards with few short items.
- **Clean fix direction**: Bound `refill_buffer()` by a non-resetting `reads < cycle_length` counter (at most one full dataset pass per refill call).

### Bug 3 [High — Active in Mixed SFT Runs]: `sft_mixed_episode_loader.build_row()` Turns Long Buckets Into Max-Length Priority Queues Instead of FIFO

- **Location**: [`nanochat/sft_dataloader.py`](../../nanochat/sft_dataloader.py#L196), [`L236-L244`](../../nanochat/sft_dataloader.py#L236-L244)
- **Mechanism**:
  Line `196` states `# waiting[0] is the best-fit buffer of the shortest length; longer levels are unbounded queues.` However, inside `build_row(level)`:
  ```python
  opens_long_episode = not row and level > 0 and waiting[level]
  best = None
  for pool in ([level] if opens_long_episode else range(level + 1)):
      for i, (conv, _) in enumerate(waiting[pool]):
          if len(conv) <= remaining and (best is None or len(conv) > best[0]):  # line 240
              best = (len(conv), pool, i)
  ```
  When `opens_long_episode` is `True`, the row is empty (`remaining == capacities[level]`), so **every** item in `waiting[level]` satisfies `len(conv) <= remaining`. Line `240` therefore always selects the **longest** queued conversation in `waiting[level]` (`len(conv) > best[0]`) instead of popping FIFO (`i = 0`).
- **Active impact on existing mixed SFT runs**:
  - Whenever a long bucket accumulates a backlog (e.g., `pretrain-1023-c4` had `~150` 13–24-cycle conversations still queued at epoch end), shorter conversations in that bucket are starved behind newly arriving longer ones.
  - In `pretrain-c511-m128` (`24` cycles = `12,265` tokens, half of `1023-c4`'s `24,553`), `waiting[2]` (`6,134..12,265` tokens) fills much faster than `24x2:2` drains it. Consequently, `build_row` cherry-picked almost exclusively `~11K–12.2K`-token delayed-answer conversations on every step — directly visible in [`pretrain-c511-m128/sft/updates.jsonl`](../../training_run/nanochat-rlm/pretrain-c511-m128/sft/updates.jsonl), where Group 24 has `0.0` supervised loss on cycles `1..17` across nearly every update `2..483`!
- **Clean fix direction**: When `opens_long_episode` is `True`, pop the oldest item `waiting[level].pop(0)` (or `deque.popleft()`), and use best-fit (`len(conv) > best[0]`) only to pack the remaining space afterward.

### Bug 4 [Medium]: `RustBPETokenizer.render_for_completion()` Silently Truncates Prompts `>2048` Tokens and Drops `<|user_end|>`

- **Location**: [`nanochat/tokenizer.py`](../../nanochat/tokenizer.py#L242-L260) (calling [`line 140`](../../nanochat/tokenizer.py#L140))
- **Mechanism**:
  ```python
  ids, mask = self.render_conversation(conversation)  # line 255: uses default max_tokens=2048!
  assistant_start = self.encode_special("<|assistant_start|>")
  ids.append(assistant_start)
  return ids
  ```
  For any prompt longer than `2,048` tokens, `render_conversation` slices `ids[:2048]`, chopping off the end of the user prompt **and `<|user_end|>`**, and `render_for_completion` then appends `<|assistant_start|>` directly onto mid-user text (`len == 2049`, no `<|user_end|>`).
- **Impact**: Short ChatCORE prompts (`< 2,048` tokens) are unaffected, but any multi-cycle long-context completion evaluation (`> 2` cycles at `text_length=1023`, or `> 4` cycles at `text_length=511`) or RL rollout is silently truncated and malformed.
- **Clean fix direction**: Pass `max_tokens=None` inside `render_for_completion` (or expose an explicit `max_tokens=None` argument).

---

## 4. Why `pretrain-c511-m128` Blew Up on SFT Step 2 (`1.609 → 5.147`)

### Exact Empirical Signature in `pretrain-c511-m128/sft/updates.jsonl`

Inspecting per-group and per-cycle losses in [`training_run/nanochat-rlm/pretrain-c511-m128/sft/updates.jsonl`](../../training_run/nanochat-rlm/pretrain-c511-m128/sft/updates.jsonl) isolates the exact site of failure:

- **Update 1 (`loss = 1.6091`)**: `g4` (`1.6020`) and `g12` (`1.6420`) start normally, while `g24` (`1.6703`, `6,828` targets) hits **five cycles with `17.2–18.2` nat losses** (`[17.284, 18.077, 0.0, 17.640, ..., 18.185, ..., 17.179, ...]`), weighted at `1/33` under `--loss-weighting microbatch`.
- **Update 2 (`loss = 5.1468`)**: **Cycle 1 is completely untouched** (`g4 c1: 1.626 → 1.645`; `g12 c1: 1.615 → 1.671`), while **every recurrent Cycle $c \ge 2$ explodes to `5.5–7.0` with a period-2 oscillation**:
  - `g4`: `[1.645, 6.529, 5.981, 6.750]`
  - `g12`: `[1.671, 6.891, 5.568, 6.676, 5.801, 6.627, 5.665, 6.628, 5.913, 6.196, 6.043, 7.045]`
  - `g24`: `[0.0 × 15, 5.043, 5.774, 6.526, 5.976, 6.603, 6.133, 6.969, 5.346, 6.284]`
- **Updates 3–10**: Loss snaps back to `1.6787` on Update 3 (`g4: [1.628, 1.605, 1.676, 1.892]`, while `g24` still hits `14.199` / `13.184` on cycles 16–17), then climbs back to `1.88–2.07` over Updates 4–10.
- **Late-run degradation (`421 → 483`)**: After recovering to `0.9943` at Update 421 (`lrm = 0.2575`, `g4: [0.981, 1.001, 0.990, 0.925]`), loss **deteriorates again during warmdown** to `1.1433` at Update 483 (`lrm = 0.0004`, `g4: [1.022, 1.150, 1.200, 1.090]`), widening the `c2 − c1` handoff gap from `+0.020` to `+0.128`.

### Causal Chain

1. **Why Cycle 1 invariance pinpoints the memory/residual pathway**: Cycle 1 has `memory = None`, and causal attention prevents Cycle 1 text from attending to the `<summarize>` suffix. Thus **`summary_embedding` has zero effect on Cycle 1 loss** and immediate direct impact on every Cycle $c \ge 2$, amplified across cycles by `x0_lambdas`, `smear_gate`, `smear_lambda`, and `backout_lambda`.
2. **6× BPTT depth jump through a 4× tighter memory bottleneck**: `pretrain-c511-m128` only pretrained for `4` cycles with `memory_tokens = 128`, then jumped straight into `24`-cycle BPTT (`6×` unroll depth) with zero gradient clipping and `17–18` nat Update-1 spikes in `g24`.
3. **Warm-started AdamW (`beta2 = 0.995`, `step = 5574`, `warmup_ratio = 0.0`, `init_lr_frac = 0.8`, `batch_scale = sqrt(2)`)**: `summary_embedding` gets `lr = 0.24` on Step 1; when 24-cycle gradients spike above pretraining's `sqrt(exp_avg_sq)`, `beta2 = 0.995` updates `exp_avg_sq` by only `0.5%` while `beta1 = 0.8` moves `exp_avg` by `20%`, causing an immediate Step-1 overshoot on the memory writer.
4. **Aggressive scalar and hardcoded smear learning rates ([`nanochat/gpt.py`](../../nanochat/gpt.py#L453-L454))**: `x0_lambdas` receives `lr = scalar_lr * batch_scale * init_lr_frac = 0.565` (unscaled by `dmodel_lr_scale`), and `smear_params` (`smear_gate.weight`, `smear_lambda`, `backout_lambda`) hardcodes `lr = 0.2` regardless of `--scalar-lr` or `dmodel_lr_scale`. Checkpoint comparison (`model_000483.pt` vs. `pretrain-1023-c4/model_000498.pt`) confirms those parameters diverged strongly in `c511-m128`:
   - `smear_gate.weight` norm: **`2.694`** (`3×` larger than `1023-c4`'s `0.901` and Old's `0.872`)
   - `smear_lambda` / `backout_lambda`: `0.340` / `0.169` (vs. `0.213` / `0.269` in `1023-c4`)
   - `x0_lambdas` norm: **`39.97`** (vs. `30.10` in `1023-c4`; e.g., layer 20 reached **`8.77`** vs. `1.02`)
5. **Bug 3 + 511-token truncation & eval rollover**: Because `24` cycles = `12,265` tokens in `c511-m128`, `1,167` of the `3,562` read-then-answer conversations (`>12,265` tokens) were truncated/skipped, while Bug 3 filled `g24` almost purely with `~11K–12.2K`-token delayed-answer items. At evaluation time, `GSM8K` (`prompt + <=512` generated tokens) crosses the `511`-token chunk boundary into that damaged Cycle 2 memory (`1.52%`), whereas `1023`-token models finish `GSM8K` inside Cycle 1.

---

## 5. Minor Risks & Safeguard Gaps

### Primary Gap: No Post-Step `require_finite_state` Check in `sft_update`

Pretraining ([`nanochat/rlm_training.py`](../../nanochat/rlm_training.py#L209-L231)) enforces a three-stage numerical firewall on every update:
1. `require_finite_loss` on every microbatch forward
2. `require_finite_gradients` before `optimizer.step()`
3. `require_finite_state(model, optimizer, step)` **after** `optimizer.step()` and **before** publishing any checkpoint

In SFT ([`nanochat/rlm_sft.py`](../../nanochat/rlm_sft.py#L107-L120), [`scripts/rlm_sft.py`](../../scripts/rlm_sft.py#L216-L220)), stages (1) and (2) run, **but stage (3) is missing**:

```python
    require_finite_gradients(model, step)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    # Missing: require_finite_state(model, optimizer, step)
```

**Why finite gradients are not sufficient**:
- `grad32.square()` inside [`adamw_step_fused`](../../nanochat/optim.py#L52) or orthogonalization/NorMuon scaling inside `Muon` can produce `Inf`/`NaN` in `exp_avg_sq` or updated weights `p` **even when every incoming gradient is finite**.
- If that happens on a `--save-every` step or the final step, [`scripts/rlm_sft.py`](../../scripts/rlm_sft.py#L218-L219) immediately calls [`save_checkpoint`](../../nanochat/checkpoint_manager.py#L81-L115), writing corrupted `model_*.pt` / `optim_*.pt` tensors to disk as a "complete" checkpoint. Furthermore, `save_checkpoint` calls `json.dump(meta_data, f, indent=2)` ([`checkpoint_manager.py`](../../nanochat/checkpoint_manager.py#L113)) **without `allow_nan=False`**, allowing non-standard `NaN` in `val_loss` metadata if validation ever turns non-finite.

### Other Verified Minor Risks

| Risk | Location | Details |
| --- | --- | --- |
| 1-cycle `--episode-mix` startup hole | [`scripts/rlm_sft.py`](../../scripts/rlm_sft.py#L58-L64), [`nanochat/sft_dataloader.py`](../../nanochat/sft_dataloader.py#L21-L29) | Passing `--episode-mix 1x32:32` passes CLI validation, runs Step 0 forward+backward with `write_memory=False`, and crashes in `require_finite_gradients` with `Missing gradient for summary_embedding`. |
| Tight `recompile_limit = 8` in pretraining | [`scripts/rlm_train.py`](../../scripts/rlm_train.py#L417) | Unlike `rlm_sft.py:144`, pretraining keeps PyTorch's default `8`. Verified that `cycles >= 4` + `scheduled` freeze already compiles `8/8` unique graphs; any extra guard causes silent eager fallback. |
| SFT eval alignment, stale `val_loss`, missing env defaults | [`scripts/rlm_sft.py`](../../scripts/rlm_sft.py#L49), [`L213-L220`](../../scripts/rlm_sft.py#L213-L220), [`L257-L260`](../../scripts/rlm_sft.py#L257-L260) | Default `--eval-batches 16` misaligns with `33`-microbatch mixes; if `--save-every` is not a multiple of `--eval-every`, checkpoints carry a stale `val_loss`; omits `NANOCHAT_CUDA_MEMORY_LIMIT_GB`, `NANOCHAT_CHECKPOINT_RESERVE_GB`, and `OMP_NUM_THREADS` defaults. |
| Hardcoded `smear_params` LR | [`nanochat/gpt.py`](../../nanochat/gpt.py#L454) | `lr=0.2` ignores `--scalar-lr`, `batch_scale`, and `dmodel_lr_scale`. |
| Duplicate shape drop in `sft_update` | [`nanochat/rlm_sft.py`](../../nanochat/rlm_sft.py#L76) | `Counter({(shape.cycles, shape.batch_size): ...})` silently drops duplicate keys if `sft_update` is called programmatically without `parse_episode_mix`. |
| `decode_token` Cycle-0 capacity check | [`nanochat/rlm.py`](../../nanochat/rlm.py#L210-L212) | Enforces `memory_tokens + 1 + text_length`, which does not catch exceeding `1 + text_length` on Cycle 0 (`memory=None`) if called directly outside `RLMEngine`/`RLMGenerator`. |
| `dataloader` `device` string check | [`nanochat/dataloader.py`](../../nanochat/dataloader.py#L118) | `use_cuda = device == "cuda"` disables `pin_memory` if a `torch.device("cuda", 0)` or `"cuda:0"` string is passed (safe for current callers). |
| Retention journal `keep_last` mismatch | [`nanochat/rlm_checkpoints.py`](../../nanochat/rlm_checkpoints.py#L197-L198) | Resuming after an interrupted retention with a different `--keep-checkpoints` raises `CheckpointRetentionError` warnings until reconciled. |

---

## 6. Suggested Follow-Ups (Unimplemented)

1. **Code fixes**: Fix Bug 3 (FIFO pop for `opens_long_episode` in `sft_mixed_episode_loader`), Bug 2 (non-resetting read cap in `refill_buffer`), Bug 4 (`max_tokens=None` in `render_for_completion`), Bug 1 (consistent resume LR/decay handling in `scripts/rlm_train.py`), and add `require_finite_state` after `optimizer.step()` in `nanochat/rlm_sft.py`.
2. **Stabilize mixed-episode SFT**:
   - Compare `--loss-weighting group-token` (e.g., exact mix weights `4:0.8788,12:0.0606,24:0.0606` first to isolate variance reduction from group reweighting) against `microbatch`.
   - Test dropping `batch_scale = sqrt(2)` in SFT (matching `scripts/chat_sft.py`), adding SFT warmup (`--warmup-ratio 0.05`), resetting AdamW (`--load-optimizer 0` or resetting unseen special-token & `summary_embedding` moments), and/or gradient-norm clipping for 12/24-cycle BPTT.

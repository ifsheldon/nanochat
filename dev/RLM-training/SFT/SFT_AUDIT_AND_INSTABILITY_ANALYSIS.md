# RLM Training Code Audit & SFT Instability / Loss-Weighting Analysis

Recorded on November 29, 2026 from an audit of branch `rlm` (`4e4dbdc`) and diagnostics across three H100 RLM SFT runs; updated November 30, 2026 with **resolution status** following the implementation of all four bug fixes, all safeguard hardening items, and the follow-up code-review fixes (`#14`–`#26`, `#28`–`#40`):

- **Old RLM `1023/512`** (`training_run/nanochat-rlm/sft/`, step `504`, fixed 4-cycle SFT, pre-Issue-#2 packer)
- **New `pretrain-1023-c4`** (`training_run/nanochat-rlm/pretrain-1023-c4/sft/`, step `498`, Nov 23 streaming mixed `4/12/24` SFT with `--loss-weighting microbatch`)
- **New `pretrain-c511-m128`** (`training_run/nanochat-rlm/pretrain-c511-m128/sft/`, step `483`, Nov 23 streaming mixed `4/12/24` SFT with `--loss-weighting microbatch`)

---

## 1. Extreme Gradient-Weight Imbalance Under `--loss-weighting microbatch`

### How `--loss-weighting microbatch` Works in Code

In [`sft_episode_loss`](../../../nanochat/rlm_sft.py#L32-L62) and [`sft_update`](../../../nanochat/rlm_sft.py#L105-L210), each microbatch $j \in \{1, \dots, A\}$ computes its own mean cross-entropy loss over supervised assistant text tokens and eligible `<EOM>` readouts:

$$
L_j = \frac{S_j}{N_j},
$$

where $S_j$ is the sum of per-token losses in microbatch $j$ and $N_j$ is its count of supervised prediction targets. With `--loss-weighting microbatch` ([`nanochat/rlm_sft.py`](../../../nanochat/rlm_sft.py#L179-L180)), every microbatch receives the identical multiplier `scale = 1.0 / accumulation`, so one optimizer update minimizes:

$$
L_{\mathrm{micro}} = \frac{1}{A} \sum_{j=1}^{A} \frac{S_j}{N_j}.
$$

Consequently, **every supervised prediction inside microbatch $j$ enters the gradient with effective coefficient**:

$$
w_{j,\mathrm{tok}} = \frac{1}{A \cdot N_j}.
$$

When every microbatch has roughly the same $N_j$ (as in fixed 4-cycle SFT), every token receives nearly the same weight. When microbatches mix 4-, 12-, and 24-cycle episodes with very different conversation densities and answer lengths, $N_j$ varies by more than two orders of magnitude.

### Measured Target-Count Skew in `4x8:29,12x2:2,24x1:2`

From the November 16 full-mixture streaming replay in `training_run/sft-answer-analysis-20261116/packed.json` (`498` updates, `A = 33` microbatches per update):

| Microbatch shape | Microbatches / update | Group grad share ($1/33$ each) | Mean $N_j$ | Median $N_j$ | p10 $N_j$ | Min $N_j$ | Max $N_j$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4x8` (4 cycles × 8 eps) | 29 | `87.88%` | `20,090` | `20,128` | `17,644` | `10,971` | `26,651` |
| `12x2` (12 cycles × 2 eps) | 2 | `6.06%` | `3,954` | `3,064` | `1,171` | **`99`** | `22,640` |
| `24x1` (24 cycles × 1 ep) | 2 | `6.06%` | `3,256` | `2,067` | `426` | **`94`** | `11,506` |

- **Up to `214×` per-token gradient amplification**: Comparing a typical `4x8` microbatch (`20,090` targets) against the sparsest `24x1` microbatch (`94` targets), each token in that `24x1` microbatch gets:
  $$\frac{20{,}090}{94} \approx 213.7\times$$
  the gradient weight of an ordinary `4x8` token (and ~`47×` at p10 `426` targets) — backpropagated through **24 unclipped recurrent cycles** (`6×` deeper than pretraining's `4` cycles).
- **Reduced gradient share on ordinary 4-cycle chat/reasoning**: `4x8` episodes (carrying ~`98.5%` of all `GSM8K` and `MMLU` targets) drop from `100%` of the update gradient in old fixed `4x8:32` SFT to `87.88%` (`29/33`).

### Visible Impact in `pretrain-1023-c4` Logs and Evaluations

In `training_run/nanochat-rlm/pretrain-1023-c4/sft/updates.jsonl`, sparse 24-cycle batches repeatedly drive spikes in the optimized `loss` relative to global token-weighted `token_loss`:

| Update | Optimized `loss` | Global `token_loss` | Gap (`loss − token_loss`) | Group `4c` (`loss`, targets) | Group `12c` (`loss`, targets) | Group `24c` (`loss`, targets) |
| ---: | ---: | ---: | ---: | --- | --- | --- |
| 3 | `1.6555` | `1.5593` | `+0.0962` | `1.556` (`581,783`) | `1.552` (`14,776`) | `1.952` (`5,298`) |
| 221 | `1.1342` | `1.0312` | `+0.1031` | `1.028` (`585,823`) | `1.587` (`1,548`) | **`2.399`** (`810`) |
| 400 | `1.0391` | `0.9666` | `+0.0725` | `0.964` (`580,712`) | `1.223` (`3,195`) | **`1.830`** (`824`) |
| 407 | `1.0403` | `0.9513` | `+0.0890` | `0.946` (`571,519`) | `1.386` (`4,864`) | **`2.037`** (`842`) |
| 491 | `1.0147` | `0.9257` | `+0.0889` | `0.920` (`587,312`) | `1.463` (`4,226`) | **`1.590`** (`1,682`) |

- **Higher late-training volatility**: across the last 50 updates, `loss` standard deviation nearly doubled relative to Old fixed-4c SFT (`0.0273` vs. `0.0156`).
- **Behavioral tradeoff**: on identical 33 mixed validation batches, New `pretrain-1023-c4` cut delayed-answer cycle-13 loss by `-0.312` nats (`1.303` vs. `1.615`), and beat Old on 4c `MMLU_test` (`0.6910` vs. `0.7212`) and `GSM8K_test` (`0.8001` vs. `0.9105`), yet regressed on `SmolTalk_test` (`+0.050` nats), `ARC-Challenge` (`42.83%` vs. `47.87%`), and `GSM8K` format adherence (`6.75%` vs. `12.05%`).

**Comparison with `group-token` and `global-token`**: [`nanochat/rlm_sft.py`](../../../nanochat/rlm_sft.py#L177-L182) now supports `--loss-weighting global-token` (recommended default; exact `1.0×` weight per supervised prediction across all microbatches) and `--loss-weighting group-token` (pools supervised targets within each cycle group so a single `94`-target microbatch cannot spike by `214×`). See [`LOSS_WEIGHTING.md`](LOSS_WEIGHTING.md).

---

## 2. SFT Updates (`498` vs. `504` vs. `574`), Warm-Started AdamW, and Original NanoChat SFT

### Why Historical Update Counts Differed (`574` vs. `504` vs. `498` vs. `483`)

All historical runs set `--num-iterations -1` (stopping on `consumed >= 789,759` conversations in `SmolTalk + MMLU x3 + GSM8K x4`):
- **Original Base `spark-d24` (`574` updates)**: `2,048`-token rows with uncropped best-fit buffering clogged earliest (`~95` updates in), needing more updates to consume one epoch.
- **Old RLM `1023/512` (`504` updates)**: `4,092`-token rows clogged (`9.05%` padding overall), finishing in `504` updates (`790,367` consumed).
- **Nov 23 `pretrain-1023-c4` (`498` updates)**: streaming mixed `4/12/24` packing cut padding to `0.25%` (`790,771` consumed). *(Current single-pass uniform interleaving via `plan_sft_epoch` plans **`499` updates** for this recipe with exact-once coverage.)*
- **Nov 23 `pretrain-c511-m128` (`483` updates)**: streaming mixed `4/12/24` with `511`-token chunks (`791,210` consumed). *(Current `plan_sft_epoch` also plans **`483` updates** with exact-once coverage.)*

### What Warm-Started AdamW (`load_optimizer=1`, `warmup_ratio=0.0`, `init_lr_frac=0.8`, historical `batch_scale=sqrt(2)`) Did

In the Nov 23 `scripts/rlm_sft.py` and [`adamw_step_fused`](../../../nanochat/optim.py#L24-L63):

1. **Historical batch-size LR scaling (`1.414×`)**: prior to its removal on Nov 29, `rlm_sft.py` multiplied all four base LRs by `sqrt(total_batch_size / 524_288)` (`1.4135×` for `1,047,552`; `1.4128×` for `1,046,528`).
2. **Immediate `16×` LR jump with zero warmup**: pretraining decays LR down to `final_lr_frac = 0.05` (`5%` of base). With `warmup_ratio = 0.0` and `init_lr_frac = 0.8`, SFT Step 1 jumps immediately to `80%` of base LR (`16×` step-change).
3. **Inherited saturated AdamW step counter (`step = 5574`)**: loading `optim_005574_rank0.pt` restores `exp_avg`, `exp_avg_sq`, and `step = 5574` (`558` for scheduled-frozen `wte`), so [`adamw_step_fused`](../../../nanochat/optim.py#L54-L59) has `bias1 ≈ 1.0` and `bias2 ≈ 1.0`.
4. **Effect on unseen SFT special tokens (IDs `32760–32767`)**: `<|user_start|>`, `<|user_end|>`, `<|assistant_start|>`, `<|assistant_end|>`, `<|python_start|>`, `<|python_end|>`, `<|output_start|>`, and `<|output_end|>` start SFT with `exp_avg == 0` and `exp_avg_sq == 0`. Without `bias2` normalizing `exp_avg_sq`, under a steady gradient the effective step relative to bias-corrected AdamW is $(1 - \beta_1^t) / \sqrt{1 - \beta_2^t}$, which is **`2.83×` on Step 1** and peaks at **`4.27×` on Step 5**:

   | Token (`id`) | Base `spark-d24` (`574`, no `batch_scale`) `wte` / `ve1` | Old `1023/512` (`504`) `wte` / `ve1` | New `1023-c4` (`498`) `wte` / `ve1` | New `c511-m128` (`483`) `wte` / `ve1` |
   | --- | ---: | ---: | ---: | ---: |
   | Ordinary vocab median | `359.0` / `64.0` | `360.1` / `61.5` | `368.1` / `66.7` | `368.5` / `70.8` |
   | `<\|user_start\|>` (`32760`) | `99.8` / `59.2` | `130.9` / `64.2` | `136.2` / `89.4` | `133.6` / `75.6` |
   | `<\|user_end\|>` (`32761`) | `102.1` / `48.4` | `133.0` / `59.1` | `137.8` / `78.4` | `145.6` / **`99.2`** |
   | `<\|assistant_end\|>` (`32763`) | `109.5` / `56.8` | `137.4` / `76.0` | `144.2` / `94.1` | `146.6` / `87.5` |
   | `<\|output_start\|>` (`32766`) | `109.1` / `72.7` | `133.0` / `84.0` | `147.1` / **`97.4`** | `155.4` / `96.9` |
   | `<\|output_end\|>` (`32767`) | `116.0` / **`86.7`** | `135.2` / **`94.7`** | `150.2` / `89.9` | `140.4` / `96.8` |

5. **Effect on dense `summary_embedding` & `eom_embedding`**: in [`GPT.setup_optimizer`](../../../nanochat/gpt.py#L456-L460), both sit in an AdamW group with `betas=(0.8, 0.995)`. With the historical `batch_scale = sqrt(2)` and `init_lr_frac = 0.8`, Step-1 LR was `0.24`; when deeper 24c SFT gradients exceed pretraining's `sqrt(exp_avg_sq)`, `beta2 = 0.995` updates `exp_avg_sq` by only `0.5%` per step while `beta1 = 0.8` moves `exp_avg` by `20%`.

### Comparison Against Original NanoChat SFT (`scripts/chat_sft.py`)

| Item above | In `scripts/chat_sft.py`? | In Nov 15–23 `scripts/rlm_sft.py`? | Detail |
| --- | :---: | :---: | --- |
| **1. `batch_scale = sqrt(total_batch / 524_288) ≈ 1.414×`** | **No** | **Yes** *(removed Nov 29)* | [`scripts/chat_sft.py`](../../../scripts/chat_sft.py#L271) passes raw unscaled LRs even when `total_batch_size = 1,048,576`. |
| **2. `16×` Step-1 LR jump (`warmup=0.0, init_lr_frac=0.8`)** | **Yes** | **Yes** | Both jump from `0.05` final pretrain LR directly to `0.8`. |
| **3. Warm-started AdamW (`load_optimizer=1, step≈5570`)** | **Yes** | **Yes** | Both restore pretraining moments and saturated `step`. |
| **4. Unseen special-token (`32760–32767`) overshoot** | **Yes** | **Yes** | Measured directly in `spark-d24` `model_000574.pt` (`value_embeds.1` up to `86.7`). |
| **5. `summary_embedding` & `eom_embedding` in `beta2=0.995`** | **No** | **Yes** | Standard `GPT` has no `_extra_embedding_parameters()` ([`nanochat/gpt.py`](../../../nanochat/gpt.py#L424-L460)). |

*Note on `_forward_embeddings`*: regular `chat_sft.py` absorbed Items 2–4 stably because (a) unscaled LRs ran `~29%` cooler, (b) embedding rows are immediately RMS-normalized in [`_forward_embeddings`](../../../nanochat/gpt.py#L483) without multi-cycle amplification, and (c) standard `GPT` has no dense recurrent memory writer (`summary_embedding`) or `4 -> 24` BPTT jump.

### Why `batch_scale` Was Removed in SFT and Warmup Paired as an Ablation

1. Assistant-only SFT averages `~597K` supervised targets per `1.05M`-position update (`1.14 × B_REF`), nearly identical to the `d12` reference `524,288` rather than pretraining's `2 × B_REF` (`1.05M` supervised tokens).
2. [`scripts/rlm_sft.py`](../../../scripts/rlm_sft.py#L159-L175) now passes unscaled base LRs (matching [`scripts/chat_sft.py`](../../../scripts/chat_sft.py#L271)), while pretraining [`nanochat/rlm_training.py`](../../../nanochat/rlm_training.py#L136-L144) keeps `batch_scale`. Any experiment intentionally reproducing Nov 23's scaled LRs (`Exp 4A`) passes explicit CLI flags ([`EXPERIMENTS_TODO.md`](EXPERIMENTS_TODO.md#reproducing-the-old-batch_scale-lrs-via-cli)).
3. Because hardcoded `smear_params` (`lr=0.2` in [`nanochat/gpt.py`](../../../nanochat/gpt.py#L454)) ignores `batch_scale`, and `--warmup-ratio 0.0` still jumps `16×` into `beta2=0.995` moments on Step 1, pairing unscaled LRs with `--warmup-ratio 0.05` ([`sft_lr_multiplier`](../../../nanochat/sft_training.py#L112-L113)) lets Update 1 run at `2e-7` multiplier to seed Adam moments safely while preserving trunk curvature (`--load-optimizer 1`). Controlled experiments `Exp 2A`/`4B` vs. `Exp 2B`/`4C` isolate these effects.

---

## 3. Detailed Walkthrough and Resolution Status of the Four Audited Codebase Bugs

*(Historical audit performed on branch `rlm` @ `4e4dbdc`; **all four bugs have since been fixed and covered by regression tests** on branch `rlm`.)*

### Bug 1 [High — FIXED]: Pretraining Resume Mixed Old Saved `initial_lr` with New CLI Muon `decay` and Logged Mismatched Metadata

- **Resolution status**: **Fixed** in [`scripts/rlm_train.py`](../../../scripts/rlm_train.py#L274-L283) and [`L550-L567`](../../../scripts/rlm_train.py#L550-L567) (including Issue `#18`, commit `5da11b2`). On resume, saved `embedding_lr`, `unembedding_lr`, `matrix_lr`, `scalar_lr`, and `weight_decay` from `metadata["training_config"]` are restored onto `config` before recording `invocation.json` and running schedules, and Muon `initial_weight_decay` is restored from (and persisted onto legacy) optimizer param groups so repeated resumes never diverge or double-rescale.
- **Historical mechanism (Nov 29 audit)**: previously `build_optimizer(model, config)` computed a new `decay` from CLI flags, `load_state_dict` overwrote `initial_lr`, and `apply_schedule` applied the new `decay` alongside the old `initial_lr` while logging mismatched `training_config`.

### Bug 2 [High — FIXED]: `sft_mixed_episode_loader.refill_buffer()` Looped Multiple Epochs & Duplicated Long Items When `0 < num_short < buffer_size`

- **Resolution status**: **Fixed** in [`nanochat/sft_dataloader.py`](../../../nanochat/sft_dataloader.py#L221) (bound by non-resetting `reads < cycle_length` and `allow_wrap=False` for single-cursor validation) AND superseded for training by single-pass CPU epoch planning [`plan_sft_epoch`](../../../nanochat/sft_dataloader.py#L496) (`#14`), which reads each conversation at most once into `_PlannedPool`.
- **Historical mechanism (Nov 29 audit)**: resetting `reads_without_short = 0` on every short item caused `refill_buffer()` to wrap the dataset `ceil(buffer_size / num_short)` times and queue thousands of duplicate long items whenever `0 < num_short < 100`.

### Bug 3 [High (Active in Nov 23 Mixed SFT Runs) — FIXED]: `sft_mixed_episode_loader.build_row()` Turned Long Buckets Into Max-Length Priority Queues Instead of FIFO

- **Resolution status**: **Fixed** in both [`nanochat/sft_dataloader.py` (`pop_long_fifo`)](../../../nanochat/sft_dataloader.py#L253-L260) and the planned training pool [`_PlannedPool._pop_fifo_long`](../../../nanochat/sft_dataloader.py#L425-L434), plus single-pass uniform interleaving (`#14`) which eliminates the epoch-end `waiting[1:]` backlog completely.
- **Historical impact on Nov 23 runs**: because `len(conv) > best[0]` ran even when `not row`, `waiting[2]` (`6,134..12,265` tokens in `c511-m128`) always popped the longest queued `~11K–12.2K`-token delayed-answer conversations on every step, starring in `pretrain-c511-m128/sft/updates.jsonl` where Group 24 had `0.0` supervised loss on cycles `1..17` across nearly every update `2..483`.

### Bug 4 [Medium — FIXED]: `RustBPETokenizer.render_for_completion()` Truncated Prompts `> 2048` Tokens and Dropped `<|user_end|>`

- **Resolution status**: **Fixed** in [`nanochat/tokenizer.py`](../../../nanochat/tokenizer.py#L242): `render_for_completion` now passes `max_tokens=None` (configurable parameter defaulting to `None`) to [`render_conversation`](../../../nanochat/tokenizer.py#L140), preventing silent truncation of prompts exceeding `2,048` tokens during multi-cycle evaluation or rollouts.

---

## 4. Why `pretrain-c511-m128` Blew Up on SFT Step 2 (`1.609 → 5.147`)

### Exact Empirical Signature in `training_run/nanochat-rlm/pretrain-c511-m128/sft/updates.jsonl`

- **Update 1 (`loss = 1.6091`)**: `g4` (`1.6020`) and `g12` (`1.6420`) start normally, while `g24` (`1.6703`, `6,828` targets) hits **five cycles with `17.2–18.2` nat losses** (`[17.284, 18.077, 0.0, 17.640, ..., 18.185, ..., 17.179, ...]`), weighted at `1/33` under `--loss-weighting microbatch`.
- **Update 2 (`loss = 5.1468`)**: **Cycle 1 is completely untouched** (`g4 c1: 1.626 → 1.645`; `g12 c1: 1.615 → 1.671`), while **every recurrent Cycle $c \ge 2$ explodes to `5.5–7.0` with a period-2 oscillation**:
  - `g4`: `[1.645, 6.529, 5.981, 6.750]`
  - `g12`: `[1.671, 6.891, 5.568, 6.676, 5.801, 6.627, 5.665, 6.628, 5.913, 6.196, 6.043, 7.045]`
  - `g24`: `[0.0 × 15, 5.043, 5.774, 6.526, 5.976, 6.603, 6.133, 6.969, 5.346, 6.284]`
- **Updates 3–10**: Loss snaps back to `1.6787` on Update 3 (`g4: [1.628, 1.605, 1.676, 1.892]`, while `g24` hits `14.199` / `13.184` on cycles 16–17), then climbs back to `1.88–2.07` over Updates 4–10.
- **Late-run degradation (`421 → 483`)**: after recovering to `0.9943` at Update 421 (`lrm = 0.2575`, `g4: [0.981, 1.001, 0.990, 0.925]`), loss **deteriorates during warmdown** to `1.1433` at Update 483 (`lrm = 0.0004`, `g4: [1.022, 1.150, 1.200, 1.090]`), widening `c2 − c1` from `+0.020` to `+0.128`.

### Causal Chain

1. **Cycle 1 invariance pinpoints the memory/residual pathway**: Cycle 1 has `memory = None`, so `summary_embedding` has zero effect on Cycle 1 loss and immediate impact on every Cycle $c \ge 2$, amplified across cycles by `x0_lambdas`, `smear_gate`, `smear_lambda`, and `backout_lambda`.
2. **6× BPTT depth jump through a 4× tighter memory bottleneck**: `pretrain-c511-m128` pretrained for `4` cycles with `memory_tokens = 128`, then jumped into `24`-cycle BPTT (`6×` unroll depth) with zero gradient clipping and `17–18` nat Update-1 spikes in `g24` amplified by `--loss-weighting microbatch`.
3. **Warm-started AdamW (`beta2 = 0.995`, `step = 5574`, `warmup_ratio = 0.0`, `init_lr_frac = 0.8`, historical `batch_scale = sqrt(2)`)**: `summary_embedding` received `lr = 0.24` on Step 1 while `beta2 = 0.995` lagged behind `beta1 = 0.8` when 24-cycle gradients exceeded pretraining variance.
4. **Aggressive scalar and hardcoded smear learning rates ([`nanochat/gpt.py`](../../../nanochat/gpt.py#L453-L454))**: `smear_params` (`lr = 0.2`) and `x0_lambdas` (`scalar_lr`) diverged sharply in `model_000483.pt` vs. `pretrain-1023-c4/model_000498.pt`: `smear_gate.weight` norm `2.694` vs. `0.901`, `smear_lambda`/`backout_lambda` `0.340`/`0.169` vs. `0.213`/`0.269`, and `x0_lambdas` norm `39.97` vs. `30.10` (layer 20 reached `8.77` vs. `1.02`).
5. **Bug 3 + `511`-token truncation & eval rollover**: with `24 × 511 = 12,264` text tokens, `1,167` of `3,562` read-then-answer items exceeded `24c`, Bug 3 fed `g24` almost purely `11K–12.2K`-token delayed answers, and at evaluation time `GSM8K` prompts + completions crossed the `511`-token chunk boundary into damaged Cycle 2 memory (`1.52%`), whereas `1023`-token models finish `GSM8K` inside Cycle 1.

---

## 5. Safeguard Gaps Audited on Nov 29 & Resolution Status

All nine safeguard gaps identified in the November 29 audit have since been **resolved** on branch `rlm` (alongside 26 additional reliability/durability fixes documented in Issues `#14`–`#26` and `#28`–`#40`):

| Item audited on Nov 29 | Status | Resolution in current code |
| --- | :---: | --- |
| Missing `require_finite_state` in `sft_update` & `allow_nan=False` in `save_checkpoint` | **Fixed** | [`sft_update`](../../../nanochat/rlm_sft.py#L194) now calls `require_finite_state(model, optimizer, step)` before any checkpoint save; [`save_checkpoint`](../../../nanochat/checkpoint_manager.py#L195) passes `allow_nan=False`. |
| 1-cycle `--episode-mix` startup / planned 1-cycle update crash on `summary_embedding` | **Fixed** | `scripts/rlm_sft.py` and `sft_update` reject mixes with `max(cycles) < 2`, and `sft_update` temporarily freezes `summary_embedding` during any planned 1-cycle-only remainder update without touching Adam moments (`#14`). |
| Tight `recompile_limit = 8` in pretraining | **Fixed** | [`scripts/rlm_train.py`](../../../scripts/rlm_train.py#L572) now raises `torch._dynamo.config.recompile_limit` to at least `16`. |
| SFT eval alignment, stale `val_loss`, `--eval-every -1`, & env defaults | **Fixed** | `--eval-batches` defaults to one complete pattern (`accumulation`); non-eval checkpoints record `val_loss=None` (`result.json` also tracks `min_val_loss`); `--eval-every -1` skips validation construction and final eval (`#26`); `scripts/rlm_sft.py` sets all standard `NANOCHAT_*` env defaults (`L344-L350`). |
| Duplicate shape drop in `sft_update` | **Fixed** | `sft_update` rejects mixes with duplicate cycle counts (`nanochat/rlm_sft.py#L111`) and logs nullable JSON metrics (`null` instead of `0.0`) via `_group_metrics` (`#25`). |
| `decode_token` Cycle-0 capacity check | **Fixed** | [`RecurrentGPT.decode_token`](../../../nanochat/rlm.py#L202) enforces the tighter `1 + text_length` bound when `memory=None` (`cache_seqlens` check). |
| `dataloader` CUDA `device` check | **Fixed** | [`nanochat/dataloader.py`](../../../nanochat/dataloader.py#L149) uses `torch.device(device).type == "cuda"` and synchronizes CUDA copy events before reusing `cpu_buffer`. |
| Retention journal `keep_last` mismatch | **Fixed** | [`prune_checkpoints`](../../../nanochat/rlm_checkpoints.py#L242-L316) finishes an interrupted prior journal cleanly before applying a changed `keep_last`. |
| Hardcoded `smear_params` `lr=0.2` in [`nanochat/gpt.py`](../../../nanochat/gpt.py#L454) | **Intentional** | Verified identical to upstream `karpathy/nanochat` and intentionally left unchanged; protected via SFT `--warmup-ratio` ablations (`Exp 2B` / `4C`). |

---

## 6. Follow-Up Status

1. **Code fixes (Done)**: Bugs 1–4, all 8 runtime/checkpoint safeguard gaps, single-pass uniform-interleaving SFT epoch planning (`#14`), nullable cycle metrics (`#25`), `--eval-every -1` skip (`#26`), SFT unscaled base LRs, and final-step checkpoint durability / terminal repair (`#17`) are implemented and test-verified on branch `rlm`.
2. **Remaining SFT stabilization & quality experiments**: tracked in [`EXPERIMENTS_TODO.md`](EXPERIMENTS_TODO.md) (`--loss-weighting global-token` vs. `group-token 94/3/3`, unscaled SFT LRs alone vs. `--warmup-ratio 0.05`, `c511-m128` Stage-1–3 recovery, and held-out long-conversation memory ablations).

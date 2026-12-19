# RLM supervised fine-tuning (SFT) settings

[`scripts/rlm_sft.py`](../../../scripts/rlm_sft.py) fine-tunes a pretrained RLM checkpoint on chat conversations in a single process (`WORLD_SIZE=1`, using [`nanochat/rlm_sft.py`](../../../nanochat/rlm_sft.py), [`nanochat/sft_dataloader.py`](../../../nanochat/sft_dataloader.py), and [`nanochat/sft_training.py`](../../../nanochat/sft_training.py)).
Because architecture comes directly from the pretraining checkpoint (`model_config`), `rlm_sft` does not take `--model-profile`.
Checkpoints are selected via the [unified RLM checkpoint selector](../CHECKPOINTS_AND_RESUME.md#unified-checkpoint-selector-scriptsrlm_sft-rlm_eval-rlm_chat_eval-rlm_sample).
`NANOCHAT_RUN_NAME` selects `training_run/<name>/`; `<name>/tokenizer/tokenizer.pkl` must match the checkpoint's `tokenizer_sha256` exactly.

Run `uv run --no-sync python -m scripts.rlm_sft --help` to inspect the current CLI.

## Training and validation data

[Base and RLM use one recipe](../../../tasks/sft.py) with [fixed dataset revisions](../../../tasks/releases.py).
The default epoch contains 791,807 conversations before packing.
It includes 460,341 SmolTalk Small Plus v2.0.0 conversations, three copies of 99,842 MMLU auxiliary examples, 29,892 GSM8K++ conversations and 2,048 Python completions.
For each of 7,473 math problems the loader joins the new A, B, C and D instructions by source row before shuffling, preserving the published placement, calculator annotations and final answer.
Four exposures already include every variant once.
The [HumanEval++ v2.0.0 training split](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus/tree/v2.0.0/conversation/train) stores each of the 512 Python conversations once.
The [shared loader](../../../tasks/sft.py) uses `PYTHON_COMPLETION_REPEATS = 4` to include each conversation four times per epoch before shuffling.
Each conversation pairs the [#43 instruction](../EVALUATION_AND_GENERATION.md#generative-prompts-for-base-and-rlm) and function prompt with one complete implementation in a Python code block.
All 164 benchmark tasks in `completion/test` and their copies in `conversation/test` stay out of training and validation.

When validation is enabled it uses 24,229 SmolTalk Small Plus conversations, 5,200 MMLU questions and 420 GSM8K++ questions with instruction B.
These last two subsets also occur in the respective full ChatCORE tests.

### Plus data preflight

Run this check from the repository root before the five SFT runs in [#49](https://github.com/ifsheldon/nanochat/issues/49).
Use the same Git commit and four dataset revisions for every run in the comparison.

```bash
uv run --no-sync python - <<'PY'
from collections import Counter
from tasks.chatcore import build_task
from tasks.sft import build_sft_datasets, training_revisions

train, val = build_sft_datasets(3, 4, validate=True)
assert train.lengths == [460341, 99842, 99842, 99842, 29892, 512, 512, 512, 512]
assert val.lengths == [24229, 5200, 420]
variants = Counter(train.tasks[4].ds.table["version"].to_pylist())
assert variants == {v: 7473 for v in "ABCD"}
assert len(build_task("GSM8K++")) == 1319
assert len(build_task("HumanEval++")) == 164
print(training_revisions(3, 4))
print(len(train), len(val), variants)
PY
```

Expect 791,807 training conversations and 29,849 validation conversations.
Base saves `training_revisions` and `python_completion_repeats` in the checkpoint's `user_config`.
RLM saves the same fields under `sft_config` in `run.json`.

## CLI options

| Option | Default | Meaning and constraints |
| --- | --- | --- |
| `--episode-mix CYCLESxBATCH:MICROBATCHES,...` | Required | Comma-separated static shapes defining valid `(cycles, batch_size)` pairs, nominal counts, and the target budget; requires distinct cycle counts and `max(cycles) >= 2` |
| `--loss-weighting {global-token,group-token,microbatch}` | Required | Global supervised-target mean (`global-token`, recommended default), weighted cycle-group token means (`group-token`), or equal microbatch means (`microbatch`) |
| `--group-loss-weights CYCLES:WEIGHT,...` | Required only for `group-token` | Unique positive cycle keys matching `--episode-mix` exactly; finite nonnegative weights summing to `1`; rejected for `global-token` and `microbatch` |
| `--total-batch-size TOKENS` | Inherit from pretraining | Nominal allocated text-position budget per optimizer update; must equal `sum(cycles * batch_size * microbatches) * text_length` |
| `--num-iterations N` | `-1` (one planned epoch) | Optimizer updates (`-1` runs all `plan.active_updates` updates from `plan_sft_epoch`; otherwise positive integer) |
| `--load-optimizer {0,1}` | `1` | Warm-start AdamW/Muon optimizer moments from the pretraining checkpoint (`0` starts fresh moments, `1` loads them; Muon `weight_decay` is reset to `0.0`) |
| `--embedding-lr`, `--unembedding-lr`, `--matrix-lr`, `--scalar-lr` | Inherit unscaled values from pretraining `training_config` | Unscaled base LRs (matching `scripts/chat_sft.py`, without pretraining's `sqrt(B / 524288)` multiplier); multiplied by `--init-lr-frac` at setup |
| `--init-lr-frac` | `0.8` | Initial LR multiplier in `(0, 1]` |
| `--max-grad-norm` | unset (no cap) | Caps each update's global gradient norm, measured over the whole accumulated update; the uncapped norm is logged as `grad_norm` in `updates.jsonl` either way |
| `--shuffle-rows` | off | Shuffles the packed rows within each episode shape, seeded by `--seed`, so every update mixes conversation lengths. Off keeps packing order, which runs from the longest conversations to the shortest over an epoch |
| `--warmup-ratio` | `0.0` | Linear warmup fraction in `[0, 1]` (`warmup_ratio + warmdown_ratio <= 1`) |
| `--warmdown-ratio` | `0.5` | Linear warmdown fraction toward `--final-lr-frac` in `[0, 1]` |
| `--final-lr-frac` | `0.0` | Final LR fraction at end of progress in `[0, 1]` |
| `--eval-every N` | `50` | Evaluate held-out validation loss every `N` updates (and on `--save-every` / final steps); `-1` skips validation dataset construction and all validation including final evaluation |
| `--eval-batches N` | One mix pattern (`sum(microbatches)`) | Positive number of held-out microbatches per validation pass (always computed as a global supervised-target mean) |
| `--save-every N` | `50` | Model-only periodic checkpoint interval; `-1` saves only the final checkpoint (which always saves optimizer state too) |
| `--mmlu-epochs`, `--gsm8k-epochs` | `3`, `4` | MMLU auxiliary copies and GSM8K++ instructions per question. Zero omits that training source. GSM8K++ cycles through A, B, C, D in order. |
| `--checkpoint-dir PATH` | `<run>/train/checkpoints` | Pretraining source checkpoint directory; `--step N` selects an exact numbered step, otherwise the newest complete checkpoint across numbered and `latest.pt` |
| `--output-dir PATH` | `<run>/sft` | New owned output directory (must not already exist or be a symlink) |
| `--device-type {cpu,cuda}` | `cuda` | Compute device |
| `--compile` / `--no-compile` | Enabled | Compile `model.forward_cycle` (`dynamic=False`) and raise `torch._dynamo.config.recompile_limit` to at least `8 * len(episode_mix)` |
| `--seed` | `42` | Random seed |

The legacy SFT options `--cycles` and `--device-batch-size` have been removed. For fixed-length SFT episodes, pass a single-entry mix such as `--episode-mix 4x8:32`.
Every runtime environment default matches direct pretraining (`NANOCHAT_ATTENTION_IMPL=sdpa`, `NANOCHAT_DTYPE=bfloat16`/`float32`, `NANOCHAT_CUDA_MEMORY_LIMIT_GB=80`, `NANOCHAT_MIN_SYSTEM_AVAILABLE_GB=16`, `NANOCHAT_CHECKPOINT_RESERVE_GB=100`, `PYTORCH_ALLOC_CONF=expandable_segments:True`, `OMP_NUM_THREADS=1`).

## Epoch planning, uniform interleaving, and validation

Rather than streaming FIFO/best-fit batches with epoch-boundary wraparound, `scripts.rlm_sft` calls [`plan_sft_epoch`](../../../nanochat/sft_dataloader.py#L496) once on CPU before the training loop and materializes batches lazily via [`render_sft_planned_updates`](../../../nanochat/sft_dataloader.py#L657):

1. **Single-pass classification and exact-once coverage**: every conversation is tokenized with `max_tokens=None` and capped to the longest configured episode (`capacities[-1] = max_cycles * text_length + 1`). Conversations without any assistant supervised target are skipped and counted (`skipped_unsupervised`); eligible conversations enter one pass without duplication or epoch-end stranding.
2. **Row construction and static microbatch padding**: complete nominal mix groups are built first (`complete_base_updates`), followed by all remaining surplus rows per cycle level (opening long episodes FIFO from the longest non-empty bucket and filling remainder space best-fit). Rows are grouped into static `(cycles, batch_size)` microbatches; any trailing partial microbatch is filled to `batch_size` using masked BOS rows (`mask=0`), keeping compiled shapes static across the entire run.
3. **Uniform full-budget interleaving**: total planned updates are `U = max(1, round(total_allocated / target_batch_size))` (`B = episode_mix_chunks(mix) * text_length`). All longer-cycle microbatches (`level >= 1`) are placed evenly across updates `0 .. U - 1` via midpoint indices, and shortest-cycle microbatches (`level = 0`) fill updates prioritizing lowest allocated text positions first (breaking ties nearest their ideal midpoint).
4. **Zero-weight and one-cycle-only updates**: under `group-token`, any planned update whose present cycle groups all have `0.0` group weight is skipped (`skipped_zero_weight_updates`), reducing `active_updates` accordingly; when only a subset of groups is present in an update, their weights renormalize to `1.0`. If a planned update contains only 1-cycle microbatches, [`sft_update`](../../../nanochat/rlm_sft.py#L105) temporarily sets `summary_embedding.requires_grad_(False)` for that update so Adam moments stay untouched instead of raising a missing-gradient error.
5. **Schedule progress and epoch rollover**: `SFTProgress` uses `--num-iterations` as the progress denominator when positive, or `plan.active_updates` when `--num-iterations -1`. Multi-epoch `--num-iterations` runs wrap cleanly across `plan.updates` after finishing the epoch.
6. **Single-cursor validation**: when `--eval-every > 0`, validation uses [`sft_mixed_episode_loader`](../../../nanochat/sft_dataloader.py#L170) with `allow_wrap=False` so held-out evaluation never silently wraps or repeats examples; if the dataset exhausts before `--eval-batches`, evaluation fails cleanly with the exact batch shortfall.

## Supervision, loss weightings, and numerical checks

Each episode keeps `[memory][<EOM>][text][summary]` and supervises:
- Shifted assistant text tokens (`targets != -1`, including `<|assistant_end|>` and `<|python_start|>`/`<|python_end|>` delimiters, excluding user text, BOS padding, and `<|output_start|>...<|output_end|>` tool outputs), plus
- Eligible `<EOM>` readouts predicting the first token of cycles `>= 2` when that boundary token is an assistant token (`eom_supervision`).

Loss-weighting modes:

- **`global-token`** (recommended default): optimizes $L_{\mathrm{global}} = \sum_j S_j / \sum_j N_j$, giving every supervised prediction across the update identical `1.0x` per-token weight and matching `token_loss` and validation.
- **`group-token`**: pools supervised losses and target counts per cycle group ($L_c = \sum_{j \in G_c} S_j / \sum_{j \in G_c} N_j$) and minimizes $\sum_c \alpha_c L_c$ using `--group-loss-weights` (renormalizing over groups present in the update).
- **`microbatch`**: minimizes $\frac{1}{A}\sum_{j=1}^{A} S_j / N_j$, giving every microbatch equal weight regardless of target count; **not recommended** for mixed-episode SFT due to extreme per-token amplification on sparse long microbatches (see [Loss weighting](LOSS_WEIGHTING.md)).

Each update transfers and backpropagates one GPU microbatch at a time from the CPU-staged batch list, then enforces `require_finite_loss`, `require_finite_gradients`, `optimizer.step()`, and `require_finite_state` before any checkpoint save (and serializes JSON/checkpoint metadata with `allow_nan=False`).

With `text_length = 1023`, `4x8:29,12x2:2,24x1:2` (`33` microbatches) and `4x8:32` (`32` microbatches) both have nominal budget `1,047,552`.
Example invocations (replacing `<name>` with your pretraining run name):

```bash
NANOCHAT_RUN_NAME='<name>' uv run --no-sync python -m scripts.rlm_sft \
    --checkpoint-dir 'training_run/<name>/train/checkpoints' \
    --output-dir 'training_run/<name>/sft-global-token' \
    --episode-mix 4x8:29,12x2:2,24x1:2 \
    --loss-weighting global-token \
    --total-batch-size 1047552 --eval-batches 33

NANOCHAT_RUN_NAME='<name>' uv run --no-sync python -m scripts.rlm_sft \
    --checkpoint-dir 'training_run/<name>/train/checkpoints' \
    --output-dir 'training_run/<name>/sft-group-token' \
    --episode-mix 4x8:29,12x2:2,24x1:2 \
    --loss-weighting group-token --group-loss-weights 4:0.94,12:0.03,24:0.03 \
    --total-batch-size 1047552 --eval-batches 33
```

## Logged metrics and checkpoint metadata

- `run.json`: records `source_checkpoint`, `model_config`, `sft_config`, `epoch_plan` (`eligible_conversations`, `skipped_unsupervised`, `complete_base_updates`, `microbatches_by_cycles`, `surplus_long_rows_by_cycles`, `surplus_long_rows`, `planned_updates`, `active_updates`, `skipped_zero_weight_updates`, `target_batch_size`, `min_allocated_text_positions`, `max_allocated_text_positions`), and `tokenizer_sha256`.
- `updates.jsonl`: records `completed_updates`, `loss` (actual optimized scalar), `token_loss` (global target-weighted mean), `supervised_targets`, `allocated_text_positions`, `non_padding_text_positions`, `text_positions_per_second`, `lr_multiplier`, `progress`, `epoch`, `consumed_conversations`, `duration_seconds`, `training_seconds`, CUDA peaks, and cycle-keyed `episode_groups`.
- `episode_groups[str(cycles)]`: stores `loss`, `supervised_targets`, `cycle_losses`, and `cycle_supervised_targets`. When a group or individual cycle has zero supervised targets in an update (for example early cycles of delayed-answer 24-cycle episodes, or an absent group under non-uniform remainder updates), `loss` / `cycle_losses` entries are serialized as JSON `null` rather than `0.0`.
- `result.json` and checkpoints: store `val_loss` and `min_val_loss` (`null` when `--eval-every -1`), `run_contract`, and `memory_contract.gradient_horizons` (list of cycle counts from `--episode-mix`).

Evaluate completed SFT checkpoints on `ChatCORE` using `scripts.rlm_chat_eval` ([Evaluation and generation](../EVALUATION_AND_GENERATION.md#chatcore-evaluation-for-sft-checkpoints-scriptsrlm_chat_eval)).

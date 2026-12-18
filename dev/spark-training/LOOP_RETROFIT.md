# D24 loop retrofit on DGX Spark

This experiment implements the first two [checkpoint retrofit proposals in issue 48](https://github.com/ifsheldon/nanochat/issues/48#issuecomment-7777051334).
It starts from the frozen `spark-d24-bf16` chat checkpoint at step 574, originally fine-tuned from pretrain step 5568.
Each experiment uses one NVIDIA GB10.
The original checkpoints stay unchanged.

## Results on December 18, 2026

**Keep the original checkpoint for general chat.**
Replaying layers 9–16 added about 30% to evaluation time without a reliable ChatCORE gain.
If the goal is math accuracy, the single-pass LoRA control is the best candidate here, with a measurable cost in dialogue loss.
This study covers a frozen SFT backbone with one extra pass and a small adapter budget.
It does not resolve whether continued pretraining or training a recurrent model from scratch would work better.

### Primary comparison

ChatCORE is the average of the five centered task scores, reported on the original scale.
The dialogue column gives held-out SmolTalk assistant-token negative log likelihood in nats, where lower is better.
For learned models the table averages seeds 48–50.
The interval is for the ChatCORE difference from the original model, resampling questions with all three seeds of each question kept together.

| Model | Dialogue NLL | ChatCORE | Difference and 95% interval | Seconds for five tasks |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.737450 | 0.22093 | Reference | 455.0 |
| Fixed output α = 0.25 | 0.754068 | 0.21384 | −0.00709 [−0.01385, −0.00095] | 595.8 |
| Fixed input α = 0.05 | 0.737456 | 0.21661 | −0.00432 [−0.00961, +0.00023] | 573.6 |
| Learned output per channel | 0.738664 | 0.22089 | −0.00004 [−0.00494, +0.00463] | 593.7 |
| Dynamic output plus second-pass LoRA | 0.737456 | 0.22093 | 0.00000 [0.00000, 0.00000] | 584.2 |
| Single-pass LoRA | 0.747567 | 0.22603 | +0.00510 [+0.00015, +0.01027] | 453.7 |

Single-pass LoRA scored 0.22592, 0.22621 and 0.22596 across seeds, ahead of the selected channel gate at 0.22194, 0.22139 and 0.21935.
Its GSM8K counts rose from 20 to 39, 40 and 32, a mean improvement of 1.29 percentage points with a paired interval of +0.48 to +2.12 points.
Its dialogue NLL increased by 0.01012 [0.00857, 0.01168].
The overall ChatCORE interval barely excludes zero and covers item uncertainty only.
The math result is stronger evidence than the aggregate for a benefit on this checkpoint.

### Why the gates behaved differently

1. **Direct repetition damaged generation.**
   For widths 4, 6, 8 and 12, direct replay increased dialogue dev NLL from 0.71427 to 0.88360, 1.00795, 1.48465 and 2.31096.
   The corresponding choice scores were 195, 179, 145 and 119 out of 384 versus 202 for the original.
   Width 8 doubled held-out NLL to 1.48985.
   Sliding the 0.25 output gate exposed strong position dependence.
   Layers 3–10 increased the last-block RMS from 202.7 to 429.5 on replay and raised dev NLL to 2.25360.
   Layers 9–16 changed RMS from 121.1 to 95.9 with dev NLL of 0.73102.
2. **The selection loss rewarded calibration.**
   The 0.25 output gate won the combined dev score, while the 0.05 input gate won on dialogue alone.
   The output gate reduced average choice test NLL from 1.32233 to 1.18854.
   Fitting a temperature on dev reduced that gap to 1.11842 versus 1.11773, leaving each model's predictions unchanged.
   The output gate also raised GSM8K truncations from 433 to 834 and reduced correct answers from 20 to 2.
   A future selection rule should check generation on separate validation questions before locking a candidate.
3. **The dynamic output gate nearly disabled replay.**
   With LoRA it averaged about 0.000001 across the activation probes.
   Every test question had the same pass or fail outcome as the original across all three seeds, although the token counts differed slightly.
   Reducing the gate learning rates by 20× with LoRA kept the gate at 0.0441, but dialogue test NLL climbed to 0.74427.
   Fixing the gate at 0.05 gave a similar 0.74373.
   These controls show that preventing gate closure alone did not restore dialogue quality.
4. **LoRA recovered some of the fixed gate's loss.**
   At seed 48 the same 0.05 output gate scored 0.21726 without LoRA and 0.22173 with LoRA.
   Single-pass LoRA reached 0.22592.
   At one tenth the LoRA rate the two trained variants reached 0.21850 and 0.22518, respectively.
   The comparison favors the simpler single pass, with limited precision for differences between the adapters.

### Full benchmark counts and cost

The table shows the primary seed 48 and the single-seed controls.
Task columns are correct counts.
The denominators are 2,376, 1,172, 14,042, 1,319 and 164.
Each row covers 19,073 questions.
The last three columns give seconds including grading, milliseconds per correct question pooled across tasks, and peak allocated CUDA memory in decimal GB.
Per-task times, milliseconds derivable from seconds per solve, model-only inference time and paired changes are in the local `report.json`.

| Model | ARC-E | ARC-C | MMLU | GSM8K | HumanEval | ChatCORE | Generated tokens | s | ms/solve | GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 1525 | 564 | 5208 | 20 | 16 | 0.22093 | 396,167 | 455.0 | 62.04 | 10.51 |
| Fixed output 0.25 | 1521 | 567 | 5223 | 2 | 12 | 0.21384 | 524,617 | 595.8 | 81.34 | 12.90 |
| Fixed input 0.05 | 1523 | 563 | 5181 | 22 | 13 | 0.21661 | 391,939 | 573.6 | 78.55 | 12.90 |
| Output per channel | 1526 | 567 | 5219 | 20 | 16 | 0.22194 | 381,445 | 587.6 | 79.96 | 12.90 |
| Dynamic output + LoRA | 1525 | 564 | 5208 | 20 | 16 | 0.22093 | 396,051 | 582.9 | 79.48 | 12.90 |
| Single-pass LoRA | 1526 | 570 | 5177 | 39 | 17 | 0.22592 | 320,603 | 449.3 | 61.30 | 10.51 |
| Original, cap 672 | 1525 | 564 | 5208 | 20 | 16 | 0.22093 | 466,486 | 579.8 | 79.07 | 12.02 |
| Single-pass LoRA, cap 672 | 1526 | 570 | 5177 | 39 | 17 | 0.22592 | 361,729 | 585.6 | 79.91 | 12.02 |
| Fixed output 0.05 | 1527 | 564 | 5203 | 11 | 14 | 0.21726 | 421,303 | 610.3 | 83.38 | 12.86 |
| Fixed output 0.05 + LoRA | 1520 | 565 | 5220 | 34 | 15 | 0.22173 | 352,865 | 579.1 | 78.75 | 12.90 |
| Fixed output 0.05 + low-rate LoRA | 1530 | 564 | 5211 | 16 | 14 | 0.21850 | 411,391 | 591.7 | 80.66 | 12.90 |
| Single-pass low-rate LoRA | 1529 | 567 | 5188 | 35 | 17 | 0.22518 | 326,102 | 449.8 | 61.31 | 10.51 |

Eight extra visits raise KV storage from 144 to 192 KiB per token per row and estimated decode work at context 512 from 1.535 to 2.013 GFLOPs per token.
Increasing both single-pass output caps to 672 used comparable time and produced the same per-question pass or fail outcomes as 512.
Batching matters for reproducibility.
The earlier instructed single-question run of step 574 scored 19 on GSM8K and 15 on HumanEval, each one lower than this batched baseline.
All comparisons here use the same batched evaluator.

### Adapter training

Each row averages three runs on layers 9–16.
The first nine rows are the original comparison.
The other six investigate fast gate closure and sensitivity to the LoRA rate.
Slow gates multiply both dynamic learning rates by 0.05.
Low-rate LoRA uses 0.00005.
The 45 completed runs used 4,326 seconds of updates in total, excluding validation, fixed sweeps, evaluation and an interrupted partial run that was restarted.
All gradient norms were finite and the largest pre-clip norm was 0.853.

| Adapter | Mean gate | Dev objective | Dialogue test NLL | Train s | Peak GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Input scalar | 0.006887 | 0.997392 | 0.737426 | 101.7 | 7.58 |
| Input per channel | 0.056110 | 1.008147 | 0.738237 | 101.4 | 7.58 |
| Input dynamic | 0.006462 | 1.000788 | 0.737579 | 101.5 | 7.60 |
| Input dynamic + LoRA | 0.000570 | 1.055322 | 0.747021 | 104.2 | 7.71 |
| Output scalar | 0.000271 | 0.998295 | 0.737471 | 84.0 | 6.31 |
| Output per channel | 0.038070 | 0.996945 | 0.738664 | 83.5 | 6.31 |
| Output dynamic | 0.000001 | 0.998182 | 0.737455 | 84.0 | 6.34 |
| Output dynamic + LoRA | 0.000001 | 0.998184 | 0.737456 | 103.4 | 7.68 |
| Single-pass LoRA | n/a | 1.060438 | 0.747567 | 91.4 | 7.63 |
| Input slow | 0.009407 | 0.998879 | 0.737419 | 101.8 | 7.60 |
| Output slow | 0.000797 | 0.998177 | 0.737507 | 83.8 | 6.34 |
| Output slow + LoRA | 0.044143 | 1.020304 | 0.744273 | 103.4 | 7.68 |
| Fixed output + LoRA | 0.050049 | 1.020315 | 0.743731 | 103.0 | 7.63 |
| Fixed output + low-rate LoRA | 0.050049 | 0.987122 | 0.737713 | 103.2 | 7.63 |
| Single-pass low-rate LoRA | n/a | 1.032942 | 0.740415 | 91.7 | 7.63 |

The small reductions in dialogue loss for the scalar input gate and slow dynamic input gate are consistent with zero.
Their paired intervals for the difference from the baseline are [−0.000158, +0.000111] and [−0.000166, +0.000104].

## Design

Let `p` enter a physical block of layers `F` and let `h = F(p)`.
The input gate returns `F(p + α(h − p))`.
The output gate returns `h + α(F(h) − h)`.
With fixed weights both gates recover the original model at zero and direct repetition at one.
For input gating with second-pass LoRA, zero still runs the adapted block, so always bypass the entire replay to recover the original.
The unchanged base model is the bypass.

- The repeated layers share frozen weights, physical residual coefficients, value embeddings, window sizes, rotary positions and the original embedding residual.
  Smear runs once and backout uses the first visit to layer 13.
  Engine models expose `cache_layers` so each attention execution has a separate KV slot.
- The fixed sweep centers widths 4, 6, 8 and 12 at layers 11–14, 10–15, 9–16 and 7–18, respectively, using one-based numbers.
  Both gate placements use α in `0, .01, .05, .1, .25, .5, 1`.
  The 56 cells include duplicate endpoints to check consistency.
- Rank fixed nonzero settings by the mean of assistant-token NLL and four-choice conditional NLL, both in nats.
  A second text-only selection minimizes assistant NLL.
  The primary width is shared by all adapter variants.
  A separate position sweep moves the primary gate by two physical layers at a time and has no effect on selection.
- The learned gates start at 0.05 and use a sigmoid on one scalar, 1,536 channel logits, or a linear projection of each RMS-normalized first-pass output with one bias.
  The dynamic gate uses 1,537 parameters.
  LoRA adds rank-8 updates to Q and V with unit scale.
  It runs on visit two with the dynamic gate or on the original single pass as the control.
  These variants share rank, layers, initial LoRA weights, examples, batch order and optimizer settings.
  The loop variant has 1,537 additional parameters.
- Use seeds 48, 49 and 50, shuffling the same 2,048 packed rows.
  Train for one pass of 256 updates with 8 × 512 positions per update.
  Minimize mean cross-entropy over supervised assistant targets per batch.
  AdamW uses betas 0.9 and 0.95, zero weight decay, clip norm 1, 13 linear warmup steps and cosine decay to 10% of peak.
  Peaks are 0.08 for scalar and channel logits, 0.001 and 0.05 for dynamic weights and bias, and 0.0005 for LoRA.
  Use the last update for every run.
  Measure training time without validation or saving.
- Rank the six gate-only variants and the two loop LoRA variants separately by mean final dev objective across seeds.
  Lock the winners before opening the held-out results.
  Use seed 48 for the initial ChatCORE comparison and all three seeds for held-out dialogue.
  After the first comparison, repeat full ChatCORE at seeds 49 and 50 for the two selected loop adapters and the matched single-pass LoRA.
  Keep the fixed-output and lower-rate diagnostic comparisons separate from this selection.
  Test the unchanged model, both fixed settings, the learned gate winner and both LoRA arms.
  These are paired comparisons on the same questions.
- Use greedy decoding, the repository's [instructed prompts](../RLM-training/EVALUATION_AND_GENERATION.md#generative-prompts-for-base-and-rlm), calculator, 512 output tokens, length-sorted batches of 64 and the full five test splits.
  Longer prompts continue with teacher-forced tokens after the shortest shared prefill, so each row sees its own prefix.
  Count generated tokens excluding stop tokens and also record actual positions, including finished rows in active batches.
  Grade each HumanEval completion with the repository guard in an offline, read-only local container.
  The wall clock includes grading.
  Inference time excludes grading and prompt rendering.
- Give each single-pass control a second generation run with its cap multiplied by the ratio of loop to base per-token FLOPs at context 512, rounded up.
  This matches approximate decode capacity, with actual consumption determined by early stops, prompts, batch padding and tool tokens.
  Reuse the unchanged multiple-choice results.
- Fit one positive logit temperature per model on the 384 validation questions by searching 201 log-spaced values from 0.1 to 10.
  This leaves accuracy unchanged.
  Report the unweighted average of three test-set choice NLLs before and after calibration.
  Use 10,000 paired bootstrap draws for 95% percentile intervals, resampling packed rows for dialogue and questions within each task for centered ChatCORE.
  These intervals cover item variation conditional on the models and exclude training-seed uncertainty and multiple-comparison adjustments.

## Data

Training uses 1,270 SmolTalk, 1,265 GSM8K and 1,272 MMLU auxiliary conversations drawn from the parent's SFT mixture.
Their supervised target counts are 186,123, 125,949 and 2,544, respectively, out of 1,048,576 allocated positions.
MC answers have only 0.81% of the target weight despite representing a third of conversations.
Pack only complete conversations that fit 512 shifted positions and mask prompts, tool outputs and padding.

The dev set contains 230 SmolTalk conversations in 128 rows with 35,017 supervised targets.
The test set contains 472 in 256 rows with 68,523 targets.
Both come from SmolTalk test, which the parent used for validation.
The retrofit excludes exact normalized user prompts overlapping the parent training mixture and the five ChatCORE benchmarks.
It also excludes benchmark prompts from adapter training.
The choice dev set takes the first 128 four-option prompts of at most 512 tokens per ARC-Easy, ARC-Challenge and MMLU validation split after the repository's seed-42 shuffle, removing duplicate question stems and those matching test or MMLU auxiliary training.
These filters ignore case and repeated whitespace and cannot detect paraphrases.
The parent itself has potential benchmark overlap, including 8, 9 and 14 question stems in the respective choice test splits that also occur in MMLU auxiliary training.

## Reproduction

The commands below document the original experiment.
They require the separate loop retrofit implementation, including `nanochat/loop_retrofit.py` and the `scripts/loop_*.py` entry points.
This report was committed separately from that code.

Use a fresh `training_run/loop-retrofit-48` for a new experiment.
Completed sweep cells, training runs and task summaries are reused within that directory.
The run name is specific to this checkpoint, protocol and data.
The existing Spark cache supplies the SFT checkpoint, tokenizer and SmolTalk test.
The project dataset cache supplies ARC and MMLU validation splits and ChatCORE test splits.
The script uses SDPA and BF16, with frozen Linear weights cast once and trainable adapters kept in FP32.
The local Docker daemon must have `rust:1-bookworm` with Debian Python 3.11 available for the isolated HumanEval grader.
The evaluator never pulls the image.

```sh
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat/spark-d24"
export NANOCHAT_ATTENTION_IMPL=sdpa NANOCHAT_DTYPE=bfloat16
export NANOCHAT_CUDA_MEMORY_LIMIT_GB=60 NANOCHAT_MIN_SYSTEM_AVAILABLE_GB=16
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
NANOCHAT_DATASETS_DIR="$NANOCHAT_BASE_DIR" uv run --no-sync python - <<'PY'
from pathlib import Path
import os
from nanochat.tokenizer import RustBPETokenizer
from scripts.loop_data import build_data
tokenizer = RustBPETokenizer.from_directory(Path(os.environ["NANOCHAT_DATASETS_DIR"]) / "tokenizer")
build_data(tokenizer, seed=4812, train_rows=2048, dev_rows=128, test_rows=256,
           length=512, output_dir=Path("training_run/loop-retrofit-48/data"))
PY
uv run --no-sync python -m scripts.loop_study sweep
uv run --no-sync python -m scripts.loop_study train
uv run --no-sync python -m scripts.loop_assess all
uv run --no-sync python -m scripts.loop_report
```

The SFT weight SHA-256 is `181ed0de4c15fa606ea87ac55623d44b207c071d0d01b43bb233ab68726c333b`.
The tokenizer SHA-256 is `387cfc082b0bee45467774fd6f1310a922ad170886a58ccddcb468f275e06a6c`.
The local data manifest records source hashes and the physical Parquet row IDs for reconstruction.
The training results contain per-step unclipped gradient norms and batch losses, pass RMS and gate percentiles on the first eight packed dev rows, including padding.
Only the adapter state is saved in each `train/<variant>-<seed>/adapter.pt`.
To load one after `selection.json` has been written, use the same environment and run the following from the repository root.

```python
import json
from scripts.loop_assess import restore
from scripts.loop_study import ROOT, setup

base, tokenizer, data = setup()
selection = json.loads((ROOT / "selection.json").read_text())
name = selection["primary"][3]
model = restore(base, name, selection["specs"][name])
```

The wrapper shares storage with the checkpoint.
Train and save only `model.adapter`.
Its inherited full-training FLOP estimate assumes gradients for every weight and overestimates the adapter workload.

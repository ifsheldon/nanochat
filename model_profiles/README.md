# RLM model profiles

RLM training, capacity probes, attention probes, and the H100 launcher require `--model-profile PATH` on every invocation, including resume.
There is no default or automatic profile selection; [`rlm-d24-c1023-m512.jsonc`](rlm-d24-c1023-m512.jsonc) is a bundled reference example.
Profiles support `//` and `/* ... */` comments and trailing commas through the `json5` parser.

| Profile | Text tokens per cycle | Memory slots | Maximum positions per cycle |
| --- | ---: | ---: | ---: |
| [`rlm-d24-c1023-m512.jsonc`](rlm-d24-c1023-m512.jsonc) | 1023 | 512 | 2048 |
| [`rlm-d24-c511-m128.jsonc`](rlm-d24-c511-m128.jsonc) | 511 | 128 | 768 |

Both profiles use the same d24 backbone; set the training cycle count separately with `--cycles`.
The [training settings reference](../dev/RLM_TRAINING_SETTINGS.md) explains episodes, token budgets, accumulation, and every trainer/launcher option.

Each profile requires exactly these seven fields:

| Field | Meaning | Reference d24 value |
| --- | --- | ---: |
| `n_layer` | Shared Transformer layers | 24 |
| `n_embd` | Model width | 1536 |
| `n_head` | Query attention heads | 12 |
| `n_kv_head` | Key/value heads; fewer than query heads enables grouped-query attention | 12 |
| `text_length` | Text tokens per recurrent cycle | 1023 |
| `memory_tokens` | Incoming memory slots and outgoing summary slots | 512 |
| `eom_tokens` | Extra learned EOM input before the text; must be the integer `1` | 1 |

All fields must be positive integers; booleans and fractional values are rejected.
The width must be at least 24 and divisible by `n_head`, the derived head dimension must be even, and `n_kv_head` must divide `n_head` without exceeding it.
Missing, unknown, or duplicate fields are rejected before model allocation.

Head dimension is `n_embd / n_head`, and maximum sequence capacity is `text_length + eom_tokens + 2 * memory_tokens`.
The first cycle has no incoming memory; training's final cycle omits the unused outgoing summary.
Vocabulary size comes from the tokenizer, and full causal attention remains fixed.
Cycles, global and device batch sizes, learning rates, schedules, initialization, embedding freezing, GPU count, precision, activation checkpointing, compilation, and output paths remain training or execution settings outside the profile.

Pass the reference profile to the trainer or H100 launcher, or copy it and edit its fields to define another model:

```bash
uv run --no-sync python -m scripts.rlm_train \
    --model-profile model_profiles/rlm-d24-c1023-m512.jsonc \
    --total-batch-token-size 1047552 \
    --mode probe --device-batch-size 16

bash runs/runh100_rlm.sh \
    --num-gpus 2 --model-profile model_profiles/rlm-d24-c1023-m512.jsonc \
    --total-batch-token-size 1047552 \
    --assets assets/h100-seed --run-name pretrain-2gpu
```

Prepare the tokenizer and dataset as described in the [Spark guide](../dev/spark-training/SPARK_RLM.md) or use the [H100 launcher](../dev/h100-training/H100_RLM.md), which prepares them automatically.
The direct trainer requires `--total-batch-token-size` in every mode, including resume; the H100 launcher requires it for a fresh run and restores it from the saved recipe when omitted on resume.
This budget counts text targets across all GPUs per optimizer update, excluding EOM predictions and memory/summary positions.
The H100 launcher keeps its four-cycle recipe; accumulation is calculated from the explicit budget, selected profile's `text_length`, device batch, and GPU count.
The global text batch must be divisible by `device_batch_size * cycles * text_length * num_gpus`.
Changing the model width requires a matching initialization embedding or fresh initialization through the direct trainer; the supplied H100 embedding has width 1536.

The separate RLM `--depth`, `--width`, `--head-dim`, `--text-length`, and `--memory-tokens` options have been removed.
The base GPT trainer's CLI is unchanged.

## Four-cycle comparison with 2K NanoChat

Use `rlm-d24-c511-m128.jsonc` with `--cycles 4` to compare an episode spanning approximately 2K text tokens against the [original d24 NanoChat setup](../dev/spark-training/SPARK_D24.md#configuration).
The model retains 24 layers, width 1536, and 12 query and KV heads.

| Per sequence or episode | Original NanoChat | RLM, 511 text tokens × 4 cycles |
| --- | ---: | ---: |
| Real-text targets | 2048 | 2044 |
| Supervised predictions, including EOM readouts | 2048 | 2048 |
| Incoming memory slots at a recurrent boundary | None | 128 |
| Training forward lengths | 2048 | 640, 768, 768, 640 |
| Total Transformer input positions | 2048 | 2816 |

RLM compresses earlier chunks into memory rather than retaining their individual tokens in a single 2048-token attention context.
The extra EOM predictions supervise chunk starts; they are not four additional text tokens.
These counts describe the architecture, not measured speed, GPU memory use, or model quality.

For 512 episodes per optimizer update, set `--total-batch-token-size 1046528`: this supplies 1,046,528 real-text targets and 1,048,576 supervised predictions, matching the original NanoChat prediction count with 0.195% fewer real-text targets.
At device batch 32, this gives 16, 8, or 4 accumulation steps with 1, 2, or 4 workers respectively.
The reference 1,047,552 text-target budget does not divide evenly into these episodes; the trainer requires a compatible budget explicitly and has no default.
After preparing the tokenizer and dataset, a direct-trainer probe is:

```bash
uv run --no-sync python -m scripts.rlm_train \
    --model-profile model_profiles/rlm-d24-c511-m128.jsonc \
    --cycles 4 --total-batch-token-size 1046528 \
    --mode probe --device-batch-size 32 --activation-checkpointing \
    --output-dir training_run/rlm-d24-c511-m128-probe
```

Keep `--cycles 4 --total-batch-token-size 1046528` when using this profile with the direct trainer for training or resume.
The H100 launcher supports the same profile and budget, with four cycles fixed by its recipe:

```bash
bash runs/runh100_rlm.sh \
    --num-gpus 2 --model-profile model_profiles/rlm-d24-c511-m128.jsonc \
    --total-batch-token-size 1046528 \
    --assets assets/h100-seed --run-name pretrain-c511-m128-2gpu
```

## Checkpoints and resume

The trainer reads the selected file once before constructing the model.
Before its first checkpoint save, the coordinator copies that original UTF-8 document to `OUTPUT/checkpoints/model-profile.jsonc`, preserving comments and line endings.
Later saves reuse the copy; an existing copy with the same fields is left unchanged, including its comments.
Probe modes do not save checkpoints or create this checkpoint copy.

Resume requires `--model-profile PATH` too.
For the direct trainer, pass `--model-profile OUTPUT/checkpoints/model-profile.jsonc` to select the saved document explicitly; the original source file can then be edited or removed without changing the resumed architecture.
You may instead pass a source profile with the same seven field values as the saved profile; its comments may differ, and the saved document is retained unchanged.
If no checkpoint profile is present, pass a profile matching the checkpoint's architecture; it is copied when the next checkpoint is saved.
Repeat the desired training and checkpoint options, including required `--total-batch-token-size`, when invoking the direct trainer; the H100 launcher restores its saved training recipe and token budget.
An explicitly supplied H100 resume budget must match that saved budget.

The H100 launcher also saves `OUTPUT/model-profile.jsonc` before its first probe and passes that same file to capacity probing, attention benchmarking, and fresh training.
Its trainer then saves `OUTPUT/train/checkpoints/model-profile.jsonc`; pass that path explicitly with `--model-profile` when resuming through the H100 launcher, or pass a matching source profile.

# RLM model profiles

RLM training, capacity probes, attention probes, and the H100 launcher require `--model-profile PATH` on every invocation, including resume.
There is no default or automatic profile selection; [`rlm-d24-c1023-m512.jsonc`](rlm-d24-c1023-m512.jsonc) is a bundled reference example.
Profiles support `//` and `/* ... */` comments and trailing commas through the `json5` parser.

| Profile | Text tokens per cycle | Memory slots | Compression ratio `(M + 1 + C) / M` | Maximum positions per cycle |
| --- | ---: | ---: | ---: | ---: |
| [`rlm-d24-c1023-m512.jsonc`](rlm-d24-c1023-m512.jsonc) | 1023 | 512 | 3:1 | 2048 |
| [`rlm-d24-c511-m128.jsonc`](rlm-d24-c511-m128.jsonc) | 511 | 128 | 5:1 | 768 |
| [`rlm-d24-c511-m256.jsonc`](rlm-d24-c511-m256.jsonc) | 511 | 256 | 3:1 | 1024 |

All three profiles use the same d24 backbone (`n_layer = 24`, `n_embd = 1536`, `n_head = 12`, `n_kv_head = 12`).
Set the training cycle count separately with `--cycles` (pretraining) or `--episode-mix` (SFT).

## Required profile fields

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

Validation rules (enforced by [`nanochat/model_profile.py`](../nanochat/model_profile.py) before model allocation):

- All fields must be positive integers; booleans and fractional values are rejected.
- `n_embd` must be at least 24 and divisible by `n_head`.
- The derived head dimension `n_embd / n_head` must be even.
- `n_kv_head` must divide `n_head` without exceeding it.
- Missing, unknown, or duplicate fields are rejected.

## Derived architecture properties

- **Head dimension**: `n_embd / n_head`.
- **Maximum sequence capacity per cycle**: `text_length + eom_tokens + 2 * memory_tokens`.
- **Cycle layouts**: the first cycle has no incoming memory (`[EOM][text][summary]`); intermediate cycles carry both incoming memory and outgoing summary (`[memory][EOM][text][summary]`); the final training cycle omits the unused outgoing summary (`[memory][EOM][text]`).
- **Backbone constants**: vocabulary size comes from the tokenizer, and full causal attention (`window_pattern="L"`) remains fixed.

Cycles, global and device batch sizes, learning rates, schedules, initialization, embedding freezing, GPU count, precision, activation checkpointing, compilation, and output paths remain training or execution settings outside the profile.
The separate RLM `--depth`, `--width`, `--head-dim`, `--text-length`, and `--memory-tokens` CLI options have been removed; the base GPT trainer's CLI is unchanged.

## Related documentation

- [RLM architecture design](../dev/RLM-architecture/RLM_DESIGN.md): model structure, cycle layout, `<EOM>` readout, inference contract, and comparison with original RMT.
- [Pretraining settings and worked budgets](../dev/RLM-training/pretrain/PRETRAIN_SETTINGS.md): worked four-cycle budgets for all three bundled profiles, comparison with 2K NanoChat, CLI options, and optimizer schedules.
- [Checkpoints and resume](../dev/RLM-training/CHECKPOINTS_AND_RESUME.md): saved `model-profile.jsonc` copies, `--model-profile` resume rules, and architecture/tokenizer verification.

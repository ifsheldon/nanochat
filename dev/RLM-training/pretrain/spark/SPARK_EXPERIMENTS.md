# Dated DGX Spark RLM pretraining experiments and measurements

This archive preserves all dated DGX Spark (`GB10`) RLM pretraining runs, checkpoint overlap benchmarks, `<EOM>` speed comparisons, memory probes, and pilot diagnostics recorded between October 8 and October 27, 2026.
For the current operational workflow, see [Spark RLM pretraining](SPARK_RLM.md).

## Four-cycle pretraining runs (October 2026)

Both October 8 and October 10, 2026 runs initialized `transformer.wte.weight` from Spark d24 base checkpoint `5568` and used `1023` text tokens per chunk, `512` memory slots, `4` cycles, device batch `32`, activation checkpointing, BF16, and SDPA.
Each update accumulated `8` microbatches for `1,047,552` real-text targets (`5,839,054,848` targets over `5,574` planned updates), launched with `NANOCHAT_CUDA_MEMORY_LIMIT_GB=100` and `NANOCHAT_MIN_SYSTEM_AVAILABLE_GB=12`.

### October 10, scheduled input-embedding freezing (`pretrain-u4-b32-frozen-20261010`)

Run `pretrain-u4-b32-frozen-20261010` started at revision `0bd758d2b56d1d8c9fe07bda80c36eb3be327d8f` with async rolling checkpoints and ten retained numbered checkpoints saved every `10` updates.
`transformer.wte.weight` was scheduled to stay frozen through update `5016` and unfreeze at `5017`.

| Date (SGT) | Checkpoint and observation |
| --- | --- |
| October 10 | Update 2 reached loss `10.255392` in `196.11 s` with `78.803 GB` CUDA reserved and at least `23.139 GB` of system memory available. The input table still matched the source SHA-256 and had no Adam state. `<EOM>` and summary inputs each completed two Adam steps. |
| October 15–16 | Available system memory fell to `10.686 GB` and stopped training before update `2491`. Resume from checkpoint `2490` at revision `269a269` used an `8 GB` guard. Update `2491` finished with loss `2.563202`. |
| October 21–27 | Training paused at checkpoint `4572`, then resumed from the archived `attempts/20261016T094647.740852Z/source/` in the run directory. Update `4573` took `209.58 s` and reached loss `2.399954`. |
| October 27 | Training paused at checkpoint `4906` of `5574` while the input table was still frozen. The upgraded `PyTorch 2.14.1+cu132` runtime loaded this checkpoint cleanly. |

Artifacts reside under `~/.cache/nanochat/spark-rlm/pretrain-u4-b32-frozen-20261010/` (`startup-verification.json`, `pretrain-u4-b32-frozen-20261010-launch.json`, and resume records ending in `20261016T094646Z.json` and `20261026T185345Z.json`).
To resume with current code, set `NANOCHAT_BASE_DIR` and `NANOCHAT_DATASETS_DIR` to `"$HOME/.cache/nanochat/spark-d24"`, set `NANOCHAT_TRAIN_SHARDS=170`, pass `--output-dir` to that run directory, select `--model-profile model_profiles/rlm-d24-c1023-m512.jsonc`, and retain the four-cycle, batch-32, `--input-embedding-freeze scheduled`, `--num-iterations 5574`, `--total-batch-token-size 1047552`, and `NANOCHAT_MIN_SYSTEM_AVAILABLE_GB=8` settings with `--resume-latest`.

### October 8, trainable input table (`pretrain-u4-b32-20261008`)

Run `pretrain-u4-b32-20261008` kept the pretrained input table trainable from step `0`.
Update `2` reached loss `10.255342` in `195.70 s`, with `79.558 GB` peak CUDA reserved and at least `33.33 GB` of system memory available; saving the `9.968 GB` step-2 checkpoint took `39.22 s`.
When training stopped on October 9 after update `381`, periodic saves (`--save-every 100` policy at the time) had last published checkpoint `300`, leaving `81` updates to repeat on resume.

Artifacts reside under `~/.cache/nanochat/spark-rlm/pretrain-u4-b32-20261008/` (`startup-verification.json`, `pause.json`, `resume-preparation/`, and `pretrain-u4-b32-20261008-launch.json`).
For that recorded stop, resume selects `--resume-from-step 300`, omits initialization and historical `--resume-transition`, and enables `--save-every 10 --keep-checkpoints 10 --checkpoint-mode async` (switching to `--resume-latest` once a rolling checkpoint exists).

An isolated rolling-save I/O validation on October 9 using checkpoint `300` (loaded on GPU without training updates) measured `37.41 s` initial `9.968 GB` write and `39.72 s` atomic replacement; full GPU reload preserved metadata and passed finite checks (`9.985 GB` CUDA reserved, `>= 102.37 GB` system available memory).
Artifacts are under `~/.cache/nanochat/spark-rlm/latest-io-validation-20261009T120257Z` (temporary duplicate checkpoint removed).

## Checkpoint overlap benchmarks (October 9, 2026)

### Synchronous vs. asynchronous checkpoint comparison

Both modes trained the full four-cycle, batch-32 model for updates `301`–`303` from independent copies of checkpoint `300` (`seed=42`, identical CPU/CUDA RNG state, identical SHA-256 across all 24 loader batches, `5574`-update schedule, `100 GB` CUDA cap, `12 GB` system guard):

| Measurement | Synchronous | Asynchronous (dedicated CUDA stream) |
| --- | ---: | ---: |
| Total for three updates and all checkpoint writes | 753.55 s | 714.71 s |
| Average per update including checkpointing | 251.18 s | 238.24 s |
| Update computation and optimizer-barrier durations | 208.96 / 196.17 / 194.32 s | 208.40 / 217.48 / 217.68 s |
| Latest writer durations | 38.53 / 36.64 / 39.38 s | 72.10 / 69.89 / 35.74 s |
| Final numbered writer duration | 39.53 s | 35.36 s |
| Maximum checkpoint wait inside an overlapped update | Not applicable | 0.00085 s |
| Peak CUDA reserved memory | 79.85 GB | 79.85 GB |
| Minimum system available memory from invocation sampler | 31.40 GB | 32.26 GB |

Asynchronous checkpointing reduced total elapsed time by `38.84 s` (`5.15%`). On warm non-final update `302`, total cycle dropped from `232.81 s` (`196.17 + 36.64`) to `217.48 s` (`-6.58%`), as overlapped saving slowed computation by `21.31 s` (`217.48` vs `196.17`).
(An initial async trial on the shared default stream took `759.42 s` due to `28.54 s` and `30.29 s` waits behind training kernels.)
Artifacts: `~/.cache/nanochat/spark-rlm/checkpoint-comparison-20261009T124713Z` and `~/.cache/nanochat/spark-rlm/checkpoint-comparison-stream-20261009T131500Z`.

### Nsight Systems checkpoint overlap profiling

A bounded Nsight Systems trace on October 9 separated computation and saving on unchanged checkpoint `300` across three fixed batch-32 four-cycle forward/backward episodes (no optimizer updates):

| Checkpoint component | Saving alone | Saving during computation |
| --- | ---: | ---: |
| GPU-to-CPU `storage.cpu()` calls | 29.770 s | 61.009 s |
| File writes | 3.247 s | 6.894 s |
| ZIP/checksum/bookkeeping (excl. writes) | 2.028 s | 3.647 s |
| File and directory `fsync` | 0.293 s | 0.519 s |
| Complete checkpoint (`9.96749 GB`) | 35.600 s | 73.384 s |

The three computation episodes took `71.884 s` alone vs. `95.202 s` during overlap (`+11.225 s` longer aggregate kernels, `+12.093 s` without a training kernel executing while `storage.cpu()` held Python's GIL for `60.876 s` of `61.500 s` writer GIL time).
This pinpointed blocking storage copies holding the GIL as the optimization target.
Artifacts: `~/.cache/nanochat/spark-rlm/checkpoint-profile-20261009T134116Z` (`75.223 GB` peak CUDA reserved, `37.379 GB` min system available).

### Pinned CPU staging comparison

Replacing direct GPU serialization with PyTorch `DefaultStager` (reusable pinned CPU buffers filled via nonblocking copies on a private stream while releasing the GIL, shared across rolling and numbered writes) gave:

| Measurement | Synchronous control | Previous async writer | Async with pinned staging |
| --- | ---: | ---: | ---: |
| Total for three updates and all checkpoint writes | 753.55 s | 714.71 s | 610.68 s |
| Average per update including checkpointing | 251.18 s | 238.24 s | 203.56 s |
| Warm non-final update 302, reconstructed cycle | 232.81 s | 217.48 s | 198.69 s |
| CPU staging durations | Included in saving | Included in saving | 3.49 / 0.18 / 0.18 s |
| Latest serialization and publication durations | 38.53 / 36.64 / 39.38 s | 72.10 / 69.89 / 35.74 s | 6.32 / 6.20 / 3.54 s |
| Final numbered serialization and publication duration | 39.53 s | 35.36 s | 3.68 s |
| Peak CUDA reserved memory | 79.85 GB | 79.85 GB | 79.85 GB |
| Minimum system available memory | 31.40 GB | 32.26 GB | 24.60 GB |

Pinned staging reduced total measured time by `14.56%` vs. the previous async writer (`-18.96%` vs. sync), adding `~9.97 GB` of retained host staging buffers while remaining above the `12 GB` guard. Max cross-run loss delta from the sync control was `0.00000644`.
Artifacts: `~/.cache/nanochat/spark-rlm/checkpoint-comparison-pinned-20261009T141227Z`.

Follow-up standalone GIL/storage-copy reproducers under `~/.cache/nanochat/spark-rlm/storage-copy-gil-issue-20261009` confirmed:
- 1-byte queued GPU-wait reproducer: `1` heartbeat during blocking `Storage.copy_` vs. `18`–`19` during `Tensor.copy_` (~`20 ms`).
- 77-line CUDA linear+AdamW `805.31 MB` checkpoint benchmark (five warm updates/process): `0.1778 s` no checkpoint vs. `2.3735 s` background `torch.save` vs. `0.4525 s` background pinned staging + `torch.save`.
- Compact 45-line reproducer (`repro_training_checkpoint.py`): `0.066 s` without saving vs. `0.558 s` during saving.

## Historical controlled recall result (October 8, 2026)

A two-layer synthetic recall task (`300` updates, batch `64`, `16`-token chunks, `4` memory slots, `512` held-out episodes, pre-`<EOM>` layout) tested recovering an earlier-chunk payload:
- Intact memory: `100%` (Wilson 95% CI: `99.26%`–`100%`)
- Zeroed memory: `12.89%`
- Shuffled memory: `13.28%` (chance: `12.5%`)

Results are in `~/.cache/nanochat/spark-rlm/recall-20261008/metrics.json`. The synthetic harness was later removed during cleanup; unit causal/gradient regression tests remain.

## `<EOM>` speed comparison and terminal-summary elision (October 8, 2026)

Controlled two-cycle, batch-32, `512`-slot, BF16, full-SDPA, activation-checkpointed runs (averaging steady updates `2` and `3`; `100 GB` cap / `12 GB` guard):

| Layout | Real-text targets / update | Steady update times | Mean update | Real-text tokens/s | Peak CUDA reserved |
| --- | ---: | --- | ---: | ---: | ---: |
| Original, `1024` text/cycle | 1,048,576 | 195.68 s, 194.53 s | 195.11 s | 5,374 | 67.64 GB |
| `<EOM>` + `1023` text/cycle (full summary) | 1,047,552 | 194.96 s, 194.06 s | 194.51 s | 5,386 | 68.02 GB |
| `<EOM>` + `1023`, unused terminal summary omitted | 1,047,552 | 165.90 s, 166.08 s | 165.99 s | 6,311 | 55.90 GB |

- **Operator profile of full-suffix `<EOM>`** (`5,995` kernels over `13.176 s` / `13.220 s`): matrix products `7.413 s` (`56.26%`), fused Triton `4.017 s` (`30.49%`), FlashAttention `1.271 s` (`9.65%`), elementwise/reductions `0.398 s` (`3.02%`), copies `0.076 s` (`0.58%`); forwards `1.255 s` + `1.679 s`, backward `9.065 s`, optimizer `0.835 s`, finite checks `0.096 s + 0.246 s`, readout slice/clone `1.747 ms`.
- **Terminal-summary elision**: omitting the unconsumed final `512` summary slots cut internal positions by `14.29%` (`1,835,008 -> 1,572,864`), cut update time by `14.66%`, boosted throughput `+17.18%`, and cut peak CUDA reserved by `12.12 GB` (`55.86 GB` allocated, `57.66 GB` min system available). In BF16 contextual-gradient parity checks, all 177 param grads were finite (`max |diff| = 1.90735e-6`, `rel L2 = 0.0663%`, `smear_lambda` tiny scalar `9.09965e-7` vs `8.82960e-7` = `2.97%` rel diff).
- Artifacts: `old-b32-control-20261008-1249`, `eom-b32-baseline-20261008-1258`, `profile-eom-b32-baseline-20261008`, `eom-elision-parity-20261008`, and `eom-b32-elided-20261008-1324` under `~/.cache/nanochat/spark-rlm/`.

### Historical frozen main input embedding probe

On October 8, freezing `transformer.wte.weight` on the elided two-cycle `<EOM>` batch-32 layout measured at update 2:

| Metric | Trainable input embedding | Frozen input embedding | Change |
| --- | ---: | ---: | ---: |
| Update 2 time | 165.897 s | 165.941 s | +0.027% |
| Real text tokens/s | 6,314.5 | 6,312.8 | -0.027% |
| Peak CUDA allocated | 55.8631 GB | 55.5611 GB | -0.3020 GB (-0.541%) |
| Peak CUDA reserved | 55.8996 GB | 55.6479 GB | -0.2517 GB (-0.450%) |
| Allocated after update | 10.0409 GB | 9.8396 GB | -0.2013 GB |

Freezing `3.64%` of parameters saved `288 MiB` (gradient + two BF16 AdamW moments) without measurable speedup because Transformer activations for the remaining parameters dominate.
Artifacts: `~/.cache/nanochat/spark-rlm/eom-b32-frozen-input-20261008-1345`.

### Four-cycle batch-32 feasibility and pretraining projection

With `<EOM>`, `1023/512`, `4` cycles (`1536, 2048, 2048, 1536`), batch `32` (`8` accum steps, `1,047,552` real text / `1,835,008` internal positions per update):

| Metric | Two cycles, batch 32 | Four cycles, batch 32 |
| --- | ---: | ---: |
| Steady update time | 165.988 s | 195.507 s |
| Real text tokens/s | 6,311 | 5,358 |
| Peak CUDA allocated | 55.863 GB | 77.824 GB |
| Peak CUDA reserved | 55.900 GB | 79.558 GB |
| Projected training-update time for 5,574 updates | 257.0 hours / 10.71 days | 302.7 hours / 12.61 days |

The four-cycle run fit under the `100 GB` cap (`32.02 GB` min system available, `14` compiled graphs total) and updated the [d24 target text budget](../../../spark-training/SPARK_D24.md#configuration) (`5,838,471,168`) to `ceil(5,838,471,168 / 1,047,552) = 5,574` updates (`5,839,054,848` real-text tokens).
Artifacts: `~/.cache/nanochat/spark-rlm/eom-u4-b32-20261008-1359`.

## Original-layout D24 memory probes and six-update pilot (October 8, 2026)

### Memory measurements (2 cycles, `1024` text, `512` memory, pre-`<EOM>`)

| Device batch | Activation checkpointing | Outcome | Peak CUDA reserved | Update time |
| --- | --- | --- | ---: | ---: |
| 16 episodes | Off | OOM during first unroll | 79.91 GB at 80 GB cap | — |
| 16 episodes | On | 2 complete finite updates | 41.75 GB (`41.55 GB` alloc, `66.69 GB` min sys) | 314.02 s first, 207.07 s second (`5,064 tok/s`) |
| 32 episodes | On | 2 complete finite updates | 67.94 GB (`67.42 GB` alloc, `40.87 GB` min sys) | 306.88 s first, 196.29 s second (`5,342 tok/s`) |
| 48 episodes | On | 16 GB guard: stopped on 2nd update (`15.85 GB`) | 94.01 GB under 100 GB cap | 325.67 s first; second incomplete (`37.27 s`) |
| 48 episodes | On | 12 GB guard + cached compile: 2 finite updates | 94.01 GB (`93.29 GB` alloc, `18.24 GB` min sys) | 206.42 s first, 202.24 s second (`5,347 tok/s`) |

(Note: batch 48 used `1,081,344` text targets per update, `+3.125%`, corresponding to `196.11 s` per `1,048,576` tokens.)
Artifacts under `~/.cache/nanochat/spark-rlm/`: `probe-b16-20261008`, `probe-b16-checkpointed-20261008`, `probe-b32-checkpointed-20261008-1135`, `probe-b48-checkpointed-100gb-20261008-1150`, `probe-b48-checkpointed-100gb-guard12-20261008-1159`, plus small CPU integration run `cpu-resume-20261008`.

### Six-update d24 learning pilot

Batch `16`, activation checkpointing, `2`-update warmup, `6,291,456` text tokens over `6` updates (`1,245.61 s` training, loss `10.3974 -> 7.0645`, `41.75 GB` CUDA reserved, `67.92 GB` min system available, `37.11 s` final checkpoint, `11.99 GB` reserved during separate batch-4 eval):
- `summary_embedding` AdamW first moment reached norm `0.000929`.
- First-cycle slot mean off-diagonal cosine similarity: `0.99878`; mean entropy effective rank: `2.57` (first 4 packed validation episodes).
- Held-out cycle-2 loss (128 episodes, `262,144` text targets, `~43.15 s`):
  - **Packed**: `6.951757` intact vs. `6.963053` zeroed (`+0.011296 ± 0.001021` SE) vs. `6.951917` shuffled (`+0.000160 ± 0.000056` SE).
  - **Uninterrupted validation documents**: `7.032266` intact vs. `7.044650` zeroed (`+0.012384 ± 0.001117` SE) vs. `7.032714` shuffled (`+0.000448 ± 0.000083` SE).
- CUDA generation consumed `1,020` prompt tokens and generated `8` tokens across the `1,024`-token boundary.
- Artifacts: `~/.cache/nanochat/spark-rlm/learning-6-20261008` (step-6 tensor files removed in cleanup below).

### Open pretraining methodological follow-ups

- Compare RLM against matched ordinary 2048-token GPT and independent 1024-token chunks on equal data and equal compute, with uncertainty intervals and shuffled-memory controls.
- Extend unrolls on longer single-document passages and measure memory/throughput at each horizon; test repeated memory rewrites beyond training horizons; evaluate a document-contiguous pretraining sampler if packing crosses unrelated documents too often.

## October 9 experiment checkpoint housekeeping

Cleanup on October 9, 2026 removed `23` experiment checkpoint tensor files (`139.55 GB`) and `1,170` abandoned pytest checkpoint files (`61.26 MB`), reclaiming `139.61 GB` while retaining all JSON metrics, logs, traces, commands, source snapshots, symlink/hardlink security fixtures, and the four production checkpoints (`2`, `100`, `200`, `300`) of `pretrain-u4-b32-20261008`.
Manifest: `~/.cache/nanochat/spark-rlm/housekeeping-20261009T154103Z`.

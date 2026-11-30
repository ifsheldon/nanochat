# Long conversations in RLM SFT

Recorded on November 14, 2026; updated November 30, 2026 for single-pass epoch planning with uniform interleaving.
This document records how SFT data loaders treat conversations longer than a four-cycle episode, the mixture census and original buffer-clogging problem, the mixed-episode design decision (`4`, `12`, and `24` cycles), and both the current planned implementation (`plan_sft_epoch`) and the earlier November 14–16 streaming replay.

For the pretraining long-document counterpart, see [Long documents in pretraining](../pretrain/LONG_DOCUMENTS.md).
For SFT objective choices and empirical evaluation results, see [SFT loss weighting](LOSS_WEIGHTING.md).
For Spark GB10 mixed-episode speed and memory measurements, see [Spark SFT benchmarks](spark/SPARK_SFT.md).
For CLI and planner configuration, see [SFT settings](SFT_SETTINGS.md).

Terms follow the [RLM terminology](../../RLM-architecture/RLM_DESIGN.md#terminology): numbers in the mixture tables below use `text_length = 1023`, so a four-cycle episode holds `4,092` text tokens.

## Summary

| Problem in original fixed-4c packer | Decision |
| --- | --- |
| `4,019` SmolTalk conversations exceed a four-cycle episode (`> 4,093` rendered tokens): `3,562` are skipped completely (no assistant token fits in 4 cycles), and the other `457` fill the 100-conversation buffer, raising overall padding from `0.3%` to `11%`. | Mix episodes of `4`, `12`, and `24` cycles across every phase of training, routing each conversation to the shortest length that holds it whole and planning a single-pass uniformly interleaved epoch (`plan_sft_epoch`). |

## How the original SFT packer works

The legacy best-fit SFT loader `sft_data_loader_bos_bestfit` in [`nanochat/sft_dataloader.py`](../../../nanochat/sft_dataloader.py#L68) maintains a buffer of 100 rendered conversations:

- It fills each row with the largest whole buffered conversation that fits, repeating until none fits, then pads the rest of the row.
- It never splits a conversation across rows.
- A conversation fitting no empty row waits until it is the shortest buffered conversation and is then truncated to the row (or skipped if no assistant token falls inside the row capacity).

The November 4 H100 fixed-4c SFT run (`pretrain-2`, step `504`) used this packer at four chunks (`4,092` tokens). Its logs match a CPU replay both before and after buffer clogging:

| Measurement | SFT log (`pretrain-2`) | Replay |
| --- | ---: | ---: |
| Conversations per episode, updates 1 to 50 | 6.75 | 6.74 |
| Supervised share of positions, updates 1 to 50 | 61% | 61% |
| Conversations per episode, updates 101 to 504 | 6.0 | 6.0 |
| Supervised share of positions, updates 101 to 504 | 55% | 55% |

(`sft_data_loader_bos_bestfit` retains `crop_long_conversations=False` by default so historical replays reproduce `pretrain-2`, while `crop_long_conversations=True` truncates over-long conversations on arrival; [`scripts/chat_sft.py`](../../../scripts/chat_sft.py) requires `--crop-long-conversations` or `--no-crop-long-conversations` explicitly.)

## The training mixture

One sample is one complete conversation rendered with a leading BOS and alternating turns; loss is masked (`-1`) everywhere except assistant tokens (plus eligible internal `<EOM>` readouts in RLM).

| Source | Mixture entries | Messages per conversation | Mean tokens | Longer than one 1023-tok chunk |
| --- | ---: | ---: | ---: | ---: |
| SmolTalk `train` | 460,341 | 4.6 | 865 | 39% |
| MMLU `auxiliary_train` (×3) | 299,526 | 2 | 384 | 0.2% |
| GSM8K `train` (×4) | 29,892 | 2 | 174 | 0% |

The `789,759`-entry mixture holds about `522M` tokens, of which about `297M` are assistant tokens.
In more than `91%` of four-cycle episodes, chunks 2 to 4 begin mid-conversation, and about `40%` of supervised tokens after buffer warmup follow a same-conversation memory handoff.

### Conversations longer than a four-cycle episode

`4,019` SmolTalk conversations (`0.87%` of SmolTalk) exceed a four-cycle row (`4,093` rendered tokens including shifted target); no sampled MMLU or GSM8K conversation does:

| Group | Conversations | Shape | Share of SFT tokens | Share of assistant tokens | Original 4c packer behavior |
| --- | ---: | --- | ---: | ---: | --- |
| Read, then answer (delayed answer) | 3,562 | Two messages: long user prompt then answer (median `185` tokens) | 8.0% | 0.23% | Skipped: no assistant token in first 4 cycles |
| Long conversation with early supervision | 457 | `449` multi-turn chats + `8` single-answer chats whose answer starts in `<= 4c` | 0.4% | 0.67% | Clogs 100-item buffer and is truncated to one row |

In the read-then-answer group, answers end at a median of `10,806` tokens (5th–95th percentiles `8,184`–`18,398`), putting the answer roughly ten chunks after the user prompt begins.

### Buffer clogging at 4 cycles

In fixed-4c `sft_data_loader_bos_bestfit`, the 457 long conversations with early supervision accumulate until filling the 100-conversation buffer around episode `24,000` (update `~95` of `504`). From then on best-fit effectively inspects one fresh conversation at a time:

| Measurement | Before clogging | After clogging |
| --- | ---: | ---: |
| Padding, share of all positions | 0.3% | 11% |
| Padding in chunk 4 | 1% | 42% |
| Conversations per episode | 6.75 | 6.0 |
| Supervised share of positions | 61% | 55% |
| Episodes holding one truncated conversation | 0% | 0.3% |

### Cycle lengths required by long conversations

Counting read-then-answer conversations whose complete answer fits inside an episode of the given cycle count (at `text_length = 1023`):

| Cycles per episode | Answer ends inside episode | Share of read-then-answer | Their share of SFT tokens |
| ---: | ---: | ---: | ---: |
| 4 | 0 | 0% | 0% |
| 6 | 7 | 0.2% | 0.01% |
| 8 | 181 | 5.1% | 0.27% |
| 10 | 1,476 | 41.4% | 2.55% |
| 12 | 2,395 | 67.2% | 4.52% |
| 14 | 2,937 | 82.5% | 5.90% |
| 16 | 3,254 | 91.4% | 6.82% |
| 20 | 3,464 | 97.2% | 7.54% |
| 24 | 3,540 | 99.4% | 7.87% |

All `457` long conversations with early supervision fit whole within `10` cycles.

## Options considered and mixed-episode decision

- **Crop conversations to four cycles on arrival**: unclogs the buffer and keeps a median `89%` of assistant tokens for early-supervision conversations, but still skips all `3,562` read-then-answer examples.
- **Crop from the front keeping the answer**: rejected because the model would be trained to answer prompts it never saw.
- **Raise cycle count for every episode**: packs mostly short conversations into expensive long-BPTT episodes.
- **Mix 4-, 12-, and 24-cycle episodes throughout training (Chosen)**: avoids ending training exclusively on long delayed-answer episodes at the lowest learning rates and routes each conversation to the shortest bucket holding it whole:

| Episode length (`1023`-tok chunks) | Conversations | Share of SFT tokens | Share of assistant tokens |
| --- | ---: | ---: | ---: |
| 4 cycles | 785,740 | 91.6% | 99.1% |
| 12 cycles | 2,852 (`2,395` read-then-answer + `449` multi-turn + `8` single-answer early) | 4.9% | 0.82% |
| 24 cycles | 1,145 read-then-answer | 3.3% | 0.08% |
| Longer than 24 cycles | 22 read-then-answer (21 skipped when cropped, 1 keeps 190 partial targets) | 0.1% | < 0.01% |

## Implementation: single-pass epoch planner vs. historical streaming loader

### Current implementation (`plan_sft_epoch` / `render_sft_planned_updates`)

Currently [`scripts/rlm_sft.py`](../../../scripts/rlm_sft.py) plans SFT training epochs in a single CPU pass via [`plan_sft_epoch`](../../../nanochat/sft_dataloader.py#L496) and lazily materializes static `(cycles, batch_size)` microbatches via [`render_sft_planned_updates`](../../../nanochat/sft_dataloader.py#L657):

- Required `--episode-mix CYCLESxBATCH:MICROBATCHES,...` defines the allowed microbatch shapes (e.g., `4x8:29,12x2:2,24x1:2` for `1023`-tok checkpoints, or `4x16:29,12x4:2,24x2:2` for `511`-tok checkpoints) and the nominal target budget `B = episode_mix_chunks(mix) * text_length`.
- Every eligible conversation enters `_PlannedPool` once (no duplicated reads and no 100-item short-buffer overflow dropping/repeating items on small datasets).
- Each longer episode opens FIFO from the longest non-empty long bucket (`_pop_fifo_long`), and fills remaining capacity best-fit via an $O(1)$ bitset (`_pop_best_fit`) from that length and shorter pools.
- After packing all complete nominal mix updates (`complete_base_updates`), all surplus long rows are packed into additional microbatches of their own static `(cycles, batch_size)` shape (using masked BOS tail padding for the last partial microbatch) and distributed **uniformly across the entire epoch** (`U = max(1, round(total_allocated / target_batch_size))` updates) by midpoint spacing longer microbatches first and greedily balancing short microbatches toward `B`.
- Replaying the `789,759`-entry mixture (`789,738` eligible, `21` skipped unsupervised):
  - **`1023`-tok recipe (`4x8:29,12x2:2,24x1:2`, target `B = 1,024` chunks)**: plans **`499` updates** spanning `14,374` `4x8` + `990` `12x2` + `1,146` `24x1` microbatches (absorbing all `154` surplus long rows), keeping allocated text positions within `1,016`–`1,048` chunks per update and visiting **100% of eligible conversations once**.
  - **`511`-tok recipe (`4x16:29,12x4:2,24x2:2`, target `B = 2,048` chunks)**: plans **`483` updates** within `2,032`–`2,096` chunks per update, again visiting **100% of eligible conversations once**.
- Validation uses [`sft_mixed_episode_loader(..., allow_wrap=False)`](../../../nanochat/sft_dataloader.py#L170) with one non-wrapping cursor across all eval batches so validation never wraps or duplicates examples.

### Historical November 14–16 streaming replay (`sft_mixed_episode_loader`)

Before single-pass epoch planning was introduced, the streaming `sft_mixed_episode_loader` emitted fixed `33`-microbatch updates until `consumed >= dataset_size` (which finished at `498` updates and `790,771` consumed occurrences with `4x8:29,12x2:2,24x1:2`):

| Measurement (Nov 14 streaming replay) | Original 4c packer (`crop=False`) | Streaming mixed-episode loader |
| --- | ---: | ---: |
| Updates in one epoch | 504 | 498 |
| Padding, share of all positions | 9.05% | 0.25% |
| Supervised text targets / update (excl. `<EOM>`) | 586,514 | 596,555 |
| 5–12c conversations trained on whole (of 2,852) | 0 | 2,842 |
| 13–24c conversations trained on whole (of 1,145) | 0 | 996 (149 still waiting at epoch end) |
| Loader time per update on CPU | 406 ms | 488 ms |

Because `24x1:2` drained slower than `13`–`24c` conversations arrived under streaming `consumed >= dataset_size`, `149` long conversations remained stranded in the queue (while `1,012` short items repeated across the boundary), and `build_row` previously popped max-length items instead of FIFO (see [SFT Audit Section 3](SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md#bug-3-high-active-in-nov-23-mixed-sft-runs--fixed-sft_mixed_episode_loaderbuild_row-turned-long-buckets-into-max-length-priority-queues-instead-of-fifo)). Both issues are now eliminated by `plan_sft_epoch` and FIFO `pop_long_fifo`.

## Open questions and measurement notes

- **Held-out long-conversation evaluation**: remain open — hold out delayed-answer conversations before training and compare intact vs. shuffled/zeroed recurrent memory to verify true long-range memory retention.
- **Objective choice (`global-token` vs. `group-token`)**: the earlier Nov 14 note preferring equal-microbatch averaging is superseded by the November 29 empirical analysis in [SFT loss weighting](LOSS_WEIGHTING.md#empirical-follow-up-november-29-2026-mixed-episode-runs-and-revised-recommendation), which found severe sparse-batch variance under `microbatch` and recommends `--loss-weighting global-token` (or gentle `group-token`).
- **Training horizon and 22 longest conversations**: one SFT epoch gives ~`4,000` multi-turn/delayed examples (`> 4c`), and `22` conversations exceed `24` cycles (`> 24,553` tokens at `1023`).
- **H100 vs. Spark capacity**: H100 mixed-episode SFT runs completed within `31.65`–`34.76 GB` peak CUDA reserved ([H100 SFT](h100/H100_SFT.md)); isolated per-shape microbatch timings were measured on Spark GB10 ([Spark SFT](spark/SPARK_SFT.md)) rather than per-shape on H100.

*Measurement methodology for the historical Nov 14 tables*: mixture length columns used `6,000` sampled conversations per source; over-long counts and cycle bins scanned all `460,341` SmolTalk conversations; original SFT replay ran `88,000` episodes at `4,092` tokens; cropping assistant-token medians used an `80,000`-conversation SmolTalk sample. Replay scripts ran from a scratch directory outside the repository.

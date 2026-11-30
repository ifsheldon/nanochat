# Long documents in RLM pretraining

Recorded on November 14, 2026.
This document records how the pretraining BOS best-fit data loader ([`nanochat/dataloader.py`](../../../nanochat/dataloader.py)) treats source documents longer than one episode, the buffer-clogging problem measured against the Spark dataset, and the `crop_long_documents=True` design decision (implemented as the loader default).
For the corresponding SFT long-conversation study and mixed-episode planner, see [Long conversations in RLM SFT](../SFT/LONG_CONVERSATIONS.md).
For the full 170-shard document-length census and boundary-crossing measurements, see [Document boundaries](DOCUMENT_BOUNDARIES.md).

Terms follow the [RLM terminology](../../RLM-architecture/RLM_DESIGN.md#terminology): an episode is one loader row of `cycles * text_length` tokens, a chunk is one `text_length`-token slice, and one cycle processes one chunk.
All replay measurements below use `text_length = 1023` and `cycles = 4`, giving `4,092` text tokens per episode.

## Summary

| Problem in original packer | Decision |
| --- | --- |
| Documents longer than a four-cycle episode (`> 4,096` tokens, ~1% of docs / ~13% of corpus tokens) can never be best-fit. They fill the 1,000-document buffer, half of those used become cropped row-end fillers, and best-fit searches a tiny fraction of the buffer. | Crop each over-long document to one episode (`crop_long_documents=True`, now default) when it enters the buffer, turning every long document into a full single-document multi-handoff episode. |

## How the pretraining packer works

RLM pretraining uses the NanoChat BOS best-fit packer in [`nanochat/dataloader.py`](../../../nanochat/dataloader.py) with row length `cycles * text_length`.
The base GPT trainer and packed evaluation loaders share this function.
It maintains a buffer of 1,000 tokenized documents and builds each row as follows:

1. Repeatedly select the largest buffered document that fits the remaining space until no buffered document fits.
2. When none fits, select the shortest buffered document, crop it to the remaining space, and discard its tail.

Every episode therefore starts at a document start (chunk 1 starts there too), while chunks 2 to 4 begin wherever the packed text happens to fall:

| Chunk | Starts at a document start | Text continuing a document from an earlier chunk | Contains no document start |
| --- | ---: | ---: | ---: |
| 1 | 100% | 0% | 0% |
| 2 | 0.1% | 47% | 19% |
| 3 | 0.2% | 42% | 14% |
| 4 | 0.1% | 44% | 6% |

The logged Spark run (`pretrain-u4-b32-frozen-20261010`, last 500 updates) agrees with this replay: 99.85% of handoffs fall inside a document, and 43.8% of the text in chunks 2 to 4 precedes the next document start.

## What goes wrong with long documents

About `1.0%` of ClimbMix documents exceed `4,096` tokens, holding about `13.3%` of the corpus's content tokens ([census](DOCUMENT_BOUNDARIES.md#full-corpus-document-lengths)).
A document longer than an episode never fits step 1 above, so it can only leave the buffer via step 2 — which requires it to be the **shortest** document in the 1,000-document buffer:

- Over-long documents accumulate until they fill the buffer after roughly 15,000 four-cycle episodes.
- From then on, best-fit searches only freshly arrived documents: a median of 83 candidates when a row starts instead of 1,000.
- The longest documents seen so far stay stranded in the buffer for the rest of the run and are never trained on.
- Any over-long document that does leave becomes either a whole single-document episode or the cropped filler at the end of a partially filled multi-document row.

## Options considered

| Option | What changes | What it costs |
| --- | --- | --- |
| **1. Crop an over-long document to one episode on arrival** | Immediately becomes the largest candidate for the next empty row, so none waits, none becomes row-end filler, and best-fit searches the whole buffer again | Text beyond the first episode of a long document is still discarded |
| **2. Cut a long document into consecutive episodes** | All tokens are used | Later pieces start mid-document with empty memory, which never happens at inference |
| **3. Variable-length episodes spanning entire documents** | All tokens are used and memory spans the full document | Variable episode unroll / truncated BPTT across optimizer steps, which the current [architecture contract](../../RLM-architecture/RLM_DESIGN.md#recurrent-cycle-structure-and-memory-handoff) rules out |

## Decision: crop on arrival (`crop_long_documents=True`)

Because pretraining cannot afford unbounded cycles per episode, `nanochat/dataloader.py` defaults to `crop_long_documents=True` (passing `False` restores the original behavior).
Because base GPT pretraining and packed evaluation share this loader, they receive the same improvement.

Length-only replay over 100,000 four-cycle episodes (excluding the first 25,000 buffer-warmup episodes) on the 170 cached shards gives:

| Measurement | Original packer (`crop_long_documents=False`) | Crop on arrival (`crop_long_documents=True`) |
| --- | ---: | ---: |
| Over-long documents waiting in the buffer | about 1,000 | 0 |
| Candidates that fit when a row starts, median | 83 | 1,087 |
| Single-document episodes | 3.4% | 7.2% |
| Over-long documents used as a whole episode | 46% | 100% |
| Over-long documents used as a row-end filler | 54% (median 2,015 tokens kept) | 0% |
| Episodes ending on a cropped document | 87% | 81% |
| Consumed tokens discarded from over-long documents | 5.7% | 7.0% |
| Consumed tokens discarded by cropping short documents | 1.5% | 1.4% |

Option 1 does not reduce discarded text tails; its benefit is turning 100% of consumed long documents into full single-document episodes (where all three memory handoffs stay within one coherent document) and keeping the best-fit buffer unclogged.
Running the real loader over its first 1,920 episodes on the cached training shards yields `6.8%` single-document episodes with `crop_long_documents=True`, and `0%` without it.

*Note on historical pretraining checkpoints*: Existing runs started before this fix (`pretrain-u4-b32-frozen-20261010`, `pretrain-2`) used the original uncropped packer; the November 14 change applies to runs launched afterward.
The replay scripts used to measure these tables ran from a scratch directory and are not part of the repository.

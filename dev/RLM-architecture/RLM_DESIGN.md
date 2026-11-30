# Recurrent latent memory design

This document covers the RLM model architecture, terminology, cycle structure, integration into NanoChat, readout and inference contract, deferred architectural experiments, and comparison with the original Recurrent Memory Transformer.
For the foundational framework proposal, see the [local `recurrent-latent-memory` submodule](recurrent-latent-memory/README.md) ([upstream repository](https://github.com/ifsheldon/recurrent-latent-memory) and [interactive memory-cycle illustration](https://recurrent-latent-memory.reify.ing)).
For all pretraining and SFT documentation, see the [RLM training guides](../RLM-training/README.md).

## Terminology

These words have one meaning throughout the RLM code and documentation.
Model dimensions come from the selected [JSONC model profile](../../model_profiles/README.md): `text_length` tokens per chunk, `memory_tokens` memory slots, and `eom_tokens = 1`.

| Term | Meaning |
| --- | --- |
| Document | One source text, tokenized with a leading BOS and no EOS in pretraining, or rendered conversation turns in chat/SFT. |
| Episode | One complete sequence of `cycles * text_length` text tokens processed across a recurrent rollout. Memory is empty at its start and discarded at its end. |
| Chunk | A fixed `text_length`-token slice of an episode. An episode with `cycles` cycles has exactly that many chunks; chunk `k` covers text positions from `(k - 1) * text_length` up to `k * text_length`. |
| Cycle | One Transformer call that processes one chunk, laid out as `[memory][<EOM>][chunk][summary slots]`. Cycle `k` processes chunk `k`. |
| Memory | The `memory_tokens` continuous vectors a cycle receives as its prefix. The first cycle of an episode receives none. |
| Summary slots | The `memory_tokens` positions appended after the chunk, whose final hidden states become the next cycle's memory. |
| `<EOM>` | The one learned input placed between memory and chunk in every cycle; its output predicts the chunk's first token. |
| Handoff | The transfer of memory from one cycle to the next. Nothing else crosses a chunk boundary. |

Use "chunk" only for this fixed `text_length`-token slice.
Do not use it for a document, a document fragment, a cycle, or any other piece of text.
Chunk boundaries are fixed token positions and ignore document or turn boundaries.
A chunk can therefore hold part of one document, several whole documents, or a mix, and one document can span several chunks.
During generation the current chunk fills one token at a time, and a new cycle begins when it reaches `text_length` tokens.

## Architecture overview and design decisions

Recurrent Latent Memory (RLM) augments a shared NanoChat GPT backbone (`RecurrentGPT` in [`nanochat/rlm.py`](../../nanochat/rlm.py)) so information carries across bounded text chunks through continuous latent memory rather than growing attention context or carrying raw text / KV states.
The shared GPT backbone uses full causal attention with `window_pattern="L"`.
While dimensions `(text_length, memory_tokens)` are parameterized per [model profile](../../model_profiles/README.md) (such as `1023/512`, `511/128`, and `511/256`), the reference architecture uses:

| Item | Design choice |
| --- | --- |
| Text per cycle, `C` | 1023 tokens in the reference profile (`511` in compact profiles) |
| Memory slots, `K` | 512 continuous vectors in the reference profile (`128` or `256` in compact profiles) |
| Summary inputs | `K` copies of one shared, trainable `<summarize>` embedding |
| Initial memory | Empty, with no learned prefix in the first cycle |
| Objective | Shifted text cross-entropy plus `<EOM>` predicting each chunk's first token |
| Memory boundary tokens | Learned `<EOM>` every cycle (`eom_tokens = 1`); defer `<bom>`, `<bosum>`, and `<eosum>` |
| Memory type objective | Defer `<M>` / `<S>` classification; auxiliary weight is zero |

## Recurrent cycle structure and memory handoff

Every cycle reuses the same Transformer weights; multiple cycles mean multiple Transformer calls and differentiable latent-memory handoffs rather than extra Transformer layers.
For example, with reference dimensions `C = 1023` and `K = 512` across two cycles:

```text
Cycle 1: [ EOM: 1 ][ text_1: 1023 ][ shared summary inputs: 512 ]
                    │                  │
                 text loss          memory_1
                                       │
Cycle 2: [ memory_1: 512 ][ EOM: 1 ][ text_2: 1023 ]
                                   │
                                EOM/text loss

Later-cycle loss backpropagates through memory_1 into cycle 1.
The terminal cycle omits summary positions unless further consolidation is needed.
```

For each cycle that writes memory, concatenate `M_t` (when present), one learned `<EOM>` embedding, the token embeddings of chunk `X_t`, and `K` copies of the shared summary embedding (`summary_embedding`).
Run the Transformer with full causal attention, then take the summary-position final normalized hidden states as `M_(t+1)`.
Callers can set `write_memory=False` on the final cycle (used throughout training and native episode forward) to omit the unconsumed summary suffix and return `memory=None`.
For reference `1023 / 512`, omitting the terminal summary reduces two-cycle positions from 3584 to 3072 without removing any prediction or memory handoff.

Causal visibility within one cycle:

- Text positions attend to incoming memory, `<EOM>`, and earlier text in the current chunk.
- Summary positions attend to incoming memory, `<EOM>`, all text in the current chunk, and earlier summary positions.
- Text positions cannot attend to their own summary suffix.

A multi-cycle episode uses separate recurrent Transformer calls so later chunks never directly attend to earlier chunks' tokens or per-layer KV caches.
Only the continuous latent matrix `M_t` crosses the handoff; it remains differentiable within an episode and is not detached inside an episode rollout.

## Model integration contract

The base transformer forward path in [`nanochat/gpt.py`](../../nanochat/gpt.py) operates over token IDs, while [`nanochat/rlm.py`](../../nanochat/rlm.py) drives an embedding-level cycle path (`_forward_embeddings`):

- Represent the shared summary input as one model-owned embedding parameter (`summary_embedding`), repeated across all `memory_tokens` summary slots and cycles; no tokenizer vocabulary change is needed for this internal query.
- Represent `<EOM>` as a second model-owned embedding parameter (`eom_embedding`) shared across cycles.
- Apply the existing input RMS normalization to the concatenated `[memory][<EOM>][text][summary]` embeddings.
- Preserve the existing causal smear operation across the combined sequence, including its region boundaries, and construct `x0` afterward using `x0_lambdas`.
- Keep the existing additional value-embedding lookups (`value_embeds`) for text positions; use zero additional value embeddings for memory, `<EOM>`, and summary positions, which still receive ordinary projected attention values.
- Extract recurrent memory after the existing backout operation (`backout_lambda`) and final RMS normalization, before the vocabulary projection (`lm_head`).
- Pass those vectors directly into the next cycle without quantization, a learned compression projection, or detachment.
- Reset RoPE positions to zero at the start of each cycle. First and non-writing final cycles have `text_length + 1 + memory_tokens` positions (1536 for `1023/512`), and intermediate cycles have `text_length + 1 + 2 * memory_tokens` positions (2048 for `1023/512`).
- Apply `lm_head` jointly to `<EOM>` and text positions, avoiding vocabulary logits for incoming memory and outgoing summary blocks.
- Keep `RLMConfig` and `CycleOutput` as structured contracts for model dimensions, cycle layout, loss/logits, and outgoing memory instead of overloaded token-tensor conventions.

Identical summary inputs do not require identical learned outputs because positions and causal attention contexts differ across summary slots.
However, NanoChat initializes attention and MLP output projections to zero, so slot differentiation emerges during learning rather than at initialization.
Immediate slot diversity is therefore not an architectural invariant.

## Prediction readout and inference contract

### Shifted targets and `<EOM>` boundary readout

Shifted next-token supervision is preserved cleanly across chunk boundaries without inserting synthetic BOS tokens or leaking future text tokens into summary queries:

- The last text input position of cycle `t` predicts the first text token of cycle `t + 1` using only cycle `t`'s local context and incoming memory; that target token is never inserted into cycle `t`'s summary input.
- The `<EOM>` position at the start of cycle `t + 1` also predicts that same boundary token using **only** the consolidated memory `M_t` (and Cycle 1's `<EOM>` predicts the episode's first token from empty memory).
- Joint readout targets over `[<EOM>, text]` are formed as `cat([text_ids[:, :1], shifted_text_targets], dim=1)` when text targets are shifted separately per chunk, so loss spans `<EOM>` plus text without ever predicting summary slots.

### Bounded-context inference and KV caching

During autoregressive generation ([`nanochat/rlm_inference.py`](../../nanochat/rlm_inference.py)), generation retains only the current cycle's incoming latent memory and the partial text tokens within the active chunk (`< text_length`):

- **Prompt prefill and rollover**: complete `text_length`-token prompt chunks are consolidated in order via `forward_cycle(..., write_memory=True)`. When an active chunk reaches `text_length` tokens during generation, the completed chunk is consolidated into outgoing `memory`, all per-cycle state is reset, and a prefix-only `[memory][<EOM>]` prefill predicts the next chunk's first token. (In generation, the completed chunk's final-position logit is superseded at the boundary by this memory-only `<EOM>` prediction.)
- **`RLMEngine` (cached intra-chunk decode)**: [`RecurrentGPT.prefill_cycle`](../../nanochat/rlm.py) and [`RecurrentGPT.decode_token`](../../nanochat/rlm.py) maintain per-layer keys/values and the previous token's pre-smear normalized embedding (`prev_embedding`) inside a bounded `KVCache` of capacity `memory_tokens + 1 + text_length`, omitting unused summary slots during single-token decode steps (and enforcing `1 + text_length` on Cycle 0 when `memory=None`). When `chunk_tokens` reaches `text_length`, `RLMEngine` calls `forward_cycle(..., write_memory=True)`, clears both `KVCache.cache_seqlens` and `prev_embedding`, and prefills `[memory][<EOM>]` cleanly so neither raw text, previous KV entries, nor smear state ever leak across a handoff.
- **`RLMGenerator` (uncached reference)**: recomputes `[memory][<EOM>][current]` on every decode step as an explicit exact reference path.

## Deferred architectural experiments

### Additional boundary tokens: `<bom>`, `<bosum>`, `<eosum>`

`<EOM>` is implemented as the memory-only first-token readout (`eom_tokens = 1`); the remaining three delimiters are deferred.
The model wrapper already knows the memory, text, and summary regions from their tensor lengths and positions.
Explicit delimiter embeddings might help identify regions when layouts or memory budgets vary, but their value needs measurement.

Changing `K` across fixed profiles (for example `memory_tokens = 512`, `256`, or `128`) does not inherently require delimiter tokens: the cycle layout adjusts automatically to `[memory: K][<EOM>: 1][text: C][summary: K]`.
Changing `K` changes the number of latent vectors rather than the width of each vector.
A model weights-trained at one fixed `K` is not automatically reliable at another `K` without explicit variable-budget training or adaptation.

- [ ] Compare explicit delimiters against the same tensor layout without delimiters, holding text and memory budgets fixed.
- [ ] Define whether memory size is fixed per episode or can change between cycles; the latter requires separate incoming-memory and outgoing-summary lengths.
- [ ] Compare fixed `K` regimes (`128`, `256`, `512`) and mixed-budget training if runtime budget selection becomes a goal.
- [ ] Decide how delimiter positions are masked and whether any receive loss without polluting text-token accounting.
- [ ] Resolve context capacity before adding the remaining three markers: at `1023 / 512`, the steady intermediate layout already uses `2048` positions, so three extra delimiters would make it `2051`.

### Two type targets: `<M>` and `<S>`

Interpretation: a small auxiliary classification loss on incoming memory (read) positions and outgoing summary (write) positions, rather than a binary or bit-level reconstruction objective.
Status: disabled (`lambda = 0`).

One concrete formulation labels final hidden states at incoming memory positions as `<M>` and outgoing summary positions as `<S>`, optimizing `L_text + lambda * L_type` with the type loss normalized separately from the text loss.
The first cycle has no incoming memory positions, and the same latent vector changes role from a summary output to the next cycle's memory input.
Targets must be defined by the current position's role rather than discretizing latent vectors or replacing carried content with type embeddings.
Because position and layout alone can make role classification trivial without useful semantic compression, any nonzero weight must be evaluated by downstream text loss and memory-ablation metrics rather than type accuracy.

- [ ] Compare `lambda = 0` with small nonzero weights (`0.01` as a literature reference point).
- [ ] Specify read/write target positions, normalization, class balancing, and whether unused terminal summary positions participate.
- [ ] Compare two vocabulary targets against a dedicated binary classification head (which avoids tokenizer vocabulary changes and full-vocab projections on memory slots).

## How original Recurrent Memory Transformer differs

The comparison below uses the 2022 RMT paper and a pinned revision of the authors' implementation.
Our design is an RMT-inspired variant tailored to NanoChat's causal GPT backbone.

| Aspect | Original RMT | This NanoChat RLM design |
| --- | --- | --- |
| Cycle input | Previous memory at both prefix and suffix | Previous memory at prefix; fresh shared summary queries at suffix |
| Initial state | Learned memory table | Empty prefix |
| Learned inputs | Independently trainable memory rows, initialized identically in code | One permanently shared `summary_embedding` + one `<EOM>` embedding |
| Attention | Bidirectional within each memory block; causal text | Fully causal across the entire cycle |
| Memory count and boundaries | Configured count and positional slicing in code | Profile-configured `memory_tokens` (e.g., 512, 256, 128); `<EOM>` readout implemented, `<bom>`/`<bosum>`/`<eosum>` deferred |
| Truncation / gradient horizon | BPTT depth counts previous segments | Explicit per-episode cycle count (`cycles`), differentiable end-to-end across all handoffs within an episode |

The [RMT paper, Section 3](https://arxiv.org/html/2207.06881v2#S3) describes memory recurrence and attention.
The authors' code shows [memory initialization](https://github.com/booydar/LM-RMT/blob/e2895080868afc390386220f2b68a56c4a218126/pytorch/mem_transformer.py#L578-L585), [initial training state](https://github.com/booydar/LM-RMT/blob/e2895080868afc390386220f2b68a56c4a218126/pytorch/train.py#L434-L441), and [input assembly](https://github.com/booydar/LM-RMT/blob/e2895080868afc390386220f2b68a56c4a218126/pytorch/mem_transformer.py#L606-L638).

RMT also provides a precedent for auxiliary supervision: Appendix A.5 describes the Transformer-XL + RMT WikiText-103 experiment using a memory-position loss of weight `0.01` targeting one fixed new special token, rather than separate `<M>` and `<S>` classes; see the [paper appendix, PDF page 15](https://arxiv.org/pdf/2207.06881v2#page=15).
The pinned implementation's [core loss path](https://github.com/booydar/LM-RMT/blob/e2895080868afc390386220f2b68a56c4a218126/pytorch/mem_transformer.py#L706-L740) selects text positions and returns memory separately, so that path should not be confused with the paper's auxiliary-loss experiment.

- [ ] Compare fresh summary queries against reusing incoming memory at the suffix on controlled baselines.
- [ ] Independently compare shared summary queries against separate learned slots, and fully causal attention against RMT's bidirectional memory-block mask.
- [ ] Keep architectural comparisons separate from boundary-token and auxiliary-loss ablations so improvements can be attributed cleanly.

# RLM evaluation and generation

Use the dedicated RLM entry points so checkpoint loading preserves the recurrent contract, tokenizer fingerprint (`tokenizer_sha256`), and model vocabulary.
Downstream entry points (`scripts.rlm_eval`, `scripts.rlm_sample`, `scripts.rlm_chat_eval`, and `scripts.rlm_sft`) all use the unified checkpoint selector described in [Checkpoints and resume](CHECKPOINTS_AND_RESUME.md#unified-checkpoint-selector-scriptsrlm_sft-rlm_eval-rlm_chat_eval-rlm_sample), which defaults to the newest complete update across numbered checkpoints and read-only `latest.pt`.

## Memory-ablation evaluation (`scripts.rlm_eval`)

`scripts.rlm_eval` ([`scripts/rlm_eval.py`](../../scripts/rlm_eval.py)) defaults to `<run>/train/checkpoints` (`--checkpoint-dir` overrides) and compares per-cycle **shifted text-only loss** (excluding `<EOM>` readouts) on identical held-out rows under three incoming-memory conditions:

1. **Intact memory** (normal trajectory carried from cycle to cycle)
2. **Zeroed memory** (incoming memory replaced by zeros at the evaluated cycle)
3. **Shuffled memory** (incoming memory permuted across episodes at the evaluated cycle)

```bash
NANOCHAT_RUN_NAME=spark-rlm-learning-20 NANOCHAT_TRAIN_SHARDS=170 \
uv run --no-sync python -m scripts.rlm_eval \
    --step 20 --cycles 2 --batch-size 2 --batches 8 \
    --sampler contiguous_documents \
    --output training_run/spark-rlm-learning-20/evaluation.json
```

Sampler modes and statistics:

- `--sampler bos_bestfit` (default): uses the existing packed validation loader.
- `--sampler contiguous_documents`: takes one uninterrupted prefix per sufficiently long validation document (`cycles * text_length + 1` tokens, with BOS only at the start), visits validation documents once, skips short documents, drops any final partial batch, and errors if the requested `--batches` count cannot be filled.
- Each intervention replaces incoming memory on the evaluated cycle while keeping the intact trajectory for subsequent transitions. Cycle 1 receives no incoming memory and cannot measure memory usage.
- Output includes per-cycle intact/zero/shuffled losses, paired per-episode differences (`zero - intact`, `shuffled - intact`) with standard errors, and separate checkpoint-load vs. evaluation memory/timing peaks. `--output PATH` must point to a new file inside an existing directory.

## Text generation (`scripts.rlm_sample`)

`scripts.rlm_sample` ([`scripts/rlm_sample.py`](../../scripts/rlm_sample.py)) defaults to `<run>/train/checkpoints` and generates tokens while carrying only incoming latent memory and the current chunk across cycle boundaries:

```bash
NANOCHAT_RUN_NAME=spark-rlm-learning-20 NANOCHAT_TRAIN_SHARDS=170 \
uv run --no-sync python -m scripts.rlm_sample \
    --step 20 --prompt "The meaning of life is" --max-tokens 128
```

Generation architecture (see [RLM inference contract](../RLM-architecture/RLM_DESIGN.md#bounded-context-inference-and-kv-caching)):

- [`RLMGenerator`](../../nanochat/rlm_inference.py) (used by `scripts.rlm_sample` and `RecurrentGPT.generate`) recomputes `[memory][<EOM>][current]` per step as an explicit uncached reference path and consolidates outgoing memory whenever a chunk reaches `text_length` tokens.
- [`RLMEngine`](../../nanochat/rlm_inference.py) accelerates intra-chunk decoding using a bounded `KVCache` of capacity `memory_tokens + 1 + text_length` via `RecurrentGPT.prefill_cycle` and `RecurrentGPT.decode_token`, resets both `cache_seqlens` and `prev_embedding` on chunk rollover, handles `<|python_start|>...<|python_end|>` calculator tool calls (using the bounded AST evaluator in [`nanochat/engine.py`](../../nanochat/engine.py)), and stops on `<|assistant_end|>` / `<|bos|>`.

## ChatCORE evaluation for SFT checkpoints (`scripts.rlm_chat_eval`)

The [RLM evaluator](../../scripts/rlm_chat_eval.py) defaults to `<run>/sft/checkpoints` and scores `ARC-Easy`, `ARC-Challenge`, `MMLU`, `GSM8K++` and `HumanEval++`.
The [Base evaluator](../../scripts/chat_eval.py) uses the same suite.
Use `-a 'ARC-Easy|ARC-Challenge|MMLU|GSM8K|HumanEval'` for the original benchmarks with the #43 instructions, or `-a 'GSM8K|HumanEval'` for those two tasks alone.
Only a complete suite from one edition gets an aggregate score.
Report the edition alongside the score and keep the outputs in separate files.

```bash
NANOCHAT_RUN_NAME='<name>' uv run --no-sync python -m scripts.rlm_chat_eval \
    --checkpoint-dir 'training_run/<name>/sft/checkpoints' \
    --batch-size 32 \
    --output 'training_run/<name>/chatcore.json'
```

Evaluation mechanics:

- **Categorical tasks** (`ARC-Easy`, `ARC-Challenge`, `MMLU`): group prompts by complete chunk count (`len // text_length`), consolidate full prompt chunks without padding via `forward_cycle(..., write_memory=True)`, and read choice-letter logits from the final `[memory][<EOM>][remainder]` position (or `[memory][<EOM>]` when prompt length is an exact multiple of `text_length`).
- **Generative tasks** (`GSM8K++`, `HumanEval++` and their original editions) use `RLMEngine` with intra-chunk `KVCache`, calculator tool state, and recurrent `text_length` rollover. `RustBPETokenizer.render_for_completion` ([`nanochat/tokenizer.py`](../../nanochat/tokenizer.py)) defaults to `max_tokens=None` so multi-cycle prompts longer than `2,048` tokens are never silently truncated before evaluation.

### Generative prompts for Base and RLM

[`scripts.chat_eval`](../../scripts/chat_eval.py) and [`scripts.rlm_chat_eval`](../../scripts/rlm_chat_eval.py) share the [ChatCORE instructions](../../tasks/chatcore.py).
Each evaluator adds a blank line between the instruction and the original question when rendering the user message.

**HumanEval++ and HumanEval** place this instruction before the selected edition's Python prompt.

> Complete the following Python function according to its docstring. Return the complete function implementation, including its signature, in a single Python code block. Do not include explanations or usage examples.

For [HumanEval++ v2.0.0](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus/tree/v2.0.0), ChatCORE loads the 164 raw prompts and grading fields from the default `completion/test` split.
The [task adapter](../../tasks/humaneval.py) keeps the raw prompt for import extraction while the model sees only the instructed user turn.
The optional `conversation/test` view stores these same tasks as complete conversations, including the instruction and the assistant's reference implementation.
If loading that view directly, send only `row["messages"][:1]` to the model and match `task_id` to `completion/test` for grading.
Adding another instruction would duplicate the prompt, and sending both turns would reveal the answer.

**GSM8K++** uses instruction B after the question, exactly once in both validation and ChatCORE.

> Use the calculator when needed. Write the final numerical answer on a separate line as `#### <answer>`.

**Original GSM8K** uses the #43 instruction after the question.

> Solve the problem step by step. Write your final numerical answer on a separate line in the format `#### <answer>`.

HumanEval reads imports from the beginning of the unwrapped prompt and runs the selected edition's tests on the first extracted code block or the full completion if there is no block.
GSM8K still grades the number after `#### ` and leaves calculator use optional.
When comparing scores, record which prompts were used because earlier ChatCORE runs sent the original questions without these instructions.

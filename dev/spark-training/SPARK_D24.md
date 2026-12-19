# d24 training on DGX Spark

This workflow trains a fresh 1,384,122,122-parameter nanochat model on one GB10 GPU through pretraining, base evaluation, SFT, and chat evaluation.
The quality target is the repository's GPT-2 reference CORE score of 0.256525; completing training does not by itself establish that capability.
Run commands from the repository root on the merged `rlm` branch.

## Configuration

On Linux ARM64, the locked GPU environment selects PyTorch 2.14.1+cu132 and Triton 3.8.0.
The same configuration selects PyTorch 2.14.1+cu126 on Linux x86-64 for H100, using CPU-architecture markers in `pyproject.toml`.
Training uses BF16 compute, existing parameter/optimizer precision, 24 layers, width 1536, 12 heads, 2048-token context, and full-context SDPA.
The runner sets `NANOCHAT_ATTENTION_IMPL=sdpa` to bypass remote FA3 kernel discovery throughout the run; the default `auto` retains upstream detection for other workflows.
Each run owns its tokenizer; preparation trains a 32,768-token tokenizer when the new run has none and validates any complete tokenizer already supplied in that run.
The global batch is 1,048,576 tokens, the target tokens-to-scaling-parameters ratio is 8, and the production horizon is 5,568 optimizer updates, or 5,838,471,168 tokens.
Initial device batch 16 requires 32 accumulation microbatches per update.
Validation halves the device batch if necessary while preserving the global batch and context.
These BF16/full-context choices differ from the upstream FP8/sliding-window speedrun, so final capability must be measured.

`NANOCHAT_CUDA_MEMORY_LIMIT_GB=80` limits the PyTorch CUDA allocator to 80,000,000,000 bytes through shared compute initialization.
Invalid, non-positive, non-finite, and above-device-capacity values raise errors.
CPU memory and CUDA allocations outside the PyTorch allocator are additional overhead.
`NANOCHAT_MIN_SYSTEM_AVAILABLE_GB=16` stops training at an update boundary if system available memory is too low.
Memory logs report CUDA allocated/reserved/peak-reserved memory and system available memory separately, without adding RSS and CUDA usage together.
`NANOCHAT_CHECKPOINT_RESERVE_GB=100` requires space for the checkpoint plus 100 GB free before saving.
All these quantities use decimal GB.

## Run the pipeline

```bash
tmux new-session -d -s nanochat-d24 'bash runs/runspark_d24.sh all'
tmux attach -t nanochat-d24
```

Detach with Ctrl-b followed by d.
The artifact root defaults to this project's `training_run/spark-d24/`; set `NANOCHAT_RUN_NAME` for another named run or `NANOCHAT_BASE_DIR` for an explicit artifact directory.
Checkpoints, tokenizer files, console and command logs, metrics, and runtime caches stay in that run directory.
Raw ClimbMix shards, SFT task data, and CORE evaluation data are shared under the project's `datasets/`, or an explicit `NANOCHAT_DATASETS_DIR`.
The d24 run selects training shards 0 through 169 and the fixed validation shard; extra shared shards do not change its training set.
Existing data, logs, and checkpoints under `~/.cache/nanochat` are preserved in place and are not migrated or copied automatically.
The model tag is `spark-d24-bf16`, and validation uses separate tags.
The runner takes an exclusive file lock, records each command and source revision/diff/untracked source, and writes timestamped command logs and JSON memory/error results.
`status.json` identifies the current stage and its log directory.
W&B is disabled.

| Stage | Behavior |
| --- | --- |
| `prepare` | Reuse or download 170 shared training shards plus validation, train the run tokenizer if absent, preload shared SFT/evaluation data, verify Parquet metadata, and record SHA-256 checksums. |
| `validate` | Run two accumulated d24 updates, pause, resume to update four with the same horizon, inspect finite model/optimizer tensors, reload for inference, and run two accumulated SFT updates. |
| `pretrain` | Start fresh production pretraining, or explicitly resume a complete checkpoint. |
| `base-eval` | Run full CORE, 20,971,520-token BPB on each split, and standard generated samples. |
| `sft` | Fine-tune the completed base checkpoint for one epoch of the [shared recipe](../RLM-training/SFT/SFT_SETTINGS.md#training-and-validation-data) with SmolTalk Small Plus, MMLU x3, GSM8K++ x4 and HumanEval++ `conversation/train` x4. |
| `chat-eval` | Run complete ARC-Easy, ARC-Challenge, MMLU, GSM8K++ and HumanEval++ evaluations and write the final report. |
| `all` | Run the six stages in order, stopping at the first failure. |

Each stage can be run as `bash runs/runspark_d24.sh STAGE`.
After running preparation and validation separately, start the remaining stages without repeating validation:

```bash
tmux new-session -d -s nanochat-d24 'bash runs/runspark_d24.sh pretrain && bash runs/runspark_d24.sh base-eval && bash runs/runspark_d24.sh sft && bash runs/runspark_d24.sh chat-eval'
```

The validation horizon uses the full production global batch but a 32,768-token validation sample to check memory and reload behavior.
Peak CUDA reserved memory must be at most 72 GB through base training, resume, inference, and SFT.
On validation OOM or excess peak memory, retry in a fresh process at device batches 8, 4, 2, and 1.
Other failures stop immediately.
If no batch passes, the workflow stops without changing the model, context, or token budget.
`validated.json` records the selected batch and projected checkpoint storage.

## Progress and recovery

Production pretraining evaluates validation BPB and saves checkpoints every 100 updates and at completion.
Its logged step line uses the upstream zero-based index; checkpoint steps count completed optimizer updates.
Full CORE runs after pretraining, and full chat evaluation runs after the final SFT checkpoint is saved.
SFT evaluates BPB every 100 updates and at completion.
Fresh runs use the shared [Plus training mixture](../RLM-training/SFT/SFT_SETTINGS.md) and [Plus ChatCORE tasks](../RLM-training/EVALUATION_AND_GENERATION.md#generative-prompts-for-base-and-rlm).
The historical results below used the original datasets.
Training aborts on non-finite loss before applying the update, or when the configured system-memory threshold fails.
There is no automatic production restart loop or automatic extension of the training horizon.

SFT `--num-iterations=N` now means exactly N optimizer updates, regardless of accumulation.
Prefetched batches do not count toward completed progress.
With the default `-1`, SFT finishes the accumulation group that crosses one dataset-consumption epoch, including excluded conversations in consumption accounting.
The overrun is bounded by one optimizer batch of consumption; best-fit buffering means this is not an exact once-only traversal of every conversation.
The learning-rate schedule uses progress before the current update and is bounded in [0, 1].

Checkpoint tensors are written to temporary files and renamed, with metadata published last after all ranks finish their tensor files.
Automatic selection requires published metadata and the required tensor files; the d24 runner additionally requires the optimizer checkpoint and passes explicit steps to every load.
An interrupted save does not publish its step.
The runner retains every checkpoint during training, and validation verifies their projected disk footprint plus the free-space reserve.
The October 8, 2026 cleanup retained d24 base checkpoints 5500 and 5568 and final SFT checkpoint 574.
Across the Spark experiments it reclaimed 573.15 GB from 68 checkpoint sets.
The manifest, archived metadata, and verification receipts are under `~/.cache/nanochat/checkpoint-cleanup-20261008T143350Z/`.

To resume an interrupted pretraining run, substitute a retained complete checkpoint step:

```bash
bash runs/runspark_d24.sh pretrain --resume-from-step=5500
```

Resume loads the selected complete checkpoint without requiring source, dependency, or saved-configuration fingerprints to match.
Model, optimizer, and training-loop state are restored; data position retains upstream approximate row-group resumption, so interrupted training is not claimed to be bit-for-bit identical.
Fresh production invocations refuse an existing production marker or checkpoint directory.
If a run fails before any complete checkpoint, preserve its artifact directory and use a new root for a fresh run.
Interrupted SFT restarts from the final base checkpoint; preserve any existing SFT output before restarting that stage.
After resuming pretraining, run `base-eval`, `sft`, and `chat-eval` sequentially.

## Results and checks

`base-results.json` records full CORE and whether it exceeds 0.256525.
`chat-results.json` records the complete per-task chat results.
Chat evaluation uses temperature 0, one sample, and 512 maximum new tokens, starting categorical tasks at batch 8 and reducing batch on OOM without reducing task coverage.
`report.json` records operational completion, capability outcome, task scores, checkpoint paths, and the interactive chat command.
A score below the target is reported explicitly; SFT and chat evaluation still complete.

```bash
NANOCHAT_RUN_NAME=spark-d24 \
NANOCHAT_CUDA_MEMORY_LIMIT_GB=80 \
NANOCHAT_ATTENTION_IMPL=sdpa \
uv run --no-sync python -m scripts.chat_cli --device-type=cuda --model-tag=spark-d24-bf16
```

Run the repository checks before production:

```bash
OMP_NUM_THREADS=1 uv run --no-sync python -m pytest -q
uv lock --check
bash -n runs/runspark_d24.sh runs/runspark.sh
git diff --check
```

## Completed d24 run

The `spark-d24-bf16` run finished chat evaluation on November 17, 2026.
Its final scores and checkpoint paths are in `~/.cache/nanochat/spark-d24/report.json`.

| Measurement | Result |
| --- | --- |
| Base checkpoint | Step 5,568 after 5,838,471,168 training tokens, validation BPB 0.690965 |
| SFT checkpoint | Step 574, validation BPB 0.271158 |
| Full base CORE | 0.253972, below the GPT-2 target of 0.256525 |
| ARC-Easy | 64.18% |
| ARC-Challenge | 48.12% |
| MMLU | 37.09% |
| GSM8K | 12.28% |
| HumanEval | 2.44% (4 of 164) |
| ChatCORE (centered) | 0.2278 |

The base and SFT validation BPB values measure different datasets.
This run used the original GSM8K and HumanEval questions without the [explicit ChatCORE instructions](../RLM-training/EVALUATION_AND_GENERATION.md#generative-prompts-for-base-and-rlm).
For a comparison with the recurrent model, see the [ARC-Easy and HumanEval answer analysis](../RLM-training/SFT/spark/ARC_EASY_HUMANEVAL_ANALYSIS.md).

## Local validation on September 5, 2026

The d24 GPU validation completed two updates, saved, resumed to update four, verified finite model/optimizer tensors and restored optimizer counters/learning rates, and reloaded for inference.
The SFT validation completed exactly two optimizer updates with 32 microbatches per update and finite losses.
Batch 16 passed with peak reserved CUDA memory of 63.145 GB, below the 72 GB acceptance threshold.
Steady validation updates took 175–180 seconds while another GPU workload was active.
Each base checkpoint occupied approximately 9.968 GB, giving a projected 568.150 GB for production checkpoints.
Validation artifacts and command metrics are under `~/.cache/nanochat/spark-d24/logs/20260905-215904-429689`.

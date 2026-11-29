# RLM pretraining on 1, 2, or 4 H100 GPUs

The launcher prepares the environment and dataset, selects a fitting batch size and attention backend, then starts training.
Each launch requires `--num-gpus` and `--model-profile`.
Fresh runs also require a seed bundle and `--total-batch-token-size`, the number of real-text targets per optimizer update across all GPUs.
The [training settings reference](../RLM_TRAINING_SETTINGS.md#h100-launcher-options-and-fixed-recipe) lists the fixed recipe and launcher options.

## Validation

The model card records three completed pretraining runs of 5,574 updates each on a single H100 NVL. [Model card and run artifacts](https://huggingface.co/rlm-exps/nanochat-rlm)
CPU tests using Gloo exercised optimizer-state repartitioning across one, two, and four workers and checkpoint resume after changing the worker count. [Distributed training tests](../../tests/test_rlm_distributed_training.py)
A single GB10 CUDA smoke run exercised asynchronous checkpoint publication and pinned staging.
Validation on two or four physical H100s remains open for NCCL execution, capacity, throughput, and checkpoint resume across GPU counts.

## Requirements

- Linux x86-64 with at least the requested 1, 2, or 4 unpartitioned H100 GPUs visible on one host, including H100 80 GB and H100 NVL 94 GB.
- A working NVIDIA driver compatible with the locked PyTorch 2.14.1 CUDA 12.6 build.
- At least 32 GB of available host RAM before launch.
- Approximately 160 GB of free disk space for a new run, plus space for the supplied bundle and Python environment.
- Git, Git LFS, `uv`, and Python 3.10 or newer available as `python3`.
- Internet access for dependencies, the supplied files, and the dataset.

Each selected GPU must have at least 75 GB (75 × 10^9 bytes) of total GPU memory; there is no upper memory limit.
The allocator budget uses the least free memory among the selected GPUs.
Capacity probes also measure host memory with local checkpoint staging and the coordinator's complete optimizer snapshot resident, so multi-GPU runs can require more than the minimum host RAM.
Use a persistent terminal session or your normal job scheduler so disconnecting SSH does not terminate training.
The launcher checks the GPU, available memory, and disk space before training; it does not install or upgrade the NVIDIA driver.

## Start pretraining

Initialize Git LFS, clone the branch, download the supplied files, and run the launcher from the repository root:

```bash
git lfs install
git clone --branch rlm https://github.com/ifsheldon/nanochat.git
cd nanochat
git lfs pull
bash runs/runh100_rlm.sh \
    --num-gpus 1 \
    --model-profile model_profiles/rlm-d24-c1023-m512.jsonc \
    --total-batch-token-size 1047552 \
    --assets assets/h100-seed \
    --run-name pretrain-1
```

For an existing checkout, run `git lfs install`, `git fetch origin`, `git switch rlm`, `git pull --ff-only`, and `git lfs pull` before launching.
The launcher uses the first requested number of visible GPUs.
Set `CUDA_VISIBLE_DEVICES` to select physical device indices or GPU UUIDs.

```bash
CUDA_VISIBLE_DEVICES=2,3 bash runs/runh100_rlm.sh \
    --num-gpus 2 --model-profile model_profiles/rlm-d24-c1023-m512.jsonc \
    --total-batch-token-size 1047552 \
    --assets assets/h100-seed --run-name pretrain-2gpu
```

Run the script directly, outside `torchrun` or another distributed worker environment.
It starts one worker per GPU on multi-GPU launches and keeps each complete recurrent episode on its assigned worker.
The launcher installs the locked Python environment, verifies the seed bundle, and installs its tokenizer.
Dataset preparation runs once, downloading any missing shards and verifying all 170 training shards and the validation shard, approximately 15.7 GB total.

The default locations are:

| Contents | Location |
| --- | --- |
| Run outputs, tokenizer, and caches | `training_run/pretrain-1/` |
| Shared dataset | `datasets/` |

Choose a new `--run-name` for each fresh run.
Use `--output-dir /path/to/run` or `--datasets-dir /path/to/datasets` if those files need to live on another disk.
Explicit cache-directory environment settings remain honored.
Use `bash runs/runh100_rlm.sh --help` for the available options.

Fresh H100 runs require an initialization bundle with a 32,768 × 1,536 embedding table and its matching tokenizer.
For the smaller text and memory profile, substitute `--model-profile model_profiles/rlm-d24-c511-m128.jsonc --total-batch-token-size 1046528` and choose a new run name.
The [model profile guide](../../model_profiles/README.md) defines the architecture fields.

## Automatic capacity selection

The launcher tries the following recipes in order with PyTorch SDPA, using one complete optimizer update for each capacity probe.
The accumulation counts below apply to the reference d24 profile's 1023 text tokens with `--total-batch-token-size 1047552`:

| Priority | Batch per GPU | Accumulation with 1 / 2 / 4 GPUs | Input embedding during probe | Selected training recipe |
| --- | --- | --- | --- | --- |
| 1 | 32 | 8 / 4 / 2 | Trainable | Batch 32; frozen for updates 1–5016, trainable for 5017–5574 |
| 2 | 32 | 8 / 4 / 2 | Frozen | Batch 32; input embedding frozen for all 5574 updates |
| 3 | 16 | 16 / 8 / 4 | Trainable | Batch 16; frozen for updates 1–5016, trainable for 5017–5574 |

After selecting a recipe, the launcher benchmarks attention and starts production from the seed bundle with a 5,574-update horizon.
A fresh budget must be divisible by `32 * 4 * text_length * num_gpus` for the first recipe.
The [worked four-cycle budgets](../RLM_TRAINING_SETTINGS.md#worked-four-cycle-budgets) give the episode counts, predictions, and accumulation for each example profile.

Only a CUDA out-of-memory result advances to the next recipe.
Other failures stop the launcher for diagnosis.
If all three recipes run out of memory, it prints a warning and exits without starting training.

## Automatic attention selection

For the selected recipe, the launcher benchmarks PyTorch SDPA and the Hugging Face FlashAttention 3 kernel in separate subprocesses using the same data and training settings.
Scheduled-freeze recipes benchmark the more demanding trainable phase, and the permanently frozen recipe keeps the embedding frozen.
After at most five warmup updates, each backend is timed for one compilation-free update with optimizer state and checkpoint staging resident.
The launcher compares the slowest worker's update duration and writes both results and the selected backend to `selected-recipe.json`.
A faster successful FA3 probe selects FA3, and a tie or failed FA3 probe selects SDPA.
A failed SDPA probe stops the launch.

## Monitor the run

`OUTPUT` below means the selected run directory, normally `training_run/pretrain-1`.

| File or directory | What to check |
| --- | --- |
| `OUTPUT/logs/TIMESTAMP/` | Dataset preparation, capacity probe, attention probe, and training logs |
| `OUTPUT/selected-recipe.json` | Schema 4: original GPU count, global text-token budget, per-worker accumulation, selected recipe, attention measurements, and training arguments |
| `OUTPUT/model-profile.jsonc` | Original profile used for fresh-launch probes and training |
| `OUTPUT/logs/TIMESTAMP/invocation.json` | Actual GPU count, global text-token budget, and accumulation for the current launch or resume |
| `OUTPUT/probes/` | Capacity probe results and any failures |
| `OUTPUT/probes/attention-sdpa/`, `OUTPUT/probes/attention-fa3/` | Attention measurements and failures when a result could be written |
| `OUTPUT/train/attempts/` | Training measurements and attempt records |
| `OUTPUT/train/result.json` | Latest completed attempt or failure |
| `OUTPUT/train/checkpoints/` | Published training checkpoints |
| `OUTPUT/train/checkpoints/model-profile.jsonc` | Original model profile copied once alongside checkpoints; pass this path explicitly when resuming |

Confirm production reaches update 2 and publishes both `latest.pt` and a numbered checkpoint before leaving it unattended.
The capacity probe checks one update; continue watching for later memory, driver, or storage failures.

The coordinator attempts to publish `latest.pt` after every optimizer update.
Ordinary save failures warn and retry on later updates, so the durable checkpoint can lag training.
The coordinator gathers CPU-staged worker optimizer states into a single portable checkpoint.
All workers wait for the pending save before the next optimizer update can mutate the parameters.
Loss averages across workers, CUDA memory reports the largest per-worker value, and throughput uses the global text batch and slowest-worker duration.

The launcher requests numbered checkpoints at update 2, every 10 updates, and the final update, retaining the four newest.
Both freeze policies require a separate `pretrain-90pct.pt` at update 5016.
Publication must finish before update 5017, when the scheduled policy unfreezes the embedding.

## Resume after interruption

When the run has a complete `latest.pt`, resume it with:

```bash
bash runs/runh100_rlm.sh \
    --num-gpus 4 --resume --run-name pretrain-1 \
    --model-profile training_run/pretrain-1/train/checkpoints/model-profile.jsonc
```

For an explicit `--output-dir`, use the original run directory.
The launcher restores the saved recipe, attention backend, text budget, and dataset directory.
An explicit `--total-batch-token-size` must match the saved value, and `--datasets-dir` can point to another copy of the data.
Resume skips downloads, probes, and initialization, so omit `--assets`.

The example resumes the one-GPU run on four GPUs.
The saved budget must divide evenly by `num_gpus * device_batch_size * 4 * text_length` at the requested GPU count.
The trainer restores the model and repartitions optimizer state across the selected workers.
At the original count, each worker restores its own loader cursor and RNG state.
At a different count, workers repartition data from the earliest saved row-group cursor and reuse saved RNG states deterministically, so continuation preserves the global batch but may change example order.

Pass the saved checkpoint profile shown above, or a source profile with the same seven field values.
If the checkpoint predates saved profiles, supply a matching profile and the trainer will copy it on the next save.
Resume requires matching architecture fields in the checkpoint's saved `model_config` (even when `model-profile.jsonc` is absent) and an exact `tokenizer_sha256` match; it does not require identical source files, identical execution settings (such as `--activation-checkpointing`), a matching saved command line, or matching dataset hashes.
Checkpoint state is loaded normally, so architecture, exact tokenizer digest, model tensors, and optimizer state must match the selected model.

If preparation or a probe failed, or production stopped before publishing a checkpoint, inspect the logs and structured results, fix the cause, and start with a new run name.
Retain the failed run's files for diagnosis.
For help on the H100 machine, provide the selected recipe when available, the latest log directory, and the relevant probe or training result.

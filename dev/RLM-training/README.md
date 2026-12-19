# RLM training documentation

All training, data-packing, checkpointing, evaluation, and host-specific documentation for Recurrent Latent Memory (RLM) lives under this directory.
For the pure model architecture, cycle layout, `<EOM>` readout, and RMT comparison, see [RLM architecture design](../RLM-architecture/RLM_DESIGN.md) and [JSONC model profiles](../../model_profiles/README.md).

## Directory map

### Shared references
- [Checkpoints, durability, and resume](CHECKPOINTS_AND_RESUME.md): saved `model-profile.jsonc` copies, rolling `latest.pt`, pinned CPU staging, numbered retention, 90% milestone preservation, final-step durability & terminal repair, unified checkpoint selector, and resume contracts.
- [Evaluation and generation](EVALUATION_AND_GENERATION.md): memory-ablation evaluation (`scripts.rlm_eval`), generation (`scripts.rlm_sample`), and `ChatCORE` SFT evaluation (`scripts.rlm_chat_eval`).

### Pretraining (`pretrain/`)
- [Pretraining settings and worked budgets](pretrain/PRETRAIN_SETTINGS.md): global text-token budget formula, worked four-cycle budgets (including `c1023-m512`, `c511-m128`, and `c511-m256`), 2K NanoChat comparison, `scripts.rlm_train` options, LR/weight-decay scaling, embedding initialization & freezing, embedding export, and operator profiling.
- [Long documents in pretraining](pretrain/LONG_DOCUMENTS.md): BOS best-fit packing, buffer clogging on documents longer than one episode, and the `crop_long_documents=True` decision.
- [Document-length and memory-boundary analysis](pretrain/DOCUMENT_BOUNDARIES.md): 170-shard ClimbMix census and packed-episode crossing/spill measurements.
- [H100 pretraining (`pretrain/h100/`)](pretrain/h100/H100_RLM.md): 1, 2, or 4 H100 launcher (`runs/runh100_rlm.sh` / `scripts.h100_rlm`), fixed recipe, ordered capacity probes, FA3/SDPA selection, monitoring, and multi-GPU resume.
- [DGX Spark pretraining (`pretrain/spark/`)](pretrain/spark/SPARK_RLM.md): Spark setup, storage overrides, cycle-count batch accounting, memory probes, training/resume examples, and [dated Spark pretraining experiments](pretrain/spark/SPARK_EXPERIMENTS.md).

### Supervised fine-tuning (`SFT/`)
- [Recurrent SFT settings](SFT/SFT_SETTINGS.md): `scripts.rlm_sft` CLI options, single-pass epoch planning with uniform full-budget interleaving, loss weightings (`global-token`, `group-token`, `microbatch`), numerical checks, and logged metrics.
- [Long conversations in SFT](SFT/LONG_CONVERSATIONS.md): mixture composition, original buffer clogging, cycle-length coverage (`4/12/24`), and the single-pass uniform-interleaving planner vs. historical streaming replay.
- [SFT loss weighting](SFT/LOSS_WEIGHTING.md): November 16 structural target analysis, November 29 empirical follow-up (`microbatch` spikes vs. `group-token` and `global-token`), and current recommendations.
- [SFT code audit and instability analysis](SFT/SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md): causal trace of the November 23 runs (`pretrain-1023-c4` and `pretrain-c511-m128`), warm-started AdamW derivation, and resolution status of all audited bugs and safeguard gaps.
- [Plus data preflight](SFT/SFT_SETTINGS.md#plus-data-preflight) for the five SFT runs in [#49](https://github.com/ifsheldon/nanochat/issues/49), with the [Base run](https://github.com/ifsheldon/nanochat/issues/49#issuecomment-7849804592) and [RLM comparison matrix](https://github.com/ifsheldon/nanochat/issues/49#issuecomment-7849805333).
- [SFT experiments TODO](SFT/EXPERIMENTS_TODO.md) records controlled smoke tests, full-epoch ablations and the shared measurement protocol.
- [H100 SFT (`SFT/h100/`)](SFT/h100/H100_SFT.md): single-process H100 SFT usage and recorded `pretrain-2`, `pretrain-1023-c4`, and `pretrain-c511-m128` H100 baselines.
- [DGX Spark SFT (`SFT/spark/`)](SFT/spark/SPARK_SFT.md): GB10 mixed-episode speed/memory benchmarks and Spark SFT notes, plus [side-by-side `ARC-Easy` and `HumanEval` failure analysis](SFT/spark/ARC_EASY_HUMANEVAL_ANALYSIS.md).

## Shared training model concepts

- **Episodes, chunks, and cycles**: An episode is one data-loader row of `cycles * text_length` text tokens processed across `cycles` sequential Transformer calls. Latent memory starts empty, flows differentiably across every cycle inside the episode, and resets between episodes and accumulation steps. See [RLM terminology](../RLM-architecture/RLM_DESIGN.md#terminology).
- **Separate token accounting**: Supervised text targets, additional `<EOM>` readouts, and internal Transformer positions (`[memory][<EOM>][text][summary]`) are counted separately so memory and summary slots never inflate data budgets, LR schedules, or reported text throughput.
- **Loader buffer lifetime**: The pretraining loader returns views into reusable buffers. Keep those indices stable until the entire episode's backward pass completes; fetching another episode early can overwrite tensors saved for embedding backward.
- **Optimizer groups for RLM parameters**: `summary_embedding` and `eom_embedding` belong to an AdamW parameter group (`betas=(0.8, 0.995)`) using `embedding_lr * (n_embd / 768)^(-1/2)`, while Transformer matrices use Muon and `transformer.wte` / `value_embeds` / `lm_head` / residual scalars keep their NanoChat optimizer groups.

## Runtime environment and storage

Both `scripts.rlm_train` and `scripts.rlm_sft` configure the environment defaults below when the caller has not already set them.
`scripts.rlm_eval`, `scripts.rlm_chat_eval`, `scripts.rlm_sample`, and `scripts.rlm_profile` also call `configure_runtime_paths()` to resolve run directories and caches consistently.
All memory and disk limits use decimal GB (`1 GB = 1,000,000,000 bytes`) and must be finite and positive.

| Environment variable | Direct trainer / SFT default | H100 pretraining launcher behavior and meaning |
| --- | --- | --- |
| `NANOCHAT_RUN_NAME` | `pretrain-1` | Selects `training_run/<name>/` unless overridden by `--run-name` or `--output-dir` |
| `NANOCHAT_BASE_DIR` | Repository `training_run/<name>/` | H100 sets its selected output root; tokenizer lives under `<run>/tokenizer` |
| `NANOCHAT_DATASETS_DIR` | Repository `datasets/` | H100 sets the selected shared dataset directory separately from run outputs |
| `NANOCHAT_TRAIN_SHARDS` | Unset (use discovered shards) | H100 sets `170`; explicit `1`–`6542` selects the first N training shards plus validation shard `06542` |
| `NANOCHAT_DTYPE` | `bfloat16` on CUDA, `float32` on CPU | H100 sets `bfloat16`; RLM accepts BF16 and FP32, not FP16 |
| `NANOCHAT_ATTENTION_IMPL` | `sdpa` | Direct values: `sdpa`, `fa3`, `auto`; H100 probes SDPA vs. FA3 and stores/restores its selection |
| `NANOCHAT_CUDA_MEMORY_LIMIT_GB` | `80` | CUDA allocator ceiling, not total process memory; H100 sets `min(free, total) - 2 GB` across selected GPUs |
| `NANOCHAT_MIN_SYSTEM_AVAILABLE_GB` | `16` | Minimum available host/shared memory during execution; H100 sets `12` after requiring `32 GB` available pre-launch |
| `NANOCHAT_CHECKPOINT_RESERVE_GB` | `100` | Free disk reserve required beyond staged checkpoint size; H100 also verifies setup/storage before launch |
| `PYTORCH_ALLOC_CONF` | `expandable_segments:True` | H100 sets the same CUDA allocator configuration |
| `OMP_NUM_THREADS` | `1` | H100 sets `1`; CPU thread count |
| `CUDA_VISIBLE_DEVICES` | Inherited | Limits visible GPUs and their order; H100 selects the first requested count |
| `PYTHONUNBUFFERED` | Inherited | H100 sets `1` for unbuffered log output |
| `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT` | Set by distributed launcher | Worker identity and rendezvous; `scripts.h100_rlm` launches workers via `torch.distributed.run`; `scripts.rlm_sft` requires `WORLD_SIZE=1` |

Library caches (`UV_CACHE_DIR`, `TORCH_HOME`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, `CUDA_CACHE_PATH`, `HF_HUB_CACHE`, `HF_XET_CACHE`, `TIKTOKEN_CACHE_DIR`) default beneath `<run>/cache/`, and `WANDB_DIR` / `WANDB_CACHE_DIR` / `WANDB_DATA_DIR` default beneath `<run>/` (without enabling W&B).
Explicit environment overrides remain honored. See [Project storage](../PROJECT_STORAGE.md) for directory layouts and path rules.

## Development checks

Run the RLM, SFT, checkpoint, distributed, H100, and profile regression suites plus repository hygiene checks before committing changes:

```bash
CUDA_VISIBLE_DEVICES='' NANOCHAT_DTYPE=float32 NANOCHAT_ATTENTION_IMPL=sdpa OMP_NUM_THREADS=1 \
uv run --no-sync python -m pytest tests/test_rlm*.py tests/test_h100*.py tests/test_sft*.py tests/test_model_profile.py -q

uv lock --check
git diff --check
```

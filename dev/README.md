# Development documentation

RLM architecture and training documentation are separated under `RLM-architecture/` and `RLM-training/`.
Base NanoChat DGX Spark guides live under `spark-training/`.
Run commands from the repository root unless a guide says otherwise.

## RLM architecture

- [Terminology, model design, inference contract, and RMT comparison](RLM-architecture/RLM_DESIGN.md)
- [Local `recurrent-latent-memory` proposal repository](RLM-architecture/recurrent-latent-memory/README.md) ([GitHub repository](https://github.com/ifsheldon/recurrent-latent-memory) and [interactive memory-cycle illustration](https://recurrent-latent-memory.reify.ing))

## RLM training

### Shared references
- [RLM training overview, shared concepts, runtime environment, and checks](RLM-training/README.md)
- [Checkpoints, durability, 90% milestones, and resume contracts](RLM-training/CHECKPOINTS_AND_RESUME.md)
- [Evaluation and generation (`rlm_eval`, `rlm_sample`, `rlm_chat_eval`)](RLM-training/EVALUATION_AND_GENERATION.md)

### Pretraining
- [Pretraining settings, worked 4-cycle budgets, CLI options, and operator profiling](RLM-training/pretrain/PRETRAIN_SETTINGS.md)
- [Long documents in pretraining: BOS best-fit buffer clogging and `crop_long_documents`](RLM-training/pretrain/LONG_DOCUMENTS.md)
- [Pretraining document lengths and memory boundaries](RLM-training/pretrain/DOCUMENT_BOUNDARIES.md)
- [H100 pretraining on 1, 2, or 4 GPUs](RLM-training/pretrain/h100/H100_RLM.md)
- [DGX Spark RLM pretraining guide](RLM-training/pretrain/spark/SPARK_RLM.md) and [dated Spark pretraining experiments](RLM-training/pretrain/spark/SPARK_EXPERIMENTS.md)

### Supervised fine-tuning (SFT)
- [SFT data plan for math and Python completion](SFT_DATA_PLAN.md) and [SmolTalk revision principles for GSM8K-related conversations](SMOLTALK_GSM8K_REVISION_PRINCIPLES.md)
- [Verify the first SmolTalk Python review](../.devcontainer/README.md#verify-the-first-smoltalk-python-review) in the original review workspace.
  The local notes in `dev/` include `SMOLTALK_PYTHON_REVISION_PRINCIPLES.md`, `SMOLTALK_PYTHON_PENDING.md` and `SMOLTALK_PYTHON_HANDOFF.md`.
- [SFT settings, CLI options, single-pass uniform interleaving, and logged metrics](RLM-training/SFT/SFT_SETTINGS.md)
- [Long conversations in SFT: mixture census, `4/12/24` mixing, and uniform epoch planning](RLM-training/SFT/LONG_CONVERSATIONS.md)
- [SFT loss weighting: `global-token`, `group-token`, `microbatch`, and Nov 29 follow-up](RLM-training/SFT/LOSS_WEIGHTING.md)
- [SFT code audit and instability analysis](RLM-training/SFT/SFT_AUDIT_AND_INSTABILITY_ANALYSIS.md)
- [SFT experiments TODO and measurement protocol](RLM-training/SFT/EXPERIMENTS_TODO.md)
- [H100 SFT usage and completed baselines](RLM-training/SFT/h100/H100_SFT.md)
- [DGX Spark SFT speed/memory benchmarks](RLM-training/SFT/spark/SPARK_SFT.md) and [`ARC-Easy` & `HumanEval` answer analysis](RLM-training/SFT/spark/ARC_EASY_HUMANEVAL_ANALYSIS.md)

## Base NanoChat on DGX Spark

- [Six-layer demo and smoke tests](spark-training/SPARK.md)
- [D24 training and final evaluation results](spark-training/SPARK_D24.md)
- [D24 loop retrofit experiments on SFT step 574](spark-training/LOOP_RETROFIT.md)

## Meeting notes

- [December 18, 2026 · SFT data and evaluation](meeting-notes/2026-12-18.md)
- [November 17, 2026 · Baselines, context length and training plans](meeting-notes/2026-11-17.md)

## Shared references

- [Fedora Dev Container for inspecting training data](../.devcontainer/README.md)
- [SmolTalk Small Plus v2.0.0](https://huggingface.co/datasets/mapleL/SmolTalkSmallPlus/tree/v2.0.0), [training recipe](RLM-training/SFT/SFT_SETTINGS.md#training-and-validation-data), and [math revision principles](SMOLTALK_GSM8K_REVISION_PRINCIPLES.md)
- [RLM model profiles: bundled profiles, seven-field spec, and validation](../model_profiles/README.md)
- [Plot NanoChat and RLM training curves](../.agents/skills/plot-nanochat-training/SKILL.md), a project-local skill with optional original NanoChat comparisons.
- [Project storage](PROJECT_STORAGE.md)
- [HumanEval++ v2.0.0](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus/tree/v2.0.0), [training and evaluation splits](HUMANEVAL_PLUS_PLUS.md#公开版本), [decisions for all 164 tasks](HUMANEVAL_PLUS_PLUS_OVERREVISION.md), and [first-pass findings and version comparisons](HUMANEVAL_PLUS_PLUS_REVIEW.md)
- [GSM8K++ on Hugging Face](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus) and [eight recurring issues with worked examples](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/blob/main/ISSUE_TYPES.md)
- [GSM8K++ revision principles](GSM8K_PLUS_PLUS_PRINCIPLES.md) and [English translation](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/blob/main/REVISION_PRINCIPLES.md)
- [GSM8K++ release, examples, and per-question changes](GSM8K_PLUS_PLUS.md) and [v1.1.0 training instructions](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/tree/v1.1.0/instructions)

## Upstream nanochat

- [Development log](upstream/LOG.md) and [GPT-2 speedrun leaderboard](upstream/LEADERBOARD.md)
- [GPT-3 CORE score estimates](upstream/estimate_gpt3_core.ipynb) and [scaling analysis](upstream/scaling_analysis.ipynb)
- [Pretraining data preparation script](upstream/repackage_data_reference.py)
- [Nanochat logo](upstream/nanochat.png) and [January 2026 scaling laws plot](upstream/scaling_laws_jan26.png)

"""Shared Plus data recipe for Base and recurrent supervised fine-tuning."""

from tasks import gsm8k, humaneval, mmlu, smoltalk
from tasks.common import TaskMixture
from tasks.releases import GSM8K_PLUS, HUMANEVAL_PLUS, MMLU_RELEASE, SMOLTALK_PLUS


PYTHON_COMPLETION_REPEATS = 4


def training_revisions(mmlu_epochs: int, gsm8k_epochs: int) -> dict[str, str]:
    sources = [SMOLTALK_PLUS, HUMANEVAL_PLUS]
    if mmlu_epochs:
        sources.append(MMLU_RELEASE)
    if gsm8k_epochs:
        sources.append(GSM8K_PLUS)
    return {source.repo: source.revision for source in sources}


def build_sft_datasets(mmlu_epochs: int, gsm8k_epochs: int, *, validate: bool):
    """Mix training conversations and keep all HumanEval benchmark tasks out of SFT."""
    tasks = [smoltalk.SmolTalk(split="train", plus=True)]
    if mmlu_epochs:
        auxiliary = mmlu.MMLU(subset="all", split="auxiliary_train", pinned=True)
        tasks.extend([auxiliary] * mmlu_epochs)
    if gsm8k_epochs:
        # Each prompt variant is already one exposure of every source question.
        tasks.append(gsm8k.GSM8K(subset="main", split="train", plus=True, epochs=gsm8k_epochs))
    tasks.extend([humaneval.PythonCompletion()] * PYTHON_COMPLETION_REPEATS)
    validation = None
    if validate:
        validation = TaskMixture([
            smoltalk.SmolTalk(split="test", plus=True),
            mmlu.MMLU(subset="all", split="test", pinned=True, stop=5200),
            gsm8k.GSM8K(subset="main", split="test", plus=True, stop=420),
        ])
    return TaskMixture(tasks), validation

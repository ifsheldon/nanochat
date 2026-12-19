"""Shared benchmark selection, scoring and model-facing instructions."""

CATEGORICAL_TASKS = ("ARC-Easy", "ARC-Challenge", "MMLU")
PLUS_TASKS = (*CATEGORICAL_TASKS, "GSM8K++", "HumanEval++")
ORIGINAL_TASKS = (*CATEGORICAL_TASKS, "GSM8K", "HumanEval")
BASELINE_ACCURACIES = {
    name: 0.25 if name in CATEGORICAL_TASKS else 0.0 for name in (*PLUS_TASKS, *ORIGINAL_TASKS)
}


def build_task(name: str, *, pinned_mmlu: bool = True):
    from tasks.arc import ARC
    from tasks.gsm8k import GSM8K
    from tasks.humaneval import HumanEval
    from tasks.mmlu import MMLU

    if name in ("GSM8K++", "GSM8K"):
        return GSM8K(subset="main", split="test", plus=name == "GSM8K++")
    if name in ("HumanEval++", "HumanEval"):
        return HumanEval(plus=name == "HumanEval++")
    if name == "MMLU":
        return MMLU(subset="all", split="test", pinned=pinned_mmlu)
    if name in ("ARC-Easy", "ARC-Challenge"):
        return ARC(subset=name, split="test")
    raise ValueError(f"Unknown ChatCORE task: {name}")


def compute_chatcore(results: dict[str, float]) -> float | None:
    """Do not mix benchmark editions or count both editions in one score."""
    for suite in (PLUS_TASKS, ORIGINAL_TASKS):
        if results.keys() == set(suite):
            return sum(
                (results[name] - BASELINE_ACCURACIES[name]) / (1 - BASELINE_ACCURACIES[name])
                for name in suite
            ) / len(suite)
    return None


def generative_eval_prompt(task, conversation):
    """Add instructions to the original benchmarks. Plus prompts are already complete."""
    from tasks.gsm8k import GSM8K
    from tasks.humaneval import HumanEval

    user, *rest = conversation["messages"]
    question = user["content"]
    if isinstance(task, HumanEval) and not task.plus:
        prompt = (
            "Complete the following Python function according to its docstring. "
            "Return the complete function implementation, including its signature, "
            "in a single Python code block. Do not include explanations or usage examples."
            f"\n\n{question}"
        )
    elif isinstance(task, GSM8K) and not task.plus:
        prompt = (
            f"{question}\n\n"
            "Solve the problem step by step. Write your final numerical answer "
            "on a separate line in the format #### <answer>."
        )
    else:
        return conversation
    return {**conversation, "messages": [{**user, "content": prompt}, *rest]}

"""Model-facing instructions for the generative ChatCORE tasks."""

from tasks.gsm8k import GSM8K
from tasks.humaneval import HumanEval


def generative_eval_prompt(task, conversation):
    """Preserve the original example for grading, including HumanEval's leading imports."""
    user, *rest = conversation["messages"]
    question = user["content"]
    if isinstance(task, HumanEval):
        prompt = (
            "Complete the following Python function according to its docstring. "
            "Return the complete function implementation, including its signature, "
            "in a single Python code block. Do not include explanations or usage examples."
            f"\n\n{question}"
        )
    elif isinstance(task, GSM8K):
        prompt = (
            f"{question}\n\n"
            "Solve the problem step by step. Write your final numerical answer "
            "on a separate line in the format #### <answer>."
        )
    else:
        return conversation
    return {**conversation, "messages": [{**user, "content": prompt}, *rest]}

"""Python completion training conversations and held-out HumanEval benchmarks."""

import re
from nanochat.execution import execute_code
from tasks.common import Task, load_hub_dataset
from tasks.releases import HUMANEVAL_PLUS

def extract_imports(prompt):
    """Extract import statements from the beginning of a code block."""
    imports = []
    for line in prompt.split('\n'):
        stripped = line.strip()
        if stripped.startswith('import ') or stripped.startswith('from '):
            imports.append(stripped)
        elif stripped and not stripped.startswith('#'):
            # Stop at first non-import, non-comment line
            break
    return '\n'.join(imports)

def extract_program(completion):
    """
    Extract Python code from LLM completion.

    Handles various output formats:
    - Code wrapped in ```python ... ``` or ``` ... ``` blocks
    - Plain code without markdown blocks
    - Extra text before/after code blocks

    Returns the first code block if found, otherwise returns the whole completion.
    """
    # Try to find markdown code blocks (```python or just ```)
    # Match ```python\n...\n``` or ```\n...\n```
    pattern = r'```(?:python)?\s*\n(.*?)\n```'
    matches = re.findall(pattern, completion, re.DOTALL)

    if matches:
        # Return the first code block found
        return matches[0].strip()

    # No code blocks found, return the whole completion
    return completion.strip()

class PythonCompletion(Task):
    """SmolTalk adaptations with the ChatCORE instruction and fenced solution already included."""

    def __init__(self):
        super().__init__()
        self.ds = HUMANEVAL_PLUS.load("conversation/train/00000.parquet")

    def num_examples(self):
        return len(self.ds)

    def get_example(self, index):
        return {"messages": self.ds[index]["messages"]}


class HumanEval(Task):

    def __init__(self, *, plus=False, **kwargs):
        super().__init__(**kwargs)
        self.plus = plus
        if plus:
            data = HUMANEVAL_PLUS.load("conversation/test/00000.parquet")
            grading = HUMANEVAL_PLUS.load("completion/test/00000.parquet").table
            # Function names can repeat, and the two splits may have different row orders.
            fields = grading.select(["task_id", "prompt", "entry_point", "test"])
            self.grading_by_id = {row["task_id"]: row for row in fields.to_pylist()}
            ids = set(data.table["task_id"].to_pylist())
            if len(ids) != len(data) or len(ids) != len(grading) or ids != self.grading_by_id.keys():
                raise ValueError("HumanEval++ test splits must match one-to-one by task_id")
        else:
            data = load_hub_dataset("openai/openai_humaneval", subset="openai_humaneval", split="test")
        self.ds = data.shuffle(seed=42)

    @property
    def eval_type(self):
        return 'generative'

    def num_examples(self):
        return len(self.ds)

    def get_example(self, index):
        row = self.ds[index]
        if self.plus:
            messages = row["messages"]
            grading = self.grading_by_id[row["task_id"]]
        else:
            grading = row
            messages = [
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": f"{row['prompt']}\n{row['canonical_solution']}"},
            ]
        return {
            "messages": messages,
            "imports": extract_imports(grading["prompt"]),
            "entry_point": grading["entry_point"],
            "test": grading["test"],
        }

    def grading_program(self, conversation, completion):
        """Prepare the candidate and tests for execution in the selected environment."""
        # Candidates can omit imports supplied in the original Python prefix.
        completion_code = extract_program(completion)
        return (
            conversation["imports"]
            + "\n\n"
            + completion_code
            + "\n\n"
            + conversation['test']
            + "\n"
            + f"check({conversation['entry_point']})"
        )

    def evaluate(self, conversation, completion):
        """Given (conversation, completion), return boolean success of the completion."""
        return execute_code(self.grading_program(conversation, completion)).success

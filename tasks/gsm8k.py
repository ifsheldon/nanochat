"""
GSM8K evaluation.
https://huggingface.co/datasets/openai/gsm8k

Example problem instance:

Question:
Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?
Answer:
Weng earns 12/60 = $<<12/60=0.2>>0.2 per minute.
Working 50 minutes, she earned 0.2 x 50 = $<<0.2*50=10>>10.
#### 10

Notice that GSM8K uses tool calls inside << >> tags.
"""

import re

import pyarrow as pa

from tasks.common import HubDataset, Task, load_hub_dataset
from tasks.releases import GSM8K_PLUS


VARIANTS = ("A", "B", "C", "D")
STANDARD_INSTRUCTION = (
    "Use the calculator when needed. Write the final numerical answer on a separate line as #### <answer>."
)


def _instructed_train(source: HubDataset, epochs: int) -> HubDataset:
    """Join the published instructions by *physical* source row, before either shuffle."""
    instructions = GSM8K_PLUS.load("instructions/train.parquet")
    prompts = {}
    for item in instructions.table.to_pylist():
        row, version = item["row"], item["version"]
        key = (row, version)
        if (item["split"] != "train" or not 0 <= row < len(source)
                or version not in VARIANTS or key in prompts):
            raise ValueError(f"Invalid or duplicate GSM8K++ training instruction {key}")
        instruction = item["instruction"]
        if item["placement"] not in ("before", "after") or "####" not in instruction:
            raise ValueError(f"Invalid GSM8K++ placement or missing answer format for {key}")
        prompts[key] = item
    if len(prompts) != len(source) * len(VARIANTS):
        raise ValueError("Each GSM8K++ training row needs exactly one A, B, C and D instruction")

    examples = []
    for row, problem in enumerate(source.table.to_pylist()):
        for epoch in range(epochs):
            version = VARIANTS[epoch % len(VARIANTS)]
            item = prompts[row, version]
            question, instruction = problem["question"], item["instruction"]
            parts = (instruction, question) if item["placement"] == "before" else (question, instruction)
            examples.append({
                "row": row, "version": version, "intent": item["intent"],
                "question": "\n\n".join(parts), "answer": problem["answer"],
            })
    return HubDataset(pa.Table.from_pylist(examples))


GSM_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
def extract_answer(completion):
    """
    Extract the numerical answer after #### marker.
    Follows official code for normalization:
    https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/dataset.py#L28
    """
    match = GSM_RE.search(completion)
    if match:
        match_str = match.group(1).strip()
        match_str = match_str.replace(",", "")
        return match_str
    return None


class GSM8K(Task):

    def __init__(self, subset, split, *, plus=False, epochs=4, **kwargs):
        super().__init__(**kwargs)
        assert subset in ["main", "socratic"], "GSM8K subset must be main|socratic"
        assert split in ["train", "test"], "GSM8K split must be train|test"
        self.plus = plus
        self.split = split
        if plus:
            if subset != "main":
                raise ValueError("GSM8K++ uses the main subset")
            data = GSM8K_PLUS.load(f"main/{split}/00000.parquet")
            if split == "train":
                data = _instructed_train(data, epochs)
        else:
            data = load_hub_dataset("openai/gsm8k", subset, split=split)
        self.ds = data.shuffle(seed=42)

    @property
    def eval_type(self):
        return 'generative'

    def num_examples(self):
        return len(self.ds)

    def get_example(self, index):
        """ Get a single problem from the dataset. """
        row = self.ds[index]
        question = row['question'] # string of the question prompt
        if self.plus and self.split == "test":
            # There is no instructions/test. Validation and ChatCORE both use B.
            question = f"{question}\n\n{STANDARD_INSTRUCTION}"
        answer = row['answer'] # string of the full solution and the answer after #### marker
        # Create and return the Conversation object
        # This is tricky because GSM8K uses tool calls, which we need to parse here.
        assistant_message_parts = []
        parts = re.split(r'(<<[^>]+>>)', answer)
        for part in parts:
            if part.startswith('<<') and part.endswith('>>'):
                # This is a calculator tool call
                inner = part[2:-2]  # Remove << >>
                # Split on = to get expression and result
                if '=' in inner:
                    expr, result = inner.rsplit('=', 1)
                else:
                    expr, result = inner, ""
                # Add the tool call as a part
                assistant_message_parts.append({"type": "python", "text": expr})
                # Add the result as a part
                assistant_message_parts.append({"type": "python_output", "text": result})
            else:
                # Regular text in between tool calls
                assistant_message_parts.append({"type": "text", "text": part})
        # Now put it all together
        messages = [
            {"role": "user", "content": question}, # note: simple string
            {"role": "assistant", "content": assistant_message_parts}, # note: list of parts (as dicts)
        ]
        conversation = {
            "messages": messages,
        }
        return conversation

    def evaluate(self, conversation, assistant_response):
        """
        Given (conversation, completion), return evaluation outcome (0 = wrong, 1 = correct)
        Note that:
        - the conversation has both user AND assistant message (containing the ground truth answer)
        - the assistant_response is usually the alternative assistant message achieved via sampling

        TODO: Technically, assistant_response should be a Message (either a string or a list of parts)
              We can handle this later possibly. For now just assume string.
        """
        assert isinstance(assistant_response, str), "Assuming simple string response for now"
        # First extract the ground truth answer
        assistant_message = conversation['messages'][-1]
        assert assistant_message['role'] == "assistant", "Last message must be from the Assistant"
        assert isinstance(assistant_message['content'], list), "This is expected to be a list of parts"
        last_text_part = assistant_message['content'][-1]['text'] # this contains the final answer in GSM8K
        # Extract both the ground truth answer and the predicted answer
        ref_num = extract_answer(last_text_part)
        pred_num = extract_answer(assistant_response)
        # Compare and return the success as int
        is_correct = int(pred_num == ref_num)
        return is_correct

    def reward(self, conversation, assistant_response):
        """
        Used during RL. To keep things simple, just re-use the evaluation above.
        Later this could be made more complex (e.g. format matching etc.)
        """
        is_correct = self.evaluate(conversation, assistant_response)
        is_correct_float = float(is_correct)
        return is_correct_float

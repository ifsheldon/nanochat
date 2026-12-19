"""Test the training inputs and held-out Plus tasks without a Hub connection."""

from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tasks.chatcore import ORIGINAL_TASKS, PLUS_TASKS, build_task, compute_chatcore, generative_eval_prompt
from tasks.common import HubDataset
from tasks.gsm8k import STANDARD_INSTRUCTION, _instructed_train
from tasks.releases import GSM8K_PLUS, HUMANEVAL_PLUS, MMLU_RELEASE, SMOLTALK_PLUS, Release
from tasks.sft import build_sft_datasets, training_revisions


def _instructions():
    # Physical order deliberately differs from both main/train and version order.
    return [
        dict(split="train", row=i, version=v, placement="before" if v == "C" else "after",
             intent="calculator" if v == "B" else "general",
             instruction=STANDARD_INSTRUCTION if v == "B" else f"{v}{i} ####")
        for i in (1, 0) for v in "CDAB"
    ]


def _dataset(rows):
    return HubDataset(pa.Table.from_pylist(rows))


def test_sft_join_preserves_prompt_target_pairs_tools_and_split_boundaries(monkeypatch):
    calls = []
    python_messages = [
        {"role": "user", "content": "Complete the following Python function ...\n\ndef f(n):\n"},
        {"role": "assistant", "content": "```python\ndef f(n):\n    return n + 1\n```"},
    ]

    def load(release, *names):
        calls.append((release, names))
        if release == SMOLTALK_PLUS:
            return _dataset([{"messages": [
                {"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"},
            ]}])
        if release == MMLU_RELEASE:
            return _dataset([dict(question="MC", choices=list("abcd"), answer=0, subject="history")])
        if release == HUMANEVAL_PLUS:
            return _dataset([dict(source_row=42, task_id=None, entry_point="f", messages=python_messages)])
        assert release == GSM8K_PLUS
        if names == ("instructions/train.parquet",):
            return _dataset(_instructions())
        assert names == ("main/train/00000.parquet",)
        return _dataset([dict(question=f"Q{i}", answer=f"<<{i}+1={i+1}>>\n#### {i+1}") for i in (0, 1)])

    monkeypatch.setattr(Release, "load", load)
    train, validation = build_sft_datasets(3, 4, validate=False)
    assert validation is None
    assert calls == [
        (SMOLTALK_PLUS, tuple(f"default/train/{i:05d}.parquet" for i in range(4))),
        (MMLU_RELEASE, ("all/auxiliary_train-00000-of-00001.parquet",)),
        (GSM8K_PLUS, ("main/train/00000.parquet",)),
        (GSM8K_PLUS, ("instructions/train.parquet",)),
        (HUMANEVAL_PLUS, ("conversation/train/00000.parquet",)),
    ]
    assert training_revisions(3, 4) == {release.repo: release.revision for release, _ in calls}
    assert len(train) == 1 + 3 + 8 + 4
    assert sum(train[i] == {"messages": python_messages} for i in range(len(train))) == 4
    seen = Counter()
    for index in range(len(train)):
        user, assistant = train[index]["messages"]
        if isinstance(assistant["content"], list):
            seen[user["content"]] += 1
            i = int(user["content"].split("Q")[1][0])
            assert assistant["content"][1:] == [
                {"type": "python", "text": f"{i}+1"},
                {"type": "python_output", "text": str(i+1)},
                {"type": "text", "text": f"\n#### {i+1}"},
            ]
    expected = []
    for i in (0, 1):
        expected.extend([f"Q{i}\n\nA{i} ####", f"Q{i}\n\n{STANDARD_INSTRUCTION}",
                         f"C{i} ####\n\nQ{i}", f"Q{i}\n\nD{i} ####"])
    assert seen == Counter(expected)


@pytest.mark.parametrize("problem", ["duplicate", "missing", "wrong_split", "invalid_row", "bad_placement"])
def test_invalid_instruction_join_is_rejected(monkeypatch, problem):
    items = _instructions()
    if problem == "missing":
        items.pop()
    elif problem == "duplicate":
        items[-1] = items[0]
    else:
        items[-1].update({
            "wrong_split": {"split": "test"},
            "invalid_row": {"row": -1},
            "bad_placement": {"placement": "between"},
        }[problem])
    monkeypatch.setattr(Release, "load", lambda *_: _dataset(items))
    with pytest.raises(ValueError, match="GSM8K\\+\\+"):
        _instructed_train(_dataset([{"question": "a"}, {"question": "b"}]), 4)


def test_held_out_math_uses_b_once(monkeypatch):
    def load(release, *names):
        assert release == GSM8K_PLUS and names == ("main/test/00000.parquet",)
        return _dataset([dict(question="Q", answer="#### 8")])

    monkeypatch.setattr(Release, "load", load)
    math = build_task("GSM8K++")
    conversation = math[0]
    assert generative_eval_prompt(math, conversation)["messages"][0]["content"] == f"Q\n\n{STANDARD_INSTRUCTION}"
    assert math.evaluate(conversation, "#### 8") == 1


def test_humaneval_plus_matches_grading_by_task_id_across_reordered_splits(monkeypatch):
    # Multiple benchmark tasks share the same entry point.
    chats = [
        dict(task_id=key, entry_point="f", messages=[
            {"role": "user", "content": f"Implement {key}."},
            {"role": "assistant", "content": "Reference answer"},
        ])
        for key in ("floor", "ceil")
    ]
    grading = [
        dict(task_id=key, entry_point="f", prompt=f"from math import {key}\n\ndef f(x):\n",
             test=f"def check(candidate):\n    assert candidate(1.5) == {expected}")
        for key, expected in (("ceil", 2), ("floor", 1))
    ]

    def load(release, name):
        assert release == HUMANEVAL_PLUS
        return _dataset({"conversation/test/00000.parquet": chats, "completion/test/00000.parquet": grading}[name])

    monkeypatch.setattr(Release, "load", load)
    task = build_task("HumanEval++")
    examples = [task[i] for i in range(len(task))]
    by_prompt = {example["messages"][0]["content"]: example for example in examples}
    for key, expected in (("floor", 1), ("ceil", 2)):
        example = by_prompt[f"Implement {key}."]
        program = task.grading_program(example, f"def f(x):\n    return {key}(x)")
        assert program.startswith(f"from math import {key}\n")
        assert f"assert candidate(1.5) == {expected}" in program


@pytest.mark.parametrize("grading_ids", [("a", "a"), ("a", "c")])
def test_humaneval_plus_rejects_duplicate_or_unmatched_task_ids(monkeypatch, grading_ids):
    def load(release, name):
        ids = ("a", "b") if name == "conversation/test/00000.parquet" else grading_ids
        return _dataset([dict(task_id=key, prompt="", test="", entry_point="f") for key in ids])

    monkeypatch.setattr(Release, "load", load)
    with pytest.raises(ValueError, match="task_id"):
        build_task("HumanEval++")


def test_metrics_keep_legacy_and_revised_results_separate():
    revised = dict.fromkeys(PLUS_TASKS, 1.0)
    original = dict.fromkeys(ORIGINAL_TASKS, 0.25)
    assert compute_chatcore(revised) == 1.0
    assert compute_chatcore(original) == pytest.approx(0.1)
    assert compute_chatcore({**revised, **original}) is None
    revised["HumanEval"] = revised.pop("HumanEval++")
    assert compute_chatcore(revised) is None


def test_pinned_download_uses_shared_cache_and_preserves_shard_order(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOCHAT_DATASETS_DIR", str(tmp_path))

    def download(*, repo_id, repo_type, revision, filename, cache_dir, token):
        assert repo_type == "dataset" and repo_id == SMOLTALK_PLUS.repo
        assert revision == SMOLTALK_PLUS.revision
        assert cache_dir == tmp_path / "task_data" / "hub"
        path = tmp_path / filename
        pq.write_table(pa.table({"file": [filename]}), path)
        return path

    monkeypatch.setattr("tasks.releases.hf_hub_download", download)
    data = SMOLTALK_PLUS.load("b.parquet", "a.parquet")
    assert [data[i]["file"] for i in range(len(data))] == ["b.parquet", "a.parquet"]

"""Exercise the held-out prompt exclusion and packing used in the loop retrofit study."""

import json

import pyarrow as pa
import pytest
import tiktoken
import torch

from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS
from scripts import loop_data
from tasks.common import HubDataset
from tasks.mmlu import MMLU
from tasks.smoltalk import SmolTalk


def test_loop_splits_exclude_parent_sft_and_benchmark_prompts(monkeypatch, tmp_path):
    def chat(prompt):
        return [{"role": "user", "content": prompt}, {"role": "assistant", "content": "a"}]

    # Repeated prompts differ in case or whitespace, and the MC task wraps its question in choices.
    train = [chat("q000"), chat(" Q999 "), chat("Q000")]
    heldout = [chat(f"q{i:03}") for i in range(1, 100)] + [chat("Q001"), chat("Q999"), chat(" q000 ")]
    monkeypatch.setattr("tasks.smoltalk.load_hub_dataset", lambda *args, split: HubDataset(
        pa.table({"messages": train if split == "train" else heldout})
    ))
    monkeypatch.setattr("tasks.mmlu.load_hub_dataset", lambda *args, **kwargs: HubDataset(
        pa.table({"question": ["q999"], "choices": [["a", "b", "c", "d"]]})
    ))
    monkeypatch.setattr(loop_data, "_sources", lambda: (
        {"chat": SmolTalk("train")}, {"heldout": SmolTalk("test")}, {"MMLU": MMLU("all", "test")}, {},
    ))
    encoding = tiktoken.Encoding(
        "bytes", pat_str=r".", mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={name: 256 + i for i, name in enumerate(SPECIAL_TOKENS)},
    )
    tokenizer = RustBPETokenizer(encoding, "<|bos|>")
    args = dict(seed=42, train_rows=1, dev_rows=12, test_rows=18, length=20)
    first = loop_data.build_data(tokenizer, output_dir=tmp_path / "first", **args)
    second = loop_data.build_data(tokenizer, output_dir=tmp_path / "second", **args)
    manifest = json.loads((tmp_path / "first" / "manifest.json").read_text())
    seen = set()
    for name, (inputs, targets) in first.items():
        assert torch.equal(inputs, second[name][0]) and torch.equal(targets, second[name][1])
        for i, origins in enumerate(manifest["splits"][name]["source_and_parquet_row"]):
            tokens, mask = [], []
            for source, index in origins:
                messages = (train if source == "chat" else heldout)[index]
                prompt = messages[0]["content"].casefold().strip()
                assert prompt != "q999" and prompt not in seen
                seen.add(prompt)
                ids, flags = tokenizer.render_conversation({"messages": messages})
                tokens.extend(ids)
                mask.extend(flags)
            padding = 21 - len(tokens)
            assert inputs[i].tolist() == (tokens + [tokenizer.get_bos_token_id()] * padding)[:-1]
            assert targets[i].tolist() == [t if m else -1 for t, m in zip(tokens, mask)][1:] + [-1] * padding
    with pytest.raises(FileExistsError):
        loop_data.build_data(tokenizer, output_dir=tmp_path / "first", **args)

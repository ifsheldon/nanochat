"""Prepare complete, assistant-masked conversations for the loop retrofit study.

Point NANOCHAT_DATASETS_DIR at a populated task cache including SmolTalk test.
The parent checkpoint saw the entire SFT training mixture. Only SmolTalk test
can supply unseen validation conversations without using ChatCORE test items.
"""

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import pyarrow.compute as pc
import torch

from nanochat.paths import get_datasets_dir
from nanochat.sft_dataloader import _pack_batch_tensors
from tasks.arc import ARC
from tasks.chatcore import generative_eval_prompt
from tasks.common import render_mc
from tasks.gsm8k import GSM8K
from tasks.humaneval import HumanEval
from tasks.mmlu import MMLU
from tasks.smoltalk import SmolTalk


def _sources():
    """Require complete local caches before constructing the repository's tasks."""
    specs = {
        "chat": ("HuggingFaceTB--smol-smoltalk/default/train", SmolTalk, ("train",)),
        "math": ("openai--gsm8k/main/train", GSM8K, ("main", "train")),
        "mc": ("cais--mmlu/all/auxiliary_train", MMLU, ("all", "auxiliary_train")),
        "heldout": ("HuggingFaceTB--smol-smoltalk/default/test", SmolTalk, ("test",)),
        "GSM8K": ("openai--gsm8k/main/test", GSM8K, ("main", "test")),
        "MMLU": ("cais--mmlu/all/test", MMLU, ("all", "test")),
        "ARC-Easy": ("allenai--ai2_arc/ARC-Easy/test", ARC, ("ARC-Easy", "test")),
        "ARC-Challenge": ("allenai--ai2_arc/ARC-Challenge/test", ARC, ("ARC-Challenge", "test")),
        "HumanEval": ("openai--openai_humaneval/openai_humaneval/test", HumanEval, ()),
    }
    root = get_datasets_dir() / "task_data"
    provenance = {}
    for name, (relative, _, _) in specs.items():
        directory = root / relative
        manifest = directory / "manifest.json"
        if any(p.is_symlink() for p in (manifest, *manifest.parents)):
            raise ValueError(f"Unexpected symlink in task cache: {manifest}")
        shards = json.loads(manifest.read_text())
        if not shards or shards != [f"{i:05d}.parquet" for i in range(len(shards))]:
            raise ValueError(f"Invalid cached shard list in {manifest}")
        digests = {}
        for shard in shards:
            path = directory / shard
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a cached parquet file at {path}")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(2**20), b""):
                    digest.update(chunk)
            digests[shard] = digest.hexdigest()
        provenance[name] = {"path": relative, "sha256": digests}
    tasks = {key: cls(*args) for key, (_, cls, args) in specs.items()}
    for name, task in tasks.items():
        provenance[name]["conversations"] = len(task)
    train = {key: tasks.pop(key) for key in ("chat", "math", "mc")}
    heldout = {"heldout": tasks.pop("heldout")}
    return train, heldout, tasks, provenance


def _key(text):
    return " ".join(text.casefold().split())


def _questions(task):
    """Include every user turn, raw questions and model-facing question formats."""
    table = task.ds.table
    if isinstance(task, SmolTalk):
        for batch in table.select(["messages"]).to_batches(max_chunksize=2048):
            turns = pc.list_flatten(batch.column(0))
            yield from turns.field("content").filter(pc.equal(turns.field("role"), "user")).to_pylist()
    else:
        yield from table["prompt" if isinstance(task, HumanEval) else "question"].to_pylist()
        if isinstance(task, MMLU):
            for batch in table.select(["question", "choices"]).to_batches(max_chunksize=2048):
                for row in batch.to_pylist():
                    yield render_mc(row["question"], task.letters, row["choices"])
        else:
            for index in range(len(task)):
                yield generative_eval_prompt(task, task[index])["messages"][0]["content"]


@dataclass
class _Example:
    source: str
    index: int
    tokens: list[int]
    mask: list[int]


def _examples(tasks, tokenizer, length, seed, excluded, counts):
    """Round-robin over independently shuffled sources without replacement."""
    rng = random.Random(seed)
    indices = {key: rng.sample(range(len(task)), len(task)) for key, task in tasks.items()}
    seen = set()
    while any(indices.values()):
        for key, task in tasks.items():
            while indices[key]:
                index = indices[key].pop()
                conversation = task[index]
                prompts = {_key(m["content"]) for m in conversation["messages"] if m["role"] == "user"}
                if isinstance(task, MMLU):
                    prompts.add(_key(task.ds[index]["question"]))
                if not prompts.isdisjoint(excluded):
                    counts[key]["excluded"] += 1
                    continue
                if not prompts.isdisjoint(seen):
                    counts[key]["duplicate"] += 1
                    continue
                tokens, mask = tokenizer.render_conversation(conversation, max_tokens=None)
                if len(tokens) > length + 1 or not any(mask[1:]):
                    counts[key]["unusable"] += 1
                    continue
                seen.update(prompts)
                yield _Example(key, int(task.ds.permutation[index]), tokens, mask)
                break


def _pack(examples, rows, length, bos):
    """Start each row in sample order, then fill with complete best fits."""
    pending, ids, masks, provenance = [], [], [], []
    counts, targets = Counter(), Counter()
    for _ in range(rows):
        row, mask, origins = [], [], []
        while len(row) < length + 1:
            while len(pending) < 32:
                item = next(examples, None)
                if item is None:
                    break
                pending.append(item)
            if not pending and not row:
                raise ValueError(f"Insufficient disjoint examples to pack {rows} rows of length {length}")
            space = length + 1 - len(row)
            fits = (i for i, item in enumerate(pending) if len(item.tokens) <= space)
            index = max(fits, key=lambda i: len(pending[i].tokens), default=None) if row else 0
            if index is None:
                row.extend([bos] * space)
                mask.extend([0] * space)
                break
            item = pending.pop(index)
            row.extend(item.tokens)
            mask.extend(item.mask)
            counts[item.source] += 1
            targets[item.source] += sum(item.mask)
            origins.append((item.source, item.index))
        ids.append(row)
        masks.append(mask)
        provenance.append(origins)
    x, y = _pack_batch_tensors(ids, masks, torch.device("cpu"))
    return (x.long(), y), {
        "rows": rows, "conversations": counts, "assistant_targets": targets,
        "source_and_parquet_row": provenance,
    }


def build_data(tokenizer, *, seed: int, train_rows: int, dev_rows: int, test_rows: int,
               length: int, output_dir: Path):
    """Create data.pt and manifest.json in a fresh directory and return the CPU batches."""
    if min(train_rows, dev_rows, test_rows, length) < 1:
        raise ValueError("All split sizes and sequence length must be positive")
    if ".." in output_dir.parts or any(p.is_symlink() for p in (output_dir, *output_dir.parents)):
        raise ValueError(f"Expected an owned output directory: {output_dir}")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    train, heldout, benchmarks, sources = _sources()
    sealed = {_key(q) for task in benchmarks.values() for q in _questions(task)}
    # Retain only the intersection so the full SFT corpus never becomes an in-memory Python set.
    candidates = {_key(q) for q in _questions(heldout["heldout"])}
    overlap = candidates.intersection(_key(q) for task in train.values() for q in _questions(task))
    skips = {key: Counter(excluded=0, duplicate=0, unusable=0) for key in (*train, *heldout)}
    manifest = {
        "seed": seed, "heldout_seed": seed + 1, "length": length, "sources": sources,
        "exclusion": "Case-folded, whitespace-collapsed exact user prompts and raw questions",
        "heldout_sft_overlap_keys": len(overlap), "chatcore_keys": len(sealed),
        "skipped_candidates": skips, "splits": {},
    }
    training = _examples(train, tokenizer, length, seed, sealed, skips)
    evaluation = _examples(heldout, tokenizer, length, seed + 1, sealed | overlap, skips)
    data = {}
    for name, rows, stream in (("train", train_rows, training), ("dev", dev_rows, evaluation),
                               ("test", test_rows, evaluation)):
        data[name], manifest["splits"][name] = _pack(stream, rows, length, tokenizer.get_bos_token_id())
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "data.pt").open("xb") as stream:
        torch.save(data, stream)
    with (output_dir / "manifest.json").open("x") as stream:
        json.dump(manifest, stream)
    return data

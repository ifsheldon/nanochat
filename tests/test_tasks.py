"""
Test the Task container machinery: slicing views, mixtures, and the
HubDataset parquet wrapper (in-memory, no network).

python -m pytest tests/test_tasks.py -v
"""

import io
import json
import os
import threading
import time
import urllib.request
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tasks.common as tasks_common
from tasks.common import Task, TaskMixture, HubDataset, load_hub_dataset, render_mc


class ToyTask(Task):
    """A trivial task: example i is just {'i': i, 'tag': tag}."""

    def __init__(self, n=10, tag="a", **kwargs):
        super().__init__(**kwargs)
        self.n = n
        self.tag = tag

    def num_examples(self):
        return self.n

    def get_example(self, index):
        return {"i": index, "tag": self.tag}


def test_task_full():
    task = ToyTask(n=10)
    assert len(task) == 10
    assert task[0] == {"i": 0, "tag": "a"}
    assert task[9] == {"i": 9, "tag": "a"}


def test_task_slicing():
    # a view of [5, 10) has 5 examples and maps logical to physical indices
    task = ToyTask(n=10, start=5, stop=10)
    assert len(task) == 5
    assert task[0]["i"] == 5
    # step slicing uses ceil division for the length
    task = ToyTask(n=10, start=0, stop=10, step=3) # 0, 3, 6, 9
    assert len(task) == 4
    assert [task[i]["i"] for i in range(4)] == [0, 3, 6, 9]


def test_mixture_covers_all_examples_deterministically():
    mixture = TaskMixture([ToyTask(n=3, tag="a"), ToyTask(n=5, tag="b")])
    assert len(mixture) == 8
    examples = [mixture[i] for i in range(8)]
    # every example appears exactly once
    keys = sorted((ex["tag"], ex["i"]) for ex in examples)
    assert keys == [("a", 0), ("a", 1), ("a", 2), ("b", 0), ("b", 1), ("b", 2), ("b", 3), ("b", 4)]
    # the shuffle is deterministic: a second instance yields the same order
    mixture2 = TaskMixture([ToyTask(n=3, tag="a"), ToyTask(n=5, tag="b")])
    assert examples == [mixture2[i] for i in range(8)]
    # and the tasks are actually interleaved, not concatenated
    assert [ex["tag"] for ex in examples] != ["a"] * 3 + ["b"] * 5


def test_mixture_oversampling():
    # passing a task twice doubles its examples
    mixture = TaskMixture([ToyTask(n=3), ToyTask(n=3)])
    assert len(mixture) == 6


def test_hub_dataset_rows():
    table = pa.table({"x": list(range(100)), "y": [str(i) for i in range(100)]})
    ds = HubDataset(table)
    assert len(ds) == 100
    assert ds[7] == {"x": 7, "y": "7"}


def test_hub_dataset_shuffle_matches_numpy():
    # the shuffle must reproduce datasets.Dataset.shuffle(seed) exactly,
    # which is a np.random.default_rng(seed) permutation
    table = pa.table({"x": list(range(100))})
    ds = HubDataset(table).shuffle(seed=42)
    perm = np.random.default_rng(42).permutation(100)
    assert [ds[i]["x"] for i in range(100)] == [int(p) for p in perm]
    # shuffling returns a view; the original order is untouched
    assert HubDataset(table)[0] == {"x": 0}


def test_render_mc_letter_binding():
    query = render_mc("What is 1+1?", ("A", "B"), ("1", "2"))
    # the letter must directly follow '=' with no whitespace, so that the
    # prompt token for "A" matches the assistant's bare "A" response token
    assert "=A\n" in query and "=B\n" in query


def _mock_hub_dataset_source(tmp_path, monkeypatch, rows):
    datasets_dir = tmp_path / "datasets"
    monkeypatch.setattr(tasks_common, "get_datasets_dir", lambda: str(datasets_dir))
    blob = io.BytesIO()
    pq.write_table(pa.table({"x": rows}), blob)
    listing_url = "https://huggingface.co/api/datasets/example/cache-test/parquet/default/train"
    shard_url = "https://example.test/00000.parquet"
    calls = []

    def fake_urlopen(url):
        calls.append(url)
        if url == listing_url:
            return io.BytesIO(json.dumps([shard_url]).encode())
        assert url == shard_url
        return io.BytesIO(blob.getvalue())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    shards_dir = datasets_dir / "task_data" / "example--cache-test" / "default" / "train"
    return shards_dir, calls


def test_load_hub_dataset_concurrent_reader_waits_for_atomic_manifest(tmp_path, monkeypatch):
    # Finding 18 acceptance check: reader starting mid-write waits for atomic publication
    shards_dir, calls = _mock_hub_dataset_source(tmp_path, monkeypatch, [10, 20, 30])
    manifest_ready_to_replace = threading.Event()
    reader_started = threading.Event()
    real_replace = os.replace

    def paused_replace(src, dst):
        assert os.path.basename(src).startswith("manifest.")
        assert not os.path.exists(dst)
        manifest_ready_to_replace.set()
        reader_started.wait(timeout=5)
        time.sleep(0.05)
        real_replace(src, dst)

    monkeypatch.setattr(tasks_common.os, "replace", paused_replace)

    results = {}
    errors = []

    def run_writer():
        try:
            results["writer"] = load_hub_dataset("example/cache-test")
        except BaseException as exc:
            errors.append(exc)

    def run_reader():
        try:
            assert manifest_ready_to_replace.wait(timeout=5)
            reader_started.set()
            results["reader"] = load_hub_dataset("example/cache-test")
        except BaseException as exc:
            errors.append(exc)

    writer_thread = threading.Thread(target=run_writer)
    reader_thread = threading.Thread(target=run_reader)
    writer_thread.start()
    reader_thread.start()
    writer_thread.join(timeout=10)
    reader_thread.join(timeout=10)

    assert not errors
    assert [results["writer"][i]["x"] for i in range(3)] == [10, 20, 30]
    assert [results["reader"][i]["x"] for i in range(3)] == [10, 20, 30]
    assert len(calls) == 2  # listing + 1 shard download total
    assert sorted(p.name for p in shards_dir.iterdir() if not p.name.endswith(".lock")) == [
        "00000.parquet",
        "manifest.json",
    ]


def test_load_hub_dataset_interrupted_before_replace_recovers_on_retry(tmp_path, monkeypatch):
    # Finding 18 acceptance check: failure before os.replace cleans temp file and retry succeeds
    shards_dir, calls = _mock_hub_dataset_source(tmp_path, monkeypatch, [1, 2])
    real_replace = os.replace

    def fail_replace(src, dst):
        raise RuntimeError("simulated interruption before replace")

    monkeypatch.setattr(tasks_common.os, "replace", fail_replace)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        load_hub_dataset("example/cache-test")

    assert not (shards_dir / "manifest.json").exists()
    assert not list(shards_dir.glob("manifest.*.tmp"))

    monkeypatch.setattr(tasks_common.os, "replace", real_replace)
    ds = load_hub_dataset("example/cache-test")
    assert [ds[i]["x"] for i in range(2)] == [1, 2]
    assert (shards_dir / "manifest.json").is_file()
    assert len(calls) == 4  # two attempts (listing + shard each)


def test_load_hub_dataset_rebuilds_malformed_manifest(tmp_path, monkeypatch):
    # Finding 18: malformed manifest from prior crash is rebuilt cleanly under the lock
    shards_dir, calls = _mock_hub_dataset_source(tmp_path, monkeypatch, [7, 8])
    shards_dir.mkdir(parents=True)
    (shards_dir / "00000.parquet").write_bytes(b"corrupt")
    (shards_dir / "manifest.json").write_text('["00000.parquet"', encoding="utf-8")

    ds = load_hub_dataset("example/cache-test")
    assert [ds[i]["x"] for i in range(2)] == [7, 8]
    assert json.loads((shards_dir / "manifest.json").read_text(encoding="utf-8")) == ["00000.parquet"]
    assert len(calls) == 2

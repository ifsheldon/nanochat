"""Regression tests for pretraining packing, CUDA buffer sync, and distributed sharding."""

import itertools

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import nanochat.dataloader as dataloader
import nanochat.dataset as dataset


class TokenizedDocuments:
    """Documents are explicit token lists, so packing choices are observable."""

    def get_bos_token_id(self):
        return 0

    def encode(self, documents, prepend, num_threads):
        return [[prepend, *document] for document in documents]


class IntegerTokenizer:
    """Space-separated integer documents for parquet-backed dataloader tests."""

    def get_bos_token_id(self):
        return 0

    def encode(self, documents, prepend, num_threads):
        return [[prepend, *map(int, document.split())] for document in documents]


LONG = list(range(100, 120))
SHORT = [1, 2, 3]
MEDIUM = [4, 5, 6, 7]


def first_row(monkeypatch, **options):
    batches = itertools.repeat(([LONG, SHORT, MEDIUM], (0, 0, 1)))
    monkeypatch.setattr(dataloader, "_document_batches", lambda *args: batches)
    loader = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
        TokenizedDocuments(), 1, 8, "train", device="cpu", buffer_size=2, **options,
    )
    inputs, targets, _ = next(loader)
    return inputs[0].tolist(), targets[0].tolist()


def test_document_longer_than_a_row_becomes_one_whole_row(monkeypatch):
    inputs, targets = first_row(monkeypatch)
    assert inputs == [0, *LONG[:7]]
    assert targets == LONG[:8]


def test_uncropped_long_document_waits_while_shorter_documents_fit(monkeypatch):
    inputs, targets = first_row(monkeypatch, crop_long_documents=False)
    assert inputs == [0, *MEDIUM, 0, *SHORT[:2]]
    assert targets == [*MEDIUM, 0, *SHORT]


@pytest.mark.parametrize("dev", ["cuda:0", torch.device("cuda", 0)])
def test_dataloader_enables_pin_memory_for_cuda_device_variants(monkeypatch, dev):
    pinned = []
    orig_empty = torch.empty

    def spy_empty(*args, **kwargs):
        pinned.append((kwargs.get("pin_memory"), kwargs.get("device")))
        safe_kwargs = dict(kwargs)
        safe_kwargs["pin_memory"] = False
        safe_kwargs["device"] = "cpu"
        return orig_empty(*args, **safe_kwargs)

    batches = itertools.repeat(([SHORT, MEDIUM], (0, 0, 1)))
    monkeypatch.setattr(dataloader, "_document_batches", lambda *args: batches)
    monkeypatch.setattr(torch, "empty", spy_empty)
    loader = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
        TokenizedDocuments(), 1, 8, "train", device=dev, buffer_size=2,
    )
    next(loader)
    assert pinned[1][0] is True


def _write_shards(tmp_path, monkeypatch, train_shards, val_shard=None):
    root = tmp_path / "data"
    root.mkdir(exist_ok=True)
    schema = pa.schema([("text", pa.string())])
    for idx, row_groups in enumerate(train_shards):
        path = root / f"shard_{idx:05d}.parquet"
        with pq.ParquetWriter(path, schema) as writer:
            for rg in row_groups:
                writer.write_table(pa.table({"text": rg}, schema=schema))
    val_rgs = [["900 901 902 903"]] if val_shard is None else val_shard
    val_path = root / f"shard_{len(train_shards):05d}.parquet"
    with pq.ParquetWriter(val_path, schema) as writer:
        for rg in val_rgs:
            writer.write_table(pa.table({"text": rg}, schema=schema))
    monkeypatch.setattr(dataset, "DATA_DIR", str(root))
    return root


def _collect_rank_cursors(monkeypatch, split, rank, world_size, count, resume_state_dict=None, inventory_matches=False):
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (world_size > 1, rank, rank, world_size))
    it = dataloader._document_batches(split, resume_state_dict, tokenizer_batch_size=10, inventory_matches=inventory_matches)
    return [(batch, cursor) for batch, cursor in itertools.islice(it, count)]


def test_single_row_group_shards_partition_across_workers_and_roll_over(tmp_path, monkeypatch):
    _write_shards(tmp_path, monkeypatch, [
        [["1 1 1 1 1"]],
        [["2 2 2 2 2"]],
        [["3 3 3 3 3"]],
    ])
    rank0 = _collect_rank_cursors(monkeypatch, "train", 0, 2, 4)
    rank1 = _collect_rank_cursors(monkeypatch, "train", 1, 2, 2)

    assert [c for _, c in rank0] == [(0, 0, 1, 0), (2, 0, 1, 2), (0, 0, 2, 0), (2, 0, 2, 2)]
    assert [c for _, c in rank1] == [(1, 0, 1, 1), (1, 0, 2, 1)]
    epoch1 = {c[:2] for _, c in rank0[:2]} | {c[:2] for _, c in rank1[:1]}
    assert epoch1 == {(0, 0), (1, 0), (2, 0)}

    # Loader state_dict persists global_rg_idx alongside pq_idx, rg_idx, epoch.
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (True, 1, 1, 2))
    loader = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
        IntegerTokenizer(), 1, 4, "train", device="cpu", buffer_size=1,
    )
    _, _, state = next(loader)
    assert state == {"pq_idx": 1, "rg_idx": 0, "epoch": 1, "global_rg_idx": 1}


def test_lazy_shard_opening_fresh_and_matching_inventory_resume(tmp_path, monkeypatch):
    _write_shards(tmp_path, monkeypatch, [
        [["1 1 1"]],
        [["2 2 2"]],
        [["3 3 3"], ["4 4 4"]],
    ])
    opened = []
    orig_parquet_file = pq.ParquetFile

    def spy_parquet_file(path, *args, **kwargs):
        opened.append(str(path).rsplit("/", 1)[-1])
        return orig_parquet_file(path, *args, **kwargs)

    monkeypatch.setattr(pq, "ParquetFile", spy_parquet_file)
    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (False, 0, 0, 1))

    fresh = dataloader._document_batches("train", None, tokenizer_batch_size=10)
    next(fresh)
    assert opened == ["shard_00000.parquet"]

    opened.clear()
    resumed = dataloader._document_batches(
        "train",
        {"pq_idx": 2, "rg_idx": 0, "epoch": 1, "global_rg_idx": 2},
        tokenizer_batch_size=10,
        inventory_matches=True,
    )
    batch, cursor = next(resumed)
    assert batch == ["4 4 4"]
    assert cursor == (2, 1, 1, 3)
    assert opened == ["shard_00002.parquet"]


@pytest.mark.parametrize("inventory_matches,use_global_key", [
    (True, True),
    (False, False),
])
def test_resume_with_changed_worker_count_across_unequal_shards(tmp_path, monkeypatch, inventory_matches, use_global_key):
    _write_shards(tmp_path, monkeypatch, [
        [["1"], ["2"], ["3"]],
        [["4"], ["5"]],
        [["6"], ["7"], ["8"], ["9"]],
    ])
    # Saved cursor after shard 0 rg 1 (global_rg_idx = 1) with 2 workers, resuming on 3 workers.
    cursor = {"pq_idx": 0, "rg_idx": 1, "epoch": 1}
    if use_global_key:
        cursor["global_rg_idx"] = 1

    # Remaining in epoch 1: global_rg_idx 2..8 (7 row groups: "3".."9").
    # Rank 0 gets 3, 6 (2 items); rank 1 gets 4, 7 (2 items); rank 2 gets 2, 5, 8 (3 items).
    r0 = _collect_rank_cursors(monkeypatch, "train", 0, 3, 2, resume_state_dict=cursor, inventory_matches=inventory_matches)
    r1 = _collect_rank_cursors(monkeypatch, "train", 1, 3, 2, resume_state_dict=cursor, inventory_matches=inventory_matches)
    r2 = _collect_rank_cursors(monkeypatch, "train", 2, 3, 3, resume_state_dict=cursor, inventory_matches=inventory_matches)

    remaining_docs = {b[0] for b, _ in r0 + r1 + r2}
    assert remaining_docs == {"3", "4", "5", "6", "7", "8", "9"}
    # Check shard rollover continuity into global_rg_idx 2..8
    all_ep1 = sorted([c for _, c in r0 + r1 + r2], key=lambda c: c[3])
    assert [c[3] for c in all_ep1] == [2, 3, 4, 5, 6, 7, 8]


@pytest.mark.parametrize("inventory_matches", [False])
def test_resume_rebases_global_rg_idx_when_earlier_shard_changed_with_empty_row_groups(tmp_path, monkeypatch, inventory_matches):
    # Shard 0 has 1 empty + 3 nonempty row groups (originally 2, changed before resume).
    # Shard 1 has [nonempty, empty, nonempty, nonempty].
    _write_shards(tmp_path, monkeypatch, [
        [[], ["s0a"], ["s0b"], ["s0c"]],
        [["s1a"], [], ["s1b"], ["s1c"]],
        [["s2a"], ["s2b"]],
    ])
    # Checkpoint saved at shard 1, physical rg_idx=2 ("s1b"), stale global_rg_idx=3 (from old shard 0).
    # With inventory_matches=False (RLM digest mismatch or base_train default), loader must rebase
    # using current shards: shard 0 has 3 nonempty, shard 1 up to rg 2 has 2 nonempty -> next is global 5.
    cursor = {"pq_idx": 1, "rg_idx": 2, "epoch": 1, "global_rg_idx": 3}

    r0 = _collect_rank_cursors(monkeypatch, "train", 0, 2, 1, resume_state_dict=cursor, inventory_matches=inventory_matches)
    r1 = _collect_rank_cursors(monkeypatch, "train", 1, 2, 2, resume_state_dict=cursor, inventory_matches=inventory_matches)

    # Global 5 ("s1c" at shard 1 rg 3) -> rank 1; global 6 ("s2a" at shard 2 rg 0) -> rank 0; global 7 ("s2b") -> rank 1.
    assert r1 == [(["s1c"], (1, 3, 1, 5)), (["s2b"], (2, 1, 1, 7))]
    assert r0 == [(["s2a"], (2, 0, 1, 6))]


def test_resume_empty_remainder_in_first_pass_rolls_to_next_epoch(tmp_path, monkeypatch):
    _write_shards(tmp_path, monkeypatch, [
        [["a"], ["b"], ["c"]],
    ])
    # Resume after rg 1 ("b"), so only rg 2 ("c", global 2) remains in epoch 1 -> rank 0 gets it,
    # rank 1 has an empty remainder in first_pass and must roll cleanly into epoch 2.
    cursor = {"pq_idx": 0, "rg_idx": 1, "epoch": 1, "global_rg_idx": 1}
    r1 = _collect_rank_cursors(monkeypatch, "train", 1, 2, 1, resume_state_dict=cursor, inventory_matches=True)
    assert r1 == [(["b"], (0, 1, 2, 1))]


def test_worker_with_zero_batches_in_full_pass_raises_clear_error(tmp_path, monkeypatch):
    _write_shards(tmp_path, monkeypatch, [
        [["only_one"]],
        [[]],
    ])
    # Fresh run: rank 0 succeeds, rank 1 fails after one full pass.
    r0 = _collect_rank_cursors(monkeypatch, "train", 0, 2, 2)
    assert [c for _, c in r0] == [(0, 0, 1, 0), (0, 0, 2, 0)]

    with pytest.raises(ValueError, match=r"train.*1 nonempty row group.*2 workers"):
        _collect_rank_cursors(monkeypatch, "train", 1, 2, 1)

    # Resume after the single row group: first_pass rolls cleanly to epoch 2, then full pass raises.
    cursor = {"pq_idx": 0, "rg_idx": 0, "epoch": 1, "global_rg_idx": 0}
    with pytest.raises(ValueError, match=r"train.*1 nonempty row group.*2 workers"):
        _collect_rank_cursors(monkeypatch, "train", 1, 2, 1, resume_state_dict=cursor, inventory_matches=True)

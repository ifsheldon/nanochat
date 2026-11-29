"""
Distributed dataloaders for pretraining.

BOS-aligned bestfit:
   - Every row starts with BOS token
   - Documents packed using best-fit algorithm to minimize cropping
   - When no document fits remaining space, crops a document to fill exactly
   - 100% utilization (no padding), ~35% tokens cropped at T=2048

Compared to the original tokenizing_distributed_data_loader:
BOS-aligned loses ~35% of tokens to cropping, but ensures that
there are fewer "confusing" tokens in the train/val batches as every token can
now attend back to the BOS token and sees the full context of the document.

Fallback to the original if you have very limited data AND long documents:
https://github.com/karpathy/nanochat/blob/3c3a3d7/nanochat/dataloader.py#L78-L117
"""

import torch
import pyarrow.parquet as pq

from nanochat.common import get_dist_info
from nanochat.dataset import list_parquet_files

def _nonempty_row_groups(pf):
    """Return physical row-group indices in `pf` that contain at least one row."""
    return [i for i in range(pf.num_row_groups) if pf.metadata.row_group(i).num_rows > 0]


def _document_batches(split, resume_state_dict, tokenizer_batch_size, inventory_matches=False):
    """
    Infinite iterator over document batches (list of text strings) from parquet files.

    Handles DDP sharding across shard boundaries and approximate resume. Each yield is
    (text_batch, (pq_idx, rg_idx, epoch, global_rg_idx)) where text_batch is a list of
    document strings, indices track position for resumption, and epoch counts how many
    times we've cycled through the dataset (starts at 1).
    """
    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()

    parquet_paths = list_parquet_files()
    assert len(parquet_paths) != 0, "No dataset parquet files found, did you run dataset.py?"
    parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]

    resume_pq_idx = resume_state_dict["pq_idx"] if resume_state_dict is not None else 0
    resume_rg_idx = resume_state_dict["rg_idx"] if resume_state_dict is not None else None
    resume_epoch = resume_state_dict.get("epoch", 1) if resume_state_dict is not None else 1
    resume_global_rg_idx = resume_state_dict.get("global_rg_idx") if resume_state_dict is not None else None
    first_pass = True
    epoch = resume_epoch
    global_rg_idx = 0

    while True:  # iterate infinitely (multi-epoch)
        pq_idx = resume_pq_idx if first_pass else 0
        full_pass = (not first_pass) or (resume_state_dict is None)
        yielded_in_pass = 0
        while pq_idx < len(parquet_paths):
            filepath = parquet_paths[pq_idx]
            pf = pq.ParquetFile(filepath)
            nonempty_rgs = _nonempty_row_groups(pf)
            if first_pass and (resume_rg_idx is not None) and (pq_idx == resume_pq_idx):
                if inventory_matches and (resume_global_rg_idx is not None):
                    local_before = sum(1 for idx in nonempty_rgs if idx < resume_rg_idx)
                    shard_start_global_rg = resume_global_rg_idx - local_before
                else:
                    shard_start_global_rg = sum(
                        len(_nonempty_row_groups(pq.ParquetFile(path)))
                        for path in parquet_paths[:pq_idx]
                    )
                start_local = sum(1 for idx in nonempty_rgs if idx <= resume_rg_idx)
                resume_rg_idx = None  # only do this once
            else:
                shard_start_global_rg = global_rg_idx
                start_local = 0

            current_global_rg = shard_start_global_rg + start_local
            rg_offset = (ddp_rank - current_global_rg) % ddp_world_size
            for local_pos in range(start_local + rg_offset, len(nonempty_rgs), ddp_world_size):
                rg_idx = nonempty_rgs[local_pos]
                batch_global_rg_idx = shard_start_global_rg + local_pos
                rg = pf.read_row_group(rg_idx)
                batch = rg.column('text').to_pylist()
                for i in range(0, len(batch), tokenizer_batch_size):
                    yielded_in_pass += 1
                    yield batch[i:i+tokenizer_batch_size], (pq_idx, rg_idx, epoch, batch_global_rg_idx)
            global_rg_idx = shard_start_global_rg + len(nonempty_rgs)
            pq_idx += 1

        if yielded_in_pass == 0 and full_pass:
            raise ValueError(
                f"Split {split!r} has {global_rg_idx} nonempty row groups for {ddp_world_size} workers "
                f"(rank {ddp_rank} received zero batches in a full pass)"
            )
        first_pass = False
        epoch += 1
        global_rg_idx = 0


def tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer, B, T, split,
    tokenizer_threads=4, tokenizer_batch_size=128,
    device="cuda", resume_state_dict=None,
    buffer_size=1000, crop_long_documents=True,
    inventory_matches=False,
):
    """
    BOS-aligned dataloader with Best-Fit Cropping.

    Reduces token waste compared to simple greedy cropping by searching a buffer
    for documents that fit well, while maintaining 100% utilization (no padding).

    Algorithm for each row:
    1. From buffered docs, pick the LARGEST doc that fits entirely
    2. Repeat until no doc fits
    3. When nothing fits, crop a doc to fill remaining space exactly

    A document longer than a row can never fit, so by default it is cropped to
    exactly one row when it enters the buffer. It is then the largest candidate
    for the next empty row and becomes a whole single-document row. Without
    this (crop_long_documents=False), such documents wait in the buffer until
    they fill it, and best-fit then searches only the freshly loaded documents.

    Key properties:
    - Every row starts with BOS
    - 100% utilization (no padding, every token is trained on)
    - Approximately 35% of all tokens are discarded due to cropping
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"

    row_capacity = T + 1
    batches = _document_batches(split, resume_state_dict, tokenizer_batch_size, inventory_matches)
    bos_token = tokenizer.get_bos_token_id()
    doc_buffer = []
    pq_idx, rg_idx, epoch, global_rg_idx = 0, 0, 1, 0

    def refill_buffer():
        nonlocal pq_idx, rg_idx, epoch, global_rg_idx
        doc_batch, cursor = next(batches)
        if len(cursor) == 3:
            pq_idx, rg_idx, epoch = cursor
        else:
            pq_idx, rg_idx, epoch, global_rg_idx = cursor
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
        for tokens in token_lists:
            doc_buffer.append(tokens[:row_capacity] if crop_long_documents else tokens)

    # Pre-allocate buffers once: layout is [inputs (B*T) | targets (B*T)]
    # This gives us contiguous views and a single HtoD transfer
    use_cuda = torch.device(device).type == "cuda"
    row_buffer = torch.empty((B, row_capacity), dtype=torch.long) # for building rows without creating Python lists
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda) # staging area (CPU)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device) # on-device buffer
    cpu_inputs = cpu_buffer[:B * T].view(B, T) # a few views into these buffers just for convenience
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    inputs = gpu_buffer[:B * T].view(B, T)
    targets = gpu_buffer[B * T:].view(B, T)
    copy_event = torch.cuda.Event() if use_cuda and torch.cuda.is_available() else None
    copy_pending = False

    while True:
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                # Ensure buffer has documents
                while len(doc_buffer) < buffer_size:
                    refill_buffer()

                remaining = row_capacity - pos

                # Find largest doc that fits entirely
                best_idx = -1
                best_len = 0
                for i, doc in enumerate(doc_buffer):
                    doc_len = len(doc)
                    if doc_len <= remaining and doc_len > best_len:
                        best_idx = i
                        best_len = doc_len

                if best_idx >= 0:
                    doc = doc_buffer.pop(best_idx)
                    doc_len = len(doc)
                    row_buffer[row_idx, pos:pos + doc_len] = torch.tensor(doc, dtype=torch.long)
                    pos += doc_len
                else:
                    # No doc fits - crop shortest in buffer to fill remaining and minimize waste
                    shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                    doc = doc_buffer.pop(shortest_idx)
                    row_buffer[row_idx, pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                    pos += remaining

        # Wait for the previous non-blocking HtoD transfer before overwriting the pinned staging buffer
        if copy_pending:
            copy_event.synchronize()
            copy_pending = False

        # Copy to pinned CPU buffer, then single HtoD transfer
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])

        state_dict = {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch, "global_rg_idx": global_rg_idx}

        # Single HtoD copy into persistent GPU buffer and yield
        gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)
        if copy_event is not None:
            copy_device = gpu_buffer.device if gpu_buffer.device.type == "cuda" else device
            copy_event.record(torch.cuda.current_stream(copy_device))
            copy_pending = True
        yield inputs, targets, state_dict

def tokenizing_distributed_data_loader_bos_bestfit(*args, **kwargs):
    """Helper that omits state_dict from yields."""
    for inputs, targets, state_dict in tokenizing_distributed_data_loader_with_state_bos_bestfit(*args, **kwargs):
        yield inputs, targets

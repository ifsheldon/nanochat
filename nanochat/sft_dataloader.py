"""BOS-aligned SFT batches that prefer complete conversations over truncation."""

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
import itertools
import math
import random
import re
from types import MappingProxyType

import torch

from nanochat.sft_training import LossWeighting


@dataclass(frozen=True)
class SFTDataState:
    consumed: int
    epoch: int


@dataclass(frozen=True)
class EpisodeShape:
    """Microbatches of one episode length inside every optimizer update."""

    cycles: int
    batch_size: int
    microbatches: int

    def __post_init__(self):
        for name in ("cycles", "batch_size", "microbatches"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Episode shape {name} must be a positive integer")


def parse_episode_mix(text: str) -> tuple[EpisodeShape, ...]:
    """Parse comma-separated CYCLESxBATCH:MICROBATCHES entries.

    '4x8:29,12x2:2,24x1:2' means that each optimizer update holds 29
    microbatches of 8 four-cycle episodes, 2 of 2 twelve-cycle episodes, and
    2 of 1 twenty-four-cycle episode. One entry selects a single episode
    length. Cycle counts must be distinct; shapes are returned shortest first.
    """
    shapes = []
    for entry in text.split(","):
        match = re.fullmatch(r"\s*(\d+)x(\d+):(\d+)\s*", entry)
        if match is None:
            raise ValueError(f"Episode mix entry must look like CYCLESxBATCH:MICROBATCHES, got {entry!r}")
        shapes.append(EpisodeShape(*map(int, match.groups())))
    return _ordered_shapes(shapes)


def _ordered_shapes(episode_mix) -> tuple[EpisodeShape, ...]:
    shapes = tuple(sorted(episode_mix, key=lambda shape: shape.cycles))
    if not shapes:
        raise ValueError("Episode mix must contain at least one shape")
    if len({shape.cycles for shape in shapes}) != len(shapes):
        raise ValueError("Episode mix cycle counts must be distinct")
    return shapes


def episode_mix_chunks(episode_mix) -> int:
    """Chunks one worker processes per optimizer update; multiply by text_length for text tokens."""
    return sum(shape.cycles * shape.batch_size * shape.microbatches for shape in episode_mix)


def sft_data_loader_bos_bestfit(
    dataset, tokenizer, batch_size: int, sequence_len: int, device: torch.device,
    rank: int = 0, world_size: int = 1, buffer_size: int = 100, *,
    crop_long_conversations: bool = False,
):
    """Yield inputs, assistant-only targets, and dataset progress.

    Pack complete conversations first. With crop_long_conversations=True,
    conversations longer than a row are truncated to row_capacity on arrival so
    they immediately fill the next empty row without accumulating in the buffer.
    With crop_long_conversations=False, full lengths are buffered and only an
    empty row truncates the shortest buffered conversation. Exclude
    conversations without a supervised target in their usable prefix, counting
    them as consumed.
    """
    if batch_size < 1 or sequence_len < 1 or buffer_size < 1:
        raise ValueError("SFT batch size, sequence length, and buffer size must be positive")
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("SFT rank must be in [0, world_size) with positive world_size")
    dataset_size = len(dataset)
    if dataset_size < world_size:
        raise ValueError("SFT dataset must contain at least one conversation per rank")

    row_capacity = sequence_len + 1
    bos_token = tokenizer.get_bos_token_id()
    conv_buffer = []
    cursor = rank
    consumed = rank
    epoch = 1
    # The cursor advances cyclically by world_size, matching the original loader.
    cycle_length = dataset_size // math.gcd(dataset_size, world_size)
    consecutive_skips = 0

    def refill_buffer():
        nonlocal cursor, consumed, epoch, consecutive_skips
        while len(conv_buffer) < buffer_size:
            ids, mask = tokenizer.render_conversation(dataset[cursor], max_tokens=None)
            cursor += world_size
            if cursor >= dataset_size:
                cursor %= dataset_size
                epoch += 1

            if crop_long_conversations:
                ids, mask = ids[:row_capacity], mask[:row_capacity]
            if not any(mask[1:row_capacity]):
                consumed += world_size
                consecutive_skips += 1
                if consecutive_skips >= cycle_length:
                    raise ValueError(
                        f"SFT rank {rank} has no supervised targets within the "
                        f"{sequence_len}-token context in its dataset cycle"
                    )
                continue
            consecutive_skips = 0
            conv_buffer.append((ids, mask))

    while True:
        rows, mask_rows = [], []
        for _ in range(batch_size):
            row, mask_row = [], []
            while len(row) < row_capacity:
                refill_buffer()
                remaining = row_capacity - len(row)
                best_idx = None
                best_len = 0
                for i, (conv, _) in enumerate(conv_buffer):
                    if best_len < len(conv) <= remaining:
                        best_idx, best_len = i, len(conv)

                if best_idx is not None:
                    conv, conv_mask = conv_buffer.pop(best_idx)
                    row.extend(conv)
                    mask_row.extend(conv_mask)
                    consumed += world_size
                elif not row:
                    # No complete conversation fits even an empty row.
                    shortest_idx = min(range(len(conv_buffer)), key=lambda i: len(conv_buffer[i][0]))
                    conv, conv_mask = conv_buffer.pop(shortest_idx)
                    row.extend(conv[:row_capacity])
                    mask_row.extend(conv_mask[:row_capacity])
                    consumed += world_size
                else:
                    # Keep the remaining conversations intact for subsequent rows.
                    row.extend([bos_token] * remaining)
                    mask_row.extend([0] * remaining)
            rows.append(row)
            mask_rows.append(mask_row)

        yield _pack_batch_tensors(rows, mask_rows, device) + (SFTDataState(consumed=consumed, epoch=epoch),)


def _pack_batch_tensors(rows, mask_rows, device: torch.device):
    """Convert padded token and mask rows into device input and target tensors."""
    use_cuda = device.type == "cuda"
    batch_tensor = torch.tensor(rows, dtype=torch.long, pin_memory=use_cuda)
    inputs = batch_tensor[:, :-1].to(device=device, dtype=torch.int32, non_blocking=use_cuda).contiguous()
    targets = batch_tensor[:, 1:].to(device=device, dtype=torch.int64, non_blocking=use_cuda).contiguous()
    mask_tensor = torch.tensor(mask_rows, dtype=torch.int8, pin_memory=use_cuda).to(device, non_blocking=use_cuda)
    targets[mask_tensor[:, 1:] == 0] = -1
    return inputs, targets


def sft_mixed_episode_loader(
    dataset, tokenizer, text_length: int, episode_mix, device: torch.device,
    rank: int = 0, world_size: int = 1, buffer_size: int = 100, *,
    allow_wrap: bool = True,
):
    """Yield inputs, assistant-only targets, and progress for mixed episode lengths.

    Each conversation is routed, when it is read, to the shortest episode
    length that holds it whole. A conversation too long for a shorter episode
    therefore never waits in the shorter episodes' buffer. A longer episode
    opens with a waiting conversation from the highest nonempty long bucket
    (FIFO), when there is one, and the rest of it is filled best-fit from that
    length and all shorter ones. A conversation longer than the longest episode
    is truncated to it, or skipped and counted as consumed when no supervised
    target would remain.

    With allow_wrap=False, the dataset cursor makes at most one pass across all
    yielded microbatches and stops cleanly instead of repeating examples.
    """
    if text_length < 1 or buffer_size < 1:
        raise ValueError("SFT text length and buffer size must be positive")
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("SFT rank must be in [0, world_size) with positive world_size")
    dataset_size = len(dataset)
    if dataset_size < world_size:
        raise ValueError("SFT dataset must contain at least one conversation per rank")

    shapes = _ordered_shapes(episode_mix)
    capacities = [shape.cycles * text_length + 1 for shape in shapes]
    order = sorted((
        ((index + 0.5) / shape.microbatches, level)
        for level, shape in enumerate(shapes) for index in range(shape.microbatches)
    ))
    pattern = [level for _, level in order]
    bos_token = tokenizer.get_bos_token_id()
    # waiting[0] is the best-fit buffer of the shortest length; longer levels are unbounded queues.
    waiting = [[] for _ in shapes]
    cursor = rank
    consumed = rank
    epoch = 1
    cycle_length = dataset_size // math.gcd(dataset_size, world_size)
    reads_total = 0
    exhausted = False
    yielded = 0

    def refill_buffer():
        nonlocal cursor, consumed, epoch, reads_total, exhausted
        if exhausted:
            return
        skips = 0
        reads = 0
        while len(waiting[0]) < buffer_size and reads < cycle_length:
            if not allow_wrap and reads_total >= cycle_length:
                exhausted = True
                break
            ids, mask = tokenizer.render_conversation(dataset[cursor], max_tokens=None)
            cursor += world_size
            reads += 1
            reads_total += 1
            if cursor >= dataset_size:
                cursor %= dataset_size
                epoch += 1
                if not allow_wrap:
                    exhausted = True

            ids, mask = ids[:capacities[-1]], mask[:capacities[-1]]
            if not any(mask[1:]):
                consumed += world_size
                skips += 1
                if skips >= cycle_length:
                    raise ValueError(
                        f"SFT rank {rank} has no supervised targets within the "
                        f"{shapes[-1].cycles}-cycle episode in its dataset cycle"
                    )
                if exhausted:
                    break
                continue
            skips = 0
            level = next(i for i, capacity in enumerate(capacities) if len(ids) <= capacity)
            waiting[level].append((ids, mask))
            if exhausted:
                break

    def pop_long_fifo(level):
        nonlocal consumed
        for src in range(level, 0, -1):
            if waiting[src]:
                conv, conv_mask = waiting[src].pop(0)
                consumed += world_size
                return conv, conv_mask
        return None

    def build_row(level):
        nonlocal consumed
        capacity = capacities[level]
        row, mask_row = [], []
        while len(row) < capacity:
            if not row and level > 0:
                opened = pop_long_fifo(level)
                if opened is not None:
                    row.extend(opened[0])
                    mask_row.extend(opened[1])
                    continue

            if len(waiting[0]) < buffer_size and (
                level == 0 or not allow_wrap or not any(waiting[1:level + 1])
            ):
                refill_buffer()

            if not row and level > 0:
                opened = pop_long_fifo(level)
                if opened is not None:
                    row.extend(opened[0])
                    mask_row.extend(opened[1])
                    continue

            remaining = capacity - len(row)
            best = None
            for pool in range(level + 1):
                for i, (conv, _) in enumerate(waiting[pool]):
                    if len(conv) <= remaining and (best is None or len(conv) > best[0]):
                        best = (len(conv), pool, i)

            if best is not None:
                conv, conv_mask = waiting[best[1]].pop(best[2])
                row.extend(conv)
                mask_row.extend(conv_mask)
                consumed += world_size
            elif not row:
                if not allow_wrap and exhausted:
                    if yielded > 0:
                        return None
                    if consumed > rank:
                        raise ValueError(
                            f"SFT rank {rank} exhausted validation dataset after {consumed - rank} examples "
                            f"before filling a {shapes[level].cycles}-cycle episode"
                        )
                raise ValueError(
                    f"SFT rank {rank} has no conversation that fits a {shapes[level].cycles}-cycle episode"
                )
            else:
                row.extend([bos_token] * remaining)
                mask_row.extend([0] * remaining)
        return row, mask_row

    for level in itertools.cycle(pattern):
        built = []
        for _ in range(shapes[level].batch_size):
            item = build_row(level)
            if item is None:
                return
            built.append(item)
        rows, mask_rows = zip(*built)
        inputs, targets = _pack_batch_tensors(rows, mask_rows, device)
        yielded += 1
        yield inputs, targets, SFTDataState(consumed=consumed, epoch=epoch)


@dataclass(frozen=True)
class PlannedMicrobatch:
    """One static-(cycles, batch_size) microbatch referencing dataset indices."""

    cycles: int
    batch_size: int
    rows: tuple[tuple[int, ...], ...]
    allocated_text_positions: int


@dataclass(frozen=True)
class PlannedSFTUpdate:
    """One planned optimizer update and its dataset consumption count."""

    microbatches: tuple[PlannedMicrobatch, ...]
    allocated_text_positions: int
    consumed_after_update: int


@dataclass(frozen=True)
class RenderedSFTUpdate:
    """Lazily rendered CPU/device microbatches for one planned update."""

    batches: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    data_state: SFTDataState
    allocated_text_positions: int
    non_padding_text_positions: int


@dataclass(frozen=True)
class SFTEpochPlan:
    """Single-pass, uniformly interleaved SFT epoch plan over static microbatches."""

    shapes: tuple[EpisodeShape, ...]
    text_length: int
    target_batch_size: int
    dataset_size: int
    rank: int
    world_size: int
    cycle_length: int
    eligible_conversations: int
    skipped_unsupervised: int
    complete_base_updates: int
    microbatches_by_cycles: Mapping[int, int]
    surplus_long_rows_by_cycles: Mapping[int, int]
    planned_updates: int
    active_updates: int
    skipped_zero_weight_updates: int
    total_allocated_text_positions: int
    min_allocated_text_positions: int
    max_allocated_text_positions: int
    updates: tuple[PlannedSFTUpdate, ...]


class _PlannedPool:
    """Index-only packing pool with O(1) FIFO long-bucket pop and bitset best-fit."""

    def __init__(self, capacities: list[int], dataset_size: int):
        self.capacities = capacities
        self.buckets_fifo = [deque() for _ in capacities]
        self.by_len = {}
        self.active_count = {}
        self.words = [0] * ((capacities[-1] >> 6) + 1)
        self.used = bytearray(dataset_size)

    def add(self, idx: int, length: int, level: int):
        self.buckets_fifo[level].append((idx, length))
        q = self.by_len.get(length)
        if q is None:
            q = deque()
            self.by_len[length] = q
        q.append(idx)
        prev = self.active_count.get(length, 0)
        self.active_count[length] = prev + 1
        if prev == 0:
            self.words[length >> 6] |= 1 << (length & 63)

    def _consume(self, idx: int, length: int):
        self.used[idx] = 1
        rem = self.active_count[length] - 1
        self.active_count[length] = rem
        if rem == 0:
            self.words[length >> 6] &= ~(1 << (length & 63))

    def _best_len(self, max_len: int) -> int:
        if max_len <= 0:
            return 0
        w_idx = max_len >> 6
        masked = self.words[w_idx] & ((1 << ((max_len & 63) + 1)) - 1)
        if masked:
            return (w_idx << 6) + masked.bit_length() - 1
        for w in range(w_idx - 1, -1, -1):
            word = self.words[w]
            if word:
                return (w << 6) + word.bit_length() - 1
        return 0

    def _pop_fifo_long(self, level: int):
        for src in range(level, 0, -1):
            fifo = self.buckets_fifo[src]
            while fifo and self.used[fifo[0][0]]:
                fifo.popleft()
            if fifo:
                idx, length = fifo.popleft()
                self._consume(idx, length)
                return idx, length
        return None

    def _pop_best_fit(self, max_len: int):
        length = self._best_len(max_len)
        if length == 0:
            return None
        q = self.by_len[length]
        while True:
            idx = q.popleft()
            if not self.used[idx]:
                self._consume(idx, length)
                return idx, length

    def build_row(self, level: int):
        capacity = self.capacities[level]
        row_entries = []
        row_len = 0
        while row_len < capacity:
            if row_len == 0 and level > 0:
                opened = self._pop_fifo_long(level)
                if opened is not None:
                    idx, length = opened
                    row_entries.append(idx)
                    row_len += length
                    continue
            best = self._pop_best_fit(capacity - row_len)
            if best is not None:
                idx, length = best
                row_entries.append(idx)
                row_len += length
            elif row_len == 0:
                return None
            else:
                break
        return tuple(row_entries)


def _chunk_and_pad_microbatches(rows: list[tuple[int, ...]], shape: EpisodeShape, text_length: int) -> list[PlannedMicrobatch]:
    alloc = shape.cycles * shape.batch_size * text_length
    microbatches = []
    for start in range(0, len(rows), shape.batch_size):
        chunk = list(rows[start:start + shape.batch_size])
        while len(chunk) < shape.batch_size:
            chunk.append(())
        microbatches.append(PlannedMicrobatch(
            cycles=shape.cycles,
            batch_size=shape.batch_size,
            rows=tuple(chunk),
            allocated_text_positions=alloc,
        ))
    return microbatches


def _has_positive_loss_weight(microbatches: list[PlannedMicrobatch], loss_config) -> bool:
    if not microbatches:
        return False
    if loss_config is None or loss_config.mode is not LossWeighting.GROUP_TOKEN:
        return True
    present_cycles = {mb.cycles for mb in microbatches}
    return sum(loss_config.group_weights[c] for c in present_cycles) > 0


def plan_sft_epoch(
    dataset, tokenizer, text_length: int, episode_mix, total_batch_size: int,
    loss_config=None, rank: int = 0, world_size: int = 1, shuffle_seed: int | None = None,
) -> SFTEpochPlan:
    """Scan the dataset once and build a uniformly interleaved full-budget epoch plan.

    Best-fit packing builds rows from the longest conversations down to the
    shortest, so build order is a length ordering. With shuffle_seed, rows are
    shuffled within each episode shape before they are grouped into
    microbatches, so every update draws an even mix of conversation lengths.
    """
    if text_length < 1 or total_batch_size < 1:
        raise ValueError("SFT text length and total batch size must be positive")
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("SFT rank must be in [0, world_size) with positive world_size")
    dataset_size = len(dataset)
    if dataset_size < world_size:
        raise ValueError("SFT dataset must contain at least one conversation per rank")

    shapes = _ordered_shapes(episode_mix)
    capacities = [shape.cycles * text_length + 1 for shape in shapes]
    max_capacity = capacities[-1]
    cycle_length = dataset_size // math.gcd(dataset_size, world_size)
    pool = _PlannedPool(capacities, dataset_size)

    eligible = 0
    skipped_unsupervised = 0
    cursor = rank
    for _ in range(cycle_length):
        entry_idx = cursor
        cursor = (cursor + world_size) % dataset_size
        ids, mask = tokenizer.render_conversation(dataset[entry_idx], max_tokens=None)
        ids, mask = ids[:max_capacity], mask[:max_capacity]
        if not any(mask[1:]):
            skipped_unsupervised += 1
            continue
        length = len(ids)
        level = next(i for i, cap in enumerate(capacities) if length <= cap)
        pool.add(entry_idx, length, level)
        eligible += 1

    if eligible == 0:
        raise ValueError(
            f"SFT rank {rank} has no supervised targets within the "
            f"{shapes[-1].cycles}-cycle episode in its dataset cycle"
        )

    base_rows = [[] for _ in shapes]
    complete_base_updates = 0
    while True:
        full_base = True
        for level, shape in enumerate(shapes):
            needed = shape.batch_size * shape.microbatches
            for _ in range(needed):
                row = pool.build_row(level)
                if row is None:
                    full_base = False
                    break
                base_rows[level].append(row)
        if not full_base:
            break
        complete_base_updates += 1

    surplus_rows = [[] for _ in shapes]
    for level in range(len(shapes)):
        while (row := pool.build_row(level)) is not None:
            surplus_rows[level].append(row)

    all_rows = [base_rows[level] + surplus_rows[level] for level in range(len(shapes))]
    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed)
        for rows in all_rows:
            rng.shuffle(rows)
    microbatches_by_level = [
        _chunk_and_pad_microbatches(all_rows[level], shape, text_length)
        for level, shape in enumerate(shapes)
    ]
    total_allocated = sum(
        mb.allocated_text_positions for mbs in microbatches_by_level for mb in mbs
    )
    planned_updates = max(1, round(total_allocated / total_batch_size))

    buckets = [[] for _ in range(planned_updates)]
    update_alloc = [0] * planned_updates
    for level in range(1, len(shapes)):
        mbs = microbatches_by_level[level]
        count = len(mbs)
        for k, mb in enumerate(mbs):
            update_idx = min(planned_updates - 1, ((2 * k + 1) * planned_updates) // (2 * count))
            buckets[update_idx].append((level, mb))
            update_alloc[update_idx] += mb.allocated_text_positions

    short_mbs = microbatches_by_level[0]
    short_count = len(short_mbs)
    if short_count > 0:
        short_alloc = shapes[0].cycles * shapes[0].batch_size * text_length
        short_per_update = [0] * planned_updates
        for k in range(short_count):
            ideal = (k + 0.5) * planned_updates / short_count
            best_u = min(
                range(planned_updates),
                key=lambda u: (update_alloc[u] - total_batch_size, abs((u + 0.5) - ideal), u),
            )
            short_per_update[best_u] += 1
            update_alloc[best_u] += short_alloc
        pos = 0
        for u, count in enumerate(short_per_update):
            if count > 0:
                buckets[u] = [(0, mb) for mb in short_mbs[pos:pos + count]] + buckets[u]
                pos += count

    active_raw = []
    skipped_zero_weight = 0
    for u in range(planned_updates):
        ordered_mbs = [mb for _, mb in sorted(buckets[u], key=lambda item: item[0])]
        if not ordered_mbs:
            continue
        if not _has_positive_loss_weight(ordered_mbs, loss_config):
            skipped_zero_weight += 1
            continue
        active_raw.append(ordered_mbs)

    if not active_raw:
        raise ValueError("Planned SFT epoch has no updates with positive loss weight")

    updates = []
    cum_entries = 0
    for idx, ordered_mbs in enumerate(active_raw):
        entries_in_update = sum(len(row) for mb in ordered_mbs for row in mb.rows)
        cum_entries += entries_in_update
        if idx == len(active_raw) - 1:
            cum_entries = cycle_length
        alloc_sum = sum(mb.allocated_text_positions for mb in ordered_mbs)
        updates.append(PlannedSFTUpdate(
            microbatches=tuple(ordered_mbs),
            allocated_text_positions=alloc_sum,
            consumed_after_update=cum_entries * world_size,
        ))

    allocs = [u.allocated_text_positions for u in updates]
    microbatches_by_cycles = {
        shape.cycles: len(microbatches_by_level[level])
        for level, shape in enumerate(shapes)
    }
    surplus_long_rows_by_cycles = {
        shape.cycles: len(all_rows[level]) - complete_base_updates * shape.microbatches * shape.batch_size
        for level, shape in enumerate(shapes) if level > 0
    }
    return SFTEpochPlan(
        shapes=shapes,
        text_length=text_length,
        target_batch_size=total_batch_size,
        dataset_size=dataset_size,
        rank=rank,
        world_size=world_size,
        cycle_length=cycle_length,
        eligible_conversations=eligible,
        skipped_unsupervised=skipped_unsupervised,
        complete_base_updates=complete_base_updates,
        microbatches_by_cycles=MappingProxyType(microbatches_by_cycles),
        surplus_long_rows_by_cycles=MappingProxyType(surplus_long_rows_by_cycles),
        planned_updates=planned_updates,
        active_updates=len(updates),
        skipped_zero_weight_updates=skipped_zero_weight,
        total_allocated_text_positions=total_allocated,
        min_allocated_text_positions=min(allocs),
        max_allocated_text_positions=max(allocs),
        updates=tuple(updates),
    )


def render_sft_planned_updates(plan: SFTEpochPlan, dataset, tokenizer, device: torch.device):
    """Lazily render planned microbatches for each update, wrapping cleanly across epochs."""
    bos_token = tokenizer.get_bos_token_id()
    max_capacity = plan.shapes[-1].cycles * plan.text_length + 1
    epoch_stride = plan.cycle_length * plan.world_size
    for epoch in itertools.count(1):
        base_consumed = (epoch - 1) * epoch_stride + plan.rank
        for planned_update in plan.updates:
            rendered_batches = []
            non_padding = 0
            for mb in planned_update.microbatches:
                capacity = mb.cycles * plan.text_length + 1
                rows, mask_rows = [], []
                for row_entries in mb.rows:
                    if not row_entries:
                        rows.append([bos_token] * capacity)
                        mask_rows.append([0] * capacity)
                        continue
                    row, mask_row = [], []
                    for idx in row_entries:
                        ids, mask = tokenizer.render_conversation(dataset[idx], max_tokens=None)
                        ids, mask = ids[:max_capacity], mask[:max_capacity]
                        row.extend(ids)
                        mask_row.extend(mask)
                    non_padding += min(len(row), mb.cycles * plan.text_length)
                    remaining = capacity - len(row)
                    if remaining > 0:
                        row.extend([bos_token] * remaining)
                        mask_row.extend([0] * remaining)
                    rows.append(row)
                    mask_rows.append(mask_row)
                rendered_batches.append(_pack_batch_tensors(rows, mask_rows, device))
            yield RenderedSFTUpdate(
                batches=tuple(rendered_batches),
                data_state=SFTDataState(
                    consumed=base_consumed + planned_update.consumed_after_update,
                    epoch=epoch,
                ),
                allocated_text_positions=planned_update.allocated_text_positions,
                non_padding_text_positions=non_padding,
            )

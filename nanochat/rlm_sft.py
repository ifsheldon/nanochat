"""Assistant-only supervised fine-tuning of recurrent latent memory episodes."""

from collections import Counter
import math
import time

import torch

from nanochat.rlm_training import require_finite_gradients, require_finite_state, synchronize
from nanochat.sft_training import LossWeighting, SFTLossConfig
from nanochat.training_runtime import require_finite_loss


def eom_supervision(targets, text_length, cycles):
    """Supervise a cycle's EOM readout only when its chunk's first token is supervised.

    Each cycle keeps the pretraining layout [memory] [EOM] [text] [summary], and
    the EOM slot predicts the first input token of its chunk. Targets are the
    inputs shifted left with -1 on unsupervised positions, so that first token
    is supervised exactly when the previous chunk's final target is not masked.
    The first chunk starts with BOS, which is never an assistant token.
    """
    if targets.ndim != 2 or targets.size(1) != cycles * text_length:
        raise ValueError("SFT targets must have shape [batch, cycles * text_length]")
    valid = torch.zeros((targets.size(0), cycles), dtype=torch.bool, device=targets.device)
    if cycles > 1:
        boundaries = torch.arange(1, cycles, device=targets.device) * text_length - 1
        valid[:, 1:] = targets[:, boundaries].ne(-1)
    return valid


def sft_episode_loss(forward_cycle, inputs, targets, text_length, cycles):
    """Average the loss over supervised text targets and supervised EOM readouts."""
    if inputs.ndim != 2 or inputs.shape != targets.shape:
        raise ValueError("Episode inputs and targets must have matching [batch, text] shapes")
    if inputs.shape[1] != cycles * text_length:
        raise ValueError("Episode length does not match cycles * text_length")
    eom_valid = eom_supervision(targets, text_length, cycles)
    memory = None
    sums = []
    counts = []
    for cycle in range(cycles):
        start = cycle * text_length
        stop = start + text_length
        chunk_targets = targets[:, start:stop]
        result = forward_cycle(
            inputs[:, start:stop], memory=memory,
            targets=chunk_targets, loss_reduction="none",
            write_memory=cycle < cycles - 1,
        )
        # Masked text positions already contribute zero through ignore_index.
        losses = result.loss.reshape(inputs.shape[0], text_length + 1)
        weight = eom_valid[:, cycle].to(losses.dtype)
        sums.append((losses[:, 0] * weight).sum() + losses[:, 1:].sum())
        counts.append(eom_valid[:, cycle].sum() + chunk_targets.ne(-1).sum())
        memory = result.memory
    cycle_sums = torch.stack(sums)
    cycle_counts = torch.stack(counts)
    total_count = cycle_counts.sum()
    if total_count.item() == 0:
        raise ValueError("SFT microbatch has no supervised targets")
    return cycle_sums.sum() / total_count, cycle_sums.detach(), cycle_counts


def _episode_cycles(inputs, targets, text_length):
    if inputs.ndim != 2 or inputs.shape != targets.shape:
        raise ValueError("Episode inputs and targets must have matching [batch, text] shapes")
    if inputs.size(1) == 0 or inputs.size(1) % text_length:
        raise ValueError("Episode width must be a positive multiple of text_length")
    return inputs.size(1) // text_length


def _stage_microbatch(inputs, targets, text_length):
    cycles = _episode_cycles(inputs, targets, text_length)
    inputs, targets = inputs.cpu(), targets.cpu()
    count = int(targets.ne(-1).sum() + eom_supervision(targets, text_length, cycles).sum())
    if count == 0:
        raise ValueError("SFT microbatch has no supervised targets")
    return inputs, targets, cycles, count


def _group_metrics(cycle_sums, cycle_counts, group_targets):
    groups = {}
    for cycles in group_targets:
        counts_list = [int(value) for value in cycle_counts[cycles].tolist()]
        sums_list = [float(value) for value in cycle_sums[cycles].tolist()]
        group_count = sum(counts_list)
        if group_count == 0:
            groups[str(cycles)] = {
                "loss": None,
                "supervised_targets": 0,
                "cycle_losses": [None] * cycles,
                "cycle_supervised_targets": [0] * cycles,
            }
        else:
            groups[str(cycles)] = {
                "loss": float(sum(sums_list) / group_count),
                "supervised_targets": group_count,
                "cycle_losses": [(loss_sum / count) if count > 0 else None for loss_sum, count in zip(sums_list, counts_list)],
                "cycle_supervised_targets": counts_list,
            }
    return groups


@torch.no_grad()
def clip_gradient_norm(model, max_norm=None):
    """Return the global gradient norm, scaling every gradient down to max_norm when it is larger.

    One read pass over the accumulated update gradient; gradients are written
    only on the updates that exceed the cap. Squares are summed in float64 so a
    huge but finite bfloat16 or float32 gradient cannot overflow to infinity,
    which would turn the scale factor into zero.
    """
    grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    norm = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(grad, dtype=torch.float64) for grad in grads])
    ).item()
    if max_norm is not None and norm > max_norm:
        scale = max_norm / norm
        for grad in grads:
            grad.mul_(scale)
    return norm


def sft_update(model, forward_cycle, optimizer, loader, step, *, episode_mix, loss_config: SFTLossConfig,
               planned_update=None, max_grad_norm=None):
    """Stage one mix or planned update on CPU, then backpropagate one episode microbatch at a time.

    The accumulated gradient's global norm is reported as grad_norm (measured
    before clipping) and capped at max_grad_norm when one is given.
    """
    text_length = model.config.text_length
    device = model.get_device()
    if not episode_mix:
        raise ValueError("SFT update requires a nonempty episode mix")
    if len({shape.cycles for shape in episode_mix}) != len(episode_mix):
        raise ValueError("Episode mix cycle counts must be distinct")
    if max(shape.cycles for shape in episode_mix) < 2:
        raise ValueError("RLM SFT requires at least one multi-cycle episode (cycles >= 2) to train recurrent memory")
    loss_config.validate_cycles(shape.cycles for shape in episode_mix)
    valid_shapes = {(shape.cycles, shape.batch_size) for shape in episode_mix}
    group_targets = {shape.cycles: 0 for shape in episode_mix}
    batches = []
    data_state = None
    synchronize(device)
    started = time.monotonic()
    # Only token tensors are staged. Every forward graph is freed by its own backward.
    if planned_update is None:
        expected = Counter({(shape.cycles, shape.batch_size): shape.microbatches for shape in episode_mix})
        accumulation = sum(expected.values())
        remaining = expected.copy()
        for _ in range(accumulation):
            inputs, targets, data_state = next(loader)
            cycles = _episode_cycles(inputs, targets, text_length)
            shape = (cycles, inputs.size(0))
            if remaining[shape] <= 0:
                raise ValueError("Loader batch does not match the configured episode mix")
            remaining[shape] -= 1
            staged = _stage_microbatch(inputs, targets, text_length)
            group_targets[cycles] += staged[3]
            batches.append(staged)
    else:
        data_state = planned_update.data_state
        for inputs, targets in planned_update.batches:
            cycles = _episode_cycles(inputs, targets, text_length)
            if (cycles, inputs.size(0)) not in valid_shapes:
                raise ValueError("Loader batch does not match the configured episode mix")
            staged = _stage_microbatch(inputs, targets, text_length)
            group_targets[cycles] += staged[3]
            batches.append(staged)
        accumulation = len(batches)
        if accumulation == 0:
            raise ValueError("SFT update has no microbatches")

    total_targets = sum(group_targets.values())
    present_groups = [c for c, count in group_targets.items() if count > 0]
    weight_norm = 1.0
    if loss_config.mode is LossWeighting.GROUP_TOKEN:
        present_weight_sum = sum(loss_config.group_weights[c] for c in present_groups)
        if present_weight_sum <= 0:
            raise ValueError("SFT update has zero total group loss weight")
        if len(present_groups) != len(group_targets):
            weight_norm = present_weight_sum

    max_update_cycles = max(cycles for _, _, cycles, _ in batches)
    summary_param = getattr(model, "summary_embedding", None)
    freeze_summary = max_update_cycles == 1 and summary_param is not None
    prev_summary_grad = summary_param.requires_grad if freeze_summary else None

    optimizer.zero_grad(set_to_none=True)
    cycle_sums = {c: torch.zeros(c, device=device) for c in group_targets}
    cycle_counts = {c: torch.zeros(c, dtype=torch.int64, device=device) for c in group_targets}
    objective = torch.zeros((), device=device)
    try:
        if freeze_summary:
            summary_param.requires_grad_(False)
        for cpu_inputs, cpu_targets, cycles, count in batches:
            inputs = cpu_inputs.to(device=device, dtype=torch.long)
            targets = cpu_targets.to(device=device)
            loss, sums, counts = sft_episode_loss(forward_cycle, inputs, targets, text_length, cycles)
            require_finite_loss(loss, step)
            if loss_config.mode is LossWeighting.GLOBAL_TOKEN:
                scale = count / total_targets
            elif loss_config.mode is LossWeighting.MICROBATCH:
                scale = 1.0 / accumulation
            else:
                scale = (loss_config.group_weights[cycles] / weight_norm) * count / group_targets[cycles]
            (loss * scale).backward()
            objective.add_(loss.detach(), alpha=scale)
            cycle_sums[cycles] += sums
            cycle_counts[cycles] += counts
            del loss, inputs, targets, sums, counts
        require_finite_gradients(
            model, step,
            frozen_parameter=summary_param if freeze_summary else None,
        )
        grad_norm = clip_gradient_norm(model, max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        require_finite_state(model, optimizer, step)
    finally:
        if freeze_summary:
            summary_param.requires_grad_(prev_summary_grad)

    synchronize(device)
    elapsed = time.monotonic() - started
    total_sum = sum(sums.sum() for sums in cycle_sums.values())
    total_count = sum(counts.sum() for counts in cycle_counts.values())
    return {
        "completed_updates": step + 1,
        "loss": objective.item(),
        "token_loss": (total_sum / total_count).item(),
        "episode_groups": _group_metrics(cycle_sums, cycle_counts, group_targets),
        "supervised_targets": int(total_count.item()),
        "grad_norm": grad_norm,
        "duration_seconds": elapsed,
    }, data_state


@torch.no_grad()
def evaluate_sft_loss(forward_cycle, loader, batches, text_length):
    """Global supervised-target mean across the requested mixed microbatches."""
    if batches <= 0:
        raise ValueError("Evaluation needs a positive number of batches")
    total = None
    count = None
    for batch_idx in range(batches):
        try:
            inputs, targets, _ = next(loader)
        except StopIteration as exc:
            raise ValueError(
                f"SFT validation dataset exhausted after {batch_idx} of {batches} eval batches "
                f"(shortfall: {batches - batch_idx})"
            ) from exc
        cycles = _episode_cycles(inputs, targets, text_length)
        _, sums, counts = sft_episode_loss(forward_cycle, inputs.long(), targets, text_length, cycles)
        batch_sum = sums.sum()
        if not torch.isfinite(batch_sum).item():
            raise FloatingPointError(f"Non-finite validation loss on eval batch {batch_idx + 1} of {batches}")
        total = batch_sum if total is None else total + batch_sum
        count = counts.sum() if count is None else count + counts.sum()
    if count is None or count.item() == 0:
        raise ValueError("SFT validation batches have no supervised targets")
    if not torch.isfinite(total).item():
        raise FloatingPointError("Non-finite validation loss sum")
    mean = (total / count).item()
    if not math.isfinite(mean):
        raise FloatingPointError(f"Non-finite validation loss mean: {mean}")
    return mean

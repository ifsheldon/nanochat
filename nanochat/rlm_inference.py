"""Checkpoint loading, bounded-context generation, and matched RLM evaluation."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path

import torch

from nanochat.common import COMPUTE_DTYPE, get_base_dir
from nanochat.engine import KVCache, RowState, sample_next_token, use_calculator
from nanochat.rlm import CycleOutput, RLMConfig, RecurrentGPT
from nanochat.rlm_checkpoints import select_and_load_rlm_checkpoint
from nanochat.tokenizer import RustBPETokenizer, get_tokenizer


def tokenizer_fingerprint() -> str:
    """Hash the tokenizer artifact used by the existing tokenizer loader."""
    path = Path(get_base_dir()) / "tokenizer" / "tokenizer.pkl"
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_rlm_checkpoint_impl(
    checkpoint_dir: Path, step: int | None, device: torch.device, *, load_optimizer: bool = False,
) -> tuple[RecurrentGPT, RustBPETokenizer, dict, dict | None, dict]:
    state, optimizer_state, metadata, source_info = select_and_load_rlm_checkpoint(
        checkpoint_dir, step, device, load_optimizer=load_optimizer,
    )
    if metadata.get("model_type") != "rlm":
        raise ValueError("Checkpoint model_type must be 'rlm'")
    if not isinstance(metadata.get("model_config"), dict):
        raise ValueError("RLM checkpoint must contain model_config")
    if metadata.get("tokenizer_sha256") != tokenizer_fingerprint():
        raise ValueError("RLM checkpoint tokenizer fingerprint does not match tokenizer.pkl")
    config = RLMConfig(**metadata["model_config"])
    tokenizer = get_tokenizer()
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("Tokenizer vocabulary size does not match RLM checkpoint")
    if device.type == "cpu":
        state = {
            key: value.float() if value.dtype in (torch.bfloat16, torch.float16) else value
            for key, value in state.items()
        }
    with torch.device("meta"):
        model = RecurrentGPT(config)
    model.to_empty(device=device)
    model.init_weights()
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    return model, tokenizer, metadata, optimizer_state, source_info


def load_rlm_checkpoint(
    checkpoint_dir: Path, step: int | None, device: torch.device,
) -> tuple[RecurrentGPT, RustBPETokenizer, dict]:
    """Load the exact RLM contract; tokenizer and state mismatches are errors.

    Saved master-weight precision is preserved by assigning checkpoint tensors.
    CPU evaluation promotes reduced-precision weights to FP32 without rounding
    FP32 master weights through the initialization dtype.
    """
    model, tokenizer, metadata, _, _ = _load_rlm_checkpoint_impl(
        checkpoint_dir, step, device, load_optimizer=False,
    )
    return model, tokenizer, metadata


def load_rlm_checkpoint_with_optimizer(
    checkpoint_dir: Path, step: int | None, device: torch.device,
) -> tuple[RecurrentGPT, RustBPETokenizer, dict, dict | None, dict]:
    """Load an RLM checkpoint and its matching optimizer state from the same publication."""
    return _load_rlm_checkpoint_impl(checkpoint_dir, step, device, load_optimizer=True)


class RLMGenerator:
    """Generate one sequence, retaining only memory and the current text chunk.

    Each call recomputes the current chunk; no previous raw text or layer cache
    crosses a boundary. A completed chunk writes its summary, and a fresh EOM
    readout from that memory predicts the next chunk's first token.
    """

    def __init__(self, model: RecurrentGPT):
        self.model = model

    @torch.inference_mode()
    def generate(
        self,
        tokens: Sequence[int],
        max_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        seed: int = 42,
        stop_token_ids: frozenset[int] = frozenset(),
    ) -> Iterator[int]:
        if self.model.training:
            raise ValueError("RLM generation requires model.eval()")
        if not tokens:
            raise ValueError("RLM generation requires a nonempty prompt")
        if max_tokens < 0:
            raise ValueError("max_tokens must be nonnegative")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive when supplied")
        vocab_size = self.model.config.vocab_size
        if any(type(token) is not int or not 0 <= token < vocab_size for token in tokens):
            raise ValueError("Prompt token IDs must be integers within the model vocabulary")
        if any(type(token) is not int or not 0 <= token < vocab_size for token in stop_token_ids):
            raise ValueError("Stop token IDs must be integers within the model vocabulary")
        if max_tokens == 0:
            return

        device = self.model.get_device()
        rng = torch.Generator(device=device).manual_seed(seed)
        text_length = self.model.config.text_length
        memory = None
        start = 0
        # Complete prompt chunks contribute only their compact memory. At an
        # exact boundary the next token comes from a fresh EOM readout.
        while len(tokens) - start >= text_length:
            ids = torch.tensor([tokens[start:start + text_length]], dtype=torch.long, device=device)
            memory = self.model.forward_cycle(ids, memory=memory).memory.clone()
            start += text_length
        current = list(tokens[start:])
        for _ in range(max_tokens):
            ids = torch.tensor([current], dtype=torch.long, device=device)
            output = self.model.forward_cycle(ids, memory=memory)
            if len(current) == text_length:
                # Own just the summary slots, releasing the completed chunk's
                # hidden storage before its memory conditions the EOM readout.
                memory = output.memory.clone()
                current = []
                del output
                ids = torch.empty((1, 0), dtype=torch.long, device=device)
                output = self.model.forward_cycle(ids, memory=memory)
            if output.logits is None:
                raise RuntimeError("RLM inference cycle did not return logits")
            token = sample_next_token(output.logits[:, -1], rng, temperature, top_k).item()
            if token in stop_token_ids:
                return
            current.append(token)
            del output
            yield token


class RLMEngine:
    """Intra-cycle KV-cached chat/inference engine with recurrent rollover and tool use.

    Within one chunk (< text_length tokens), keys, values, and the smear input
    embedding are cached across single-token decode steps. When a chunk reaches
    text_length tokens, it is consolidated into outgoing latent memory via
    forward_cycle(..., write_memory=True), the KVCache (including prev_embedding)
    is reset, and the next cycle begins with a fresh [memory][EOM] prefill.
    No raw text, KV state, or smear state ever crosses a chunk boundary.
    """

    def __init__(self, model: RecurrentGPT, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @torch.inference_mode()
    def generate(
        self,
        tokens: Sequence[int],
        num_samples: int = 1,
        max_tokens: int | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        seed: int = 42,
    ) -> Iterator[tuple[list[int], list[int]]]:
        if self.model.training:
            raise ValueError("RLM generation requires model.eval()")
        if not isinstance(tokens, Sequence) or not tokens:
            raise ValueError("RLM generation requires a nonempty prompt")
        if type(num_samples) is not int or num_samples <= 0:
            raise ValueError("num_samples must be a positive integer")
        if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 0):
            raise ValueError("max_tokens must be a nonnegative integer when supplied")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if top_k is not None and (type(top_k) is not int or top_k <= 0):
            raise ValueError("top_k must be a positive integer when supplied")
        vocab_size = self.model.config.vocab_size
        if any(type(token) is not int or not 0 <= token < vocab_size for token in tokens):
            raise ValueError("Prompt token IDs must be integers within the model vocabulary")
        if max_tokens == 0:
            return

        python_start = self.tokenizer.encode_special("<|python_start|>")
        python_end = self.tokenizer.encode_special("<|python_end|>")
        output_start = self.tokenizer.encode_special("<|output_start|>")
        output_end = self.tokenizer.encode_special("<|output_end|>")
        assistant_end = self.tokenizer.encode_special("<|assistant_end|>")
        bos = self.tokenizer.get_bos_token_id()

        device = self.model.get_device()
        rng = torch.Generator(device=device).manual_seed(seed)
        cfg = self.model.config
        text_length = cfg.text_length
        max_cycle_cache_len = cfg.memory_tokens + 1 + text_length
        kv_kwargs = {
            "num_heads": cfg.n_kv_head,
            "head_dim": cfg.n_embd // cfg.n_head,
            "num_layers": cfg.n_layer,
            "device": device,
            "dtype": COMPUTE_DTYPE,
        }

        # 1) Consolidate any complete prompt chunks into latent memory (batch=1).
        memory = None
        start = 0
        while len(tokens) - start >= text_length:
            chunk_ids = torch.tensor([tokens[start:start + text_length]], dtype=torch.long, device=device)
            memory = self.model.forward_cycle(chunk_ids, memory=memory, write_memory=True).memory.clone()
            start += text_length
        remainder = list(tokens[start:])

        # 2) Prefill the active cycle [memory][EOM][remainder] once (batch=1),
        #    then replicate into the per-sample intra-cycle decode KVCache.
        prefill_len = (cfg.memory_tokens if memory is not None else 0) + 1 + len(remainder)
        kv_cache_prefill = KVCache(batch_size=1, seq_len=prefill_len, **kv_kwargs)
        rem_ids = torch.tensor([remainder], dtype=torch.long, device=device)
        logits = self.model.prefill_cycle(rem_ids, memory=memory, kv_cache=kv_cache_prefill)
        logits = logits.expand(num_samples, -1)

        kv_cache_decode = KVCache(batch_size=num_samples, seq_len=max_cycle_cache_len, **kv_kwargs)
        kv_cache_decode.prefill(kv_cache_prefill)
        del kv_cache_prefill

        if memory is not None and num_samples > 1:
            memory = memory.expand(num_samples, -1, -1).clone()

        # 3) Intra-cycle decoding with calculator tool state and chunk rollover.
        row_states = [RowState(list(tokens)) for _ in range(num_samples)]
        chunk_tokens = [remainder.copy() for _ in range(num_samples)]
        num_generated = 0
        while True:
            if max_tokens is not None and num_generated >= max_tokens:
                break
            if all(state.completed for state in row_states):
                break

            next_ids = sample_next_token(logits, rng, temperature, top_k)
            sampled_tokens = next_ids[:, 0].tolist()

            token_column = []
            token_masks = []
            for i, state in enumerate(row_states):
                if state.completed:
                    token_masks.append(0)
                    token_column.append(bos)
                    chunk_tokens[i].append(bos)
                    continue
                is_forced = len(state.forced_tokens) > 0
                token_masks.append(0 if is_forced else 1)
                next_token = state.forced_tokens.popleft() if is_forced else sampled_tokens[i]
                token_column.append(next_token)
                state.current_tokens.append(next_token)
                chunk_tokens[i].append(next_token)
                if next_token == assistant_end or next_token == bos:
                    state.completed = True
                if next_token == python_start:
                    state.in_python_block = True
                    state.python_expr_tokens = []
                elif next_token == python_end and state.in_python_block:
                    state.in_python_block = False
                    if state.python_expr_tokens:
                        expr = self.tokenizer.decode(state.python_expr_tokens)
                        result = use_calculator(expr)
                        if isinstance(result, str):
                            result_tokens = self.tokenizer.encode(result)
                            state.forced_tokens.append(output_start)
                            state.forced_tokens.extend(result_tokens)
                            state.forced_tokens.append(output_end)
                    state.python_expr_tokens = []
                elif state.in_python_block:
                    state.python_expr_tokens.append(next_token)

            yield token_column, token_masks
            num_generated += 1

            if max_tokens is not None and num_generated >= max_tokens:
                break
            if all(state.completed for state in row_states):
                break

            if len(chunk_tokens[0]) == text_length:
                chunk_ids = torch.tensor(chunk_tokens, dtype=torch.long, device=device)
                memory = self.model.forward_cycle(chunk_ids, memory=memory, write_memory=True).memory.clone()
                chunk_tokens = [[] for _ in range(num_samples)]
                kv_cache_decode.reset()
                empty_ids = torch.empty((num_samples, 0), dtype=torch.long, device=device)
                logits = self.model.prefill_cycle(empty_ids, memory=memory, kv_cache=kv_cache_decode)
            else:
                step_ids = torch.tensor(token_column, dtype=torch.long, device=device).unsqueeze(1)
                logits = self.model.decode_token(step_ids, kv_cache=kv_cache_decode)

    def generate_batch(self, tokens: Sequence[int], num_samples: int = 1, **kwargs) -> tuple[list[list[int]], list[list[int]]]:
        """Non-streaming batch generation; strips terminal assistant_end and bos tokens."""
        assistant_end = self.tokenizer.encode_special("<|assistant_end|>")
        bos = self.tokenizer.get_bos_token_id()
        results = [list(tokens) for _ in range(num_samples)]
        masks = [[0] * len(tokens) for _ in range(num_samples)]
        completed = [False] * num_samples
        for token_column, token_masks in self.generate(tokens, num_samples, **kwargs):
            for i, (token, mask) in enumerate(zip(token_column, token_masks)):
                if not completed[i]:
                    if token == assistant_end or token == bos:
                        completed[i] = True
                    else:
                        results[i].append(token)
                        masks[i].append(mask)
            if all(completed):
                break
        return results, masks


@torch.inference_mode()
def predict_next_logits(
    model: RecurrentGPT,
    prompt_batch: Sequence[Sequence[int]],
    pad_token_id: int,
) -> torch.Tensor:
    """Return next-token logits (B, vocab_size) for variable-length prompts under RLM rollover.

    Prompts are grouped by complete chunk count (len // text_length) so outgoing
    memory is consolidated only from exact, unpadded chunks. Within the final
    cycle of each group, causal attention allows right-padding shorter tails
    without changing logits at their true terminal positions; an exact chunk
    boundary (remainder == 0) reads from the fresh [memory][EOM] slot (index 0).
    """
    if model.training:
        raise ValueError("RLM prompt scoring requires model.eval()")
    if not prompt_batch:
        raise ValueError("prompt_batch must be nonempty")
    vocab_size = model.config.vocab_size
    if type(pad_token_id) is not int or not 0 <= pad_token_id < vocab_size:
        raise ValueError("pad_token_id must be an integer within the model vocabulary")
    for ids in prompt_batch:
        if not ids:
            raise ValueError("Each prompt in prompt_batch must be nonempty")
        if any(type(token) is not int or not 0 <= token < vocab_size for token in ids):
            raise ValueError("Prompt token IDs must be integers within the model vocabulary")

    device = model.get_device()
    text_length = model.config.text_length
    groups: dict[int, list[int]] = {}
    for idx, ids in enumerate(prompt_batch):
        groups.setdefault(len(ids) // text_length, []).append(idx)

    result: torch.Tensor | None = None
    for full_chunks, indices in groups.items():
        memory = None
        for chunk_idx in range(full_chunks):
            start = chunk_idx * text_length
            stop = start + text_length
            chunk_ids = torch.tensor(
                [list(prompt_batch[i][start:stop]) for i in indices],
                dtype=torch.long,
                device=device,
            )
            memory = model.forward_cycle(chunk_ids, memory=memory, write_memory=True).memory.clone()
        remainders = [list(prompt_batch[i][full_chunks * text_length:]) for i in indices]
        max_rem = max(len(rem) for rem in remainders)
        padded = [rem + [pad_token_id] * (max_rem - len(rem)) for rem in remainders]
        tail_ids = torch.tensor(padded, dtype=torch.long, device=device)
        cycle_out = model.forward_cycle(tail_ids, memory=memory, write_memory=False)
        if cycle_out.logits is None:
            raise RuntimeError("RLM prompt scoring cycle did not return logits")
        if result is None:
            result = torch.empty(
                (len(prompt_batch), vocab_size), dtype=cycle_out.logits.dtype, device=device,
            )
        for local_idx, batch_idx in enumerate(indices):
            rem_len = len(remainders[local_idx])
            result[batch_idx] = cycle_out.logits[local_idx, rem_len]
    assert result is not None
    return result


@dataclass(frozen=True)
class PairedDelta:
    episodes: int
    mean: float
    standard_error: float | None


@dataclass(frozen=True)
class CycleLoss:
    cycle: int
    targets: int
    intact: float
    zero: float
    shuffled: float
    zero_minus_intact: PairedDelta
    shuffled_minus_intact: PairedDelta


@dataclass(frozen=True)
class MemoryEvaluation:
    batches: int
    episodes: int
    cycles: tuple[CycleLoss, ...]

    def to_dict(self) -> dict:
        result = asdict(self)
        result["loss_unit"] = "nats_per_text_token"
        result["controls"] = "per_cycle_interventions_on_intact_history"
        result["delta_weighting"] = "equal_weight_per_episode_with_valid_targets"
        result["standard_error_assumption"] = "independent_episodes"
        return result


def _loss_per_episode(output: CycleOutput, targets: torch.Tensor) -> torch.Tensor:
    if output.loss is None:
        raise RuntimeError("RLM evaluation cycle did not return text loss")
    # Evaluation retains the shifted-text metric, excluding the additional EOM
    # training targets, which also predict each cycle's first input token.
    return output.loss.reshape(targets.size(0), targets.size(1) + 1)[:, 1:].double().sum(dim=1)


def _paired_delta(count: int, total: float, square_total: float) -> PairedDelta:
    mean = total / count
    # One observation cannot estimate sampling uncertainty. Roundoff may make
    # the centered sum of squares very slightly negative for constant deltas.
    standard_error = None
    if count > 1:
        centered_sum = max(0.0, square_total - total * mean)
        standard_error = math.sqrt(centered_sum / (count * (count - 1)))
    return PairedDelta(count, mean, standard_error)


@torch.inference_mode()
def evaluate_memory_controls(
    model: RecurrentGPT,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    num_batches: int,
    cycles: int,
    seed: int = 42,
) -> MemoryEvaluation:
    """Score the same rows with intact, zero, and wrong-row incoming memory.

    Each intervention uses the intact trajectory's incoming memory. Its output
    is discarded; only the intact output continues to the next cycle. A random
    cyclic permutation assigns every lane another lane's memory. Cycle one has
    no memory intervention and is reported identically for all three controls.
    Paired deltas average the per-token loss difference within each episode,
    then give each episode equal weight. Standard errors treat episodes as
    independent observations; they are descriptive when rows are correlated.
    """
    if num_batches <= 0 or cycles < 2:
        raise ValueError("Memory evaluation requires positive num_batches and at least two cycles")
    device = model.get_device()
    rng = torch.Generator(device=device).manual_seed(seed)
    loss_sums = torch.zeros((cycles, 3), device=device, dtype=torch.float64)
    counts = torch.zeros(cycles, device=device, dtype=torch.int64)
    delta_sums = torch.zeros((cycles, 2), device=device, dtype=torch.float64)
    delta_square_sums = torch.zeros_like(delta_sums)
    episode_counts = torch.zeros_like(counts)
    episodes = 0
    iterator = iter(batches)
    was_training = model.training
    model.eval()
    try:
        for _ in range(num_batches):
            try:
                inputs, targets = next(iterator)
            except StopIteration as exc:
                raise ValueError("Evaluation loader ended before num_batches") from exc
            if inputs.ndim != 2 or targets.shape != inputs.shape:
                raise ValueError("Evaluation inputs and targets must have matching [batch, text] shapes")
            if inputs.size(0) < 2:
                raise ValueError("Shuffled-memory evaluation requires at least two batch lanes")
            if inputs.size(1) != cycles * model.config.text_length:
                raise ValueError("Evaluation row length must equal cycles * text_length")
            if inputs.device != device or targets.device != device:
                raise ValueError("Evaluation inputs and targets must be on the model device")
            episodes += inputs.size(0)
            memory = None
            for cycle in range(cycles):
                start = cycle * model.config.text_length
                stop = start + model.config.text_length
                text = inputs[:, start:stop]
                target = targets[:, start:stop]
                row_counts = (target != -1).sum(dim=1)
                valid = row_counts > 0
                counts[cycle] += row_counts.sum()
                episode_counts[cycle] += valid.sum()
                output = model.forward_cycle(text, memory=memory, targets=target, loss_reduction="none")
                intact_losses = _loss_per_episode(output, target)
                loss_sums[cycle, 0] += intact_losses.sum()
                if memory is None:
                    loss_sums[cycle, 1:] += intact_losses.sum()
                else:
                    order = torch.randperm(memory.size(0), generator=rng, device=device)
                    permutation = torch.empty_like(order)
                    permutation[order] = order.roll(1)
                    alternatives = (torch.zeros_like(memory), memory[permutation])
                    for column, alternative in enumerate(alternatives, start=1):
                        control = model.forward_cycle(text, memory=alternative, targets=target, loss_reduction="none")
                        control_losses = _loss_per_episode(control, target)
                        loss_sums[cycle, column] += control_losses.sum()
                        deltas = (control_losses - intact_losses)[valid] / row_counts[valid]
                        delta_sums[cycle, column - 1] += deltas.sum()
                        delta_square_sums[cycle, column - 1] += deltas.square().sum()
                memory = output.memory
        if bool((counts == 0).any()):
            raise ValueError("Each evaluated cycle must contain at least one supervised target")
        averages = (loss_sums / counts[:, None]).tolist()
        if any(not math.isfinite(value) for row in averages for value in row):
            raise RuntimeError("RLM evaluation produced non-finite text loss")
        metrics = []
        statistics = zip(counts.tolist(), averages, episode_counts.tolist(), delta_sums.tolist(), delta_square_sums.tolist())
        for index, (count, losses, episode_count, totals, squares) in enumerate(statistics):
            deltas = [_paired_delta(episode_count, total, square) for total, square in zip(totals, squares)]
            metrics.append(CycleLoss(index + 1, count, *losses, *deltas))
        return MemoryEvaluation(num_batches, episodes, tuple(metrics))
    finally:
        model.train(was_training)

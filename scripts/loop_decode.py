"""Greedy ChatCORE decoding for one batch of independently prompted GPT rows."""

import torch

from nanochat.common import COMPUTE_DTYPE
from nanochat.engine import KVCache, RowState, TokenProcessor


@torch.inference_mode()
def decode(model, tokenizer, prompts: list[list[int]], max_tokens: int) -> tuple[list[list[int]], int]:
    """Return completions in prompt order and total forward positions, including finished rows.

    Group similar lengths before calling. All rows use the same cache position.
    Longer prompts continue through their real tokens as shorter rows begin decoding.
    """
    if max_tokens < 0:
        raise ValueError("max_tokens must be non-negative")
    if any(not prompt for prompt in prompts):
        raise ValueError("Prompts must contain at least one token")
    outputs = [[] for _ in prompts]
    if not prompts or not max_tokens:
        return outputs, 0

    prefix = min(map(len, prompts))
    longest = max(map(len, prompts))
    # The final prediction never needs to be fed back into the model.
    capacity = longest + max_tokens - 1
    cos = getattr(model, "cos", None)
    rotary_limit = cos.size(1) if cos is not None else getattr(model, "rotary_seq_len", None)
    if rotary_limit is not None:
        if longest > rotary_limit:
            raise ValueError(f"Prompt length ({longest}) exceeds rotary capacity ({rotary_limit})")
        capacity = min(capacity, rotary_limit)

    config = model.config
    device = model.get_device()
    cache = KVCache(
        batch_size=len(prompts), num_heads=config.n_kv_head, seq_len=capacity,
        head_dim=config.n_embd // config.n_head, num_layers=model.cache_layers,
        device=device, dtype=COMPUTE_DTYPE,
    )
    processor = TokenProcessor(tokenizer)
    states = [RowState() for _ in prompts]
    ids = torch.tensor([p[:prefix] for p in prompts], device=device, dtype=torch.long)
    positions = 0
    for pos in range(prefix, capacity + 1):
        hidden = model._forward_hidden(ids, kv_cache=cache)
        positions += ids.numel()
        sampled = model._compute_logits(hidden[:, -1]).argmax(dim=-1).tolist()
        column = []
        for prompt, state, output, token in zip(prompts, states, outputs, sampled, strict=True):
            if pos < len(prompt):
                # Prompt tokens never trigger stop conditions or calculator calls.
                column.append(prompt[pos])
                continue
            token, _ = processor.step(state, token)
            if not state.completed:
                output.append(token)
                if len(output) == max_tokens:
                    state.completed = True
            column.append(token)
        if pos == capacity or all(state.completed for state in states):
            break
        ids = torch.tensor(column, device=device, dtype=torch.long).unsqueeze(1)
    return outputs, positions

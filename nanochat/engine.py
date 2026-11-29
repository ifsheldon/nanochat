"""
Engine for efficient inference of our models.

Everything works around token sequences:
- The user can send token sequences to the engine
- The engine returns the next token

Notes:
- The engine knows nothing about tokenization, it's purely token id sequences.

The whole thing is made as efficient as possible.
"""

import ast
import math
import operator
import re
import torch
import torch.nn.functional as F
from collections import deque
from nanochat.common import compute_init, autodetect_device_type, COMPUTE_DTYPE
from nanochat.checkpoint_manager import load_model

# -----------------------------------------------------------------------------
# Calculator tool helpers
_MAX_CALC_EXPR_LEN = 256
_MAX_CALC_AST_NODES = 64
_MAX_CALC_INT_BITS = 4096
_THOUSANDS_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w.,])")
_CALC_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
}
_CALC_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class _CalcRejected(Exception):
    """Internal signal for rejected calculator expressions."""


def _is_calc_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_calc_number(value):
    if not _is_calc_number(value):
        raise _CalcRejected()
    if isinstance(value, int):
        if value.bit_length() > _MAX_CALC_INT_BITS:
            raise _CalcRejected()
    elif not math.isfinite(value):
        raise _CalcRejected()
    return value


def _normalize_thousands(expr):
    """Strip thousands-separator commas in numeric operands while preserving string literals and .count() args."""
    out = []
    paren_stack = []
    n = len(expr)
    i = 0
    while i < n:
        ch = expr[i]
        if expr.startswith("'''", i) or expr.startswith('"""', i):
            quote = expr[i:i + 3]
            out.append(quote)
            i += 3
            while i < n:
                if expr.startswith(quote, i):
                    out.append(quote)
                    i += 3
                    break
                c = expr[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(expr[i])
                    i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            out.append(quote)
            i += 1
            while i < n:
                c = expr[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(expr[i])
                    i += 1
                elif c == quote:
                    break
            continue
        if ch == "(":
            paren_stack.append(expr[:i].rstrip().endswith(".count"))
            out.append(ch)
            i += 1
            continue
        if ch == ")":
            if paren_stack:
                paren_stack.pop()
            out.append(ch)
            i += 1
            continue
        if (
            ch.isdigit()
            and not (paren_stack and paren_stack[-1])
            and (i == 0 or not (expr[i - 1].isalnum() or expr[i - 1] in "._,"))
        ):
            match = _THOUSANDS_RE.match(expr, i)
            if match:
                out.append(match.group(0).replace(",", ""))
                i = match.end()
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _eval_calc_node(node):
    if isinstance(node, ast.Expression):
        return _eval_calc_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return node.value
        return _validate_calc_number(node.value)
    if isinstance(node, ast.UnaryOp):
        op_fn = _CALC_UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise _CalcRejected()
        operand = _validate_calc_number(_eval_calc_node(node.operand))
        return _validate_calc_number(op_fn(operand))
    if isinstance(node, ast.BinOp):
        op_fn = _CALC_BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise _CalcRejected()
        left = _validate_calc_number(_eval_calc_node(node.left))
        right = _validate_calc_number(_eval_calc_node(node.right))
        try:
            result = op_fn(left, right)
        except (ZeroDivisionError, OverflowError, ValueError) as exc:
            raise _CalcRejected() from exc
        return _validate_calc_number(result)
    if isinstance(node, ast.Call):
        if (
            not isinstance(node.func, ast.Attribute)
            or node.func.attr != "count"
            or node.keywords
            or not (1 <= len(node.args) <= 3)
            or any(isinstance(arg, ast.Starred) for arg in node.args)
            or not isinstance(node.func.value, ast.Constant)
            or not isinstance(node.func.value.value, str)
        ):
            raise _CalcRejected()
        sub = _eval_calc_node(node.args[0])
        if not isinstance(sub, str):
            raise _CalcRejected()
        slice_args = []
        for arg in node.args[1:]:
            val = _eval_calc_node(arg)
            if not (isinstance(val, int) and not isinstance(val, bool)):
                raise _CalcRejected()
            slice_args.append(val)
        return _validate_calc_number(node.func.value.value.count(sub, *slice_args))
    raise _CalcRejected()


def use_calculator(expr):
    """
    Evaluate a bounded arithmetic or literal-string .count() expression safely.
    Returns a formatted string result, or None if the expression is invalid or rejected.
    """
    if not isinstance(expr, str) or len(expr) > _MAX_CALC_EXPR_LEN:
        return None
    expr = expr.strip()
    if not expr:
        return None
    normalized = _normalize_thousands(expr)
    try:
        tree = ast.parse(normalized, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    if sum(1 for _ in ast.walk(tree)) > _MAX_CALC_AST_NODES:
        return None
    try:
        result = _validate_calc_number(_eval_calc_node(tree))
    except _CalcRejected:
        return None
    return str(result)

# -----------------------------------------------------------------------------
class KVCache:
    """
    KV Cache designed for Flash Attention 3's flash_attn_with_kvcache API.

    Key differences from FA2-style cache:
    - Tensors are (B, T, H, D) not (B, H, T, D)
    - FA3 updates the cache in-place during flash_attn_with_kvcache
    - Position tracked per batch element via cache_seqlens tensor
    """

    def __init__(self, batch_size, num_heads, seq_len, head_dim, num_layers, device, dtype):
        self.batch_size = batch_size
        self.max_seq_len = seq_len
        self.n_layers = num_layers
        self.n_heads = num_heads
        self.head_dim = head_dim
        # Pre-allocate cache tensors: (n_layers, B, T, H, D)
        self.k_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
        self.v_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
        # Current sequence length per batch element (FA3 needs int32)
        self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        # Previous token's normalized embedding for smear (set by model forward pass)
        self.prev_embedding = None
        # Optional cycle-specific capacity limit set by RecurrentGPT.prefill_cycle
        self.rlm_max_positions = None

    def reset(self):
        """Reset cache to empty state."""
        self.cache_seqlens.zero_()
        self.prev_embedding = None
        self.rlm_max_positions = None

    def get_pos(self):
        """Get current position (assumes all batch elements at same position)."""
        return self.cache_seqlens[0].item()

    def get_layer_cache(self, layer_idx):
        """Return (k_cache, v_cache) views for a specific layer."""
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def advance(self, num_tokens):
        """Advance the cache position by num_tokens."""
        self.cache_seqlens += num_tokens

    def prefill(self, other):
        """
        Copy cached KV from another cache into this one.
        Used when we do batch=1 prefill and then want to generate multiple samples in parallel.
        """
        assert self.get_pos() == 0, "Cannot prefill a non-empty KV cache"
        assert self.n_layers == other.n_layers and self.n_heads == other.n_heads and self.head_dim == other.head_dim
        assert self.max_seq_len >= other.max_seq_len
        other_pos = other.get_pos()
        self.k_cache[:, :, :other_pos, :, :] = other.k_cache[:, :, :other_pos, :, :]
        self.v_cache[:, :, :other_pos, :, :] = other.v_cache[:, :, :other_pos, :, :]
        self.cache_seqlens.fill_(other_pos)
        # Copy smear state: expand batch=1 prev_embedding to num_samples
        if other.prev_embedding is not None:
            self.prev_embedding = other.prev_embedding.expand(self.batch_size, -1, -1).clone()
        self.rlm_max_positions = other.rlm_max_positions

# -----------------------------------------------------------------------------
@torch.inference_mode()
def sample_next_token(logits, rng, temperature=1.0, top_k=None):
    """Sample a single next token from given logits of shape (B, vocab_size). Returns (B, 1)."""
    assert temperature >= 0.0, "temperature must be non-negative"
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        vals, idx = torch.topk(logits, k, dim=-1)
        vals = vals / temperature
        probs = F.softmax(vals, dim=-1)
        choice = torch.multinomial(probs, num_samples=1, generator=rng)
        return idx.gather(1, choice)
    else:
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=rng)

# -----------------------------------------------------------------------------

class RowState:
    # Per-row state tracking during generation
    def __init__(self):
        self.forced_tokens = deque() # Queue of tokens to force inject
        self.in_python_block = False # Whether we are inside a python block
        self.python_expr_tokens = [] # Tokens of the current python expression
        self.completed = False # Whether this row has completed generation

class Engine:

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer # needed for tool use

    @torch.inference_mode()
    def generate(self, tokens, num_samples=1, max_tokens=None, temperature=1.0, top_k=None, seed=42):
        """Same as generate, but does single prefill and then clones the KV cache."""
        assert isinstance(tokens, list) and len(tokens) > 0 and isinstance(tokens[0], int), "expecting list of ints"
        if max_tokens is not None and max_tokens < 0:
            raise ValueError(f"max_tokens must be non-negative, got {max_tokens}")
        if max_tokens == 0:
            return

        cos = getattr(self.model, "cos", None)
        rotary_limit = cos.size(1) if cos is not None else getattr(self.model, "rotary_seq_len", None)
        prompt_len = len(tokens)
        if rotary_limit is not None and prompt_len > rotary_limit:
            raise ValueError(f"Prompt length ({prompt_len}) exceeds rotary capacity ({rotary_limit})")

        if rotary_limit is not None:
            remaining_capacity = rotary_limit - prompt_len + 1
            effective_max = min(max_tokens, remaining_capacity) if max_tokens is not None else remaining_capacity
        else:
            effective_max = max_tokens

        device = self.model.get_device()
        # Allocate the KV cache in the compute dtype so it matches what the forward pass emits
        dtype = COMPUTE_DTYPE
        rng = torch.Generator(device=device)
        rng.manual_seed(seed)

        # Get the special tokens we need to coordinate the tool use state machine
        get_special = lambda s: self.tokenizer.encode_special(s)
        python_start = get_special("<|python_start|>")
        python_end = get_special("<|python_end|>")
        output_start = get_special("<|output_start|>")
        output_end = get_special("<|output_end|>")
        assistant_end = get_special("<|assistant_end|>") # if sampled, ends row
        bos = self.tokenizer.get_bos_token_id() # if sampled, ends row

        # 1) Run a batch 1 prefill of the prompt tokens
        m = self.model.config
        kv_model_kwargs = {"num_heads": m.n_kv_head, "head_dim": m.n_embd // m.n_head, "num_layers": m.n_layer}
        kv_cache_prefill = KVCache(
            batch_size=1,
            seq_len=prompt_len,
            device=device,
            dtype=dtype,
            **kv_model_kwargs,
        )
        ids = torch.tensor([tokens], dtype=torch.long, device=device)
        logits = self.model.forward(ids, kv_cache=kv_cache_prefill)
        logits = logits[:, -1, :].expand(num_samples, -1)  # (num_samples, vocab_size)

        # 2) Replicate the KV cache for each sample/row
        if max_tokens is not None:
            kv_length_hint = prompt_len + effective_max - 1
        else:
            kv_length_hint = max(prompt_len, m.sequence_len)
            if rotary_limit is not None:
                kv_length_hint = min(kv_length_hint, rotary_limit)
        kv_cache_decode = KVCache(
            batch_size=num_samples,
            seq_len=kv_length_hint,
            device=device,
            dtype=dtype,
            **kv_model_kwargs,
        )
        kv_cache_decode.prefill(kv_cache_prefill)
        del kv_cache_prefill # no need to keep this memory around

        # 3) Initialize states for each sample
        row_states = [RowState() for _ in range(num_samples)]

        # 4) Main generation loop
        num_generated = 0
        while True:
            # Stop condition: we've reached max tokens / remaining capacity
            if effective_max is not None and num_generated >= effective_max:
                break
            # Stop condition: all rows are completed
            if all(state.completed for state in row_states):
                break

            # Sample the next token for each row
            next_ids = sample_next_token(logits, rng, temperature, top_k)  # (B, 1)
            sampled_tokens = next_ids[:, 0].tolist()

            # Process each row: choose the next token, update state, optional tool use
            token_column = [] # contains the next token id along each row
            token_masks = [] # contains the mask (was it sampled (1) or forced (0)?) along each row
            for i, state in enumerate(row_states):
                if state.completed:
                    token_masks.append(0)
                    token_column.append(bos)
                    continue
                # Select the next token in this row
                is_forced = len(state.forced_tokens) > 0 # are there tokens waiting to be forced in deque?
                token_masks.append(0 if is_forced else 1) # mask is 0 if forced, 1 if sampled
                next_token = state.forced_tokens.popleft() if is_forced else sampled_tokens[i]
                token_column.append(next_token)
                # On <|assistant_end|> or <|bos|>, mark the row as completed
                if next_token == assistant_end or next_token == bos:
                    state.completed = True
                    continue
                # Handle tool logic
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

            # Yield the token column
            yield token_column, token_masks
            num_generated += 1

            # Stop before running another forward once budget/capacity or all lanes finish
            if effective_max is not None and num_generated >= effective_max:
                break
            if all(state.completed for state in row_states):
                break

            if kv_cache_decode.get_pos() >= kv_cache_decode.max_seq_len:
                new_seq_len = max(kv_cache_decode.max_seq_len * 2, kv_cache_decode.get_pos() + 1)
                if rotary_limit is not None:
                    new_seq_len = min(new_seq_len, rotary_limit)
                grown_cache = KVCache(
                    batch_size=num_samples,
                    seq_len=new_seq_len,
                    device=device,
                    dtype=dtype,
                    **kv_model_kwargs,
                )
                grown_cache.prefill(kv_cache_decode)
                kv_cache_decode = grown_cache

            # Prepare logits for next iteration
            ids = torch.tensor(token_column, dtype=torch.long, device=device).unsqueeze(1)
            logits = self.model.forward(ids, kv_cache=kv_cache_decode)[:, -1, :]  # (B, vocab_size)

    def generate_batch(self, tokens, num_samples=1, **kwargs):
        """
        Non-streaming batch generation that just returns the final token sequences.
        Returns a list of token sequences (list of lists of ints).
        Terminal tokens (assistant_end, bos) are not included in the results.
        """
        assistant_end = self.tokenizer.encode_special("<|assistant_end|>")
        bos = self.tokenizer.get_bos_token_id()
        results = [tokens.copy() for _ in range(num_samples)]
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
            # Stop if all rows are completed
            if all(completed):
                break
        return results, masks


if __name__ == "__main__":
    """
    Quick inline test to make sure that the naive/slow model.generate function
    is equivalent to the faster Engine.generate function here.
    """
    import time
    # init compute
    device_type = autodetect_device_type()
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    # load the model and tokenizer
    model, tokenizer, meta = load_model("base", device, phase="eval")
    bos_token_id = tokenizer.get_bos_token_id()
    # common hyperparameters
    kwargs = dict(max_tokens=64, temperature=0.0)
    # set the starting prompt
    prompt_tokens = tokenizer.encode("The chemical formula of water is", prepend=bos_token_id)
    # generate the reference sequence using the model.generate() function
    generated_tokens = []
    torch.cuda.synchronize()
    t0 = time.time()
    stream = model.generate(prompt_tokens, **kwargs)
    for token in stream:
        generated_tokens.append(token)
        chunk = tokenizer.decode([token])
        print(chunk, end="", flush=True)
    print()
    torch.cuda.synchronize()
    t1 = time.time()
    print(f"Reference time: {t1 - t0:.2f}s")
    reference_ids = generated_tokens
    # generate tokens with Engine
    generated_tokens = []
    engine = Engine(model, tokenizer)
    stream = engine.generate(prompt_tokens, num_samples=1, **kwargs) # note: runs in fp32
    torch.cuda.synchronize()
    t0 = time.time()
    for token_column, token_masks in stream:
        token = token_column[0] # only print out the first row
        generated_tokens.append(token)
        chunk = tokenizer.decode([token])
        print(chunk, end="", flush=True)
    print()
    torch.cuda.synchronize()
    t1 = time.time()
    print(f"Engine time: {t1 - t0:.2f}s")
    # compare the two sequences
    for i in range(len(reference_ids)):
        if reference_ids[i] != generated_tokens[i]:
            print(f"Mismatch at {i}: {reference_ids[i]} != {generated_tokens[i]}")
            break
    print(f"Match: {reference_ids == generated_tokens}")

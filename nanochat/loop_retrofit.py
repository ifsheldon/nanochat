"""Run a shared range of a frozen GPT twice, or adapt it once as a control."""

import math
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Literal

import torch
from torch import nn

from nanochat.gpt import GPT, Linear, norm


@dataclass(frozen=True)
class LoopSpec:
    """The repeated range uses zero-based physical layer indices."""

    start: int
    width: int
    mode: Literal["input", "output", "single"]
    gate: Literal["fixed", "scalar", "vector", "dynamic"]
    alpha: float
    rank: int = 0

    def __post_init__(self):
        if self.start < 0 or self.width <= 0 or self.rank < 0:
            raise ValueError("Loop start and LoRA rank must be nonnegative and width must be positive")
        if self.mode not in ("input", "output", "single") or self.gate not in ("fixed", "scalar", "vector", "dynamic"):
            raise ValueError("Unknown loop mode or gate")
        if not 0 <= self.alpha <= 1:
            raise ValueError("Loop alpha must be in [0, 1]")
        if self.mode != "single" and self.gate != "fixed" and self.alpha in (0, 1):
            raise ValueError("A learned sigmoid gate needs an initial alpha strictly between 0 and 1")

    @property
    def stop(self):
        return self.start + self.width


class _AdaptedProjection(nn.Module):
    """Add the low-rank update at the selected visit of the projection."""

    def __init__(self, base, delta):
        super().__init__()
        self.base = base
        self.delta = delta

    def forward(self, x):
        return self.base(x) + self.delta(x)


class LoopAdapter(nn.Module):
    """Only the gate and Q/V updates belong to the saved adapter."""

    def __init__(self, spec, n_embd):
        super().__init__()
        self.lora = nn.ModuleDict()
        if spec.mode == "single":
            self.gate = None
        elif spec.gate == "fixed":
            self.register_buffer("gate", torch.tensor(float(spec.alpha)))
        else:
            bias = math.log(spec.alpha / (1 - spec.alpha))
            if spec.gate == "dynamic":
                self.gate = nn.Linear(n_embd, 1)
                nn.init.zeros_(self.gate.weight)
                nn.init.constant_(self.gate.bias, bias)
            else:
                shape = () if spec.gate == "scalar" else (n_embd,)
                self.gate = nn.Parameter(torch.full(shape, bias))

    def set_alpha(self, alpha: float):
        if "gate" not in self._buffers:
            raise ValueError("set_alpha requires a fixed gate")
        if not 0 <= alpha <= 1:
            raise ValueError("Loop alpha must be in [0, 1]")
        self.gate.fill_(alpha)

    def forward(self, first):
        if isinstance(self.gate, nn.Linear):
            alpha = self.gate(norm(first.float())).sigmoid()
        elif isinstance(self.gate, nn.Parameter):
            alpha = self.gate.sigmoid()
        else:
            alpha = self.gate
        return alpha.to(first.dtype)

    def adapt(self, i, attention, rank):
        for name in ("c_q", "c_v"):
            projection = getattr(attention, name)
            delta = nn.Sequential(
                Linear(projection.in_features, rank, bias=False),
                Linear(rank, projection.out_features, bias=False),
            )
            nn.init.zeros_(delta[1].weight)
            self.lora[f"{i}_{name}"] = delta
            setattr(attention, name, _AdaptedProjection(projection, delta))


class LoopGPT(GPT):
    """Reuse frozen checkpoint storage while keeping cache indices and adapters private.

    Train and save only `model.adapter`. The inherited training FLOP estimate
    assumes full backpropagation through all weights and overstates adapter work.
    """

    @classmethod
    def from_base(cls, base: GPT, spec: LoopSpec) -> "LoopGPT":
        if spec.stop > base.config.n_layer:
            raise ValueError("Repeated range extends past the final GPT layer")

        # assign=True shares detached storage without freezing the caller's parameters.
        with torch.device("meta"):
            model = cls(replace(base.config), pad_vocab_size_to=base.transformer.wte.num_embeddings)
        model.requires_grad_(False)
        model.load_state_dict(base.state_dict(), strict=True, assign=True)
        model.cos, model.sin = base.cos, base.sin
        model.spec = spec
        model._base_counts = base.num_scaling_params()
        with torch.device(base.get_device()):
            model.adapter = LoopAdapter(spec, model.config.n_embd)
            middle = model.transformer.h[spec.start:spec.stop]
            if spec.mode != "single":
                # The second visit needs different cache slots but exactly the same weights.
                model.replay = deepcopy(middle, {id(p): p for p in middle.parameters()})
                middle = model.replay
                for block in (*middle, *model.transformer.h[spec.stop:]):
                    block.attn.layer_idx += spec.width
                # Keep physical indices intact for apply_block. GPT's cost estimates
                # sum over all windows and need the additional visits too.
                model.window_sizes.extend(model.window_sizes[spec.start:spec.stop])
            if spec.rank:
                for i, block in enumerate(middle, spec.start):
                    model.adapter.adapt(i, block.attn, spec.rank)
        return model.train(base.training)

    @property
    def cache_layers(self) -> int:
        return len(self.window_sizes)

    def num_matmul_params(self):
        # GPT counts each Linear module once, including replay modules that
        # share frozen weights. The dynamic gate uses a biased nn.Linear.
        total = super().num_matmul_params()
        if isinstance(self.adapter.gate, nn.Linear):
            total += self.adapter.gate.weight.numel()
        return total

    def num_scaling_params(self):
        """Count shared weights once and separate the adapter in both controls and loops."""
        adapter = sum(p.numel() for p in self.adapter.parameters())
        return {**self._base_counts, "adapter": adapter, "total": self._base_counts["total"] + adapter}

    def _forward_blocks(self, x, apply_block):
        spec = self.spec
        if spec.mode == "single":
            return super()._forward_blocks(x, apply_block)

        backout_layer = self.config.n_layer // 2
        for i, block in enumerate(self.transformer.h):
            if i == spec.start:
                prelude = x
            x = apply_block(i, block, x)
            if i == backout_layer:
                # Keep the original physical layer's first visit, even inside the loop.
                x_backout = x
            if i + 1 == spec.stop:
                first = x
                alpha = self.adapter(first)
                if spec.mode == "input":
                    x = torch.lerp(prelude, first, alpha)
                for j, repeat in enumerate(self.replay, spec.start):
                    x = apply_block(j, repeat, x)
                if spec.mode == "output":
                    x = torch.lerp(first, x, alpha)
        return x, x_backout

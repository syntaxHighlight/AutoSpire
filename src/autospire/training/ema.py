"""Bias-corrected Exponential Moving Average (EMA) weights for stable greedy evaluation."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn


class EMAWeights:
    """Maintain bias-corrected EMA shadow weights matching ``model.state_dict()``.

    Effective decay at update ``s`` (0-indexed before increment) is:
        ``d_eff = min(decay, (1 + s) / (10 + s))``
    which eliminates early random-initialization drag while converging smoothly to ``decay``.
    """

    def __init__(self, model: nn.Module, *, decay: float = 0.999) -> None:
        if not 0.0 < decay <= 1.0:
            raise ValueError(f"EMA decay must be in (0, 1], got {decay}")
        self.decay = float(decay)
        self.step = 0
        self._shadow: dict[str, Tensor] = {
            name: tensor.detach().clone()
            for name, tensor in model.state_dict().items()
        }
        self._float_keys: tuple[str, ...] = tuple(
            name for name, tensor in self._shadow.items() if tensor.is_floating_point()
        )
        self._nonfloat_keys: tuple[str, ...] = tuple(
            name for name, tensor in self._shadow.items() if not tensor.is_floating_point()
        )

    @property
    def effective_decay(self) -> float:
        return min(self.decay, (1.0 + self.step) / (10.0 + self.step))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Blend live model parameters into the shadow state using bias-corrected decay."""
        live = model.state_dict()
        d_eff = self.effective_decay
        alpha = 1.0 - d_eff
        if self._float_keys:
            shadows = [self._shadow[k] for k in self._float_keys]
            sources = [live[k].detach() for k in self._float_keys]
            torch._foreach_lerp_(shadows, sources, alpha)
        for key in self._nonfloat_keys:
            self._shadow[key].copy_(live[key].detach())
        self.step += 1

    @torch.no_grad()
    def sync_character_adapter(self, model: nn.Module, character_index: int) -> int:
        """Immediately copy one character's reset ActionHead strategic adapter slices into EMA shadow."""
        action_head = getattr(model, "action_head", None)
        if action_head is None or not hasattr(action_head, "character_adapter_slot_range"):
            return 0
        num_chars = int(getattr(action_head, "num_characters", 0))
        if not 0 <= character_index < num_chars:
            return 0
        lo, hi = action_head.character_adapter_slot_range(character_index)
        live = model.state_dict()
        copied = 0
        for attr in ("strategy_adapter_down", "strategy_adapter_up", "strategy_adapter_score"):
            key = f"action_head.{attr}"
            shadow = self._shadow.get(key)
            src = live.get(key)
            if (
                shadow is not None
                and src is not None
                and shadow.ndim >= 1
                and 0 <= lo < hi <= shadow.shape[0]
            ):
                shadow[lo:hi].copy_(src[lo:hi].detach().to(device=shadow.device))
                copied += 1
        return copied

    def state_dict(self) -> dict[str, Tensor]:
        return self._shadow

    @torch.no_grad()
    def load_state_dict(self, weights: Mapping[str, Tensor], *, step: int) -> None:
        if type(step) is not int or step < 0:
            raise ValueError(f"EMA step must be a nonnegative integer, got {step!r}")
        expected = set(self._shadow)
        incoming = set(weights)
        if expected != incoming:
            missing = sorted(expected - incoming)
            extra = sorted(incoming - expected)
            raise ValueError(f"EMA state_dict key mismatch (missing={missing[:4]}, extra={extra[:4]})")
        for key, target in self._shadow.items():
            src = weights[key]
            if src.shape != target.shape or src.dtype != target.dtype:
                raise ValueError(
                    f"EMA tensor {key} has {src.dtype} {tuple(src.shape)}, "
                    f"expected {target.dtype} {tuple(target.shape)}"
                )
            target.copy_(src.to(device=target.device))
        self.step = step

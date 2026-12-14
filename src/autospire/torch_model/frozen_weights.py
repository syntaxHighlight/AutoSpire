"""Detached compute copies, kept out of module state and optimizer parameters."""

from __future__ import annotations

import torch
from torch import nn


def refresh_copy(previous: torch.Tensor | None, source: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Preserve graph-captured addresses between snapshots on the same device."""
    if previous is None or previous.device != source.device or previous.dtype != dtype:
        previous = torch.empty_like(source, dtype=dtype)
    return previous.copy_(source.detach())


class FrozenLinear(nn.Linear):
    """An ordinary FP32 projection with an optional frozen compute copy."""

    frozen_weight: torch.Tensor | None = None
    frozen_bias: torch.Tensor | None = None
    frozen = False

    def refresh(self, dtype: torch.dtype) -> None:
        self.frozen = dtype != self.weight.dtype
        if self.frozen:
            self.frozen_weight = refresh_copy(self.frozen_weight, self.weight, dtype)
            if self.bias is not None:
                self.frozen_bias = refresh_copy(self.frozen_bias, self.bias, dtype)

    def disable(self, *, release: bool) -> None:
        self.frozen = False
        if release:
            self.frozen_weight = self.frozen_bias = None

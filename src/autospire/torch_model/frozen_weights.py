"""Detached compute copies, kept out of module state and optimizer parameters."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def refresh_copy(previous: torch.Tensor | None, source: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Preserve graph-captured addresses between snapshots on the same device."""
    with torch.inference_mode(False), torch.no_grad():
        if previous is None or previous.device != source.device or previous.dtype != dtype or previous.shape != source.shape:
            previous = torch.empty_like(source, dtype=dtype)
        return previous.copy_(source.detach())


class ComputeBuffer:
    """Plain detached compute buffer kept outside nn.Module state_dict and parameters."""

    __slots__ = ("tensor", "active")

    def __init__(self) -> None:
        self.tensor: torch.Tensor | None = None
        self.active: bool = False

    def publish(
        self, source: torch.Tensor, dtype: torch.dtype, *, force: bool = False, active: bool = True,
    ) -> None:
        if force or dtype != source.dtype:
            self.tensor = refresh_copy(self.tensor, source, dtype)
            self.active = active
        else:
            self.active = False

    def set_active(self, active: bool) -> None:
        if active and self.tensor is None:
            raise RuntimeError("Cannot activate an unpublished ComputeBuffer")
        self.active = active

    def clear(self, *, release: bool = False) -> None:
        self.active = False
        if release:
            self.tensor = None

    def get(self, fallback: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if self.active and self.tensor is not None and not torch.is_grad_enabled():
            return self.tensor
        return fallback if fallback.dtype == dtype else fallback.to(dtype)


class FrozenLinear(nn.Linear):
    """An ordinary FP32 projection with an optional frozen compute copy."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._weight_buf = ComputeBuffer()
        self._bias_buf = ComputeBuffer()

    @property
    def frozen(self) -> bool:
        return self._weight_buf.active

    @property
    def frozen_weight(self) -> torch.Tensor | None:
        return self._weight_buf.tensor

    @property
    def frozen_bias(self) -> torch.Tensor | None:
        return self._bias_buf.tensor

    def publish_compute_weights(self, dtype: torch.dtype, *, active: bool = True) -> None:
        self._weight_buf.publish(self.weight, dtype, active=active)
        if self.bias is not None:
            self._bias_buf.publish(self.bias, dtype, active=active)

    def set_compute_active(self, active: bool) -> None:
        self._weight_buf.set_active(active)
        if self.bias is not None:
            self._bias_buf.set_active(active)

    def clear_compute_weights(self, *, release: bool = False) -> None:
        self._weight_buf.clear(release=release)
        self._bias_buf.clear(release=release)

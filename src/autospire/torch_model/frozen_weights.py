"""Detached compute copies, kept out of module state and optimizer parameters."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn


def _tensor_version(source: torch.Tensor) -> tuple[int, int]:
    return (id(source), -1 if source.is_inference() else source._version)


def refresh_copy(previous: torch.Tensor | None, source: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Preserve graph-captured addresses between snapshots on the same device."""
    with torch.inference_mode(False), torch.no_grad():
        if previous is None or previous.device != source.device or previous.dtype != dtype or previous.shape != source.shape:
            previous = torch.empty_like(source, dtype=dtype)
        return previous.copy_(source.detach())


class _TrainingWeightCopy(torch.autograd.Function):
    """Attach a fresh autograd edge from a pre-cast BF16 copy back to its FP32 master."""

    @staticmethod
    def forward(ctx: Any, copy: torch.Tensor, master: torch.Tensor) -> torch.Tensor:
        del ctx, master
        return copy.detach()

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[None, torch.Tensor]:
        del ctx
        (grad,) = grad_outputs
        return None, grad.float()


class ComputeBuffer:
    """Plain detached compute buffer kept outside nn.Module state_dict and parameters."""

    __slots__ = ("tensor", "active", "training_active", "version")

    def __init__(self) -> None:
        self.tensor: torch.Tensor | None = None
        self.active: bool = False
        self.training_active: bool = False
        self.version: tuple[int, int] | None = None

    def publish(
        self,
        source: torch.Tensor,
        dtype: torch.dtype,
        *,
        force: bool = False,
        active: bool = True,
        training: bool = False,
        check_versions: bool = False,
    ) -> None:
        if not force and dtype == source.dtype:
            self.active = False
            self.training_active = False
            return
        ver = _tensor_version(source)
        if (
            check_versions
            and self.tensor is not None
            and self.version == ver
            and self.tensor.device == source.device
            and self.tensor.dtype == dtype
            and self.tensor.shape == source.shape
        ):
            self.active = active
            self.training_active = training
            return
        self.tensor = refresh_copy(self.tensor, source, dtype)
        self.version = ver
        self.active = active
        self.training_active = training

    def set_active(self, active: bool) -> None:
        if active and self.tensor is None:
            raise RuntimeError("Cannot activate an unpublished ComputeBuffer")
        self.active = active

    def clear(self, *, release: bool = False) -> None:
        self.active = False
        self.training_active = False
        if release:
            self.tensor = None
            self.version = None

    def clear_training(self, *, release: bool = False) -> None:
        self.training_active = False
        if release and not self.active:
            self.tensor = None
            self.version = None

    def is_training_current(self, master: torch.Tensor, dtype: torch.dtype) -> bool:
        return (
            self.training_active
            and self.tensor is not None
            and self.tensor.dtype == dtype
            and self.tensor.device == master.device
            and self.version == _tensor_version(master)
        )

    def get(self, fallback: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if fallback.dtype == dtype:
            return fallback
        if self.active and self.tensor is not None and not torch.is_grad_enabled():
            return self.tensor
        if self.is_training_current(fallback, dtype):
            assert self.tensor is not None
            if torch.is_grad_enabled() and fallback.requires_grad:
                return cast(torch.Tensor, _TrainingWeightCopy.apply(self.tensor, fallback))
            return self.tensor
        return fallback.to(dtype)


class FrozenLinear(nn.Linear):
    """A bias-free FP32 projection with optional frozen and training BF16 compute copies."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        if bias:
            raise ValueError("FrozenLinear is bias-free")
        super().__init__(in_features, out_features, bias=False, device=device, dtype=dtype)
        self._weight_buf = ComputeBuffer()

    @property
    def frozen(self) -> bool:
        return self._weight_buf.active

    @property
    def training_cached(self) -> bool:
        return self._weight_buf.training_active

    @property
    def frozen_weight(self) -> torch.Tensor | None:
        return self._weight_buf.tensor

    def compute_weight(self, dtype: torch.dtype) -> torch.Tensor:
        return self._weight_buf.get(self.weight, dtype)

    def publish_compute_weights(
        self, dtype: torch.dtype, *, active: bool = True, check_versions: bool = False,
    ) -> None:
        self._weight_buf.publish(
            self.weight, dtype, active=active, training=not active, check_versions=check_versions,
        )

    def publish_training_weights(self, dtype: torch.dtype, *, check_versions: bool = False) -> None:
        self._weight_buf.publish(
            self.weight, dtype, active=False, training=True, check_versions=check_versions,
        )

    def set_compute_active(self, active: bool) -> None:
        self._weight_buf.set_active(active)

    def clear_compute_weights(self, *, release: bool = False) -> None:
        self._weight_buf.clear(release=release)

    def clear_training_weights(self, *, release: bool = False) -> None:
        self._weight_buf.clear_training(release=release)

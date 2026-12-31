"""Detached compute copies, kept out of module state and optimizer parameters."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any, NamedTuple, cast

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
        active: bool = True,
        training: bool = False,
        check_versions: bool = False,
    ) -> None:
        if dtype == source.dtype:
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

    def clear(self, *, release: bool = False) -> None:
        self.active = False
        self.training_active = False
        self.version = None
        if release:
            self.tensor = None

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
        if not torch.compiler.is_compiling() and self.is_training_current(fallback, dtype):
            assert self.tensor is not None
            if torch.is_grad_enabled() and fallback.requires_grad:
                return cast(torch.Tensor, _TrainingWeightCopy.apply(self.tensor, fallback))
            return self.tensor
        return fallback.to(dtype)


class ComputeBinding(NamedTuple):
    """Binds a ComputeBuffer to its master tensor and device/training scope."""

    buffer: ComputeBuffer
    source: torch.Tensor
    cuda_only: bool = False
    training_managed: bool = False


type ComputeSnapshot = tuple[tuple[ComputeBinding, bool, bool, torch.dtype | None], ...]


def iter_compute_bindings(
    modules: nn.Module | Sequence[nn.Module],
    *,
    exclude: Sequence[nn.Module] = (),
) -> list[ComputeBinding]:
    """Collect all ComputeBindings under one or more nn.Module subtrees."""
    roots = (modules,) if isinstance(modules, nn.Module) else modules
    excluded = {id(m) for m in exclude}
    seen: set[int] = set()
    bindings: list[ComputeBinding] = []

    def visit(mod: nn.Module) -> None:
        mid = id(mod)
        if mid in excluded or mid in seen:
            return
        seen.add(mid)
        getter = getattr(mod, "_compute_bindings", None)
        if getter is not None:
            bindings.extend(getter())
        for child in mod.children():
            visit(child)

    for root in roots:
        visit(root)
    return bindings


def publish_compute_weights(
    modules: nn.Module | Sequence[nn.Module],
    dtype: torch.dtype,
    *,
    active: bool = True,
    training: bool = False,
    check_versions: bool = False,
    exclude: Sequence[nn.Module] = (),
    include_cuda_only: bool = False,
) -> None:
    """Publish detached compute buffers across one or more module subtrees."""
    for binding in iter_compute_bindings(modules, exclude=exclude):
        if (binding.cuda_only and not include_cuda_only and not binding.source.is_cuda) or dtype == binding.source.dtype:
            binding.buffer.clear(release=False)
        else:
            binding.buffer.publish(
                binding.source, dtype, active=active, training=training, check_versions=check_versions,
            )


def clear_compute_weights(
    modules: nn.Module | Sequence[nn.Module],
    *,
    release: bool = False,
    exclude: Sequence[nn.Module] = (),
) -> None:
    """Clear detached compute buffers across one or more module subtrees."""
    for binding in iter_compute_bindings(modules, exclude=exclude):
        binding.buffer.clear(release=release)


def snapshot_compute_weights(
    modules: nn.Module | Sequence[nn.Module],
    *,
    exclude: Sequence[nn.Module] = (),
) -> ComputeSnapshot:
    """Capture active/training flags and compute dtypes for later in-place restoration."""
    return tuple(
        (
            binding,
            binding.buffer.active,
            binding.buffer.training_active,
            binding.buffer.tensor.dtype if binding.buffer.tensor is not None else None,
        )
        for binding in iter_compute_bindings(modules, exclude=exclude)
    )


def restore_compute_weights(snapshot: ComputeSnapshot) -> None:
    """Restore ComputeBuffer states in-place without reallocating matching tensors."""
    for binding, was_active, was_training, prev_dtype in snapshot:
        if not was_active and not was_training:
            binding.buffer.clear(release=False)
        else:
            assert prev_dtype is not None
            binding.buffer.publish(
                binding.source, prev_dtype, active=was_active, training=was_training, check_versions=True,
            )


@contextmanager
def frozen_compute_weights(
    modules: nn.Module | Sequence[nn.Module],
    dtype: torch.dtype,
    *,
    exclude: Sequence[nn.Module] = (),
) -> Generator[None]:
    """Temporarily publish frozen compute buffers for a subtree and restore previous state on exit."""
    snap = snapshot_compute_weights(modules, exclude=exclude)
    try:
        publish_compute_weights(modules, dtype, active=True, training=False, check_versions=True, exclude=exclude)
        yield
    finally:
        restore_compute_weights(snap)


def refresh_training_weights(model: nn.Module, dtype: torch.dtype = torch.bfloat16) -> None:
    """Publish detached BF16 compute copies for every FrozenLinear and StaticMoEBranch once per step."""
    for binding in iter_compute_bindings(model):
        if binding.training_managed:
            binding.buffer.publish(binding.source, dtype, active=False, training=True, check_versions=True)


def clear_training_weights(model: nn.Module, *, release: bool = False) -> None:
    for binding in iter_compute_bindings(model):
        if binding.training_managed:
            binding.buffer.clear_training(release=release)


class FrozenLinear(nn.Linear):
    """A bias-free FP32 projection with optional frozen and training BF16 compute copies."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device: Any = None,
        dtype: Any = None,
        *,
        cuda_only: bool = False,
    ) -> None:
        if bias:
            raise ValueError("FrozenLinear is bias-free")
        super().__init__(in_features, out_features, bias=False, device=device, dtype=dtype)
        self._weight_buf = ComputeBuffer()
        self._cuda_only = cuda_only

    def _compute_bindings(self) -> tuple[ComputeBinding, ...]:
        return (ComputeBinding(self._weight_buf, self.weight, cuda_only=self._cuda_only, training_managed=True),)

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

    def clear_compute_weights(self, *, release: bool = False) -> None:
        self._weight_buf.clear(release=release)

    def clear_training_weights(self, *, release: bool = False) -> None:
        self._weight_buf.clear_training(release=release)

"""Shared setup for synchronous online training."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from autospire.json_types import JSONObject, JSONValue
from autospire.training.optimizing import MoonlightOptimizer, make_optimizer
from kernels.torch_device import cuda_active, default_device

_MIB = 1024 * 1024
type Emit = Callable[[JSONValue], None]


@dataclass(frozen=True, slots=True)
class PolicyVersion:
    completed_rounds: int
    optimizer_updates: int
    policy_id: str


@dataclass(slots=True)
class FloorStats:
    count: int = 0
    total: int = 0
    maximum: int = 0

    def add(self, floors: int) -> None:
        self.count += 1
        self.total += floors
        self.maximum = max(self.maximum, floors)

    def merge(self, group: FloorStats) -> None:
        self.count += group.count
        self.total += group.total
        self.maximum = max(self.maximum, group.maximum)

    @property
    def mean(self) -> float | None:
        return self.total / self.count if self.count else None

    def to_json(self) -> JSONObject:
        return {
            "mean_floors_reached": self.mean,
            "max_floors_reached": self.maximum if self.count else None,
        }


def materialize() -> None:
    if cuda_active():
        torch.cuda.current_stream().synchronize()


_round_peak_bytes = 0


def memory_active() -> int:
    device = default_device()
    return int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else 0


def memory_cache() -> int:
    device = default_device()
    return int(torch.cuda.memory_reserved(device)) if device.type == "cuda" else 0


def memory_peak() -> int:
    device = default_device()
    if device.type != "cuda":
        return 0
    return max(_round_peak_bytes, int(torch.cuda.max_memory_allocated(device)))


def reset_memory_peak() -> None:
    global _round_peak_bytes
    _round_peak_bytes = 0
    device = default_device()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def sample_memory_peak() -> int:
    """Return current CUDA peak bytes, preserve round-wide peak, and reset peak stats."""
    global _round_peak_bytes
    device = default_device()
    if device.type != "cuda":
        return 0
    peak = int(torch.cuda.max_memory_allocated(device))
    if peak > _round_peak_bytes:
        _round_peak_bytes = peak
    torch.cuda.reset_peak_memory_stats(device)
    return peak


def memory_alloc_retries() -> int:
    device = default_device()
    if device.type != "cuda":
        return 0
    return int(torch.cuda.memory_stats(device).get("num_alloc_retries", 0))


def memory_device_total() -> int:
    device = default_device()
    if device.type != "cuda":
        return 0
    return int(torch.cuda.get_device_properties(device).total_memory)


def memory_device_used() -> int:
    device = default_device()
    if device.type != "cuda":
        return 0
    free, total = torch.cuda.mem_get_info(device)
    return max(0, int(total) - int(free))


def _snapshot_device_group(
    items: Sequence[tuple[str, torch.Tensor]],
) -> list[tuple[str, torch.Tensor]]:
    """Coalesce same-(device, dtype) non-CPU tensors into a single contiguous D2H transfer."""
    if len(items) == 1:
        name, tensor = items[0]
        return [(name, tensor.to(device="cpu", copy=True, memory_format=torch.contiguous_format))]
    flat_dev = torch.cat([tensor.reshape(-1) for _, tensor in items])
    flat_cpu = flat_dev.to(device="cpu", non_blocking=False)
    del flat_dev
    sizes = [tensor.numel() for _, tensor in items]
    return [
        (name, chunk.view_as(tensor))
        for (name, tensor), chunk in zip(items, flat_cpu.split(sizes), strict=True)
    ]


def _cpu_snapshot(views: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Copy directly into storage owned by the writer, coalescing non-CPU D2H by (device, dtype)."""
    if not views:
        return {}
    saved: dict[str, torch.Tensor] = {}
    device_groups: dict[tuple[torch.device, torch.dtype], list[tuple[str, torch.Tensor]]] = {}
    for name, value in views.items():
        detached = value.detach()
        if detached.device.type == "cpu":
            saved[name] = detached.clone(memory_format=torch.contiguous_format)
        else:
            device_groups.setdefault((detached.device, detached.dtype), []).append((name, detached))
    if not device_groups:
        return saved
    for items in device_groups.values():
        for name, cpu_tensor in _snapshot_device_group(items):
            saved[name] = cpu_tensor
    return {name: saved[name] for name in views}


def _training_optimizer_state(model: nn.Module, optimizer: MoonlightOptimizer) -> dict[str, torch.Tensor]:
    del model
    return _cpu_snapshot(optimizer.state_views(training_checkpoint=True))


def _optimizer(
    model: nn.Module, optimizer_configuration: JSONObject, state: Mapping[str, torch.Tensor],
    *, expected_updates: int | None = None,
) -> MoonlightOptimizer:
    optimizer = make_optimizer(model, optimizer_configuration)
    optimizer.load_state_tensors(
        state, expected_updates=expected_updates, training_checkpoint=True,
    )
    return optimizer


def _configure_memory() -> None:
    if cuda_active():
        torch.cuda.empty_cache()

"""Shared setup for synchronous online training."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import torch
from torch import nn

from autospire.config import integer
from autospire.json_types import JSONObject, JSONValue
from autospire.training.checkpoint import _sync_directory, verify_checkpoint_tensors
from autospire.training.optimizing import MoonlightOptimizer, make_optimizer
from kernels.torch_device import cuda_active, default_device

_MIB = 1024 * 1024
_EMA_PREFIX = "scene_encoder_ema."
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


def target_batch_width(fields: JSONObject, concurrency: int) -> int:
    return min(integer(fields, "rolloutBatchSize", concurrency), integer(fields, "onlineMaximumInFlight", concurrency))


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


@runtime_checkable
class SceneEncoderEMA(Protocol):
    def scene_ema_sources(self) -> dict[str, torch.Tensor]: ...

    def scene_ema_parameters(self) -> dict[str, torch.Tensor]: ...

    def load_scene_ema_parameters(self, weights: Mapping[str, torch.Tensor]) -> None: ...

    def advance_scene_ema(self, decay: float) -> None: ...


def _write_json(path: Path, value: JSONValue, *, durable: bool = False) -> None:
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.") as stream:
        stream.write(data)
        stream.flush()
        if durable:
            os.fsync(stream.fileno())
        os.link(stream.name, path)
    if durable:
        _sync_directory(path.parent)


def _training_optimizer_state(model: nn.Module, optimizer: MoonlightOptimizer) -> dict[str, torch.Tensor]:
    state = optimizer.state_tensors(training_checkpoint=True)
    if isinstance(model, SceneEncoderEMA):
        state.update((_EMA_PREFIX + name, value) for name, value in model.scene_ema_parameters().items())
    return state


def _optimizer(
    model: nn.Module, optimizer_configuration: JSONObject, state: Mapping[str, torch.Tensor],
    *, expected_updates: int | None = None,
) -> MoonlightOptimizer:
    teacher = model if isinstance(model, SceneEncoderEMA) else None
    ema = {key.removeprefix(_EMA_PREFIX): value for key, value in state.items() if key.startswith(_EMA_PREFIX)}
    verify_checkpoint_tensors(ema, teacher.scene_ema_sources() if teacher is not None else {}, prefix=_EMA_PREFIX)
    optimizer = make_optimizer(model, optimizer_configuration)
    optimizer.load_state_tensors(
        {k: v for k, v in state.items() if not k.startswith(_EMA_PREFIX)},
        expected_updates=expected_updates, training_checkpoint=True,
    )
    if teacher is not None:
        teacher.load_scene_ema_parameters(ema)
    return optimizer


def _configure_memory() -> None:
    if cuda_active():
        torch.cuda.empty_cache()

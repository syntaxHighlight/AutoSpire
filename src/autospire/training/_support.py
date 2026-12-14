"""Shared setup for online RLOO training."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol, runtime_checkable

import torch
from torch import nn

from autospire.config import TrainingConfig
from autospire.json_types import JSONObject, JSONValue
from autospire.training.checkpoint import _sync_directory
from autospire.training.optimizing import MoonlightOptimizer, make_optimizer
from kernels.torch_device import cuda_active, mps_active

_MIB = 1024 * 1024
_EMA_PREFIX = "scene_encoder_ema."
type Emit = Callable[[JSONValue], None]
type WeightSnapshot = tuple[tuple[str, torch.Tensor], ...]

_mps_peak_bytes: int = 0


def seed_device(seed: int) -> None:
    torch.manual_seed(seed)
    if cuda_active():
        torch.cuda.manual_seed_all(seed)
    if mps_active():
        torch.mps.manual_seed(seed)


def materialize(*_items: object) -> None:
    if cuda_active():
        torch.cuda.current_stream().synchronize()
    elif mps_active():
        torch.mps.synchronize()


def flatten_parameters(model: nn.Module) -> WeightSnapshot:
    return tuple((name, value.detach().clone()) for name, value in model.state_dict().items())


def memory_active() -> int:
    global _mps_peak_bytes
    if cuda_active():
        return int(torch.cuda.memory_allocated())
    if mps_active():
        current = int(torch.mps.current_allocated_memory())
        if current > _mps_peak_bytes:
            _mps_peak_bytes = current
        return current
    return 0


def memory_cache() -> int:
    if cuda_active():
        return int(torch.cuda.memory_reserved())
    if mps_active():
        return int(torch.mps.driver_allocated_memory())
    return 0


def memory_peak() -> int:
    global _mps_peak_bytes
    if cuda_active():
        return int(torch.cuda.max_memory_allocated())
    if mps_active():
        current = int(torch.mps.current_allocated_memory())
        if current > _mps_peak_bytes:
            _mps_peak_bytes = current
        return _mps_peak_bytes
    return 0


def reset_memory_peak() -> None:
    global _mps_peak_bytes
    if cuda_active():
        torch.cuda.reset_peak_memory_stats()
    elif mps_active():
        _mps_peak_bytes = int(torch.mps.current_allocated_memory())


@runtime_checkable
class SceneEncoderEMA(Protocol):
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
    state = optimizer.state_tensors()
    if isinstance(model, SceneEncoderEMA):
        state.update((_EMA_PREFIX + name, value) for name, value in model.scene_ema_parameters().items())
    return state


def _restore_scene_ema(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    if isinstance(model, SceneEncoderEMA):
        ema_state = {
            key.removeprefix(_EMA_PREFIX): value for key, value in state.items() if key.startswith(_EMA_PREFIX)
        }
        if ema_state:
            model.load_scene_ema_parameters(ema_state)


def _optimizer(
    model: nn.Module, optimizer_configuration: JSONObject, state: Mapping[str, torch.Tensor],
) -> MoonlightOptimizer:
    _restore_scene_ema(model, state)
    optimizer = make_optimizer(model, optimizer_configuration)
    optimizer.load_state_tensors({k: v for k, v in state.items() if not k.startswith(_EMA_PREFIX)})
    return optimizer


def trim_device_cache(limit_bytes: int) -> None:
    """Release fragmented allocator pools when driver reservations exceed the training budget."""
    if mps_active() and memory_cache() > limit_bytes:
        torch.mps.empty_cache()


def _configure_memory(_configuration: TrainingConfig) -> None:
    if mps_active():
        torch.mps.empty_cache()
    elif cuda_active():
        torch.cuda.empty_cache()

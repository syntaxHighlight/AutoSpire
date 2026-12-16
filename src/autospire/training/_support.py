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
from kernels.torch_device import cuda_active

_MIB = 1024 * 1024
_EMA_PREFIX = "scene_encoder_ema."
type Emit = Callable[[JSONValue], None]
type WeightSnapshot = tuple[tuple[str, torch.Tensor], ...]


def seed_device(seed: int) -> None:
    torch.manual_seed(seed)
    if cuda_active():
        torch.cuda.manual_seed_all(seed)


def materialize(*_items: object) -> None:
    if cuda_active():
        torch.cuda.current_stream().synchronize()


def flatten_parameters(model: nn.Module) -> WeightSnapshot:
    return tuple((name, value.detach().clone()) for name, value in model.state_dict().items())


_round_peak_bytes = 0


def memory_active() -> int:
    return int(torch.cuda.memory_allocated()) if cuda_active() else 0


def memory_cache() -> int:
    return int(torch.cuda.memory_reserved()) if cuda_active() else 0


def memory_peak() -> int:
    if not cuda_active():
        return 0
    return max(_round_peak_bytes, int(torch.cuda.max_memory_allocated()))


def reset_memory_peak() -> None:
    global _round_peak_bytes
    _round_peak_bytes = 0
    if cuda_active():
        torch.cuda.reset_peak_memory_stats()


def sample_memory_peak() -> int:
    """Return current CUDA peak bytes, preserve round-wide peak, and reset peak stats."""
    global _round_peak_bytes
    if not cuda_active():
        return 0
    peak = int(torch.cuda.max_memory_allocated())
    if peak > _round_peak_bytes:
        _round_peak_bytes = peak
    torch.cuda.reset_peak_memory_stats()
    return peak


def memory_alloc_retries() -> int:
    if not cuda_active():
        return 0
    return int(torch.cuda.memory_stats().get("num_alloc_retries", 0))


def memory_device_total() -> int:
    if not cuda_active():
        return 0
    return int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)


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


def trim_device_cache(_limit_bytes: int) -> None:
    """No-op on CUDA/CPU; PyTorch caching allocator manages CUDA pools directly."""


def _configure_memory(_configuration: TrainingConfig) -> None:
    if cuda_active():
        torch.cuda.empty_cache()

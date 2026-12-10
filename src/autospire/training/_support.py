"""Shared setup for online RLOO training."""

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, runtime_checkable

import mlx.core as mx
from mlx import nn
from mlx.optimizers import Optimizer
from mlx.utils import tree_flatten, tree_unflatten

from autospire.config import TrainingConfig, integer, real
from autospire.json_types import JSONObject, JSONValue
from autospire.mlx_model._mlx_types import flatten_arrays
from autospire.training.checkpoint import _sync_directory
from autospire.training.optimizing import make_optimizer

_MIB = 1024 * 1024
_EMA_PREFIX = "scene_encoder_ema."
type Emit = Callable[[JSONValue], None]
type WeightSnapshot = tuple[tuple[str, mx.array], ...]


def seed_device(seed: int) -> None:
    mx.random.seed(seed)


def materialize(*items: object) -> None:
    mx.eval(*items)


def flatten_parameters(model: nn.Module) -> WeightSnapshot:
    return tuple(flatten_arrays(model.parameters()))


def memory_peak() -> int:
    return int(mx.get_peak_memory())


def reset_memory_peak() -> None:
    mx.reset_peak_memory()


def memory_active() -> int:
    return int(mx.get_active_memory())


def memory_cache() -> int:
    return int(mx.get_cache_memory())


@runtime_checkable
class SceneEncoderEMA(Protocol):
    def scene_ema_parameters(self) -> dict[str, mx.array]: ...

    def load_scene_ema_parameters(self, weights: dict[str, mx.array]) -> None: ...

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


def _training_optimizer_state(model: nn.Module, optimizer: Optimizer) -> dict[str, mx.array]:
    state = dict(tree_flatten(optimizer.state))
    if isinstance(model, SceneEncoderEMA):
        state.update((_EMA_PREFIX + name, value) for name, value in model.scene_ema_parameters().items())
    mx.eval(state)
    return state


def _restore_scene_ema(model: nn.Module, state: dict[str, mx.array]) -> None:
    if isinstance(model, SceneEncoderEMA):
        model.load_scene_ema_parameters({
            key.removeprefix(_EMA_PREFIX): value for key, value in state.items() if key.startswith(_EMA_PREFIX)
        })


def _optimizer(model: nn.Module, optimizer_configuration: JSONObject, state: dict[str, mx.array]) -> Optimizer:
    _restore_scene_ema(model, state)
    optimizer = make_optimizer(model, optimizer_configuration)
    optimizer.state = tree_unflatten([(key, value) for key, value in state.items() if not key.startswith(_EMA_PREFIX)])
    base_lr = real(optimizer_configuration, "learningRate")
    sub_optimizers = getattr(optimizer, "optimizers", (optimizer,))
    for sub in sub_optimizers:
        schedulers = getattr(sub, "_schedulers", {})
        if "learning_rate" in schedulers:
            sub.learning_rate = schedulers["learning_rate"](sub.step)
        else:
            sub.learning_rate = base_lr
    return optimizer


def _configure_memory(configuration: TrainingConfig) -> None:
    fields = configuration.fields
    if fields.get("mlxCacheLimitMiB") is not None:
        mx.set_cache_limit(integer(fields, "mlxCacheLimitMiB", minimum=0) * _MIB)

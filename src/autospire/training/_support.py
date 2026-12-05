"""Shared setup for training, checkpoint collection, and fixed replay."""

import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, runtime_checkable

import mlx.core as mx
from mlx import nn
from mlx.optimizers import Optimizer
from mlx.utils import tree_flatten, tree_unflatten

from autospire.config import ModelConfig, TrainingConfig, integer, string
from autospire.identity import canonical_json, is_content_id
from autospire.json_types import JSONValue
from autospire.training.checkpoint import (
    CheckpointMetadata,
    _sync_directory,
    read_checkpoint_metadata,
)
from autospire.training.optimizing import make_optimizer

_MIB = 1024 * 1024
_EMA_PREFIX = "scene_encoder_ema."
type Emit = Callable[[JSONValue], None]


@runtime_checkable
class SceneEncoderEMA(Protocol):
    def scene_ema_parameters(self) -> dict[str, mx.array]: ...

    def load_scene_ema_parameters(self, weights: dict[str, mx.array]) -> None: ...

    def advance_scene_ema(self, decay: float) -> None: ...


def _write_json(path: Path, value: JSONValue, *, durable: bool = False) -> None:
    data = canonical_json(value) + b"\n"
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


def _optimizer(model: nn.Module, metadata: CheckpointMetadata, state: dict[str, mx.array]) -> Optimizer:
    _restore_scene_ema(model, state)
    optimizer = make_optimizer(model, metadata.optimizer_configuration)
    optimizer.state = tree_unflatten([(key, value) for key, value in state.items() if not key.startswith(_EMA_PREFIX)])
    return optimizer


def _configure_memory(configuration: TrainingConfig) -> None:
    fields = configuration.fields
    if fields.get("mlxCacheLimitMiB") is not None:
        mx.set_cache_limit(integer(fields, "mlxCacheLimitMiB", minimum=0) * _MIB)


def _critic_move_vocabulary(metadata: CheckpointMetadata, model: ModelConfig) -> tuple[str, int] | None:
    if model.critic is None:
        return None
    move_id = string(metadata.vocabulary, "criticMoveVocabularyID")
    if not is_content_id(move_id):
        raise ValueError("Critic checkpoint requires a valid critic move vocabulary ID")
    return move_id, integer(metadata.vocabulary, "criticMoveCount")


def _read_recipe_checkpoint_metadata(path: Path) -> CheckpointMetadata:
    prefix, separator, suffix = path.name.partition("-")
    if prefix != "round" or not separator or not suffix.isascii() or not suffix.isdigit() or str(int(suffix)) != suffix:
        raise ValueError("Expected a Python checkpoint directory named round-N")
    return read_checkpoint_metadata(path.parent, int(suffix))

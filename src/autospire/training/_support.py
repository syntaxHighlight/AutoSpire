"""Shared setup for training, checkpoint collection, and fixed replay."""

import os
import tempfile
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx.optimizers import Optimizer
from mlx.utils import tree_unflatten

from autospire.config import ModelConfig, TrainingConfig, integer, real, string
from autospire.engine.session import EngineOptions
from autospire.identity import canonical_json, is_content_id
from autospire.json_types import JSONValue
from autospire.training.checkpoint import (
    CheckpointMetadata,
    LoadedCheckpoint,
    load_checkpoint,
)
from autospire.training.optimizing import make_optimizer

_MIB = 1024 * 1024
type Emit = Callable[[JSONValue], None]


def _write_json(path: Path, value: JSONValue) -> None:
    data = canonical_json(value) + b"\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.") as stream:
        stream.write(data)
        stream.flush()
        os.link(stream.name, path)


def _engine(configuration: TrainingConfig, *, command_timing: bool = False) -> EngineOptions:
    engine = configuration.engine
    return EngineOptions(
        fork=Path(string(engine, "fork")), dotnet=Path(string(engine, "dotnet")),
        character=string(engine, "character"), act_pool=string(engine, "actPool"), locale=string(engine, "locale"),
        ascension=integer(engine, "ascension", minimum=0) if engine.get("ascension") is not None else None,
        timeout=real(engine, "timeoutSeconds"),
        rng_mode=string(engine, "rngMode"),
        command_timing=command_timing,
    )


def _optimizer(model: nn.Module, metadata: CheckpointMetadata, state: dict[str, mx.array]) -> Optimizer:
    optimizer = make_optimizer(model, metadata.optimizer_configuration)
    optimizer.state = tree_unflatten(list(state.items()))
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


def _read_recipe_checkpoint(path: Path) -> LoadedCheckpoint:
    prefix, separator, suffix = path.name.partition("-")
    if prefix != "round" or not separator or not suffix.isascii() or not suffix.isdigit() or str(int(suffix)) != suffix:
        raise ValueError("Expected a Python checkpoint directory named round-N")
    return load_checkpoint(path.parent, int(suffix))

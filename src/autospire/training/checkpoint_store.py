"""Thin one-way mirror of completed round-N/ checkpoints for cross-machine persistence."""

import json
import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from autospire.json_types import JSONObject
from autospire.training.checkpoint import (
    _MANIFEST,
    _OPTIMIZER,
    _WEIGHTS,
    CheckpointError,
    CheckpointMetadata,
    _checkpoint_rounds,
    _round_directory,
    _sync_directory,
    read_checkpoint_metadata,
)

_COPY_BLOCK = 1024 * 1024


def _require_distinct(store: Path, experiment: Path) -> None:
    durable, local = store.resolve(), experiment.resolve()
    if durable.is_relative_to(local) or local.is_relative_to(durable):
        raise CheckpointError("The persistent store and local experiment must be separate directories")


def _copy_durable(source: Path, destination: Path) -> None:
    with source.open("rb") as incoming, destination.open("wb") as outgoing:
        shutil.copyfileobj(incoming, outgoing, _COPY_BLOCK)
        outgoing.flush()
        os.fsync(outgoing.fileno())


def _write_json(path: Path, value: JSONObject) -> None:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
    pending = path.with_name(f".{path.name}.tmp")
    with pending.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)


def save_configuration(directory: Path, model: JSONObject, training: JSONObject) -> None:
    """Both in-place runs and remote mirrors can be evaluated and resumed by name."""
    directory.mkdir(parents=True, exist_ok=True)
    _write_json(directory / "model.json", model)
    _write_json(directory / "training.json", training)


def _valid_round(store: Path, completed_rounds: int) -> CheckpointMetadata | None:
    directory = _round_directory(store, completed_rounds)
    if not all((directory / name).is_file() for name in (_WEIGHTS, _OPTIMIZER, _MANIFEST)):
        return None
    try:
        return read_checkpoint_metadata(store, completed_rounds)
    except CheckpointError:
        return None


def _prune_older(store: Path, current_round: int) -> None:
    rounds = sorted(_checkpoint_rounds(store), reverse=True)
    complete: list[int] = []
    for index in rounds:
        if index <= current_round and _valid_round(store, index) is not None:
            complete.append(index)
            if len(complete) == 2:
                break
    if len(complete) < 2:
        return
    keep_from = complete[-1]
    for index in rounds:
        if index < keep_from:
            shutil.rmtree(_round_directory(store, index))


class CheckpointStore:
    """Mirror each locally published round-N/ directory and retain the last two complete copies."""

    def __init__(self, store: Path, experiment: Path, training: JSONObject) -> None:
        _require_distinct(store, experiment)
        self.directory = store
        self.training = training

    def sync(self, checkpoint: CheckpointMetadata, *, reason: str = "periodic") -> bool:
        del reason
        self.directory.mkdir(parents=True, exist_ok=True)
        destination = _round_directory(self.directory, checkpoint.completed_rounds)
        if destination.exists():
            shutil.rmtree(destination)
        destination.mkdir()
        # Copy tensors first and write checkpoint.json last so partial copies are ignored on restore.
        for name in (_WEIGHTS, _OPTIMIZER):
            _copy_durable(checkpoint.directory / name, destination / name)
        if not all((self.directory / name).is_file() for name in ("model.json", "training.json")):
            save_configuration(self.directory, checkpoint.model_configuration, self.training)
        _copy_durable(checkpoint.directory / _MANIFEST, destination / _MANIFEST)
        _prune_older(self.directory, checkpoint.completed_rounds)
        return True


def latest_complete_checkpoint(store: Path) -> CheckpointMetadata:
    """Ignore unfinished uploads, as in cross-session restore."""
    try:
        rounds = sorted(_checkpoint_rounds(store), reverse=True)
    except FileNotFoundError:
        rounds = []
    for completed_rounds in rounds:
        metadata = _valid_round(store, completed_rounds)
        if metadata is not None:
            return metadata
    raise CheckpointError(f"No complete checkpoint in {store}")


def restore_checkpoint(store: Path, experiment: Path) -> CheckpointMetadata:
    """Copy the newest complete round-N/ from store into a fresh local experiment directory."""
    _require_distinct(store, experiment)
    if os.path.lexists(experiment):
        raise CheckpointError(f"Restore destination already exists: {experiment}")
    metadata = latest_complete_checkpoint(store)
    completed_rounds = metadata.completed_rounds
    experiment.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".restore-checkpoint-", dir=experiment.parent))
    try:
        target = _round_directory(stage / "checkpoints", completed_rounds)
        target.mkdir(parents=True)
        for name in (_WEIGHTS, _OPTIMIZER, _MANIFEST):
            _copy_durable(metadata.directory / name, target / name)
        for config_name in ("model.json", "training.json"):
            source = store / config_name
            if source.is_file():
                _copy_durable(source, stage / config_name)
        os.replace(stage, experiment)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    _sync_directory(experiment.parent)
    return replace(metadata, directory=_round_directory(experiment / "checkpoints", completed_rounds))

"""Atomic RLOO checkpoints and the exclusive experiment lock."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, BinaryIO

from autospire.json_types import JSONObject, JSONValue, load_json

if TYPE_CHECKING:
    from mlx.core import array as Array

_FORMAT = "autospire-checkpoint-v2"
_MANIFEST = "checkpoint.json"
_WEIGHTS = "model.safetensors"
_OPTIMIZER = "optimizer.safetensors"
_ROUND_NAME = re.compile(r"round-(0|[1-9][0-9]*)")


class CheckpointError(ValueError):
    """Checkpoint metadata, compatibility, or tensor loading failed."""


class CheckpointExistsError(CheckpointError):
    """The requested round already has an entry."""


class ExperimentLockedError(CheckpointError):
    """Another trainer is operating on the experiment."""


class ExperimentLock:
    """Keep one trainer in control from startup through shutdown."""

    def __init__(self, experiment_directory: Path) -> None:
        self.directory = experiment_directory
        self._descriptor: int | None = None

    def __enter__(self) -> ExperimentLock:
        if self._descriptor is not None:
            raise RuntimeError("The experiment lock is already held by this context")
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / "train.lock"
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise CheckpointError(f"Experiment lock is not a regular file: {path}")
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ExperimentLockedError(f"Another trainer holds the experiment lock: {path}") from error
        except BaseException:
            os.close(descriptor)
            raise
        self._descriptor = descriptor
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._descriptor is not None:
            os.close(self._descriptor)
            self._descriptor = None


@dataclass(frozen=True, slots=True)
class CheckpointMetadata:
    directory: Path
    completed_rounds: int
    model_configuration: JSONObject
    optimizer_kind: str
    vocabulary: JSONObject
    optimizer_configuration: JSONObject
    optimizer_updates: int
    curriculum_state: JSONObject | None = None
    online_policy_id: str | None = None
    evaluated_round: int = 0


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    metadata: CheckpointMetadata
    weights: dict[str, Array]
    optimizer_state: dict[str, Array]


def _round_directory(checkpoints_directory: Path, completed_rounds: int) -> Path:
    if type(completed_rounds) is not int or completed_rounds < 0:
        raise CheckpointError("Checkpoint round must be a nonnegative integer")
    return checkpoints_directory / f"round-{completed_rounds}"


def _open_regular(path: Path) -> BinaryIO:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise CheckpointError(f"Checkpoint entry is not a regular file: {path}")
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


def _write_arrays(path: Path, arrays: Mapping[str, Array]) -> None:
    from mlx import core as mx

    with path.open("xb") as stream:
        mx.save_safetensors(stream, dict(sorted(arrays.items())))
        stream.flush()
        os.fsync(stream.fileno())


def _load_arrays(path: Path) -> dict[str, Array]:
    try:
        with _open_regular(path) as stream:
            from mlx import core as mx

            tensors = mx.load(stream, format="safetensors")
            if not isinstance(tensors, dict):
                raise CheckpointError(f"Invalid SafeTensors payload: {path}")
            # File-object loads are lazy; materialize before closing the stream.
            mx.eval(tensors)
            return tensors
    except (OSError, RuntimeError) as error:
        raise CheckpointError(f"Could not load checkpoint tensors: {path}") from error


def _sync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _diff_objects(actual: JSONObject, expected: JSONObject, prefix: str = "") -> list[str]:
    diffs: list[str] = []
    for key in sorted(set(actual) | set(expected)):
        label = f"{prefix}.{key}" if prefix else key
        if key not in actual:
            diffs.append(f"{label} (missing in checkpoint, expected={expected[key]!r})")
        elif key not in expected:
            diffs.append(f"{label} (checkpoint={actual[key]!r}, unexpected)")
        else:
            left, right = actual[key], expected[key]
            if isinstance(left, dict) and isinstance(right, dict):
                diffs.extend(_diff_objects(left, right, label))
            elif left != right or type(left) is not type(right):
                diffs.append(f"{label} (checkpoint={left!r}, expected={right!r})")
    return diffs


def verify_checkpoint_compatibility(
    metadata: CheckpointMetadata,
    *,
    model_configuration: JSONObject | None = None,
    optimizer_kind: str | None = None,
    vocabulary: JSONObject | None = None,
) -> None:
    """Verify structural model, optimizer kind, and vocabulary compatibility with exact field diffs."""
    if model_configuration is not None:
        diffs = _diff_objects(metadata.model_configuration, model_configuration)
        if diffs:
            raise CheckpointError(
                f"Checkpoint model configuration mismatch ({', '.join(diffs)}): {metadata.directory}"
            )
    if optimizer_kind is not None and metadata.optimizer_kind != optimizer_kind:
        raise CheckpointError(
            f"Checkpoint optimizer kind mismatch "
            f"(checkpoint={metadata.optimizer_kind!r}, expected={optimizer_kind!r}): {metadata.directory}"
        )
    if vocabulary is not None:
        diffs = _diff_objects(metadata.vocabulary, vocabulary)
        if diffs:
            raise CheckpointError(
                f"Checkpoint vocabulary mismatch ({', '.join(diffs)}): {metadata.directory}"
            )


def _metadata(directory: Path, completed_rounds: int, manifest: JSONValue) -> CheckpointMetadata:
    def malformed() -> CheckpointError:
        return CheckpointError(f"Invalid checkpoint metadata: {directory}")

    if not isinstance(manifest, dict) or manifest.get("format") != _FORMAT:
        raise malformed()
    declared_round = manifest.get("completed_rounds")
    model_configuration = manifest.get("model")
    vocabulary = manifest.get("vocabulary")
    optimizer = manifest.get("optimizer")
    if (
        type(declared_round) is not int or declared_round != completed_rounds
        or not isinstance(model_configuration, dict)
        or not isinstance(vocabulary, dict)
        or not isinstance(optimizer, dict)
    ):
        raise malformed()
    optimizer_kind = optimizer.get("kind")
    optimizer_configuration = optimizer.get("configuration")
    optimizer_updates = optimizer.get("updates")
    if (
        not isinstance(optimizer_kind, str) or not optimizer_kind
        or not isinstance(optimizer_configuration, dict)
        or type(optimizer_updates) is not int or not 0 <= optimizer_updates <= completed_rounds
    ):
        raise malformed()
    curriculum_state = None
    if "curriculum_state" in manifest:
        curriculum_state = manifest["curriculum_state"]
        if not isinstance(curriculum_state, dict):
            raise malformed()
    online_policy_id = manifest.get("online_policy_id")
    if online_policy_id is not None and (not isinstance(online_policy_id, str) or not online_policy_id):
        raise malformed()
    evaluated_round = manifest.get("evaluated_round", 0)
    if type(evaluated_round) is not int or not 0 <= evaluated_round <= completed_rounds:
        raise malformed()
    return CheckpointMetadata(
        directory, completed_rounds, model_configuration, optimizer_kind, vocabulary,
        optimizer_configuration, optimizer_updates, curriculum_state, online_policy_id, evaluated_round,
    )


def save_checkpoint(
    checkpoints_directory: Path,
    completed_rounds: int,
    *,
    model_configuration: JSONObject,
    vocabulary: JSONObject,
    optimizer_configuration: JSONObject,
    weights: Mapping[str, Array],
    optimizer_state: Mapping[str, Array],
    optimizer_updates: int = 0,
    curriculum_state: JSONObject | None = None,
    online_policy_id: str | None = None,
    evaluated_round: int = 0,
    overwrite: bool = False,
) -> CheckpointMetadata:
    """Atomically publish one round directory (tensors first, manifest last) under the experiment lock."""
    directory = _round_directory(checkpoints_directory, completed_rounds)
    if not isinstance(model_configuration, dict) or not isinstance(vocabulary, dict):
        raise CheckpointError("Checkpoint model configuration and vocabulary must be objects")
    if not isinstance(optimizer_configuration, dict):
        raise CheckpointError("Checkpoint optimizer configuration must be an object")
    optimizer_kind = optimizer_configuration.get("kind")
    if not isinstance(optimizer_kind, str) or not optimizer_kind:
        raise CheckpointError("Checkpoint optimizer configuration requires a nonempty kind")
    if type(optimizer_updates) is not int or not 0 <= optimizer_updates <= completed_rounds:
        raise CheckpointError("Checkpoint optimizer updates must be between zero and the completed round")
    if curriculum_state is not None and not isinstance(curriculum_state, dict):
        raise CheckpointError("Checkpoint curriculum state must be an object")
    if online_policy_id is not None and (not isinstance(online_policy_id, str) or not online_policy_id):
        raise CheckpointError("Invalid online policy identifier")
    if type(evaluated_round) is not int or not 0 <= evaluated_round <= completed_rounds:
        raise CheckpointError("Checkpoint evaluated round must be between zero and the completed round")
    checkpoints_directory.mkdir(parents=True, exist_ok=True)
    if not overwrite and os.path.lexists(directory):
        raise CheckpointExistsError(f"Checkpoint already exists: {directory}")
    stage = Path(tempfile.mkdtemp(prefix=".checkpoint-", dir=checkpoints_directory))
    backup: Path | None = None
    try:
        _write_arrays(stage / _WEIGHTS, weights)
        _write_arrays(stage / _OPTIMIZER, optimizer_state)
        manifest: JSONObject = {
            "format": _FORMAT,
            "completed_rounds": completed_rounds,
            "model": model_configuration,
            "vocabulary": vocabulary,
            "optimizer": {
                "kind": optimizer_kind,
                "configuration": optimizer_configuration,
                "updates": optimizer_updates,
            },
        }
        if curriculum_state is not None:
            manifest["curriculum_state"] = curriculum_state
        if online_policy_id is not None:
            manifest["online_policy_id"] = online_policy_id
        if evaluated_round > 0:
            manifest["evaluated_round"] = evaluated_round
        payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
        with (stage / _MANIFEST).open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        _sync_directory(stage)
        if overwrite and os.path.lexists(directory):
            backup = Path(tempfile.mkdtemp(prefix=".checkpoint-old-", dir=checkpoints_directory))
            backup.rmdir()
            os.replace(directory, backup)
        try:
            os.replace(stage, directory)
        except OSError as error:
            if backup is not None and backup.exists() and not os.path.lexists(directory):
                os.replace(backup, directory)
                backup = None
            if error.errno in (errno.EEXIST, errno.ENOTEMPTY):
                raise CheckpointExistsError(f"Checkpoint already exists: {directory}") from error
            raise
        if backup is not None and backup.exists():
            shutil.rmtree(backup)
            backup = None
        _sync_directory(checkpoints_directory)
        return CheckpointMetadata(
            directory, completed_rounds, model_configuration, optimizer_kind, vocabulary,
            optimizer_configuration, optimizer_updates, curriculum_state, online_policy_id, evaluated_round,
        )
    finally:
        if stage.exists():
            shutil.rmtree(stage)
        if backup is not None and backup.exists():
            shutil.rmtree(backup)


def read_checkpoint_metadata(checkpoints_directory: Path, completed_rounds: int) -> CheckpointMetadata:
    """Read and validate the manifest without opening MLX or the tensor files."""
    directory = _round_directory(checkpoints_directory, completed_rounds)
    try:
        if not stat.S_ISDIR(directory.lstat().st_mode):
            raise CheckpointError(f"Checkpoint is not a directory: {directory}")
        with _open_regular(directory / _MANIFEST) as stream:
            manifest = load_json(stream.read())
    except (OSError, ValueError) as error:
        raise CheckpointError(f"Could not read checkpoint manifest: {directory}") from error
    return _metadata(directory, completed_rounds, manifest)


def load_checkpoint_tensors(metadata: CheckpointMetadata) -> LoadedCheckpoint:
    """Load tensors using already validated checkpoint metadata."""
    return LoadedCheckpoint(
        metadata,
        _load_arrays(metadata.directory / _WEIGHTS),
        _load_arrays(metadata.directory / _OPTIMIZER),
    )


def load_checkpoint(
    checkpoints_directory: Path,
    completed_rounds: int,
    *,
    model_configuration: JSONObject | None = None,
    optimizer_kind: str | None = None,
    vocabulary: JSONObject | None = None,
) -> LoadedCheckpoint:
    metadata = read_checkpoint_metadata(checkpoints_directory, completed_rounds)
    verify_checkpoint_compatibility(
        metadata,
        model_configuration=model_configuration,
        optimizer_kind=optimizer_kind,
        vocabulary=vocabulary,
    )
    return load_checkpoint_tensors(metadata)


def _checkpoint_rounds(checkpoints_directory: Path) -> list[int]:
    return [
        int(match[1])
        for entry in checkpoints_directory.iterdir()
        if (match := _ROUND_NAME.fullmatch(entry.name)) is not None and entry.is_dir()
    ]


def prune_checkpoints(checkpoint: CheckpointMetadata) -> None:
    """Retire earlier checkpoints after durable publication, under the experiment lock."""
    parent = checkpoint.directory.parent
    earlier = [round_index for round_index in _checkpoint_rounds(parent) if round_index < checkpoint.completed_rounds]
    for round_index in earlier:
        shutil.rmtree(_round_directory(parent, round_index))
    if earlier:
        _sync_directory(parent)


def load_latest_checkpoint(
    checkpoints_directory: Path,
    *,
    model_configuration: JSONObject | None = None,
    optimizer_kind: str | None = None,
    vocabulary: JSONObject | None = None,
) -> LoadedCheckpoint | None:
    """Recover the latest published round. Abandoned stages are ignored."""
    try:
        rounds = _checkpoint_rounds(checkpoints_directory)
    except FileNotFoundError:
        return None
    if not rounds:
        return None
    return load_checkpoint(
        checkpoints_directory,
        max(rounds),
        model_configuration=model_configuration,
        optimizer_kind=optimizer_kind,
        vocabulary=vocabulary,
    )

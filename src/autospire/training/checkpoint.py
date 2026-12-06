"""Immutable GRPO checkpoints and the exclusive trainer lock."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import io
import os
import re
import shutil
import stat
import sys
import tempfile
from collections.abc import Buffer, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, BinaryIO

from autospire.config import RECIPE_MODEL_ARCHITECTURE
from autospire.identity import canonical_json, content_id, is_content_id
from autospire.json_types import JSONObject, JSONValue, load_json

if TYPE_CHECKING:
    from mlx.core import array as Array

_FORMAT = "autospire-python-training-checkpoint-v1"
_POLICY_BINDING: JSONObject = {
    "input_schema": "recipe-scene-input-v1",
    "model_architecture": RECIPE_MODEL_ARCHITECTURE,
    "observation_schema": "scene-action-model-v1",
    "history_schema": "recipe-settled-history-v1",
    "action_schema": "recipe-route-v1",
    "action_codec": "legal-recipe-prefix-v1",
    "sampling_rule": "legal-policy-categorical-v1",
}
_MANIFEST = "checkpoint.json"
_WEIGHTS = "model.safetensors"
_OPTIMIZER = "optimizer.safetensors"
_ROUND_NAME = re.compile(r"round-(0|[1-9][0-9]*)")
_RENAME_EXCL = 0x04
_RENAME_NOREPLACE = 1
_AT_FDCWD = -100


class CheckpointError(ValueError):
    """Checkpoint metadata or tensor integrity could not be verified."""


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
    experiment_id: str
    policy_id: str
    optimizer_id: str
    catalog_id: str
    model_configuration: JSONObject
    vocabulary: JSONObject
    optimizer_configuration: JSONObject
    weights_sha256: str
    optimizer_sha256: str
    optimizer_updates: int
    curriculum_state: JSONObject | None = None
    online_policy_id: str | None = None


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    metadata: CheckpointMetadata
    weights: dict[str, Array]
    optimizer_state: dict[str, Array]


@dataclass(frozen=True, slots=True)
class LoadedCheckpointPolicy:
    metadata: CheckpointMetadata
    weights: dict[str, Array]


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


class _DigestWriter(io.BufferedWriter):
    """Hash MLX's sequential SafeTensors writes without a second file read."""

    def __init__(self, raw: io.FileIO) -> None:
        super().__init__(raw)
        self.digest = hashlib.sha256()

    def write(self, buffer: Buffer, /) -> int:
        written = super().write(buffer)
        self.digest.update(memoryview(buffer).cast("B")[:written])
        return written


def _write_arrays(path: Path, arrays: Mapping[str, Array]) -> str:
    from mlx import core as mx

    # Pass a stable parameter order to the pinned MLX serializer so rebuilding
    # a parameter map does not change the emitted digest.
    with _DigestWriter(io.FileIO(path, "xb")) as stream:
        mx.save_safetensors(stream, dict(sorted(arrays.items())))
        stream.flush()
        os.fsync(stream.fileno())
        return stream.digest.hexdigest()


def _load_arrays(path: Path, digest: str) -> dict[str, Array]:
    try:
        with _open_regular(path) as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise CheckpointError(f"Checkpoint tensors do not match their digest: {path}")
            stream.seek(0)
            from mlx import core as mx

            tensors = mx.load(stream, format="safetensors")
            if not isinstance(tensors, dict):
                raise CheckpointError(f"Invalid SafeTensors payload: {path}")
            # File-object loads are lazy. Materialize before closing the file
            # so callers never receive parameters tied to the stream lifetime.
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


def _rename_exclusive(source: Path, destination: Path) -> None:
    # os.rename() may replace an empty directory. The kernel's no-replace
    # operation protects a round even if another publisher wins the race.
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename = libc.renamex_np
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        result = rename(os.fsencode(source), os.fsencode(destination), _RENAME_EXCL)
    elif sys.platform == "linux":
        rename = libc.renameat2
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        result = rename(_AT_FDCWD, os.fsencode(source), _AT_FDCWD, os.fsencode(destination), _RENAME_NOREPLACE)
    else:
        raise OSError(errno.ENOTSUP, "Atomic, no-replace checkpoint publication is unavailable")
    if result != 0:
        code = ctypes.get_errno()
        if code in (errno.EEXIST, errno.ENOTEMPTY):
            raise CheckpointExistsError(f"Checkpoint already exists: {destination}")
        raise OSError(code, os.strerror(code), destination)


def _metadata(
    directory: Path, completed_rounds: int, manifest: JSONValue,
) -> CheckpointMetadata:
    def malformed() -> CheckpointError:
        return CheckpointError(f"Invalid checkpoint metadata or identity: {directory}")

    if not isinstance(manifest, dict) or manifest.get("format") != _FORMAT:
        raise malformed()
    declared_round = manifest.get("completed_rounds")
    experiment_id = manifest.get("experiment_id")
    policy_id = manifest.get("policy_id")
    optimizer_id = manifest.get("optimizer_id")
    policy = manifest.get("policy")
    optimizer = manifest.get("optimizer")
    if (
        type(declared_round) is not int or declared_round != completed_rounds
        or not isinstance(experiment_id, str) or not experiment_id
        or not isinstance(policy_id, str) or not isinstance(optimizer_id, str)
        or not isinstance(policy, dict) or not isinstance(optimizer, dict)
    ):
        raise malformed()
    catalog_id = policy.get("catalog_id")
    model_configuration = policy.get("configuration")
    vocabulary = policy.get("vocabulary")
    optimizer_configuration = optimizer.get("configuration")
    weights_sha256 = policy.get("weights_sha256")
    optimizer_sha256 = optimizer.get("state_sha256")
    optimizer_updates = optimizer.get("updates")
    if (
        not isinstance(catalog_id, str) or not is_content_id(catalog_id)
        or not isinstance(model_configuration, dict) or not isinstance(vocabulary, dict)
        or vocabulary.get("definitionCatalogID") != catalog_id
        or not isinstance(optimizer_configuration, dict)
        or not isinstance(weights_sha256, str) or not is_content_id(weights_sha256)
        or not isinstance(optimizer_sha256, str) or not is_content_id(optimizer_sha256)
        or type(optimizer_updates) is not int or not 0 <= optimizer_updates <= completed_rounds
        or any(policy.get(key) != value for key, value in _POLICY_BINDING.items())
        or content_id("python-policy-v1", policy) != policy_id
        or content_id("python-optimizer-v1", optimizer) != optimizer_id
    ):
        raise malformed()
    curriculum_state = None
    if "curriculum_state" in manifest:
        curriculum_state = manifest["curriculum_state"]
        if not isinstance(curriculum_state, dict):
            raise malformed()
    online_policy_id = manifest.get("online_policy_id")
    if online_policy_id is not None and (not isinstance(online_policy_id, str) or not is_content_id(online_policy_id)):
        raise malformed()
    return CheckpointMetadata(
        directory, completed_rounds, experiment_id, policy_id, optimizer_id, catalog_id,
        model_configuration, vocabulary, optimizer_configuration, weights_sha256, optimizer_sha256, optimizer_updates,
        curriculum_state, online_policy_id,
    )


def save_checkpoint(
    checkpoints_directory: Path,
    completed_rounds: int,
    *,
    experiment_id: str,
    model_configuration: JSONObject,
    vocabulary: JSONObject,
    catalog_id: str,
    optimizer_configuration: JSONObject,
    weights: Mapping[str, Array],
    optimizer_state: Mapping[str, Array],
    optimizer_updates: int = 0,
    curriculum_state: JSONObject | None = None,
    online_policy_id: str | None = None,
) -> CheckpointMetadata:
    """Save one immutable round and return the published policy and state identities."""
    directory = _round_directory(checkpoints_directory, completed_rounds)
    if (
        not isinstance(experiment_id, str) or not experiment_id
        or not is_content_id(catalog_id) or not isinstance(vocabulary, dict)
        or vocabulary.get("definitionCatalogID") != catalog_id
    ):
        raise CheckpointError("Checkpoint experiment and catalog-bound vocabulary are required")
    if not isinstance(model_configuration, dict) or not isinstance(optimizer_configuration, dict):
        raise CheckpointError("Checkpoint model and optimizer configurations must be objects")
    if type(optimizer_updates) is not int or not 0 <= optimizer_updates <= completed_rounds:
        raise CheckpointError("Checkpoint optimizer updates must be between zero and the completed round")
    if curriculum_state is not None and not isinstance(curriculum_state, dict):
        raise CheckpointError("Checkpoint curriculum state must be an object")
    if online_policy_id is not None and not is_content_id(online_policy_id):
        raise CheckpointError("Invalid online policy identity")
    checkpoints_directory.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(directory):
        raise CheckpointExistsError(f"Checkpoint already exists: {directory}")
    stage = Path(tempfile.mkdtemp(prefix=".grpo-checkpoint-", dir=checkpoints_directory))
    try:
        weights_sha256 = _write_arrays(stage / _WEIGHTS, weights)
        optimizer_sha256 = _write_arrays(stage / _OPTIMIZER, optimizer_state)
        policy: JSONObject = {
            **_POLICY_BINDING,
            "configuration": model_configuration,
            "vocabulary": vocabulary,
            "catalog_id": catalog_id,
            "weights_sha256": weights_sha256,
        }
        optimizer: JSONObject = {
            "configuration": optimizer_configuration,
            "state_sha256": optimizer_sha256,
            "updates": optimizer_updates,
        }
        policy_id = content_id("python-policy-v1", policy)
        optimizer_id = content_id("python-optimizer-v1", optimizer)
        manifest: JSONObject = {
            "format": _FORMAT,
            "completed_rounds": completed_rounds,
            "experiment_id": experiment_id,
            "policy": policy,
            "policy_id": policy_id,
            "optimizer": optimizer,
            "optimizer_id": optimizer_id,
        }
        if curriculum_state is not None:
            manifest["curriculum_state"] = curriculum_state
        if online_policy_id is not None:
            manifest["online_policy_id"] = online_policy_id
        metadata = CheckpointMetadata(
            directory, completed_rounds, experiment_id, policy_id, optimizer_id, catalog_id,
            model_configuration, vocabulary, optimizer_configuration, weights_sha256, optimizer_sha256, optimizer_updates,
            curriculum_state, online_policy_id,
        )
        with (stage / _MANIFEST).open("xb") as stream:
            stream.write(canonical_json(manifest))
            stream.flush()
            os.fsync(stream.fileno())
        _sync_directory(stage)
        _rename_exclusive(stage, directory)
        _sync_directory(checkpoints_directory)
        return metadata
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def read_checkpoint_metadata(
    checkpoints_directory: Path, completed_rounds: int, *, manifest_sha256: str | None = None,
) -> CheckpointMetadata:
    """Validate the manifest without opening MLX or the tensor files."""
    directory = _round_directory(checkpoints_directory, completed_rounds)
    try:
        if not stat.S_ISDIR(directory.lstat().st_mode):
            raise CheckpointError(f"Checkpoint is not a directory: {directory}")
        with _open_regular(directory / _MANIFEST) as stream:
            data = stream.read()
        manifest = load_json(data)
    except (OSError, ValueError) as error:
        raise CheckpointError(f"Could not read checkpoint manifest: {directory}") from error
    if manifest_sha256 is not None and hashlib.sha256(data).hexdigest() != manifest_sha256:
        raise CheckpointError(f"Checkpoint manifest does not match its digest: {directory}")
    return _metadata(directory, completed_rounds, manifest)


def load_checkpoint_policy(checkpoints_directory: Path, completed_rounds: int) -> LoadedCheckpointPolicy:
    """Load the frozen policy without consuming or depending on optimizer tensors."""
    return load_checkpoint_policy_tensors(read_checkpoint_metadata(checkpoints_directory, completed_rounds))


def load_checkpoint_policy_tensors(metadata: CheckpointMetadata) -> LoadedCheckpointPolicy:
    """Load only policy tensors using already verified checkpoint metadata."""
    return LoadedCheckpointPolicy(metadata, _load_arrays(metadata.directory / _WEIGHTS, metadata.weights_sha256))


def load_checkpoint_tensors(metadata: CheckpointMetadata) -> LoadedCheckpoint:
    """Load tensors using already verified checkpoint metadata."""
    return LoadedCheckpoint(
        metadata,
        _load_arrays(metadata.directory / _WEIGHTS, metadata.weights_sha256),
        _load_arrays(metadata.directory / _OPTIMIZER, metadata.optimizer_sha256),
    )


def load_checkpoint(
    checkpoints_directory: Path,
    completed_rounds: int,
    *,
    experiment_id: str | None = None,
    model_configuration: JSONObject | None = None,
    optimizer_configuration: JSONObject | None = None,
    catalog_id: str | None = None,
) -> LoadedCheckpoint:
    metadata = read_checkpoint_metadata(checkpoints_directory, completed_rounds)
    expect: tuple[tuple[str, JSONValue, JSONValue], ...] = (
        ("experiment", metadata.experiment_id, experiment_id),
        ("model configuration", metadata.model_configuration, model_configuration),
        ("optimizer configuration", metadata.optimizer_configuration, optimizer_configuration),
        ("catalog", metadata.catalog_id, catalog_id),
    )
    for field, actual, required in expect:
        if required is not None and canonical_json(actual) != canonical_json(required):
            raise CheckpointError(f"Checkpoint {field} disagrees with the requested identity: {metadata.directory}")
    return load_checkpoint_tensors(metadata)


def _checkpoint_rounds(checkpoints_directory: Path) -> list[int]:
    return [
        int(match[1])
        for entry in checkpoints_directory.iterdir()
        if (match := _ROUND_NAME.fullmatch(entry.name)) is not None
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
    experiment_id: str | None = None,
    model_configuration: JSONObject | None = None,
    optimizer_configuration: JSONObject | None = None,
    catalog_id: str | None = None,
) -> LoadedCheckpoint | None:
    """Recover the latest published round. Abandoned stages are undiscoverable."""
    try:
        rounds = _checkpoint_rounds(checkpoints_directory)
    except FileNotFoundError:
        return None
    if not rounds:
        return None
    return load_checkpoint(
        checkpoints_directory, max(rounds), experiment_id=experiment_id,
        model_configuration=model_configuration, optimizer_configuration=optimizer_configuration,
        catalog_id=catalog_id,
    )

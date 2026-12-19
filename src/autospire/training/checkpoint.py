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
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, BinaryIO, Self

from autospire.json_types import JSONObject, JSONValue, load_json

if TYPE_CHECKING:
    from torch import Tensor

_FORMAT = "autospire-checkpoint-v3"
_MANIFEST = "checkpoint.json"
_WEIGHTS = "model.safetensors"
_OPTIMIZER = "optimizer.safetensors"
_ROUND_NAME = re.compile(r"round-(0|[1-9][0-9]*)")
_MAX_HEADER_BYTES = 100_000_000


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

    def __enter__(self) -> Self:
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
    evaluation_receipts: JSONObject | None = None


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    metadata: CheckpointMetadata
    weights: dict[str, Tensor]
    optimizer_state: dict[str, Tensor]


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


def _safetensors_dtypes() -> tuple[dict[object, str], dict[str, object]]:
    import torch

    to_code: dict[object, str] = {
        torch.float32: "F32",
        torch.bfloat16: "BF16",
        torch.float16: "F16",
        torch.float64: "F64",
        torch.int64: "I64",
        torch.int32: "I32",
        torch.int16: "I16",
        torch.int8: "I8",
        torch.uint8: "U8",
        torch.bool: "BOOL",
    }
    from_code: dict[str, object] = {code: dtype for dtype, code in to_code.items()}
    return to_code, from_code


def _write_arrays(path: Path, arrays: Mapping[str, Tensor]) -> None:
    import torch

    to_code, _ = _safetensors_dtypes()
    header: dict[str, dict[str, object]] = {}
    tensors: list[Tensor] = []
    cursor = 0
    for name in sorted(arrays):
        tensor = arrays[name].detach().cpu().contiguous()
        code = to_code.get(tensor.dtype)
        if code is None:
            raise CheckpointError(f"Unsupported SafeTensors dtype {tensor.dtype} for {name}")
        nbytes = tensor.numel() * tensor.element_size()
        end = cursor + nbytes
        header[name] = {"dtype": code, "shape": list(tensor.shape), "data_offsets": [cursor, end]}
        if nbytes:
            tensors.append(tensor)
        cursor = end
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    with path.open("xb") as stream:
        stream.write(len(header_bytes).to_bytes(8, "little"))
        stream.write(header_bytes)
        for tensor in tensors:
            stream.write(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
        stream.flush()
        os.fsync(stream.fileno())


def _load_arrays(path: Path) -> dict[str, Tensor]:
    import torch

    _, from_code = _safetensors_dtypes()
    try:
        with _open_regular(path) as stream:
            file_size = os.fstat(stream.fileno()).st_size
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise CheckpointError(f"Truncated SafeTensors header: {path}")
            header_size = int.from_bytes(prefix, "little")
            if not 2 <= header_size <= min(_MAX_HEADER_BYTES, file_size - 8):
                raise CheckpointError(f"Invalid SafeTensors header size: {path}")
            header = load_json(stream.read(header_size))
            if not isinstance(header, dict):
                raise CheckpointError(f"Invalid SafeTensors header object: {path}")
            data_origin = 8 + header_size
            payload_size = file_size - data_origin
            tensors: dict[str, Tensor] = {}
            for name, entry in header.items():
                if name == "__metadata__":
                    continue
                if not isinstance(entry, dict):
                    raise CheckpointError(f"Invalid SafeTensors tensor entry {name!r} in {path}")
                dtype_code = entry.get("dtype")
                shape_raw = entry.get("shape")
                offsets = entry.get("data_offsets")
                dtype = from_code.get(dtype_code) if isinstance(dtype_code, str) else None
                if (
                    not isinstance(dtype, torch.dtype)
                    or not isinstance(shape_raw, list)
                    or not isinstance(offsets, list)
                    or len(offsets) != 2
                ):
                    raise CheckpointError(f"Malformed SafeTensors metadata for {name!r} in {path}")
                shape: list[int] = []
                for dim in shape_raw:
                    if type(dim) is not int or dim < 0:
                        raise CheckpointError(f"Malformed SafeTensors shape for {name!r} in {path}")
                    shape.append(dim)
                start, end = offsets[0], offsets[1]
                if type(start) is not int or type(end) is not int:
                    raise CheckpointError(f"Malformed SafeTensors offsets for {name!r} in {path}")
                numel = 1
                for dim in shape:
                    numel *= dim
                expected_bytes = numel * dtype.itemsize
                if start < 0 or end < start or end > payload_size or (end - start) != expected_bytes:
                    raise CheckpointError(f"Corrupt SafeTensors byte range for {name!r} in {path}")
                if expected_bytes == 0:
                    tensors[name] = torch.empty(shape, dtype=dtype)
                else:
                    stream.seek(data_origin + start)
                    raw = stream.read(expected_bytes)
                    if len(raw) != expected_bytes:
                        raise CheckpointError(f"Corrupt SafeTensors byte range for {name!r} in {path}")
                    tensors[name] = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(dtype).reshape(shape)
    except CheckpointError:
        raise
    except (OSError, ValueError) as error:
        raise CheckpointError(f"Could not load checkpoint tensors: {path}") from error
    return tensors


def _sync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_json(path: Path, value: JSONObject) -> None:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete_on_close=False) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
        stream.close()
        os.replace(Path(stream.name), path)


@contextmanager
def _stage_checkpoint(directory: Path) -> Generator[Path]:
    """Commit a new round by a single rename, keeping unfinished copies out of discovery."""
    if os.path.lexists(directory):
        raise CheckpointExistsError(f"Checkpoint already exists: {directory}")
    stage = Path(tempfile.mkdtemp(prefix=".checkpoint-", dir=directory.parent))
    try:
        yield stage
        _sync_directory(stage)
        try:
            os.replace(stage, directory)
        except OSError as error:
            if error.errno in (errno.EEXIST, errno.ENOTEMPTY):
                raise CheckpointExistsError(f"Checkpoint already exists: {directory}") from error
            raise
        _sync_directory(directory.parent)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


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


def valid_checkpoint_values(value: Tensor, *, nonnegative: bool = False) -> bool:
    """Check CPU checkpoint values in one reduction without allocating a tensor-sized mask."""
    if not value.is_floating_point() or not value.numel():
        return True
    low, high = value.aminmax()
    minimum = float(low.item())
    return isfinite(minimum) and isfinite(float(high.item())) and (not nonnegative or minimum >= 0)


def verify_checkpoint_tensors(
    tensors: Mapping[str, Tensor], expected: Mapping[str, Tensor], *, prefix: str = "",
) -> None:
    """Check layout and values before PyTorch can copy a partial state or implicitly cast weights."""
    for name, target in expected.items():
        value = tensors.get(name)
        if value is None:
            raise CheckpointError(f"Missing checkpoint tensor {prefix}{name}")
        if value.shape != target.shape or value.dtype != target.dtype:
            raise CheckpointError(
                f"Checkpoint tensor {prefix}{name} has {value.dtype} {tuple(value.shape)}, "
                f"expected {target.dtype} {tuple(target.shape)}"
            )
        if not valid_checkpoint_values(value):
            raise CheckpointError(f"Nonfinite checkpoint tensor {prefix}{name}")
    if extra := tensors.keys() - expected.keys():
        raise CheckpointError(f"Unexpected checkpoint tensor {prefix}{min(extra)}")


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
    receipts = manifest.get("evaluation_receipts")
    if receipts is not None and not isinstance(receipts, dict):
        raise malformed()
    _validate_receipts(receipts, completed_rounds, evaluated_round, online_policy_id)
    return CheckpointMetadata(
        directory, completed_rounds, model_configuration, optimizer_kind, vocabulary,
        optimizer_configuration, optimizer_updates, curriculum_state, online_policy_id, evaluated_round, receipts,
    )


def _manifest(metadata: CheckpointMetadata) -> JSONObject:
    manifest: JSONObject = {
        "format": _FORMAT,
        "completed_rounds": metadata.completed_rounds,
        "model": metadata.model_configuration,
        "vocabulary": metadata.vocabulary,
        "optimizer": {
            "kind": metadata.optimizer_kind,
            "configuration": metadata.optimizer_configuration,
            "updates": metadata.optimizer_updates,
        },
    }
    if metadata.curriculum_state is not None:
        manifest["curriculum_state"] = metadata.curriculum_state
    if metadata.online_policy_id is not None:
        manifest["online_policy_id"] = metadata.online_policy_id
    if metadata.evaluated_round > 0:
        manifest["evaluated_round"] = metadata.evaluated_round
    if metadata.evaluation_receipts is not None:
        manifest["evaluation_receipts"] = metadata.evaluation_receipts
    return manifest


def _validate_receipts(
    receipts: JSONObject | None, completed: int, evaluated: int, policy_id: str | None,
) -> None:
    if receipts is None:
        return
    if evaluated == completed or policy_id is None or not receipts:
        raise CheckpointError("Only a pending policy evaluation can carry receipts")
    for report in receipts.values():
        if (not isinstance(report, dict) or report.get("status") != "completed"
                or report.get("policy_id") != policy_id or report.get("round") != completed):
            raise CheckpointError("Evaluation receipt does not match the checkpoint policy and round")


def _validate_progress(completed_rounds: int, curriculum_state: JSONObject | None, evaluated_round: int) -> None:
    if curriculum_state is not None and not isinstance(curriculum_state, dict):
        raise CheckpointError("Checkpoint curriculum state must be an object")
    if type(evaluated_round) is not int or not 0 <= evaluated_round <= completed_rounds:
        raise CheckpointError("Checkpoint evaluated round must be between zero and the completed round")


def verify_checkpoint_progress_update(previous: CheckpointMetadata, updated: CheckpointMetadata) -> None:
    """Only evaluation and curriculum may change for a published policy and round."""
    if (
        previous.completed_rounds != updated.completed_rounds
        or previous.online_policy_id is None or previous.online_policy_id != updated.online_policy_id
        or type(updated.optimizer_updates) is not int or previous.optimizer_updates != updated.optimizer_updates
    ):
        raise CheckpointError(f"Checkpoint round, policy ID or optimizer updates mismatch: {previous.directory}")
    verify_checkpoint_compatibility(
        previous, model_configuration=updated.model_configuration, optimizer_kind=updated.optimizer_kind,
        vocabulary=updated.vocabulary,
    )
    diffs = _diff_objects(previous.optimizer_configuration, updated.optimizer_configuration)
    if diffs:
        raise CheckpointError(f"Checkpoint optimizer configuration mismatch ({', '.join(diffs)}): {previous.directory}")
    _validate_progress(updated.completed_rounds, updated.curriculum_state, updated.evaluated_round)
    _validate_receipts(
        updated.evaluation_receipts, updated.completed_rounds, updated.evaluated_round, updated.online_policy_id,
    )
    if updated.evaluated_round < previous.evaluated_round:
        raise CheckpointError(f"Checkpoint evaluated round cannot go backwards: {previous.directory}")


def _publish_progress(previous: CheckpointMetadata, updated: CheckpointMetadata) -> None:
    verify_checkpoint_progress_update(previous, updated)
    if not all((previous.directory / name).is_file(follow_symlinks=False) for name in (_WEIGHTS, _OPTIMIZER)):
        raise CheckpointError(f"Missing checkpoint tensors: {previous.directory}")
    _write_json(previous.directory / _MANIFEST, _manifest(updated))
    _sync_directory(previous.directory)


def update_checkpoint_progress(
    checkpoints_directory: Path, completed_rounds: int, *,
    online_policy_id: str, optimizer_updates: int, curriculum_state: JSONObject | None, evaluated_round: int,
    evaluation_receipts: JSONObject | None = None,
) -> CheckpointMetadata:
    """Commit evaluation and curriculum under the experiment lock without rewriting tensors."""
    previous = read_checkpoint_metadata(checkpoints_directory, completed_rounds)
    updated = replace(
        previous, online_policy_id=online_policy_id, optimizer_updates=optimizer_updates,
        curriculum_state=curriculum_state, evaluated_round=evaluated_round, evaluation_receipts=evaluation_receipts,
    )
    _publish_progress(previous, updated)
    return updated


def save_checkpoint(
    checkpoints_directory: Path,
    completed_rounds: int,
    *,
    model_configuration: JSONObject,
    vocabulary: JSONObject,
    optimizer_configuration: JSONObject,
    weights: Mapping[str, Tensor],
    optimizer_state: Mapping[str, Tensor],
    optimizer_updates: int = 0,
    curriculum_state: JSONObject | None = None,
    online_policy_id: str | None = None,
    evaluated_round: int = 0,
    evaluation_receipts: JSONObject | None = None,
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
    if online_policy_id is not None and (not isinstance(online_policy_id, str) or not online_policy_id):
        raise CheckpointError("Invalid online policy identifier")
    _validate_progress(completed_rounds, curriculum_state, evaluated_round)
    _validate_receipts(evaluation_receipts, completed_rounds, evaluated_round, online_policy_id)
    metadata = CheckpointMetadata(
        directory, completed_rounds, model_configuration, optimizer_kind, vocabulary,
        optimizer_configuration, optimizer_updates, curriculum_state, online_policy_id, evaluated_round, evaluation_receipts,
    )
    checkpoints_directory.mkdir(parents=True, exist_ok=True)
    with _stage_checkpoint(directory) as stage:
        _write_arrays(stage / _WEIGHTS, weights)
        _write_arrays(stage / _OPTIMIZER, optimizer_state)
        _write_json(stage / _MANIFEST, _manifest(metadata))
    return metadata


def read_checkpoint_metadata(checkpoints_directory: Path, completed_rounds: int) -> CheckpointMetadata:
    """Read and validate the manifest without opening PyTorch or the tensor files."""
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

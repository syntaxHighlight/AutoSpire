"""Atomic RLOO checkpoints and the exclusive experiment lock."""

from __future__ import annotations

import errno
import fcntl
import os
import re
import shutil
import stat
import sys
import tempfile
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, NoReturn, Protocol, Self

from autospire.json_types import JSONObject, JSONValue, _sync_directory, load_json, write_json
from autospire.training._checkpoint_errors import (
    CheckpointError,
    CheckpointExistsError,
    ExperimentLockedError,
)
from autospire.training.vocab_migration import (
    VocabMigrationReport,
    remap_checkpoint_vocabulary,
)

if TYPE_CHECKING:
    from torch import Tensor

    from autospire.engine.training_vocabulary import InstalledVocabulary
    from autospire.recipes import RecipeVocabulary

__all__ = [
    "CHECKPOINT_FILES", "CHECKPOINT_FILES_SET", "EMA_WEIGHTS_NAME", "MANIFEST_NAME", "OPTIMIZER_NAME",
    "READONLY_FILES", "READONLY_FILES_SET", "ROUND_DIR_RE", "WEIGHTS_NAME",
    "ArchiveStatus", "CheckpointError", "CheckpointExistsError", "CheckpointInspection", "CheckpointMetadata",
    "CheckpointStatus", "ExperimentLock", "ExperimentLockedError", "LoadedCheckpoint", "VocabMigrationReport",
    "checkpoint_rounds", "classify_checkpoint_archive", "commit_staged_into_incomplete",
    "inspect_checkpoint_round", "inspect_checkpoint_rounds",
    "load_checkpoint", "load_checkpoint_ema_weights", "load_checkpoint_into_model", "load_checkpoint_tensors",
    "load_checkpoint_weights", "load_latest_checkpoint",
    "load_model_weights_with_vocab_migration",
    "parse_checkpoint_metadata", "prune_checkpoints", "publish_progress", "read_checkpoint_metadata",
    "remap_checkpoint_vocabulary", "round_directory", "save_checkpoint", "select_latest_complete_checkpoint",
    "stage_checkpoint", "update_checkpoint_progress", "valid_checkpoint_values", "validate_evaluation_counts",
    "verify_checkpoint_compatibility",
    "verify_checkpoint_progress_update", "verify_checkpoint_tensors",
]

_FORMAT = "autospire-checkpoint-v10"
MANIFEST_NAME = _MANIFEST = "checkpoint.json"
WEIGHTS_NAME = _WEIGHTS = "model.pt"
EMA_WEIGHTS_NAME = _EMA_WEIGHTS = "ema_model.pt"
OPTIMIZER_NAME = _OPTIMIZER = "optimizer.pt"
CHECKPOINT_FILES = _REQUIRED_FILES = (_WEIGHTS, _OPTIMIZER, _MANIFEST)
CHECKPOINT_FILES_SET = frozenset(_REQUIRED_FILES)
READONLY_FILES = _READONLY_FILES = (_WEIGHTS, _MANIFEST)
READONLY_FILES_SET = frozenset(_READONLY_FILES)
ROUND_DIR_RE = _ROUND_NAME = re.compile(r"round-(0|[1-9][0-9]*)")

CheckpointStatus = Literal["complete", "incomplete", "corrupt", "read_error"]
ArchiveStatus = Literal["archived", "unarchived", "unknown"]


class _WeightLoadableModel(Protocol):
    def state_dict(self) -> Mapping[str, Tensor]: ...
    def load_weights(self, weights: Mapping[str, Tensor]) -> Any: ...


def _raise_os_error(error: str | None, err_no: int | None, fallback: str) -> NoReturn:
    message = error or fallback
    if err_no is not None:
        raise OSError(err_no, message)
    raise OSError(message)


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
    vocabulary: JSONObject
    optimizer_configuration: JSONObject
    optimizer_updates: int
    online_policy_id: str | None = None
    evaluated_round: int = 0
    evaluation_receipts: JSONObject | None = None
    evaluated_openings: tuple[tuple[str, int], ...] | None = None
    curriculum_state: JSONObject | None = None
    experiment_kind: str | None = None
    archived: bool = False
    training_configuration: JSONObject | None = None
    has_ema: bool = False
    ema_step: int = 0
    format: str = _FORMAT


@dataclass(frozen=True, slots=True)
class CheckpointInspection:
    completed_rounds: int
    directory: Path
    status: CheckpointStatus
    metadata: CheckpointMetadata | None = None
    missing_files: tuple[str, ...] = ()
    error: str | None = None
    errno: int | None = None
    archive_status: ArchiveStatus = "unknown"
    archive_error: str | None = None
    archive_errno: int | None = None

    def raise_if_read_error(self) -> None:
        if self.status == "read_error":
            _raise_os_error(self.error, self.errno, f"Could not read checkpoint round-{self.completed_rounds}")

    def raise_if_archive_read_error(self) -> None:
        if self.archive_status == "unknown" and self.archive_errno is not None:
            _raise_os_error(
                self.archive_error,
                self.archive_errno,
                f"Could not determine archive status for round-{self.completed_rounds}",
            )


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    metadata: CheckpointMetadata
    weights: dict[str, Tensor]
    optimizer_state: dict[str, Tensor]
    ema_weights: dict[str, Tensor] | None = None


def round_directory(checkpoints_directory: Path, completed_rounds: int) -> Path:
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


def _write_arrays(path: Path, arrays: Mapping[str, Tensor]) -> None:
    import torch

    payload = {name: tensor.detach().cpu().contiguous() for name, tensor in arrays.items()}
    with path.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())


def _load_arrays(path: Path) -> dict[str, Tensor]:
    import torch

    try:
        with _open_regular(path) as stream:
            loaded = torch.load(stream, map_location="cpu", weights_only=True)
    except CheckpointError:
        raise
    except Exception as error:
        raise CheckpointError(f"Could not load checkpoint tensors: {path}") from error
    if not isinstance(loaded, dict) or not all(
        isinstance(name, str) and isinstance(value, torch.Tensor)
        for name, value in loaded.items()
    ):
        raise CheckpointError(f"Invalid checkpoint tensor mapping: {path}")
    return loaded


@contextmanager
def stage_checkpoint(directory: Path) -> Generator[Path]:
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


def verify_checkpoint_compatibility(
    metadata: CheckpointMetadata,
    *,
    model_configuration: JSONObject | None = None,
    vocabulary: JSONObject | None = None,
) -> None:
    """Verify checkpoint format version, model configuration, and vocabulary compatibility."""
    if metadata.format != _FORMAT:
        raise CheckpointError(
            f"Checkpoint format mismatch (checkpoint={metadata.format!r}, expected={_FORMAT!r}): {metadata.directory}"
        )
    if model_configuration is not None and metadata.model_configuration != model_configuration:
        raise CheckpointError(f"Checkpoint model configuration mismatch: {metadata.directory}")
    if vocabulary is not None:
        vocab_changed = (
            metadata.vocabulary.get("recipeVocabularyID") != vocabulary.get("recipeVocabularyID")
            or metadata.vocabulary.get("tableSize") != vocabulary.get("tableSize")
        )
        moves_changed = (
            metadata.vocabulary.get("criticMoveVocabularyID") != vocabulary.get("criticMoveVocabularyID")
            or metadata.vocabulary.get("criticMoveCount") != vocabulary.get("criticMoveCount")
        )
        if vocab_changed:
            raw_symbols = metadata.vocabulary.get("symbols")
            if not isinstance(raw_symbols, list) or not all(isinstance(s, str) for s in raw_symbols):
                raise CheckpointError(
                    f"Checkpoint vocabulary mismatch without embedded symbols for migration: {metadata.directory}"
                )
        if moves_changed:
            raw_moves = metadata.vocabulary.get("moves")
            if not isinstance(raw_moves, list) or not all(isinstance(m, str) for m in raw_moves):
                raise CheckpointError(
                    f"Checkpoint critic move vocabulary mismatch without embedded moves for migration: {metadata.directory}"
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


def parse_checkpoint_metadata(directory: Path, completed_rounds: int, manifest: JSONValue) -> CheckpointMetadata:
    def malformed() -> CheckpointError:
        return CheckpointError(f"Invalid checkpoint metadata: {directory}")

    if not isinstance(manifest, dict) or not isinstance(fmt := manifest.get("format"), str) or fmt != _FORMAT:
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
    optimizer_configuration = optimizer.get("configuration")
    optimizer_updates = optimizer.get("updates")
    if (
        not isinstance(optimizer_configuration, dict)
        or type(optimizer_updates) is not int or optimizer_updates < 0 or (completed_rounds == 0 and optimizer_updates > 0)
    ):
        raise malformed()
    online_policy_id = manifest.get("online_policy_id")
    if online_policy_id is not None and (not isinstance(online_policy_id, str) or not online_policy_id):
        raise malformed()
    evaluated_round = manifest.get("evaluated_round", 0)
    if type(evaluated_round) is not int or not 0 <= evaluated_round <= completed_rounds:
        raise malformed()
    evaluated_openings = _parse_evaluated_openings(manifest.get("evaluated_openings"), directory)
    receipts = manifest.get("evaluation_receipts")
    if receipts is not None and not isinstance(receipts, dict):
        raise malformed()
    _validate_receipts(receipts, completed_rounds, evaluated_round, online_policy_id, evaluated_openings)
    curriculum_state = None
    if "curriculum_state" in manifest:
        curriculum_state = manifest["curriculum_state"]
        if not isinstance(curriculum_state, dict):
            raise malformed()
    experiment_kind = manifest.get("experimentKind")
    if experiment_kind is not None and (not isinstance(experiment_kind, str) or not experiment_kind):
        raise malformed()
    archived = manifest.get("archived", False)
    if type(archived) is not bool:
        raise malformed()
    training_configuration = manifest.get("trainingConfiguration")
    if training_configuration is not None and not isinstance(training_configuration, dict):
        raise malformed()
    has_ema = False
    ema_step = 0
    if "ema" in manifest:
        ema_obj = manifest["ema"]
        if not isinstance(ema_obj, dict):
            raise malformed()
        raw_ema_step = ema_obj.get("step")
        if type(raw_ema_step) is not int or raw_ema_step < 0:
            raise malformed()
        has_ema = True
        ema_step = raw_ema_step
    return CheckpointMetadata(
        directory, completed_rounds, model_configuration, vocabulary,
        optimizer_configuration, optimizer_updates, online_policy_id, evaluated_round, receipts,
        evaluated_openings=evaluated_openings, curriculum_state=curriculum_state,
        experiment_kind=experiment_kind, archived=archived, training_configuration=training_configuration,
        has_ema=has_ema, ema_step=ema_step, format=fmt,
    )


def _manifest(metadata: CheckpointMetadata) -> JSONObject:
    manifest: JSONObject = {
        "format": _FORMAT,
        "completed_rounds": metadata.completed_rounds,
        "model": metadata.model_configuration,
        "vocabulary": metadata.vocabulary,
        "optimizer": {
            "configuration": metadata.optimizer_configuration,
            "updates": metadata.optimizer_updates,
        },
        "archived": metadata.archived,
    }
    if metadata.online_policy_id is not None:
        manifest["online_policy_id"] = metadata.online_policy_id
    if metadata.evaluated_round > 0 or metadata.evaluated_openings is not None:
        manifest["evaluated_round"] = metadata.evaluated_round
    if metadata.evaluated_openings is not None:
        manifest["evaluated_openings"] = [
            {"character": character, "ascension": ascension}
            for character, ascension in metadata.evaluated_openings
        ]
    if metadata.evaluation_receipts is not None:
        manifest["evaluation_receipts"] = metadata.evaluation_receipts
    if metadata.curriculum_state is not None:
        manifest["curriculum_state"] = metadata.curriculum_state
    if metadata.experiment_kind is not None:
        manifest["experimentKind"] = metadata.experiment_kind
    if metadata.training_configuration is not None:
        manifest["trainingConfiguration"] = metadata.training_configuration
    if metadata.has_ema:
        manifest["ema"] = {"step": metadata.ema_step}
    return manifest


def evaluation_budget_exhausted(report: JSONObject) -> int:
    """Read optional integer count of decision-budget-exhausted evaluation episodes."""
    budget = report.get("budget_exhausted", 0)
    if type(budget) is not int or budget < 0:
        raise CheckpointError(f"Invalid evaluation receipt budget_exhausted={budget!r}")
    return budget


def validate_evaluation_counts(
    report: JSONObject, *, expected_attempts: int | None = None,
) -> tuple[int, int, int]:
    """Validate integer count invariants 0 <= wins <= verified_terminal_runs <= attempts."""
    wins = report.get("wins")
    verified = report.get("verified_terminal_runs")
    attempts = report.get("attempts")
    budget = evaluation_budget_exhausted(report)
    if (
        type(wins) is not int
        or type(verified) is not int
        or type(attempts) is not int
        or attempts < 1
        or not 0 <= wins <= verified <= attempts
        or verified + budget > attempts
    ):
        raise CheckpointError(
            f"Invalid evaluation receipt counts: wins={wins!r}, "
            f"verified_terminal_runs={verified!r}, budget_exhausted={budget!r}, attempts={attempts!r}"
        )
    if expected_attempts is not None and attempts != expected_attempts:
        raise CheckpointError(
            f"Evaluation receipt attempts ({attempts}) does not match configured seed count ({expected_attempts})"
        )
    return wins, verified, attempts


def _parse_evaluated_openings(
    raw: JSONValue, directory: Path,
) -> tuple[tuple[str, int], ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw:
        raise CheckpointError(f"Invalid checkpoint metadata: {directory}")
    openings: list[tuple[str, int]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise CheckpointError(f"Invalid checkpoint metadata: {directory}")
        character = item.get("character")
        ascension = item.get("ascension")
        if (
            not isinstance(character, str)
            or not character.strip()
            or type(ascension) is not int
            or ascension < 0
        ):
            raise CheckpointError(f"Invalid checkpoint metadata: {directory}")
        openings.append((character.strip(), ascension))
    return tuple(openings)


def _validate_evaluated_openings(
    evaluated_openings: tuple[tuple[str, int], ...] | None, evaluated_round: int,
) -> None:
    if evaluated_openings is None:
        return
    if evaluated_round < 0 or not evaluated_openings:
        raise CheckpointError("Evaluated openings require a nonnegative evaluated round and non-empty targets")
    for character, ascension in evaluated_openings:
        if not isinstance(character, str) or not character.strip() or type(ascension) is not int or ascension < 0:
            raise CheckpointError("Invalid evaluated opening entry")


def _validate_receipts(
    receipts: JSONObject | None,
    completed: int,
    evaluated: int,
    policy_id: str | None,
    evaluated_openings: tuple[tuple[str, int], ...] | None = None,
) -> None:
    if receipts is None:
        return
    if policy_id is None or not receipts:
        raise CheckpointError("Only a pending policy evaluation can carry receipts")
    if completed > 0 and evaluated == completed and evaluated_openings is None:
        raise CheckpointError("Only a pending policy evaluation can carry receipts")
    for report in receipts.values():
        if (not isinstance(report, dict) or report.get("status") != "completed"
                or report.get("policy_id") != policy_id or report.get("round") != completed):
            raise CheckpointError("Evaluation receipt does not match the checkpoint policy and round")
        validate_evaluation_counts(report)


def _validate_progress(completed_rounds: int, evaluated_round: int, curriculum_state: JSONObject | None) -> None:
    if curriculum_state is not None and not isinstance(curriculum_state, dict):
        raise CheckpointError("Checkpoint curriculum state must be an object")
    if type(evaluated_round) is not int or not 0 <= evaluated_round <= completed_rounds:
        raise CheckpointError("Checkpoint evaluated round must be between zero and the completed round")


def verify_checkpoint_progress_update(previous: CheckpointMetadata, updated: CheckpointMetadata) -> None:
    """Evaluation and curriculum progress may change for a published policy and round."""
    if (
        previous.completed_rounds != updated.completed_rounds
        or previous.online_policy_id is None or previous.online_policy_id != updated.online_policy_id
        or type(updated.optimizer_updates) is not int or previous.optimizer_updates != updated.optimizer_updates
    ):
        raise CheckpointError(f"Checkpoint round, policy ID or optimizer updates mismatch: {previous.directory}")
    verify_checkpoint_compatibility(
        previous, model_configuration=updated.model_configuration, vocabulary=updated.vocabulary,
    )
    if previous.vocabulary != updated.vocabulary:
        raise CheckpointError(f"Checkpoint vocabulary mismatch: {previous.directory}")
    if previous.optimizer_configuration != updated.optimizer_configuration:
        raise CheckpointError(f"Checkpoint optimizer configuration mismatch: {previous.directory}")
    if previous.training_configuration != updated.training_configuration:
        raise CheckpointError(f"Checkpoint training configuration mismatch: {previous.directory}")
    if previous.has_ema != updated.has_ema or previous.ema_step != updated.ema_step:
        raise CheckpointError(f"Checkpoint EMA state mismatch: {previous.directory}")
    _validate_progress(updated.completed_rounds, updated.evaluated_round, updated.curriculum_state)
    _validate_evaluated_openings(updated.evaluated_openings, updated.evaluated_round)
    _validate_receipts(
        updated.evaluation_receipts, updated.completed_rounds, updated.evaluated_round,
        updated.online_policy_id, updated.evaluated_openings,
    )
    if updated.evaluated_round < previous.evaluated_round:
        raise CheckpointError(f"Checkpoint evaluated round cannot go backwards: {previous.directory}")
    if previous.archived and not updated.archived:
        raise CheckpointError(f"Checkpoint archive status cannot be revoked: {previous.directory}")


def publish_progress(previous: CheckpointMetadata, updated: CheckpointMetadata) -> None:
    verify_checkpoint_progress_update(previous, updated)
    required = (_WEIGHTS, _OPTIMIZER, _EMA_WEIGHTS) if updated.has_ema else (_WEIGHTS, _OPTIMIZER)
    if not all((previous.directory / name).is_file(follow_symlinks=False) for name in required):
        raise CheckpointError(f"Missing checkpoint tensors: {previous.directory}")
    write_json(previous.directory / _MANIFEST, _manifest(updated), durable=True, overwrite=True, sort_keys=True)


def update_checkpoint_progress(
    checkpoints_directory: Path, completed_rounds: int, *,
    online_policy_id: str, optimizer_updates: int, evaluated_round: int,
    evaluation_receipts: JSONObject | None = None,
    evaluated_openings: tuple[tuple[str, int], ...] | None = None,
    curriculum_state: JSONObject | None = None,
    archived: bool | None = None,
) -> CheckpointMetadata:
    """Commit evaluation and curriculum progress without rewriting tensors."""
    if archived is not None and type(archived) is not bool:
        raise CheckpointError("Checkpoint archived flag must be a boolean")
    previous = read_checkpoint_metadata(checkpoints_directory, completed_rounds)
    updated = replace(
        previous, online_policy_id=online_policy_id, optimizer_updates=optimizer_updates,
        evaluated_round=evaluated_round, evaluation_receipts=evaluation_receipts,
        evaluated_openings=evaluated_openings if evaluated_openings is not None else previous.evaluated_openings,
        curriculum_state=curriculum_state if curriculum_state is not None else previous.curriculum_state,
        archived=previous.archived if archived is None else archived,
    )
    publish_progress(previous, updated)
    return updated


def commit_staged_into_incomplete(directory: Path, stage: Path) -> None:
    """Replace only checkpoint files inside a verified-incomplete directory, manifest last."""
    _sync_directory(stage)
    manifest = directory / _MANIFEST
    manifest.unlink(missing_ok=True)
    _sync_directory(directory)
    for name in (_WEIGHTS, _OPTIMIZER):
        os.replace(stage / name, directory / name)
    ema_staged = stage / _EMA_WEIGHTS
    ema_dest = directory / _EMA_WEIGHTS
    if ema_staged.is_file(follow_symlinks=False):
        os.replace(ema_staged, ema_dest)
    else:
        ema_dest.unlink(missing_ok=True)
    _sync_directory(directory)
    os.replace(stage / _MANIFEST, manifest)
    _sync_directory(directory)


def save_checkpoint(
    checkpoints_directory: Path,
    completed_rounds: int,
    *,
    model_configuration: JSONObject,
    vocabulary: JSONObject,
    optimizer_configuration: JSONObject,
    weights: Mapping[str, Tensor],
    optimizer_state: Mapping[str, Tensor],
    ema_weights: Mapping[str, Tensor] | None = None,
    ema_step: int = 0,
    optimizer_updates: int = 0,
    online_policy_id: str | None = None,
    evaluated_round: int = 0,
    evaluation_receipts: JSONObject | None = None,
    evaluated_openings: tuple[tuple[str, int], ...] | None = None,
    curriculum_state: JSONObject | None = None,
    experiment_kind: str | None = None,
    archived: bool = False,
    training_configuration: JSONObject | None = None,
) -> CheckpointMetadata:
    """Atomically publish one round directory (tensors first, manifest last) under the experiment lock."""
    directory = round_directory(checkpoints_directory, completed_rounds)
    if not isinstance(model_configuration, dict) or not isinstance(vocabulary, dict):
        raise CheckpointError("Checkpoint model configuration and vocabulary must be objects")
    if not isinstance(optimizer_configuration, dict):
        raise CheckpointError("Checkpoint optimizer configuration must be an object")
    if training_configuration is not None and not isinstance(training_configuration, dict):
        raise CheckpointError("Checkpoint training configuration must be an object")
    if type(optimizer_updates) is not int or optimizer_updates < 0 or (completed_rounds == 0 and optimizer_updates > 0):
        raise CheckpointError("Checkpoint optimizer updates must be a non-negative integer (and zero at round 0)")
    if online_policy_id is not None and (not isinstance(online_policy_id, str) or not online_policy_id):
        raise CheckpointError("Invalid online policy identifier")
    if experiment_kind is not None and (not isinstance(experiment_kind, str) or not experiment_kind):
        raise CheckpointError("Invalid checkpoint experiment kind")
    if type(archived) is not bool:
        raise CheckpointError("Checkpoint archived flag must be a boolean")
    if type(ema_step) is not int or ema_step < 0:
        raise CheckpointError("Checkpoint ema_step must be a nonnegative integer")
    if ema_weights is None and ema_step > 0:
        raise CheckpointError("Checkpoint ema_step requires ema_weights")
    _validate_progress(completed_rounds, evaluated_round, curriculum_state)
    _validate_evaluated_openings(evaluated_openings, evaluated_round)
    _validate_receipts(evaluation_receipts, completed_rounds, evaluated_round, online_policy_id, evaluated_openings)
    metadata = CheckpointMetadata(
        directory, completed_rounds, model_configuration, vocabulary,
        optimizer_configuration, optimizer_updates, online_policy_id, evaluated_round, evaluation_receipts,
        evaluated_openings=evaluated_openings, curriculum_state=curriculum_state,
        experiment_kind=experiment_kind, archived=archived, training_configuration=training_configuration,
        has_ema=ema_weights is not None, ema_step=ema_step,
    )
    checkpoints_directory.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(directory):
        inspection = inspect_checkpoint_round(checkpoints_directory, completed_rounds)
        inspection.raise_if_read_error()
        if inspection.status == "complete":
            raise CheckpointExistsError(f"Checkpoint already exists: {directory}")
        if inspection.status == "corrupt":
            raise CheckpointError(f"Refusing to overwrite corrupt checkpoint directory: {directory} ({inspection.error})")
        if inspection.archive_status == "unknown":
            inspection.raise_if_archive_read_error()
            raise CheckpointError(
                f"Refusing to overwrite checkpoint with unknown archive status: {directory} ({inspection.archive_error})"
            )
        if inspection.archive_status == "archived":
            raise CheckpointExistsError(f"Archived checkpoint already exists: {directory}")
        stage = Path(tempfile.mkdtemp(prefix=".checkpoint-", dir=directory.parent))
        try:
            _write_arrays(stage / _WEIGHTS, weights)
            _write_arrays(stage / _OPTIMIZER, optimizer_state)
            if ema_weights is not None:
                _write_arrays(stage / _EMA_WEIGHTS, ema_weights)
            write_json(stage / _MANIFEST, _manifest(metadata), durable=True, overwrite=True, sort_keys=True)
            commit_staged_into_incomplete(directory, stage)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        return metadata
    with stage_checkpoint(directory) as stage:
        _write_arrays(stage / _WEIGHTS, weights)
        _write_arrays(stage / _OPTIMIZER, optimizer_state)
        if ema_weights is not None:
            _write_arrays(stage / _EMA_WEIGHTS, ema_weights)
        write_json(stage / _MANIFEST, _manifest(metadata), durable=True, overwrite=True, sort_keys=True)
    return metadata


def read_checkpoint_metadata(checkpoints_directory: Path, completed_rounds: int) -> CheckpointMetadata:
    """Read and validate the manifest without opening PyTorch or the tensor files."""
    directory = round_directory(checkpoints_directory, completed_rounds)
    try:
        mode = directory.lstat().st_mode
    except FileNotFoundError as error:
        raise CheckpointError(f"Could not read checkpoint manifest: {directory}") from error
    if not stat.S_ISDIR(mode):
        raise CheckpointError(f"Checkpoint is not a directory: {directory}")
    try:
        with _open_regular(directory / _MANIFEST) as stream:
            raw = stream.read()
    except FileNotFoundError as error:
        raise CheckpointError(f"Could not read checkpoint manifest: {directory}") from error
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.EMLINK):
            raise CheckpointError(f"Checkpoint entry is not a regular file: {directory / _MANIFEST}") from error
        raise
    try:
        manifest = load_json(raw)
    except ValueError as error:
        raise CheckpointError(f"Could not read checkpoint manifest: {directory}") from error
    return parse_checkpoint_metadata(directory, completed_rounds, manifest)


def classify_checkpoint_archive(
    checkpoints_directory: Path, completed_rounds: int,
) -> tuple[ArchiveStatus, str | None, int | None]:
    """Classify local round archive eligibility via single-pass directory inspection."""
    inspection = inspect_checkpoint_round(checkpoints_directory, completed_rounds)
    return inspection.archive_status, inspection.archive_error, inspection.archive_errno


def inspect_checkpoint_round(
    checkpoints_directory: Path, completed_rounds: int, *, require_optimizer: bool = True,
) -> CheckpointInspection:
    """Classify one round directory (completeness and archive status) in a single pass."""
    directory = round_directory(checkpoints_directory, completed_rounds)
    required_files = _REQUIRED_FILES if require_optimizer else _READONLY_FILES
    try:
        dir_mode = directory.lstat().st_mode
    except FileNotFoundError:
        return CheckpointInspection(
            completed_rounds=completed_rounds,
            directory=directory,
            status="incomplete",
            missing_files=required_files,
            archive_status="unarchived",
        )
    except OSError as error:
        return CheckpointInspection(
            completed_rounds=completed_rounds,
            directory=directory,
            status="read_error",
            error=str(error),
            errno=error.errno,
            archive_status="unknown",
            archive_error=str(error),
            archive_errno=error.errno,
        )
    if not stat.S_ISDIR(dir_mode):
        msg = f"Checkpoint is not a directory: {directory}"
        return CheckpointInspection(
            completed_rounds=completed_rounds,
            directory=directory,
            status="corrupt",
            error=msg,
            archive_status="unknown",
            archive_error=msg,
        )
    missing: list[str] = []
    for name in required_files:
        entry = directory / name
        try:
            entry_mode = entry.lstat().st_mode
        except FileNotFoundError:
            missing.append(name)
            continue
        except OSError as error:
            return CheckpointInspection(
                completed_rounds=completed_rounds,
                directory=directory,
                status="read_error",
                error=str(error),
                errno=error.errno,
                archive_status="unknown",
                archive_error=str(error),
                archive_errno=error.errno,
            )
        if not stat.S_ISREG(entry_mode):
            msg = f"Checkpoint entry is not a regular file: {entry}"
            return CheckpointInspection(
                completed_rounds=completed_rounds,
                directory=directory,
                status="corrupt",
                error=msg,
                archive_status="unknown",
                archive_error=msg,
            )
    if missing:
        archive_status: ArchiveStatus = "unarchived"
        archive_error: str | None = None
        archive_errno: int | None = None
        if _MANIFEST not in missing:
            try:
                partial_meta = read_checkpoint_metadata(checkpoints_directory, completed_rounds)
                archive_status = "archived" if partial_meta.archived else "unarchived"
            except OSError as error:
                archive_status = "unknown"
                archive_error = str(error)
                archive_errno = error.errno
            except CheckpointError as error:
                archive_status = "unknown"
                archive_error = str(error)
        return CheckpointInspection(
            completed_rounds=completed_rounds,
            directory=directory,
            status="incomplete",
            missing_files=tuple(missing),
            archive_status=archive_status,
            archive_error=archive_error,
            archive_errno=archive_errno,
        )
    try:
        metadata = read_checkpoint_metadata(checkpoints_directory, completed_rounds)
    except OSError as error:
        return CheckpointInspection(
            completed_rounds=completed_rounds,
            directory=directory,
            status="read_error",
            error=str(error),
            errno=error.errno,
            archive_status="unknown",
            archive_error=str(error),
            archive_errno=error.errno,
        )
    except CheckpointError as error:
        return CheckpointInspection(
            completed_rounds=completed_rounds,
            directory=directory,
            status="corrupt",
            error=str(error),
            archive_status="unknown",
            archive_error=str(error),
        )
    manifest_archive: ArchiveStatus = "archived" if metadata.archived else "unarchived"
    if metadata.has_ema:
        ema_entry = directory / _EMA_WEIGHTS
        try:
            ema_mode = ema_entry.lstat().st_mode
        except FileNotFoundError:
            return CheckpointInspection(
                completed_rounds=completed_rounds,
                directory=directory,
                status="incomplete",
                missing_files=(_EMA_WEIGHTS,),
                archive_status=manifest_archive,
            )
        except OSError as error:
            return CheckpointInspection(
                completed_rounds=completed_rounds,
                directory=directory,
                status="read_error",
                error=str(error),
                errno=error.errno,
                archive_status="unknown",
                archive_error=str(error),
                archive_errno=error.errno,
            )
        if not stat.S_ISREG(ema_mode):
            msg = f"Checkpoint entry is not a regular file: {ema_entry}"
            return CheckpointInspection(
                completed_rounds=completed_rounds,
                directory=directory,
                status="corrupt",
                error=msg,
                archive_status="unknown",
                archive_error=msg,
            )
    return CheckpointInspection(
        completed_rounds=completed_rounds,
        directory=directory,
        status="complete",
        metadata=metadata,
        archive_status=manifest_archive,
    )


def inspect_checkpoint_rounds(
    checkpoints_directory: Path, *, require_optimizer: bool = True,
) -> list[CheckpointInspection]:
    """Inspect all round entries (enumerated by name first) in descending round order."""
    try:
        rounds = sorted(checkpoint_rounds(checkpoints_directory), reverse=True)
    except FileNotFoundError:
        return []
    return [inspect_checkpoint_round(checkpoints_directory, r, require_optimizer=require_optimizer) for r in rounds]


def select_latest_complete_checkpoint(
    checkpoints_directory: Path, *, require_optimizer: bool = True,
) -> CheckpointMetadata | None:
    """Select the newest complete checkpoint, distinguishing incomplete, corrupt, and read errors."""
    corrupt_newer: list[CheckpointInspection] = []
    for entry in inspect_checkpoint_rounds(checkpoints_directory, require_optimizer=require_optimizer):
        entry.raise_if_read_error()
        if entry.status == "incomplete":
            continue
        if entry.status == "corrupt":
            corrupt_newer.append(entry)
            continue
        assert entry.metadata is not None
        for bad in corrupt_newer:
            print(
                f"[checkpoint] skipping corrupt round-{bad.completed_rounds} ({bad.error}); "
                f"falling back to round-{entry.completed_rounds}",
                file=sys.stderr,
                flush=True,
            )
        return entry.metadata
    if corrupt_newer:
        newest = corrupt_newer[0]
        raise CheckpointError(
            f"Latest checkpoint round-{newest.completed_rounds} is corrupt ({newest.error}) "
            f"and no earlier complete checkpoint exists in {checkpoints_directory}"
        )
    return None


def load_checkpoint_weights(metadata: CheckpointMetadata) -> dict[str, Tensor]:
    """Load only the model for a round selected by validated metadata."""
    return _load_arrays(metadata.directory / _WEIGHTS)


def load_checkpoint_ema_weights(metadata: CheckpointMetadata) -> dict[str, Tensor] | None:
    """Load optional EMA model weights when declared by the checkpoint manifest."""
    if not metadata.has_ema:
        return None
    return _load_arrays(metadata.directory / _EMA_WEIGHTS)


def load_checkpoint_tensors(metadata: CheckpointMetadata) -> LoadedCheckpoint:
    """Load tensors using already validated checkpoint metadata."""
    return LoadedCheckpoint(
        metadata,
        load_checkpoint_weights(metadata),
        _load_arrays(metadata.directory / _OPTIMIZER),
        ema_weights=load_checkpoint_ema_weights(metadata),
    )


def load_checkpoint(
    checkpoints_directory: Path,
    completed_rounds: int,
    *,
    model_configuration: JSONObject | None = None,
    vocabulary: JSONObject | None = None,
) -> LoadedCheckpoint:
    metadata = read_checkpoint_metadata(checkpoints_directory, completed_rounds)
    verify_checkpoint_compatibility(
        metadata,
        model_configuration=model_configuration,
        vocabulary=vocabulary,
    )
    return load_checkpoint_tensors(metadata)


def checkpoint_rounds(checkpoints_directory: Path) -> list[int]:
    """Enumerate round numbers strictly by entry name so directory-level errors are never hidden by is_dir()."""
    return [
        int(match[1])
        for entry in checkpoints_directory.iterdir()
        if (match := _ROUND_NAME.fullmatch(entry.name)) is not None
    ]


def prune_checkpoints(
    checkpoint: CheckpointMetadata, *, keep_rounds: Collection[int] = (), keep_archived: bool = True,
) -> None:
    """Retire earlier unarchived rounds and confirmed-incomplete newer stubs under the experiment lock."""
    parent = checkpoint.directory.parent
    protected = frozenset(keep_rounds)
    removable: list[int] = []
    for round_index in checkpoint_rounds(parent):
        if round_index == checkpoint.completed_rounds or round_index in protected:
            continue
        inspection = inspect_checkpoint_round(parent, round_index)
        inspection.raise_if_read_error()
        if inspection.status == "corrupt":
            print(
                f"[checkpoint] preserving corrupt round-{round_index} during prune ({inspection.error})",
                file=sys.stderr,
                flush=True,
            )
            continue
        if inspection.archive_status == "unknown":
            inspection.raise_if_archive_read_error()
            print(
                f"[checkpoint] preserving round-{round_index} with unknown archive status ({inspection.archive_error})",
                file=sys.stderr,
                flush=True,
            )
            continue
        if round_index > checkpoint.completed_rounds:
            # Reclaim confirmed-incomplete unarchived newer stubs so in-place republication never collides.
            if inspection.status == "incomplete" and inspection.archive_status == "unarchived":
                removable.append(round_index)
            continue
        if keep_archived and inspection.archive_status == "archived":
            continue
        removable.append(round_index)
    for round_index in removable:
        shutil.rmtree(round_directory(parent, round_index))
    if removable:
        _sync_directory(parent)


def load_latest_checkpoint(
    checkpoints_directory: Path,
    *,
    model_configuration: JSONObject | None = None,
    vocabulary: JSONObject | None = None,
) -> LoadedCheckpoint | None:
    """Recover the latest complete published round. Abandoned stages and incomplete dirs are ignored."""
    metadata = select_latest_complete_checkpoint(checkpoints_directory)
    if metadata is None:
        return None
    verify_checkpoint_compatibility(
        metadata,
        model_configuration=model_configuration,
        vocabulary=vocabulary,
    )
    return load_checkpoint_tensors(metadata)


def load_model_weights_with_vocab_migration(
    metadata: CheckpointMetadata,
    expected_weights: Mapping[str, Tensor],
    *,
    vocabulary_id: str,
    table_size: int,
    new_symbols: Sequence[str] | Callable[[], Sequence[str]],
    weights: Mapping[str, Tensor] | None = None,
    optimizer_state: Mapping[str, Tensor] | None = None,
    move_id: str | None = None,
    critic_move_count: int | None = None,
    new_moves: Sequence[str] | None = None,
    allow_migration: bool = True,
    verify_tensors: bool = True,
    emit: Callable[[JSONValue], None] | None = None,
    migration_round: int | None = None,
) -> tuple[dict[str, Tensor], dict[str, Tensor] | None, VocabMigrationReport | None]:
    """Load or reuse checkpoint weights/optimizer tensors, migrate vocabulary rows if needed, and verify."""
    resolved_weights = dict(load_checkpoint_weights(metadata) if weights is None else weights)
    resolved_opt = dict(optimizer_state) if optimizer_state is not None else None
    old_vocab = metadata.vocabulary
    vocab_mismatch = (
        old_vocab.get("recipeVocabularyID") != vocabulary_id
        or old_vocab.get("tableSize") != table_size
    )
    moves_mismatch = (
        (move_id is not None and old_vocab.get("criticMoveVocabularyID") != move_id)
        or (critic_move_count is not None and old_vocab.get("criticMoveCount") != critic_move_count)
    )
    report: VocabMigrationReport | None = None
    if allow_migration and (vocab_mismatch or moves_mismatch):
        resolved_symbols = new_symbols if isinstance(new_symbols, Sequence) else new_symbols()
        resolved_weights, resolved_opt, report = remap_checkpoint_vocabulary(
            resolved_weights,
            resolved_opt,
            old_vocabulary=old_vocab,
            new_symbols=resolved_symbols,
            new_moves=new_moves,
            new_move_id=move_id,
            expected_weights=expected_weights,
        )
        if report.migrated and emit is not None:
            emit({
                "type": "vocabulary_migrated",
                "round": metadata.completed_rounds if migration_round is None else migration_round,
                "old_table_size": report.old_table_size,
                "new_table_size": report.new_table_size,
                "preserved": report.preserved,
                "added": list(report.added),
                "dropped": list(report.dropped),
            })
    if verify_tensors:
        verify_checkpoint_tensors(resolved_weights, expected_weights)
    return resolved_weights, resolved_opt, report


def load_checkpoint_into_model(
    model: _WeightLoadableModel,
    metadata: CheckpointMetadata,
    vocabulary: InstalledVocabulary | RecipeVocabulary,
    *,
    weights: Mapping[str, Tensor] | None = None,
    optimizer_state: Mapping[str, Tensor] | None = None,
    move_id: str | None = None,
    critic_move_count: int | None = None,
    allow_migration: bool = True,
    verify_tensors: bool = True,
    apply_weights: bool = True,
    emit: Callable[[JSONValue], None] | None = None,
    migration_round: int | None = None,
) -> tuple[dict[str, Tensor], dict[str, Tensor] | None, VocabMigrationReport | None]:
    """Load checkpoint weights (and optional optimizer state) with vocab migration into a model."""
    from autospire.engine.training_vocabulary import InstalledVocabulary, vocabulary_symbols

    installed = vocabulary if isinstance(vocabulary, InstalledVocabulary) else vocabulary.message
    new_moves = installed.moves if (move_id is not None or critic_move_count is not None) else None
    resolved_weights, resolved_opt, report = load_model_weights_with_vocab_migration(
        metadata,
        model.state_dict(),
        vocabulary_id=installed.vocabulary_id,
        table_size=vocabulary.table_size,
        new_symbols=lambda: vocabulary_symbols(installed),
        weights=weights,
        optimizer_state=optimizer_state,
        move_id=move_id,
        critic_move_count=critic_move_count,
        new_moves=new_moves,
        allow_migration=allow_migration,
        verify_tensors=verify_tensors,
        emit=emit,
        migration_round=migration_round,
    )
    if apply_weights:
        model.load_weights(resolved_weights)
    return resolved_weights, resolved_opt, report

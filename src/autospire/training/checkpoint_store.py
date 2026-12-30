"""Local and S3/R2 checkpoint mirroring, pruning, and cross-session restoration."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from autospire.json_types import JSONObject, _sync_directory, load_json, write_json
from autospire.storage import (
    S3Backend,
    StorageError,
    run_batch,
    validate_experiment_name,
)
from autospire.training.checkpoint import (
    CHECKPOINT_FILES,
    CHECKPOINT_FILES_SET,
    EMA_WEIGHTS_NAME,
    MANIFEST_NAME,
    OPTIMIZER_NAME,
    READONLY_FILES_SET,
    ROUND_DIR_RE,
    WEIGHTS_NAME,
    ArchiveStatus,
    CheckpointError,
    CheckpointMetadata,
    classify_checkpoint_archive,
    commit_staged_into_incomplete,
    inspect_checkpoint_round,
    inspect_checkpoint_rounds,
    parse_checkpoint_metadata,
    publish_progress,
    read_checkpoint_metadata,
    round_directory,
    select_latest_complete_checkpoint,
    stage_checkpoint,
    verify_checkpoint_progress_update,
)

_COPY_BLOCK = 1024 * 1024


def _remote_checkpoint_prefix(experiment: str) -> str:
    return f"experiments/{experiment}/checkpoints"


def _remote_round_numbers(backend: S3Backend, prefix: str) -> list[int]:
    rounds: list[int] = []
    for name in backend.list_prefixes(prefix):
        match = ROUND_DIR_RE.fullmatch(name)
        if match:
            rounds.append(int(match.group(1)))
    return sorted(rounds, reverse=True)


def _remote_round_files(backend: S3Backend, prefix: str, round_number: int) -> set[str]:
    return set(backend.list_files(f"{prefix}/round-{round_number}"))


def _prune_rounds(
    rounds: Sequence[int],
    current_round: int,
    *,
    is_complete: Callable[[int], bool],
    archive_status: Callable[[int], ArchiveStatus],
    remove: Callable[[int], None],
    on_unknown: Callable[[int], None] | None = None,
) -> None:
    complete: list[int] = []
    for index in rounds:
        if index <= current_round and is_complete(index):
            complete.append(index)
            if len(complete) == 2:
                break
    if len(complete) < 2:
        return
    keep_from = complete[-1]
    for index in rounds:
        if index < keep_from:
            status = archive_status(index)
            if status == "archived":
                continue
            if status == "unknown":
                if on_unknown is not None:
                    on_unknown(index)
                continue
            remove(index)


def require_distinct(store: Path, experiment: Path) -> None:
    durable, local = store.resolve(), experiment.resolve()
    if durable.is_relative_to(local) or local.is_relative_to(durable):
        raise CheckpointError("The persistent store and local experiment must be separate directories")


def _copy_durable(source: Path, destination: Path) -> None:
    with source.open("rb") as incoming, destination.open("wb") as outgoing:
        shutil.copyfileobj(incoming, outgoing, _COPY_BLOCK)
        outgoing.flush()
        os.fsync(outgoing.fileno())


def _copy_round(source: Path, destination: Path) -> None:
    for name in CHECKPOINT_FILES:
        _copy_durable(source / name, destination / name)
    ema_src = source / EMA_WEIGHTS_NAME
    if ema_src.is_file(follow_symlinks=False):
        _copy_durable(ema_src, destination / EMA_WEIGHTS_NAME)


def save_configuration(directory: Path, model: JSONObject, training: JSONObject) -> None:
    """Both in-place runs and remote mirrors can be evaluated and resumed by name."""
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "model.json", model, durable=True, overwrite=True, sort_keys=True)
    write_json(directory / "training.json", training, durable=True, overwrite=True, sort_keys=True)


def _prune_older(store: Path, current_round: int) -> None:
    inspections = {entry.completed_rounds: entry for entry in inspect_checkpoint_rounds(store)}
    for entry in inspections.values():
        if entry.status == "read_error":
            if entry.errno is not None:
                raise OSError(entry.errno, entry.error or f"Could not read checkpoint round-{entry.completed_rounds}")
            raise OSError(entry.error or f"Could not read checkpoint round-{entry.completed_rounds}")

    unknown_reasons: dict[int, str] = {}

    def classify_archive(index: int) -> ArchiveStatus:
        entry = inspections.get(index)
        if entry is not None and entry.status == "corrupt":
            unknown_reasons[index] = entry.error or f"corrupt round-{index}"
            return "unknown"
        status, err_msg, err_no = classify_checkpoint_archive(store, index)
        if status == "unknown":
            if err_no is not None:
                raise OSError(err_no, err_msg or f"Could not read checkpoint round-{index}")
            unknown_reasons[index] = err_msg or f"unknown archive eligibility for round-{index}"
        return status

    def report_unknown(index: int) -> None:
        reason = unknown_reasons.get(index, "unknown archive eligibility")
        print(
            f"[checkpoint] preserving round-{index} in {store} during prune ({reason})",
            file=sys.stderr,
            flush=True,
        )

    _prune_rounds(
        sorted(inspections, reverse=True),
        current_round,
        is_complete=lambda index: (entry := inspections.get(index)) is not None and entry.status == "complete",
        archive_status=classify_archive,
        remove=lambda index: shutil.rmtree(round_directory(store, index)),
        on_unknown=report_unknown,
    )


class CheckpointStore:
    """Mirror each locally published round-N/ directory and retain the last two complete copies."""

    def __init__(
        self,
        store: Path,
        experiment: Path,
        training: JSONObject,
        *,
        sync_training: bool = False,
    ) -> None:
        require_distinct(store, experiment)
        self.directory = store
        self.training = training
        self._sync_training = sync_training

    def sync(self, checkpoint: CheckpointMetadata, *, reason: str = "periodic") -> bool:
        del reason
        self.directory.mkdir(parents=True, exist_ok=True)
        destination = round_directory(self.directory, checkpoint.completed_rounds)
        if not all((self.directory / name).is_file() for name in ("model.json", "training.json")):
            save_configuration(self.directory, checkpoint.model_configuration, self.training)
            self._sync_training = False
        if not os.path.lexists(destination):
            with stage_checkpoint(destination) as stage:
                _copy_round(checkpoint.directory, stage)
        else:
            inspection = inspect_checkpoint_round(self.directory, checkpoint.completed_rounds)
            if inspection.status == "read_error":
                if inspection.errno is not None:
                    raise OSError(
                        inspection.errno,
                        inspection.error or f"Could not read checkpoint round-{checkpoint.completed_rounds}",
                    )
                raise OSError(inspection.error or f"Could not read checkpoint round-{checkpoint.completed_rounds}")
            if inspection.status == "corrupt":
                raise CheckpointError(inspection.error or f"Corrupt checkpoint directory: {destination}")
            if inspection.status == "incomplete":
                archive_status, archive_error, archive_errno = classify_checkpoint_archive(
                    self.directory, checkpoint.completed_rounds,
                )
                if archive_status == "unknown":
                    if archive_errno is not None:
                        raise OSError(
                            archive_errno,
                            archive_error or f"Could not inspect incomplete checkpoint round-{checkpoint.completed_rounds}",
                        )
                    raise CheckpointError(
                        f"Refusing to overwrite incomplete checkpoint with unreadable manifest: "
                        f"{destination} ({archive_error})"
                    )
                with tempfile.TemporaryDirectory(prefix=".checkpoint-repair-", dir=destination.parent) as temporary:
                    stage = Path(temporary)
                    _copy_round(checkpoint.directory, stage)
                    commit_staged_into_incomplete(destination, stage)
            else:
                assert inspection.metadata is not None
                publish_progress(inspection.metadata, checkpoint)
        if self._sync_training:
            write_json(self.directory / "training.json", self.training, durable=True, overwrite=True, sort_keys=True)
            self._sync_training = False
        _prune_older(self.directory, checkpoint.completed_rounds)
        return True


def latest_complete_checkpoint(store: Path) -> CheckpointMetadata:
    """Ignore unfinished uploads, as in cross-session restore."""
    metadata = select_latest_complete_checkpoint(store)
    if metadata is None:
        raise CheckpointError(f"No complete checkpoint in {store}")
    return metadata


def restore_checkpoint(store: Path, experiment: Path) -> CheckpointMetadata:
    """Copy the newest complete round-N/ from store into a fresh local experiment directory."""
    require_distinct(store, experiment)
    if os.path.lexists(experiment):
        raise CheckpointError(f"Restore destination already exists: {experiment}")
    metadata = latest_complete_checkpoint(store)
    completed_rounds = metadata.completed_rounds
    experiment.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".restore-checkpoint-", dir=experiment.parent))
    try:
        target = round_directory(stage / "checkpoints", completed_rounds)
        target.mkdir(parents=True)
        _copy_round(metadata.directory, target)
        model_source = store / "model.json"
        if model_source.is_file():
            _copy_durable(model_source, stage / "model.json")
        if metadata.training_configuration is not None:
            write_json(
                stage / "training.json",
                metadata.training_configuration,
                durable=True,
                overwrite=True,
                sort_keys=True,
            )
        else:
            training_source = store / "training.json"
            if training_source.is_file():
                _copy_durable(training_source, stage / "training.json")
        os.replace(stage, experiment)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    _sync_directory(experiment.parent)
    return replace(metadata, directory=round_directory(experiment / "checkpoints", completed_rounds))


def remote_experiment_exists(backend: S3Backend, experiment: str) -> bool:
    return backend.prefix_exists(_remote_checkpoint_prefix(experiment))


class S3CheckpointStore:
    """Mirror completed round-N/ checkpoints to S3/R2, skipping round-0 startup bursts."""

    def __init__(
        self,
        backend: S3Backend,
        experiment: str,
        training: JSONObject,
        *,
        restored: CheckpointMetadata | None = None,
        sync_training: bool = False,
    ) -> None:
        self.backend = backend
        self.experiment = experiment
        self.prefix = _remote_checkpoint_prefix(experiment)
        self.directory = backend.target(self.prefix)
        self.training = training
        self._published = restored
        self._sync_training = sync_training
        self._archived_cache: dict[int, bool] = (
            {restored.completed_rounds: restored.archived} if restored is not None else {}
        )

    def sync(self, checkpoint: CheckpointMetadata, *, reason: str = "periodic") -> bool:
        del reason
        if (
            checkpoint.completed_rounds == 0
            and not checkpoint.evaluation_receipts
            and not checkpoint.evaluated_openings
        ):
            return False
        round_prefix = f"{self.prefix}/round-{checkpoint.completed_rounds}"
        files = _remote_round_files(self.backend, self.prefix, checkpoint.completed_rounds)
        required_files = CHECKPOINT_FILES_SET | ({EMA_WEIGHTS_NAME} if checkpoint.has_ema else set())
        if not required_files.issubset(files):
            # A stale marker could otherwise expose replacement tensors before their new manifest commits.
            if MANIFEST_NAME in files:
                self.backend.delete_file(f"{round_prefix}/{MANIFEST_NAME}")
            self._upload_round(checkpoint, round_prefix)
        elif self._published is not None and self._published.completed_rounds == checkpoint.completed_rounds:
            verify_checkpoint_progress_update(self._published, checkpoint)
        else:
            # A reopened store may already contain this round, even before its first sync here.
            raw = self.backend.read_bytes(f"{round_prefix}/{MANIFEST_NAME}")
            try:
                manifest = load_json(raw)
            except ValueError as error:
                raise CheckpointError(f"Could not read checkpoint manifest: {round_prefix}") from error
            previous = parse_checkpoint_metadata(checkpoint.directory, checkpoint.completed_rounds, manifest)
            verify_checkpoint_progress_update(previous, checkpoint)
        self.backend.upload_file(checkpoint.directory / MANIFEST_NAME, f"{round_prefix}/{MANIFEST_NAME}")
        if self._sync_training:
            self.backend.upload_json(self.training, f"{self.prefix}/training.json")
            self._sync_training = False
        self._archived_cache[checkpoint.completed_rounds] = checkpoint.archived
        if self._published is None or checkpoint.completed_rounds >= self._published.completed_rounds:
            self._published = checkpoint
        self._prune_older(self._published.completed_rounds)
        return True

    def _upload_round(self, checkpoint: CheckpointMetadata, round_prefix: str) -> None:
        # Upload tensor files and initial configuration concurrently first, and checkpoint.json last
        # so interrupted uploads are ignored on restore. Overridden training.json is uploaded only
        # after checkpoint.json commits so a failed upload cannot pollute the prior committed round.
        pre_manifest_tasks: list[Callable[[], None]] = [
            lambda name=name: self.backend.upload_file(checkpoint.directory / name, f"{round_prefix}/{name}")
            for name in (WEIGHTS_NAME, OPTIMIZER_NAME)
        ]
        if (checkpoint.directory / EMA_WEIGHTS_NAME).is_file(follow_symlinks=False):
            pre_manifest_tasks.append(
                lambda: self.backend.upload_file(
                    checkpoint.directory / EMA_WEIGHTS_NAME, f"{round_prefix}/{EMA_WEIGHTS_NAME}",
                )
            )
        if self._published is None:
            pre_manifest_tasks.append(
                lambda: self.backend.upload_json(checkpoint.model_configuration, f"{self.prefix}/model.json")
            )
            if not self._sync_training:
                pre_manifest_tasks.append(
                    lambda: self.backend.upload_json(self.training, f"{self.prefix}/training.json")
                )
        run_batch(pre_manifest_tasks)

    def _remote_archive_status(self, round_number: int, files: set[str]) -> tuple[ArchiveStatus, str | None]:
        cached = self._archived_cache.get(round_number)
        if cached is not None:
            return ("archived" if cached else "unarchived"), None
        if MANIFEST_NAME not in files:
            return "unarchived", None
        manifest_key = f"{self.prefix}/round-{round_number}/{MANIFEST_NAME}"
        try:
            raw = self.backend.read_bytes(manifest_key)
        except (OSError, StorageError) as error:
            return "unknown", f"could not read archive flag ({error})"
        try:
            manifest = load_json(raw)
            metadata = parse_checkpoint_metadata(Path(f"round-{round_number}"), round_number, manifest)
        except (CheckpointError, ValueError) as error:
            return "unknown", f"malformed checkpoint manifest ({error})"
        self._archived_cache[round_number] = metadata.archived
        return ("archived" if metadata.archived else "unarchived"), None

    def _prune_older(self, current_round: int) -> None:
        files_cache: dict[int, set[str]] = {}
        unknown_reasons: dict[int, str] = {}

        def round_files(index: int) -> set[str]:
            found = files_cache.get(index)
            if found is None:
                found = _remote_round_files(self.backend, self.prefix, index)
                files_cache[index] = found
            return found

        def is_complete(index: int) -> bool:
            found = round_files(index)
            if not CHECKPOINT_FILES_SET.issubset(found):
                return False
            if EMA_WEIGHTS_NAME in found:
                return True
            if self._published is not None and self._published.completed_rounds == index:
                return not self._published.has_ema
            return _remote_manifest_ema_satisfied(self.backend, self.prefix, index, found)

        def archive_status(index: int) -> ArchiveStatus:
            status, reason = self._remote_archive_status(index, round_files(index))
            if status == "unknown" and reason is not None:
                unknown_reasons[index] = reason
            return status

        def report_unknown(index: int) -> None:
            reason = unknown_reasons.get(index, "unknown archive eligibility")
            print(
                f"[storage] preserving round-{index} in {self.directory} during prune: {reason}",
                file=sys.stderr,
                flush=True,
            )

        _prune_rounds(
            _remote_round_numbers(self.backend, self.prefix),
            current_round,
            is_complete=is_complete,
            archive_status=archive_status,
            remove=lambda index: self.backend.purge(f"{self.prefix}/round-{index}"),
            on_unknown=report_unknown,
        )


@dataclass(frozen=True, slots=True)
class RestoredCheckpoint:
    """A selected round and its configuration, which can live outside the round's parent."""

    metadata: CheckpointMetadata
    configuration_directory: Path

    @property
    def model_path(self) -> Path:
        return self.configuration_directory / "model.json"

    @property
    def training_path(self) -> Path:
        return self.configuration_directory / "training.json"


def _remote_manifest_ema_satisfied(
    backend: S3Backend, prefix: str, round_number: int, files: set[str],
) -> bool:
    if EMA_WEIGHTS_NAME in files:
        return True
    try:
        raw = backend.read_bytes(f"{prefix}/round-{round_number}/{MANIFEST_NAME}")
        metadata = parse_checkpoint_metadata(Path(f"round-{round_number}"), round_number, load_json(raw))
    except (CheckpointError, OSError, StorageError, ValueError):
        return False
    return not metadata.has_ema


def restore_remote_checkpoint(
    backend: S3Backend,
    experiment: str,
    local_dir: Path,
    *,
    purpose: Literal["resume", "eval", "play", "weights"] = "resume",
    round_number: int | None = None,
) -> RestoredCheckpoint:
    """Select the newest complete (or explicit) remote round, then download only what the caller needs."""
    if os.path.lexists(local_dir):
        raise CheckpointError(f"Restore destination already exists: {local_dir}")
    prefix = _remote_checkpoint_prefix(experiment)
    required = READONLY_FILES_SET if purpose in ("weights", "play") else CHECKPOINT_FILES_SET
    chosen: int | None = None
    chosen_files: set[str] = set()
    if round_number is not None:
        if type(round_number) is not int or round_number < 0:
            raise CheckpointError("Checkpoint round must be a nonnegative integer")
        files_present = _remote_round_files(backend, prefix, round_number)
        if not required.issubset(files_present) or not _remote_manifest_ema_satisfied(
            backend, prefix, round_number, files_present,
        ):
            raise CheckpointError(f"Remote checkpoint round-{round_number} is incomplete in {backend.target(prefix)}")
        chosen = round_number
        chosen_files = files_present
    else:
        for index in _remote_round_numbers(backend, prefix):
            files_present = _remote_round_files(backend, prefix, index)
            if required.issubset(files_present) and _remote_manifest_ema_satisfied(
                backend, prefix, index, files_present,
            ):
                chosen = index
                chosen_files = files_present
                break
    if chosen is None:
        raise CheckpointError(f"No complete checkpoint in {backend.target(prefix)}")
    local_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".restore-remote-checkpoint-", dir=local_dir.parent))
    try:
        target = round_directory(stage / "checkpoints", chosen)
        target.mkdir(parents=True)
        # The manifest embeds the model configuration. Only resume needs optimizer.pt and standalone configs.
        files = list(CHECKPOINT_FILES if purpose == "resume" else (WEIGHTS_NAME, MANIFEST_NAME))
        if EMA_WEIGHTS_NAME in chosen_files:
            files.append(EMA_WEIGHTS_NAME)
        downloads = [(f"{prefix}/round-{chosen}/{name}", target / name) for name in files]
        if purpose == "resume":
            downloads.append((f"{prefix}/model.json", stage / "model.json"))
        backend.download_files(downloads)
        metadata = read_checkpoint_metadata(stage / "checkpoints", chosen)
        if purpose not in ("play", "weights"):
            if metadata.training_configuration is not None:
                write_json(
                    stage / "training.json",
                    metadata.training_configuration,
                    durable=True,
                    overwrite=True,
                    sort_keys=True,
                )
            else:
                backend.download_files([(f"{prefix}/training.json", stage / "training.json")])
        os.replace(stage, local_dir)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    _sync_directory(local_dir.parent)
    return RestoredCheckpoint(replace(metadata, directory=round_directory(local_dir / "checkpoints", chosen)), local_dir)


def _read_local_weights_round(directory: Path, completed_rounds: int) -> CheckpointMetadata:
    weights_path = directory / WEIGHTS_NAME
    if not weights_path.is_file(follow_symlinks=False):
        raise CheckpointError(f"Checkpoint is missing weights file: {weights_path}")
    return read_checkpoint_metadata(directory.parent, completed_rounds)


def _resolve_local_readonly_checkpoint(path: Path) -> CheckpointMetadata:
    """Resolve a local round-N/, checkpoints/, or experiment directory without reading optimizer.pt."""
    if not path.is_dir():
        raise CheckpointError(f"Checkpoint source directory does not exist: {path}")
    match = ROUND_DIR_RE.fullmatch(path.name)
    if match is not None and (path / MANIFEST_NAME).is_file(follow_symlinks=False):
        return _read_local_weights_round(path, int(match.group(1)))
    checkpoints_dir = path / "checkpoints" if (path / "checkpoints").is_dir() else path
    selected = select_latest_complete_checkpoint(checkpoints_dir, require_optimizer=False)
    if selected is None:
        raise CheckpointError(f"No readable checkpoint (checkpoint.json + model.pt) found in {path}")
    return selected


def _parse_experiment_source(source: str) -> tuple[str, int | None]:
    """Parse `<experiment>`, `<experiment>/round-N`, or `<experiment>/checkpoints/round-N`."""
    parts = [part for part in source.strip().strip("/").split("/") if part]
    if len(parts) == 1:
        return validate_experiment_name(parts[0]), None
    if len(parts) == 2 and (match := ROUND_DIR_RE.fullmatch(parts[1])) is not None:
        return validate_experiment_name(parts[0]), int(match.group(1))
    if len(parts) == 3 and parts[1] == "checkpoints" and (match := ROUND_DIR_RE.fullmatch(parts[2])) is not None:
        return validate_experiment_name(parts[0]), int(match.group(1))
    raise CheckpointError(
        f"Invalid checkpoint experiment source {source!r}: expected local path, <experiment>, or <experiment>/round-N"
    )


@contextmanager
def open_readonly_checkpoint(
    source: str | Path,
    *,
    remote: S3Backend | None = None,
    local_root: Path | None = None,
    scratch_parent: Path | None = None,
) -> Generator[CheckpointMetadata]:
    """Resolve a local path, local storage experiment, or S3 experiment to read-only checkpoint metadata.

    Only reads or downloads `checkpoint.json` and `model.pt` (never `optimizer.pt`).
    """
    source_str = str(source)
    candidate = Path(source_str)
    if candidate.is_dir():
        yield _resolve_local_readonly_checkpoint(candidate)
        return
    # Also handle `<exp>/round-N` when checkpoints live under `<exp>/checkpoints/round-N`.
    if (match := ROUND_DIR_RE.fullmatch(candidate.name)) is not None:
        nested = candidate.parent / "checkpoints" / candidate.name
        if nested.is_dir():
            yield _read_local_weights_round(nested, int(match.group(1)))
            return

    exp_name, round_number = _parse_experiment_source(source_str)
    if local_root is not None:
        base = local_root / exp_name / "checkpoints"
        if base.is_dir():
            if round_number is not None:
                yield _read_local_weights_round(round_directory(base, round_number), round_number)
            else:
                yield _resolve_local_readonly_checkpoint(base)
            return
    if remote is not None:
        parent = scratch_parent if scratch_parent is not None else Path(".local/runtime/readonly-checkpoints")
        parent.mkdir(parents=True, exist_ok=True)
        temp_root = Path(tempfile.mkdtemp(prefix=".readonly-ckpt-", dir=parent))
        try:
            restored = restore_remote_checkpoint(
                remote, exp_name, temp_root / "ckpt", purpose="weights", round_number=round_number,
            )
            yield restored.metadata
        finally:
            shutil.rmtree(temp_root, ignore_errors=True)
        return

    # Fall back to the local `train` run category.
    run_dir = Path(".local/runs") / "train" / exp_name
    checkpoints_dir = run_dir / "checkpoints"
    if checkpoints_dir.is_dir():
        if round_number is not None:
            yield _read_local_weights_round(round_directory(checkpoints_dir, round_number), round_number)
        else:
            yield _resolve_local_readonly_checkpoint(checkpoints_dir)
        return

    raise CheckpointError(f"Could not find checkpoint source: {source_str}")

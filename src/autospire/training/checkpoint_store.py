"""Local and S3/R2 checkpoint mirroring, pruning, and cross-session restoration."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from autospire.json_types import JSONObject, _sync_directory, load_json, write_json
from autospire.storage import _CHECKPOINT_FILES_SET, _ROUND_DIR_RE, S3Backend, StorageError, run_batch
from autospire.training.checkpoint import (
    MANIFEST_NAME,
    OPTIMIZER_NAME,
    WEIGHTS_NAME,
    CheckpointError,
    CheckpointMetadata,
    inspect_checkpoint_rounds,
    parse_checkpoint_metadata,
    publish_progress,
    read_checkpoint_metadata,
    round_directory,
    select_latest_complete_checkpoint,
    stage_checkpoint,
    verify_checkpoint_progress_update,
)

_CHECKPOINT_FILES = (WEIGHTS_NAME, OPTIMIZER_NAME, MANIFEST_NAME)
_COPY_BLOCK = 1024 * 1024


def _remote_checkpoint_prefix(experiment: str) -> str:
    return f"experiments/{experiment}/checkpoints"


def _remote_round_numbers(backend: S3Backend, prefix: str) -> list[int]:
    rounds: list[int] = []
    for name in backend.list_prefixes(prefix):
        match = _ROUND_DIR_RE.fullmatch(name)
        if match:
            rounds.append(int(match.group(1)))
    return sorted(rounds, reverse=True)


def _remote_round_files(backend: S3Backend, prefix: str, round_number: int) -> set[str]:
    return set(backend.list_files(f"{prefix}/round-{round_number}"))


def _remote_round_complete(backend: S3Backend, prefix: str, round_number: int) -> bool:
    return _CHECKPOINT_FILES_SET.issubset(_remote_round_files(backend, prefix, round_number))


def _prune_rounds(
    rounds: Sequence[int],
    current_round: int,
    *,
    is_complete: Callable[[int], bool],
    remove: Callable[[int], None],
    archive_every_rounds: int = 0,
    is_archived: Callable[[int], bool] | None = None,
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
            if is_complete(index) and (
                (archive_every_rounds > 0 and index > 0 and index % archive_every_rounds == 0)
                or (is_archived is not None and is_archived(index))
            ):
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
    for name in _CHECKPOINT_FILES:
        _copy_durable(source / name, destination / name)


def _incomplete_round(directory: Path) -> bool:
    if not directory.is_dir(follow_symlinks=False):
        raise CheckpointError(f"Checkpoint is not a directory: {directory}")
    members = [entry for entry in directory.iterdir() if entry.name in _CHECKPOINT_FILES_SET]
    for entry in members:
        if not entry.is_file(follow_symlinks=False):
            raise CheckpointError(f"Checkpoint entry is not a regular file: {entry}")
    return len(members) != len(_CHECKPOINT_FILES)


def _repair_round(source: Path, destination: Path) -> None:
    """Stage the whole copy before replacing only checkpoint files in an incomplete directory."""
    with tempfile.TemporaryDirectory(prefix=".checkpoint-repair-", dir=destination.parent) as temporary:
        stage = Path(temporary)
        _copy_round(source, stage)
        _sync_directory(stage)
        # Retire any stale commit marker before a missing tensor can make the round discoverable.
        manifest = destination / MANIFEST_NAME
        manifest.unlink(missing_ok=True)
        _sync_directory(destination)
        for name in (WEIGHTS_NAME, OPTIMIZER_NAME):
            os.replace(stage / name, destination / name)
        _sync_directory(destination)
        os.replace(stage / MANIFEST_NAME, manifest)
        _sync_directory(destination)


def save_configuration(directory: Path, model: JSONObject, training: JSONObject) -> None:
    """Both in-place runs and remote mirrors can be evaluated and resumed by name."""
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "model.json", model, durable=True, overwrite=True, sort_keys=True)
    write_json(directory / "training.json", training, durable=True, overwrite=True, sort_keys=True)


def _prune_older(store: Path, current_round: int, *, archive_every_rounds: int = 0) -> None:
    inspections = {entry.completed_rounds: entry for entry in inspect_checkpoint_rounds(store)}
    for entry in inspections.values():
        if entry.status == "read_error":
            if entry.errno is not None:
                raise OSError(entry.errno, entry.error or f"Could not read checkpoint round-{entry.completed_rounds}")
            raise OSError(entry.error or f"Could not read checkpoint round-{entry.completed_rounds}")

    def remove(index: int) -> None:
        entry = inspections.get(index)
        if entry is not None and entry.status == "corrupt":
            return
        shutil.rmtree(round_directory(store, index))

    _prune_rounds(
        sorted(inspections, reverse=True),
        current_round,
        is_complete=lambda index: (entry := inspections.get(index)) is not None and entry.status == "complete",
        is_archived=lambda index: (
            (entry := inspections.get(index)) is not None
            and entry.metadata is not None
            and entry.metadata.archived
        ),
        remove=remove,
        archive_every_rounds=archive_every_rounds,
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
        archive_every_rounds: int = 0,
    ) -> None:
        if archive_every_rounds < 0:
            raise ValueError("archive_every_rounds must be >= 0")
        require_distinct(store, experiment)
        self.directory = store
        self.training = training
        self.archive_every_rounds = archive_every_rounds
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
        elif _incomplete_round(destination):
            _repair_round(checkpoint.directory, destination)
        else:
            previous = read_checkpoint_metadata(self.directory, checkpoint.completed_rounds)
            publish_progress(previous, checkpoint)
        if self._sync_training:
            write_json(self.directory / "training.json", self.training, durable=True, overwrite=True, sort_keys=True)
            self._sync_training = False
        _prune_older(self.directory, checkpoint.completed_rounds, archive_every_rounds=self.archive_every_rounds)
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
        for config_name in ("model.json", "training.json"):
            source = store / config_name
            if source.is_file():
                _copy_durable(source, stage / config_name)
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
        archive_every_rounds: int = 512,
    ) -> None:
        if archive_every_rounds < 0:
            raise ValueError("archive_every_rounds must be >= 0")
        self.backend = backend
        self.experiment = experiment
        self.prefix = _remote_checkpoint_prefix(experiment)
        self.directory = backend.target(self.prefix)
        self.training = training
        self.archive_every_rounds = archive_every_rounds
        self._published = restored
        self._sync_training = sync_training
        self._archived_cache: dict[int, bool] = (
            {restored.completed_rounds: restored.archived} if restored is not None else {}
        )

    def sync(self, checkpoint: CheckpointMetadata, *, reason: str = "periodic") -> bool:
        del reason
        if checkpoint.completed_rounds == 0:
            return False
        round_prefix = f"{self.prefix}/round-{checkpoint.completed_rounds}"
        files = _remote_round_files(self.backend, self.prefix, checkpoint.completed_rounds)
        if not _CHECKPOINT_FILES_SET.issubset(files):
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
        if self._published is None:
            pre_manifest_tasks.append(
                lambda: self.backend.upload_json(checkpoint.model_configuration, f"{self.prefix}/model.json")
            )
            if not self._sync_training:
                pre_manifest_tasks.append(
                    lambda: self.backend.upload_json(self.training, f"{self.prefix}/training.json")
                )
        run_batch(pre_manifest_tasks)

    def _is_remote_archived(self, round_number: int) -> bool:
        cached = self._archived_cache.get(round_number)
        if cached is not None:
            return cached
        manifest_key = f"{self.prefix}/round-{round_number}/{MANIFEST_NAME}"
        try:
            raw = self.backend.read_bytes(manifest_key)
        except (OSError, StorageError) as error:
            print(
                f"[storage] skipping prune for round {round_number}: could not read archive flag ({error})",
                file=sys.stderr, flush=True,
            )
            return True
        try:
            manifest = load_json(raw)
            metadata = parse_checkpoint_metadata(Path(f"round-{round_number}"), round_number, manifest)
        except (CheckpointError, ValueError):
            return False
        self._archived_cache[round_number] = metadata.archived
        return metadata.archived

    def _prune_older(self, current_round: int) -> None:
        complete_cache: dict[int, bool] = {}

        def is_complete(index: int) -> bool:
            result = complete_cache.get(index)
            if result is None:
                result = _remote_round_complete(self.backend, self.prefix, index)
                complete_cache[index] = result
            return result

        _prune_rounds(
            _remote_round_numbers(self.backend, self.prefix),
            current_round,
            is_complete=is_complete,
            is_archived=self._is_remote_archived,
            remove=lambda index: self.backend.purge(f"{self.prefix}/round-{index}"),
            archive_every_rounds=self.archive_every_rounds,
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


def restore_remote_checkpoint(
    backend: S3Backend, experiment: str, local_dir: Path, *, purpose: Literal["resume", "eval", "play"] = "resume",
) -> RestoredCheckpoint:
    """Select the newest complete remote round, then download only what the caller needs."""
    if os.path.lexists(local_dir):
        raise CheckpointError(f"Restore destination already exists: {local_dir}")
    prefix = _remote_checkpoint_prefix(experiment)
    rounds = _remote_round_numbers(backend, prefix)
    chosen: int | None = None
    for index in rounds:
        if _remote_round_complete(backend, prefix, index):
            chosen = index
            break
    if chosen is None:
        raise CheckpointError(f"No complete checkpoint in {backend.target(prefix)}")
    local_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".restore-remote-checkpoint-", dir=local_dir.parent))
    try:
        target = round_directory(stage / "checkpoints", chosen)
        target.mkdir(parents=True)
        # The manifest embeds the model configuration. Only resume needs both standalone configs.
        files = _CHECKPOINT_FILES if purpose == "resume" else (WEIGHTS_NAME, MANIFEST_NAME)
        downloads = [(f"{prefix}/round-{chosen}/{name}", target / name) for name in files]
        if purpose == "resume":
            downloads.append((f"{prefix}/model.json", stage / "model.json"))
        if purpose != "play":
            downloads.append((f"{prefix}/training.json", stage / "training.json"))
        backend.download_files(downloads)
        metadata = read_checkpoint_metadata(stage / "checkpoints", chosen)
        os.replace(stage, local_dir)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    _sync_directory(local_dir.parent)
    return RestoredCheckpoint(replace(metadata, directory=round_directory(local_dir / "checkpoints", chosen)), local_dir)

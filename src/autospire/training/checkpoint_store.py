"""Copy published checkpoints between local experiments and single-writer storage."""

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

from autospire.identity import digest_bytes, is_content_id
from autospire.json_types import JSONObject, load_json
from autospire.training.checkpoint import (
    _MANIFEST,
    _OPTIMIZER,
    _WEIGHTS,
    CheckpointError,
    CheckpointMetadata,
    _open_regular,
    _rename_exclusive,
    _round_directory,
    _sync_directory,
    read_checkpoint_metadata,
)

_MARKER = "snapshot.json"
_FORMAT = "autospire-checkpoint-snapshot-v1"
_STORE_OWNER = ".autospire-checkpoint-store-v1-"
_LOCAL_OWNER = ".autospire-checkpoint-lineage-v1-"
_SNAPSHOT_NAME = re.compile(r"snapshot-(0|[1-9][0-9]*)")
_COPY_BLOCK = 1024 * 1024


def _json_bytes(value: JSONObject) -> bytes:
    # The training seed is an unsigned 64-bit integer.
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def _require_distinct_directories(store: Path, experiment: Path) -> None:
    durable, local = store.resolve(), experiment.resolve()
    if durable.is_relative_to(local) or local.is_relative_to(durable):
        raise CheckpointError("The persistent store and local experiment must be separate directories")


def _snapshot_directory(store: Path, completed_rounds: int) -> Path:
    return store / f"snapshot-{completed_rounds}"


@dataclass(frozen=True, slots=True)
class _Owner:
    experiment_id: str
    lineage_id: str

    def marker(self, directory: Path, prefix: str) -> Path:
        return directory / f"{prefix}{self.experiment_id}-{self.lineage_id}"


def _read_owner(marker: Path, prefix: str) -> _Owner:
    experiment_id, _, lineage_id = marker.name.removeprefix(prefix).partition("-")
    if (not is_content_id(experiment_id) or re.fullmatch(r"[0-9a-f]{32}", lineage_id) is None
            or not stat.S_ISREG(marker.lstat().st_mode)):
        raise CheckpointError(f"Unrecognized checkpoint lineage marker: {marker}")
    return _Owner(experiment_id, lineage_id)


def _read_local_owner(experiment: Path) -> _Owner | None:
    markers = list(experiment.glob(f"{_LOCAL_OWNER}*"))
    if len(markers) > 1:
        raise CheckpointError(f"Multiple checkpoint lineage markers in the local experiment: {experiment}")
    return _read_owner(markers[0], _LOCAL_OWNER) if markers else None


def _inspect_store(store: Path) -> tuple[_Owner | None, list[int]]:
    """Recognize a dedicated store before considering any entry for replacement or pruning."""
    try:
        entries = list(store.iterdir())
    except FileNotFoundError:
        return None, []
    if not entries:
        return None, []
    owners = [entry for entry in entries if entry.name.startswith(_STORE_OWNER)]
    if len(owners) != 1:
        raise CheckpointError(f"Unrecognized checkpoint store: {store}")
    owner_marker, = owners
    owner = _read_owner(owner_marker, _STORE_OWNER)
    rounds: list[int] = []
    for entry in entries:
        if entry == owner_marker:
            continue
        match = _SNAPSHOT_NAME.fullmatch(entry.name)
        if match is None or not stat.S_ISDIR(entry.lstat().st_mode):
            raise CheckpointError(f"Unexpected entry in checkpoint store: {entry}")
        completed_rounds = int(match[1])
        checkpoint_directory = _round_directory(entry, completed_rounds)
        for child in entry.iterdir():
            mode = child.lstat().st_mode
            if child == checkpoint_directory and stat.S_ISDIR(mode):
                for payload in child.iterdir():
                    if (payload.name not in {_MANIFEST, _WEIGHTS, _OPTIMIZER}
                            or not stat.S_ISREG(payload.lstat().st_mode)):
                        raise CheckpointError(f"Unexpected entry in checkpoint snapshot: {payload}")
            elif child.name != _MARKER or not stat.S_ISREG(mode):
                raise CheckpointError(f"Unexpected entry in checkpoint snapshot: {child}")
        rounds.append(completed_rounds)
    return owner, sorted(rounds, reverse=True)


def _open_payload(path: Path) -> BinaryIO:
    try:
        return _open_regular(path)
    except OSError as error:
        raise CheckpointError(f"Could not open snapshot file: {path}") from error


def _read_payload(stream: BinaryIO, path: Path, size: int = -1) -> bytes:
    try:
        return stream.read(size)
    except OSError as error:
        raise CheckpointError(f"Could not read snapshot file: {path}") from error


def _check_digest(path: Path, expected: str) -> None:
    with _open_payload(path) as stream:
        try:
            observed = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError as error:
            raise CheckpointError(f"Could not read snapshot file: {path}") from error
    if observed != expected:
        raise CheckpointError(f"Snapshot file does not match its digest: {path}")


def _copy_payload(source: Path, destination: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with _open_payload(source) as incoming, destination.open("xb") as outgoing:
        while block := _read_payload(incoming, source, _COPY_BLOCK):
            outgoing.write(block)
            digest.update(block)
        if digest.hexdigest() != expected:
            raise CheckpointError(f"Snapshot file does not match its digest: {source}")
        outgoing.flush()
        os.fsync(outgoing.fileno())


def _write_durable(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _snapshot_files(metadata: CheckpointMetadata, manifest_digest: str) -> tuple[tuple[str, str], ...]:
    return (
        (_MANIFEST, manifest_digest),
        (_WEIGHTS, metadata.weights_sha256),
        (_OPTIMIZER, metadata.optimizer_sha256),
    )


def _evaluation_records(experiment: Path, metadata: CheckpointMetadata) -> JSONObject:
    round_name = f"round-{metadata.completed_rounds}"
    policy_id = metadata.online_policy_id or metadata.policy_id
    records: JSONObject = {}
    # These are the completed same-round panels reused by online curriculum recovery.
    for path in sorted((experiment / "evaluation").glob(f"{round_name}-*/metrics.json")):
        report = load_json(path.read_bytes())
        if (isinstance(report, dict) and report.get("policy_id") == policy_id
                and report.get("status") == "completed"):
            records[path.relative_to(experiment).as_posix()] = report
    if metadata.online_policy_id is None:
        record = experiment / "evaluation" / f"curriculum-{round_name}.json"
        if record.is_file():
            records[record.relative_to(experiment).as_posix()] = load_json(record.read_bytes())
    return records


def _evaluation_path_matches(name: str, completed_rounds: int) -> bool:
    round_name = f"round-{completed_rounds}"
    return re.fullmatch(
        rf"evaluation/(?:curriculum-{round_name}\.json|{round_name}-[A-Za-z]+(?:-capture-[0-9]+)?/metrics\.json)",
        name,
    ) is not None


@dataclass(frozen=True, slots=True)
class _Snapshot:
    metadata: CheckpointMetadata
    manifest_digest: str
    training: JSONObject
    evaluation: dict[str, JSONObject]


def _read_snapshot(store: Path, completed_rounds: int, owner: _Owner) -> _Snapshot:
    directory = _snapshot_directory(store, completed_rounds)
    path = directory / _MARKER
    with _open_payload(path) as stream:
        data = _read_payload(stream, path)
    try:
        marker = load_json(data)
    except ValueError as error:
        raise CheckpointError(f"Could not read snapshot marker: {path}") from error
    if not isinstance(marker, dict):
        raise CheckpointError(f"Invalid snapshot marker: {path}")
    body = marker.get("snapshot")
    if not isinstance(body, dict) or body.get("format") != _FORMAT:
        raise CheckpointError(f"Invalid snapshot marker: {path}")
    try:
        digest = digest_bytes(_json_bytes(body))
    except ValueError as error:
        raise CheckpointError(f"Invalid snapshot marker: {path}") from error
    if marker.get("sha256") != digest:
        raise CheckpointError(f"Invalid snapshot marker: {path}")
    if body.get("lineage_id") != owner.lineage_id:
        raise CheckpointError(f"Snapshot belongs to another training run: {directory}")
    manifest_digest, training, evaluation = body.get("manifest_sha256"), body.get("training"), body.get("evaluation")
    if (not isinstance(manifest_digest, str) or not is_content_id(manifest_digest)
            or not isinstance(training, dict) or not isinstance(evaluation, dict)):
        raise CheckpointError(f"Invalid snapshot marker: {path}")
    records: dict[str, JSONObject] = {}
    for name, report in evaluation.items():
        if not _evaluation_path_matches(name, completed_rounds) or not isinstance(report, dict):
            raise CheckpointError(f"Invalid evaluation record in snapshot marker: {path}")
        records[name] = report
    metadata = read_checkpoint_metadata(directory, completed_rounds, manifest_sha256=manifest_digest)
    if metadata.experiment_id != owner.experiment_id:
        raise CheckpointError(f"Snapshot belongs to a different experiment: {directory}")
    return _Snapshot(metadata, manifest_digest, training, records)


def _verify_snapshot(store: Path, completed_rounds: int, owner: _Owner) -> CheckpointMetadata:
    metadata = _read_snapshot(store, completed_rounds, owner).metadata
    _check_digest(metadata.directory / _WEIGHTS, metadata.weights_sha256)
    _check_digest(metadata.directory / _OPTIMIZER, metadata.optimizer_sha256)
    return metadata


class CheckpointStore:
    """Publish each locally saved round and retain the last verified predecessor."""

    def __init__(self, store: Path, experiment: Path, training: JSONObject) -> None:
        _require_distinct_directories(store, experiment)
        self.directory = store
        self.experiment = experiment
        self.training = training
        self.latest: CheckpointMetadata | None = None

    def _check_owner(self, experiment_id: str, persistent: _Owner | None) -> _Owner | None:
        local_owner = _read_local_owner(self.experiment)
        if persistent is not None and persistent.experiment_id != experiment_id:
            raise CheckpointError(f"Checkpoint store belongs to a different experiment: {self.directory}")
        if local_owner is not None and local_owner.experiment_id != experiment_id:
            raise CheckpointError(f"Local checkpoint lineage disagrees with the experiment configuration: {self.experiment}")
        if persistent is not None and local_owner != persistent:
            raise CheckpointError(
                f"Checkpoint store belongs to another training run: {self.directory}. Restore it to a new local experiment."
            )
        return local_owner

    def check_local(self, local: CheckpointMetadata | None, experiment_id: str) -> None:
        persistent, rounds = _inspect_store(self.directory)
        self._check_owner(experiment_id, persistent)
        if persistent is None:
            return
        for completed_rounds in rounds:
            try:
                metadata = _verify_snapshot(self.directory, completed_rounds, persistent)
            except CheckpointError:
                continue
            if local is None or metadata.completed_rounds > local.completed_rounds:
                raise CheckpointError(f"Restore the latest complete checkpoint from {self.directory} before training")
            if metadata.completed_rounds == local.completed_rounds and replace(local, directory=metadata.directory) != metadata:
                raise CheckpointError(f"Local checkpoint conflicts with the persistent snapshot: {metadata.directory}")
            self.latest = metadata
            break

    def sync(self, checkpoint: CheckpointMetadata) -> bool:
        assert self.latest is None or self.latest.completed_rounds <= checkpoint.completed_rounds
        experiment_id = checkpoint.experiment_id
        persistent, rounds = _inspect_store(self.directory)
        owner = self._check_owner(experiment_id, persistent)
        if self.latest is not None and self.latest.completed_rounds == checkpoint.completed_rounds:
            return False
        if owner is None:
            if not is_content_id(experiment_id):
                raise CheckpointError("A checkpoint store requires a content-addressed experiment identity")
            owner = _Owner(experiment_id, uuid4().hex)
            _write_durable(owner.marker(self.experiment, _LOCAL_OWNER), b"")
            _sync_directory(self.experiment)
        if persistent is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            _write_durable(owner.marker(self.directory, _STORE_OWNER), b"")
        completed_rounds = checkpoint.completed_rounds
        snapshot = _snapshot_directory(self.directory, completed_rounds)
        destination = _round_directory(snapshot, completed_rounds)
        if completed_rounds in rounds:
            try:
                existing = _verify_snapshot(self.directory, completed_rounds, owner)
            except CheckpointError:
                shutil.rmtree(snapshot)
            else:
                if replace(checkpoint, directory=destination) != existing:
                    raise CheckpointError(f"Local checkpoint conflicts with the persistent snapshot: {destination}")
                self.latest = existing
                return False
        destination.mkdir(parents=True)
        manifest_digest = digest_bytes((checkpoint.directory / _MANIFEST).read_bytes())
        for name, digest in _snapshot_files(checkpoint, manifest_digest):
            _copy_payload(checkpoint.directory / name, destination / name, digest)
            _check_digest(destination / name, digest)
        evaluation = _evaluation_records(self.experiment, checkpoint) if checkpoint.curriculum_state is not None else {}
        body: JSONObject = {
            "format": _FORMAT, "manifest_sha256": manifest_digest, "training": self.training, "evaluation": evaluation,
            "lineage_id": owner.lineage_id,
        }
        marker = _json_bytes({"snapshot": body, "sha256": digest_bytes(_json_bytes(body))})
        # Drive only needs ordinary files. Readers require the final marker and all digests.
        _write_durable(snapshot / _MARKER, marker)
        _check_digest(snapshot / _MARKER, digest_bytes(marker))
        oldest_to_keep = self.latest.completed_rounds if self.latest is not None else checkpoint.completed_rounds
        self.latest = replace(checkpoint, directory=destination)
        for older_round in rounds:
            if older_round < oldest_to_keep:
                shutil.rmtree(_snapshot_directory(self.directory, older_round))
        return True


def restore_checkpoint(store: Path, experiment: Path) -> CheckpointMetadata:
    """Restore the newest verified snapshot into a fresh local experiment."""
    _require_distinct_directories(store, experiment)
    if os.path.lexists(experiment):
        raise CheckpointError(f"Restore destination already exists: {experiment}")
    owner, rounds = _inspect_store(store)
    if owner is None:
        raise CheckpointError(f"No complete checkpoint snapshot in {store}")
    latest_error: CheckpointError | None = None
    for completed_rounds in rounds:
        try:
            snapshot = _read_snapshot(store, completed_rounds, owner)
        except CheckpointError as error:
            latest_error = latest_error or error
            continue
        metadata = snapshot.metadata
        experiment.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".restore-checkpoint-", dir=experiment.parent) as temporary:
            stage = Path(temporary)
            checkpoints = stage / "checkpoints"
            target = _round_directory(checkpoints, completed_rounds)
            target.mkdir(parents=True)
            try:
                for name, digest in _snapshot_files(metadata, snapshot.manifest_digest):
                    _copy_payload(metadata.directory / name, target / name, digest)
            except CheckpointError as error:
                latest_error = latest_error or error
                continue
            _write_durable(stage / "model.json", _json_bytes(metadata.model_configuration))
            _write_durable(stage / "training.json", _json_bytes(snapshot.training))
            _write_durable(owner.marker(stage, _LOCAL_OWNER), b"")
            for name, report in snapshot.evaluation.items():
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                _write_durable(path, _json_bytes(report))
            for root, _, _ in os.walk(stage, topdown=False):
                _sync_directory(Path(root))
            _rename_exclusive(stage, experiment)
            _sync_directory(experiment.parent)
            return replace(metadata, directory=_round_directory(experiment / "checkpoints", completed_rounds))
    detail = f" ({latest_error})" if latest_error is not None else ""
    raise CheckpointError(f"No complete checkpoint snapshot in {store}{detail}")

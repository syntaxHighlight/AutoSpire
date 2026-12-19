"""Unified local and S3-compatible (Cloudflare R2 / AWS S3) storage backend for checkpoints, archives, and dashboard snapshots."""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from autospire.json_types import JSONObject, load_json
from autospire.training.checkpoint import (
    _MANIFEST,
    _OPTIMIZER,
    _WEIGHTS,
    CheckpointError,
    CheckpointMetadata,
    _metadata,
    _round_directory,
    _sync_directory,
    read_checkpoint_metadata,
    verify_checkpoint_progress_update,
)

_S3_BUCKET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,61}[A-Za-z0-9]$")
_ROUND_DIR_RE = re.compile(r"^round-(\d+)$")
_CHECKPOINT_FILES = frozenset((_WEIGHTS, _OPTIMIZER, _MANIFEST))
_DEFAULT_BATCH_WORKERS = 4


def _run_batch(tasks: Sequence[Callable[[], None]], *, max_workers: int = _DEFAULT_BATCH_WORKERS) -> None:
    if not tasks:
        return
    if len(tasks) == 1 or max_workers <= 1:
        for task in tasks:
            task()
        return
    with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
        futures = [pool.submit(task) for task in tasks]
        wait(futures)
        for future in futures:
            future.result()


@dataclass(frozen=True)
class StorageLocation:
    """Parsed --storage specification: either a local filesystem path or an S3 URI (s3://<bucket>[/<prefix>])."""

    kind: str  # "local" | "s3"
    raw: str
    path: Path | None = None
    bucket: str | None = None
    prefix: str = ""

    @property
    def is_remote(self) -> bool:
        return self.kind == "s3"

    def display(self) -> str:
        if self.kind == "s3":
            assert self.bucket is not None
            root = f"s3://{self.bucket}/{self.prefix}" if self.prefix else f"s3://{self.bucket}"
        else:
            assert self.path is not None
            root = str(self.path)
        # Keep a trailing space inside the last path component when this value is reused.
        return f"{root}/" if root[-1].isspace() else root


def parse_storage(value: str | Path | None) -> StorageLocation | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    if raw.startswith("s3://"):
        remainder = raw.removeprefix("s3://")
        bucket, _, prefix = remainder.partition("/")
        prefix = prefix.strip("/")
        if not bucket or not _S3_BUCKET_RE.fullmatch(bucket):
            raise ValueError(f"Invalid S3 storage URI: {raw!r} (expected s3://<bucket>[/<prefix>])")
        return StorageLocation(kind="s3", raw=raw, bucket=bucket, prefix=prefix)
    return StorageLocation(kind="local", raw=raw, path=Path(raw))


def resolve_dashboard_storage(explicit: str | None, storage: StorageLocation | None) -> StorageLocation | None:
    """Resolve the S3 target for live online dashboard publishing independently of checkpoint storage."""
    if explicit is None:
        return storage if (storage is not None and storage.is_remote) else None
    cleaned = explicit.strip()
    if not cleaned:
        raise ValueError("--dashboard-storage requires an S3 URI (e.g. s3://autospire) or 'none'")
    if cleaned.lower() in ("none", "off"):
        return None
    parsed = parse_storage(cleaned)
    if parsed is None or not parsed.is_remote:
        raise ValueError(f"Invalid --dashboard-storage: {explicit!r} (expected s3://<bucket>[/<prefix>] or 'none')")
    return parsed


def dashboard_run_key(experiment: str, run_id: str) -> str:
    """Flat, URL-safe key under dashboard/meta/ and dashboard/runs/."""
    raw = f"{experiment}--{run_id}" if experiment else run_id
    return re.sub(r"[^a-zA-Z0-9._-]", "_", raw)


class StorageError(RuntimeError):
    """Raised when an S3 object-store operation fails."""


def _make_s3_client(*, timeout: float = 600.0) -> Any:
    import boto3
    from botocore.config import Config

    endpoint = (os.environ.get("AUTOSPIRE_S3_ENDPOINT") or "").strip() or None
    access_key = (os.environ.get("AUTOSPIRE_S3_ACCESS_KEY_ID") or "").strip() or None
    secret_key = (os.environ.get("AUTOSPIRE_S3_SECRET_ACCESS_KEY") or "").strip() or None
    region = (os.environ.get("AUTOSPIRE_S3_REGION") or "").strip() or "auto"
    config = Config(
        region_name=region,
        signature_version="s3v4",
        retries={"max_attempts": 5, "mode": "standard"},
        connect_timeout=30,
        read_timeout=timeout,
        max_pool_connections=16,
        s3={"addressing_style": "path"},
        request_checksum_calculation="when_required",
        response_checksum_validation="when_required",
    )
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=config,
    )


def _transfer_config() -> Any:
    from boto3.s3.transfer import TransferConfig

    return TransferConfig(multipart_threshold=64 * 1024 * 1024, max_concurrency=2)


class S3Backend:
    """S3-compatible object-store backend (Cloudflare R2, AWS S3, MinIO) powered by boto3."""

    def __init__(self, location: StorageLocation, *, client: Any = None, timeout: float = 600.0) -> None:
        if not location.is_remote or not location.bucket:
            raise ValueError(f"Expected an S3 storage location, got {location!r}")
        self.location = location
        self.bucket = location.bucket
        self.timeout = timeout
        self._client: Any = client
        self._transfer: Any = None

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = _make_s3_client(timeout=self.timeout)
        return self._client

    @property
    def transfer_config(self) -> Any:
        if self._transfer is None:
            self._transfer = _transfer_config()
        return self._transfer

    def key(self, relpath: str = "") -> str:
        cleaned = relpath.strip("/")
        parts = [p for p in (self.location.prefix, cleaned) if p]
        return "/".join(parts)

    def target(self, relpath: str = "") -> str:
        full_key = self.key(relpath)
        return f"s3://{self.bucket}/{full_key}" if full_key else f"s3://{self.bucket}"

    def list_entries(
        self, relpath: str = "", *, dirs_only: bool = False, files_only: bool = False,
    ) -> list[dict[str, Any]]:
        from botocore.exceptions import BotoCoreError, ClientError

        base = self.key(relpath)
        prefix = f"{base}/" if base else ""
        entries: list[dict[str, Any]] = []
        seen_dirs: set[str] = set()
        seen_files: set[str] = set()
        try:
            paginator = self.client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix, Delimiter="/"):
                if not files_only:
                    for item in page.get("CommonPrefixes", ()):
                        raw_prefix = str(item.get("Prefix", ""))
                        name = raw_prefix.removeprefix(prefix).strip("/")
                        if name and name not in seen_dirs:
                            seen_dirs.add(name)
                            entries.append({"Name": name, "IsDir": True})
                if not dirs_only:
                    for obj in page.get("Contents", ()):
                        raw_key = str(obj.get("Key", ""))
                        if raw_key == prefix:
                            continue
                        name = raw_key.removeprefix(prefix)
                        if name and "/" not in name and name not in seen_files:
                            seen_files.add(name)
                            entries.append({"Name": name, "IsDir": False})
        except (BotoCoreError, ClientError) as error:
            raise StorageError(f"S3 list failed for {self.target(relpath)}: {error}") from error
        return sorted(entries, key=lambda item: (not item["IsDir"], item["Name"]))

    def exists(self, relpath: str) -> bool:
        from botocore.exceptions import BotoCoreError, ClientError

        base = self.key(relpath)
        if not base:
            return True
        try:
            exact = self.client.list_objects_v2(Bucket=self.bucket, Prefix=base, MaxKeys=2)
            for obj in exact.get("Contents", ()):
                found = str(obj.get("Key", ""))
                if found == base or found.startswith(f"{base}/"):
                    return True
            return False
        except (BotoCoreError, ClientError) as error:
            raise StorageError(f"S3 exists check failed for {self.target(relpath)}: {error}") from error

    def upload_file(self, local_path: Path, relpath: str) -> None:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            self.client.upload_file(str(local_path), self.bucket, self.key(relpath), Config=self.transfer_config)
        except (BotoCoreError, ClientError, OSError) as error:
            raise StorageError(f"S3 upload failed for {self.target(relpath)}: {error}") from error

    def upload_bytes(self, data: bytes, relpath: str, *, gzip_compress: bool = False) -> None:
        from botocore.exceptions import BotoCoreError, ClientError

        payload = gzip.compress(data, compresslevel=6) if gzip_compress else data
        content_type = "application/gzip" if gzip_compress else "application/octet-stream"
        if not gzip_compress and relpath.endswith(".json"):
            content_type = "application/json"
        try:
            self.client.put_object(Bucket=self.bucket, Key=self.key(relpath), Body=payload, ContentType=content_type)
        except (BotoCoreError, ClientError) as error:
            raise StorageError(f"S3 put_object failed for {self.target(relpath)}: {error}") from error

    def upload_json(self, value: Any, relpath: str, *, gzip_compress: bool = False) -> None:
        raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.upload_bytes(raw, relpath, gzip_compress=gzip_compress)

    def upload_files(
        self, items: Sequence[tuple[Path, str]], *, max_workers: int = _DEFAULT_BATCH_WORKERS,
    ) -> None:
        _run_batch(
            [lambda lp=local_path, rp=relpath: self.upload_file(lp, rp) for local_path, relpath in items],
            max_workers=max_workers,
        )

    def upload_dir(
        self, local_dir: Path, relpath: str, *, max_workers: int = _DEFAULT_BATCH_WORKERS,
    ) -> None:
        base = relpath.strip("/")
        items: list[tuple[Path, str]] = []
        for path in sorted(local_dir.rglob("*")):
            if path.is_file():
                rel = path.relative_to(local_dir).as_posix()
                dest = f"{base}/{rel}" if base else rel
                items.append((path, dest))
        self.upload_files(items, max_workers=max_workers)

    def download_file(self, relpath: str, local_path: Path) -> None:
        from botocore.exceptions import BotoCoreError, ClientError

        local_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.client.download_file(self.bucket, self.key(relpath), str(local_path), Config=self.transfer_config)
        except (BotoCoreError, ClientError, OSError) as error:
            raise StorageError(f"S3 download failed for {self.target(relpath)}: {error}") from error

    def read_bytes(self, relpath: str) -> bytes:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            with closing(self.client.get_object(Bucket=self.bucket, Key=self.key(relpath))["Body"]) as body:
                return body.read()
        except (BotoCoreError, ClientError, OSError) as error:
            raise StorageError(f"S3 get_object failed for {self.target(relpath)}: {error}") from error

    def download_files(
        self, items: Sequence[tuple[str, Path]], *, max_workers: int = _DEFAULT_BATCH_WORKERS,
    ) -> None:
        _run_batch(
            [lambda rp=relpath, lp=local_path: self.download_file(rp, lp) for relpath, local_path in items],
            max_workers=max_workers,
        )

    def delete_file(self, relpath: str) -> None:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            self.client.delete_object(Bucket=self.bucket, Key=self.key(relpath))
        except (BotoCoreError, ClientError) as error:
            raise StorageError(f"S3 delete failed for {self.target(relpath)}: {error}") from error

    def delete_files(self, relpaths: Sequence[str]) -> None:
        from botocore.exceptions import BotoCoreError, ClientError

        keys: list[str] = []
        seen: set[str] = set()
        for relpath in relpaths:
            full_key = self.key(relpath)
            if full_key and full_key not in seen:
                seen.add(full_key)
                keys.append(full_key)
        if not keys:
            return
        try:
            for start in range(0, len(keys), 1000):
                batch = [{"Key": k} for k in keys[start:start + 1000]]
                self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": batch, "Quiet": True})
        except (BotoCoreError, ClientError) as error:
            raise StorageError(f"S3 batch delete failed for {self.target()}: {error}") from error

    def purge(self, relpath: str) -> None:
        from botocore.exceptions import BotoCoreError, ClientError

        base = self.key(relpath)
        prefix = f"{base}/" if base else ""
        keys: list[str] = []
        try:
            paginator = self.client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.bucket, Prefix=base):
                for obj in page.get("Contents", ()):
                    found = str(obj.get("Key", ""))
                    if not base or found == base or found.startswith(prefix):
                        keys.append(found)
            for start in range(0, len(keys), 1000):
                batch = [{"Key": k} for k in keys[start:start + 1000]]
                self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": batch, "Quiet": True})
        except (BotoCoreError, ClientError) as error:
            raise StorageError(f"S3 purge failed for {self.target(relpath)}: {error}") from error


def _remote_checkpoint_prefix(experiment: str) -> str:
    return f"experiments/{experiment}/checkpoints"


def _remote_round_numbers(backend: S3Backend, prefix: str) -> list[int]:
    rounds: list[int] = []
    for entry in backend.list_entries(prefix, dirs_only=True):
        name = str(entry.get("Name", "")).strip("/")
        match = _ROUND_DIR_RE.fullmatch(name)
        if match:
            rounds.append(int(match.group(1)))
    return sorted(rounds, reverse=True)


def _remote_round_files(backend: S3Backend, prefix: str, round_number: int) -> set[str]:
    return {
        str(entry.get("Name", ""))
        for entry in backend.list_entries(f"{prefix}/round-{round_number}", files_only=True)
    }


def _remote_round_complete(backend: S3Backend, prefix: str, round_number: int) -> bool:
    return _CHECKPOINT_FILES.issubset(_remote_round_files(backend, prefix, round_number))


def remote_experiment_exists(backend: S3Backend, experiment: str) -> bool:
    return backend.exists(_remote_checkpoint_prefix(experiment))


class S3CheckpointStore:
    """Mirror completed round-N/ checkpoints to S3/R2, skipping round-0 startup bursts and throttling periodic syncs."""

    def __init__(
        self,
        backend: S3Backend,
        experiment: str,
        training: JSONObject,
        *,
        restored: CheckpointMetadata | None = None,
        min_interval_seconds: float = 1800.0,
    ) -> None:
        self.backend = backend
        self.experiment = experiment
        self.prefix = _remote_checkpoint_prefix(experiment)
        self.directory = backend.target(self.prefix)
        self.training = training
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._published = restored
        self._last_sync_at: float | None = None

    def sync(self, checkpoint: CheckpointMetadata, *, reason: str = "periodic") -> bool:
        if checkpoint.completed_rounds == 0:
            return False
        if (
            reason == "periodic"
            and self._last_sync_at is not None
            and (time.monotonic() - self._last_sync_at) < self.min_interval_seconds
        ):
            return False
        round_prefix = f"{self.prefix}/round-{checkpoint.completed_rounds}"
        files = _remote_round_files(self.backend, self.prefix, checkpoint.completed_rounds)
        if not _CHECKPOINT_FILES.issubset(files):
            # A stale marker could otherwise expose replacement tensors before their new manifest commits.
            if _MANIFEST in files:
                self.backend.delete_file(f"{round_prefix}/{_MANIFEST}")
            self._upload_round(checkpoint, round_prefix)
        elif self._published is not None and self._published.completed_rounds == checkpoint.completed_rounds:
            verify_checkpoint_progress_update(self._published, checkpoint)
        else:
            # A reopened store may already contain this round, even before its first sync here.
            manifest = load_json(self.backend.read_bytes(f"{round_prefix}/{_MANIFEST}"))
            previous = _metadata(checkpoint.directory, checkpoint.completed_rounds, manifest)
            verify_checkpoint_progress_update(previous, checkpoint)
        self.backend.upload_file(checkpoint.directory / _MANIFEST, f"{round_prefix}/{_MANIFEST}")
        self._published = checkpoint
        self._prune_older(checkpoint.completed_rounds)
        self._last_sync_at = time.monotonic()
        return True

    def _upload_round(self, checkpoint: CheckpointMetadata, round_prefix: str) -> None:
        # Upload tensor files and configuration concurrently first, and checkpoint.json last
        # so interrupted uploads are ignored on restore.
        pre_manifest_tasks: list[Callable[[], None]] = [
            lambda name=name: self.backend.upload_file(checkpoint.directory / name, f"{round_prefix}/{name}")
            for name in (_WEIGHTS, _OPTIMIZER)
        ]
        if self._published is None:
            pre_manifest_tasks.append(
                lambda: self.backend.upload_json(checkpoint.model_configuration, f"{self.prefix}/model.json")
            )
            pre_manifest_tasks.append(
                lambda: self.backend.upload_json(self.training, f"{self.prefix}/training.json")
            )
        _run_batch(pre_manifest_tasks)

    def _prune_older(self, current_round: int) -> None:
        rounds = _remote_round_numbers(self.backend, self.prefix)
        complete: list[int] = []
        for index in rounds:
            if index <= current_round and _remote_round_complete(self.backend, self.prefix, index):
                complete.append(index)
                if len(complete) == 2:
                    break
        if len(complete) < 2:
            return
        keep_from = complete[-1]
        for index in rounds:
            if index < keep_from:
                self.backend.purge(f"{self.prefix}/round-{index}")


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


def restore_remote_checkpoint(backend: S3Backend, experiment: str, local_dir: Path) -> RestoredCheckpoint:
    """Download the newest complete remote round-N/ checkpoint into a fresh local experiment directory."""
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
        target = _round_directory(stage / "checkpoints", chosen)
        target.mkdir(parents=True)
        downloads: list[tuple[str, Path]] = [
            (f"{prefix}/round-{chosen}/{name}", target / name) for name in (_WEIGHTS, _OPTIMIZER, _MANIFEST)
        ]
        for config_name in ("model.json", "training.json"):
            downloads.append((f"{prefix}/{config_name}", stage / config_name))
        backend.download_files(downloads)
        metadata = read_checkpoint_metadata(stage / "checkpoints", chosen)
        os.replace(stage, local_dir)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    _sync_directory(local_dir.parent)
    return RestoredCheckpoint(replace(metadata, directory=_round_directory(local_dir / "checkpoints", chosen)), local_dir)


def archive_run_to_remote(backend: S3Backend, experiment: str, run_id: str, directory: Path) -> None:
    """Compress full events.jsonl and archive run artifacts to S3/R2 in a concurrent batch."""
    archive_prefix = f"experiments/{experiment}/runs/{run_id}"
    events = directory / "events.jsonl"
    tmp_path: Path | None = None
    uploads: list[tuple[Path, str]] = []
    try:
        if events.is_file():
            with tempfile.NamedTemporaryFile(prefix="autospire-events-", suffix=".jsonl.gz", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            with events.open("rb") as src, gzip.open(tmp_path, "wb", compresslevel=6) as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            uploads.append((tmp_path, f"{archive_prefix}/events.jsonl.gz"))
        for filename in ("gpu-summary.json", "version.json"):
            path = directory / filename
            if path.is_file():
                uploads.append((path, f"{archive_prefix}/{filename}"))
        backend.upload_files(uploads)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def publish_benchmark_snapshot(backend: S3Backend, name: str, directory: Path) -> None:
    """Publish a compact dashboard snapshot for an archived benchmark directory."""
    from autospire.training.dashboard import _RunCache

    source = directory / "events.jsonl"
    if not source.is_file():
        source = directory / "benchmark.json"
    if not source.is_file():
        return
    key = dashboard_run_key("bench", name)
    cache = _RunCache(run_id=key, path=source)
    if not cache.refresh():
        return
    now = time.time()
    summary = cache.summary_payload(now)
    summary["name"] = f"bench/{name}"
    summary["path"] = backend.target(f"bench/{name}")
    series = cache.series_payload(max_points=None)
    backend.upload_json(series, f"dashboard/runs/{key}.json.gz", gzip_compress=True)
    backend.upload_json(summary, f"dashboard/meta/{key}.json")


class DashboardPublisher:
    """Non-blocking background publisher that mirrors compact columnar dashboard snapshots to S3/R2."""

    def __init__(
        self,
        backend: S3Backend,
        experiment: str,
        run_id: str,
        directory: Path,
        *,
        display_path: str | None = None,
        min_interval_seconds: float = 120.0,
        debounce_seconds: float = 2.0,
    ) -> None:
        self.backend = backend
        self.experiment = experiment
        self.run_id = run_id
        self.key = dashboard_run_key(experiment, run_id)
        self.directory = directory
        self.display_path = display_path
        self.min_interval = max(0.01, float(min_interval_seconds))
        self.debounce_seconds = max(0.0, float(debounce_seconds))
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop = False
        self._dirty = False
        self._force = False
        self._force_deadline: float | None = None
        self._force_first_at: float | None = None
        self._last_publish: float | None = None
        self._last_published_stamp: tuple[int, int, int, tuple[tuple[str, tuple[int, int, int]], ...]] | None = None
        self._thread: threading.Thread | None = None
        self._cache: Any = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="dashboard-publisher", daemon=True)
        self._thread.start()

    def notify(self, *, force: bool = False) -> None:
        now = time.monotonic()
        with self._lock:
            self._dirty = True
            if force:
                self._force = True
                if self.debounce_seconds > 0.0:
                    if self._force_first_at is None:
                        self._force_first_at = now
                    self._force_deadline = min(
                        now + self.debounce_seconds,
                        self._force_first_at + self.debounce_seconds * 5.0,
                    )
                else:
                    self._force_deadline = now
        self._wakeup.set()

    def close(self) -> None:
        with self._lock:
            self._stop = True
            self._dirty = True
            self._force = True
            self._force_deadline = None
            self._force_first_at = None
        self._wakeup.set()
        if self._thread is not None:
            self._thread.join(timeout=60.0)
            self._thread = None
        else:
            self._publish_once()

    def _loop(self) -> None:
        while True:
            self._wakeup.clear()
            with self._lock:
                stopping = self._stop
                dirty = self._dirty
                force = self._force
                force_deadline = self._force_deadline
            now = time.monotonic()
            should_publish = False
            wait_timeout: float | None = None
            if stopping:
                should_publish = dirty
            elif not dirty:
                wait_timeout = self.min_interval
            elif force:
                if force_deadline is None or now >= force_deadline:
                    should_publish = True
                else:
                    wait_timeout = max(0.01, force_deadline - now)
            else:
                if self._last_publish is None:
                    should_publish = True
                else:
                    remaining = self.min_interval - (now - self._last_publish)
                    if remaining <= 0.0:
                        should_publish = True
                    else:
                        wait_timeout = max(0.01, remaining)

            if not should_publish:
                if stopping:
                    return
                self._wakeup.wait(timeout=wait_timeout)
                continue

            with self._lock:
                self._dirty = False
                self._force = False
                self._force_deadline = None
                self._force_first_at = None
            try:
                self._publish_once()
            except (OSError, StorageError, ValueError) as error:
                print(f"[storage] dashboard snapshot upload failed: {error}", file=sys.stderr, flush=True)
            if stopping:
                return

    def _publish_once(self) -> None:
        from autospire.training.dashboard import _RunCache

        events_path = self.directory / "events.jsonl"
        if not events_path.is_file():
            return
        if self._cache is None:
            self._cache = _RunCache(run_id=self.key, path=events_path)
        if not self._cache.refresh():
            return
        stamp = (
            self._cache.dev,
            self._cache.ino,
            self._cache.offset,
            tuple(sorted(self._cache.archive_stats.items())),
        )
        if stamp == self._last_published_stamp:
            return
        now = time.time()
        summary = self._cache.summary_payload(now)
        summary["name"] = f"{self.experiment}/{self.run_id}"
        summary["experiment"] = self.experiment
        summary["path"] = self.display_path or self.backend.target(f"experiments/{self.experiment}/runs/{self.run_id}")
        series = self._cache.series_payload(max_points=None)
        self.backend.upload_json(series, f"dashboard/runs/{self.key}.json.gz", gzip_compress=True)
        self.backend.upload_json(summary, f"dashboard/meta/{self.key}.json")
        self._last_published_stamp = stamp
        self._last_publish = time.monotonic()


def list_storage(location: StorageLocation, *, backend: S3Backend | None = None) -> dict[str, Any]:
    """List experiments, benchmarks, and dashboard panel entries in local or remote storage."""
    if not location.is_remote:
        assert location.path is not None
        root = location.path
        experiments: list[dict[str, Any]] = []
        benchmarks: list[str] = []
        if root.is_dir():
            for entry in sorted(root.iterdir()):
                if not entry.is_dir():
                    continue
                if entry.name == "bench":
                    benchmarks = sorted(p.name for p in entry.iterdir() if p.is_dir())
                    continue
                if entry.name in ("colab-cache", "dashboard"):
                    continue
                ckpts = entry / "checkpoints"
                rounds: list[int] = []
                if ckpts.is_dir():
                    for sub in ckpts.iterdir():
                        m = _ROUND_DIR_RE.fullmatch(sub.name)
                        if m and sub.is_dir() and (sub / _MANIFEST).is_file():
                            rounds.append(int(m.group(1)))
                experiments.append({"name": entry.name, "latest_round": max(rounds) if rounds else None})
        return {"storage": location.display(), "experiments": experiments, "benchmarks": benchmarks, "panel": []}

    s3 = backend or S3Backend(location)
    experiments = []
    for entry in s3.list_entries("experiments", dirs_only=True):
        exp_name = str(entry.get("Name", "")).strip("/")
        if not exp_name:
            continue
        rounds = _remote_round_numbers(s3, _remote_checkpoint_prefix(exp_name))
        latest = next((r for r in rounds if _remote_round_complete(s3, _remote_checkpoint_prefix(exp_name), r)), None)
        experiments.append({"name": exp_name, "latest_round": latest})
    benchmarks = sorted(
        str(entry.get("Name", "")).strip("/")
        for entry in s3.list_entries("bench", dirs_only=True)
        if str(entry.get("Name", "")).strip("/")
    )
    panel = sorted(
        str(entry.get("Name", "")).removesuffix(".json")
        for entry in s3.list_entries("dashboard/meta", files_only=True)
        if str(entry.get("Name", "")).endswith(".json")
    )
    return {"storage": location.display(), "experiments": experiments, "benchmarks": benchmarks, "panel": panel}


def _panel_files(key: str) -> tuple[str, str, str]:
    return f"dashboard/meta/{key}.json", f"dashboard/runs/{key}.json.gz", f"dashboard/runs/{key}.json"


def remove_panel_entry(location: StorageLocation, key: str, *, backend: S3Backend | None = None) -> None:
    if not location.is_remote:
        raise ValueError("rm-panel is only applicable to remote storage (e.g. s3://autospire)")
    cleaned = key.removesuffix(".json").strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned:
        raise ValueError(f"Invalid panel key: {key!r}")
    s3 = backend or S3Backend(location)
    s3.delete_files(_panel_files(cleaned))


def remove_experiment(location: StorageLocation, experiment: str, *, backend: S3Backend | None = None) -> list[str]:
    cleaned = experiment.strip()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", cleaned) or cleaned in ("bench", "colab-cache", "dashboard"):
        raise ValueError(f"Invalid experiment name: {experiment!r}")
    if not location.is_remote:
        assert location.path is not None
        target = location.path / cleaned
        if target.exists():
            shutil.rmtree(target)
        return [str(target)]
    s3 = backend or S3Backend(location)
    # Experiment names may themselves contain "--". Only the published metadata proves ownership.
    prefix = f"{cleaned}--"
    owned: list[str] = []
    for entry in s3.list_entries("dashboard/meta", files_only=True):
        name = str(entry.get("Name", ""))
        if not (name.startswith(prefix) and name.endswith(".json")):
            continue
        try:
            meta = load_json(s3.read_bytes(f"dashboard/meta/{name}"))
        except ValueError:
            continue
        if isinstance(meta, dict) and meta.get("experiment") == cleaned:
            owned.append(name.removesuffix(".json"))
    s3.purge(f"experiments/{cleaned}")
    s3.delete_files([path for key in owned for path in _panel_files(key)])
    return [s3.target(f"experiments/{cleaned}"), *(f"panel:{key}" for key in owned)]


def remove_benchmark(location: StorageLocation, name: str, *, backend: S3Backend | None = None) -> list[str]:
    cleaned = name.strip()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", cleaned):
        raise ValueError(f"Invalid benchmark name: {name!r}")
    if not location.is_remote:
        assert location.path is not None
        target = location.path / "bench" / cleaned
        if target.exists():
            shutil.rmtree(target)
        return [str(target)]
    s3 = backend or S3Backend(location)
    s3.purge(f"bench/{cleaned}")
    key = dashboard_run_key("bench", cleaned)
    remove_panel_entry(location, key, backend=s3)
    return [s3.target(f"bench/{cleaned}"), f"panel:{key}"]

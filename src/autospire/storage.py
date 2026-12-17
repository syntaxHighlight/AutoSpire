"""Unified local and rclone (R2 / S3 / remote) storage backend for checkpoints, archives, and dashboard snapshots."""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from autospire.json_types import JSONObject
from autospire.training.checkpoint import (
    _MANIFEST,
    _OPTIMIZER,
    _WEIGHTS,
    CheckpointError,
    CheckpointMetadata,
    _round_directory,
    _sync_directory,
    read_checkpoint_metadata,
)

_REMOTE_SPEC_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_.-]{1,}):(.*)$")
_ROUND_DIR_RE = re.compile(r"^round-(\d+)$")


@dataclass(frozen=True)
class StorageLocation:
    """Parsed --storage specification: either a local filesystem path or an rclone remote prefix."""

    kind: str  # "local" | "rclone"
    raw: str
    path: Path | None = None
    remote: str | None = None
    prefix: str = ""

    @property
    def is_remote(self) -> bool:
        return self.kind == "rclone"

    def display(self) -> str:
        if self.kind == "rclone":
            assert self.remote is not None
            return f"{self.remote}:{self.prefix}" if self.prefix else f"{self.remote}:"
        assert self.path is not None
        return str(self.path)


def parse_storage(value: str | Path | None) -> StorageLocation | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    if raw.startswith("rclone:"):
        match = _REMOTE_SPEC_RE.fullmatch(raw.removeprefix("rclone:"))
        if not match:
            raise ValueError(f"Invalid rclone storage target: {raw!r} (expected rclone:<remote>:<path>)")
        remote, prefix = match.group(1), match.group(2).strip("/")
        return StorageLocation(kind="rclone", raw=raw, remote=remote, prefix=prefix)
    # Match bare <remote>:<path> when remote name has >=2 chars (avoids Windows drive letters like C:\foo).
    if not raw.startswith(("/", ".", "~")):
        match = _REMOTE_SPEC_RE.fullmatch(raw)
        if match:
            remote, prefix = match.group(1), match.group(2).strip("/")
            return StorageLocation(kind="rclone", raw=raw, remote=remote, prefix=prefix)
    return StorageLocation(kind="local", raw=raw, path=Path(raw))


def dashboard_run_key(experiment: str, run_id: str) -> str:
    """Flat, URL-safe key under dashboard/meta/ and dashboard/runs/."""
    raw = f"{experiment}--{run_id}" if experiment else run_id
    return re.sub(r"[^a-zA-Z0-9._-]", "_", raw)


class RcloneError(RuntimeError):
    """Raised when an rclone command fails."""


class RcloneBackend:
    """Thin wrapper around the `rclone` CLI for object-store persistence (e.g. Cloudflare R2)."""

    def __init__(self, location: StorageLocation, *, executable: str = "rclone", timeout: float = 600.0) -> None:
        if not location.is_remote or not location.remote:
            raise ValueError(f"Expected an rclone storage location, got {location!r}")
        self.location = location
        self.executable = executable
        self.timeout = timeout

    def target(self, relpath: str = "") -> str:
        cleaned = relpath.strip("/")
        parts = [p for p in (self.location.prefix, cleaned) if p]
        return f"{self.location.remote}:{'/'.join(parts)}"

    def _run(self, args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        if shutil.which(self.executable) is None:
            raise RcloneError(f"'{self.executable}' not found in PATH. Install rclone to use remote storage.")
        env = {**os.environ}
        env.setdefault("RCLONE_S3_NO_CHECK_BUCKET", "true")
        result = subprocess.run(
            [self.executable, *args],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
        if check and result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise RcloneError(f"rclone {' '.join(args[:2])} failed ({result.returncode}): {detail}")
        return result

    def lsjson(
        self, relpath: str = "", *, dirs_only: bool = False, files_only: bool = False, recursive: bool = False,
    ) -> list[dict[str, Any]]:
        args = ["lsjson", "--no-modtime", "--no-mimetype"]
        if dirs_only:
            args.append("--dirs-only")
        if files_only:
            args.append("--files-only")
        if recursive:
            args.append("--recursive")
        args.append(self.target(relpath))
        result = self._run(args, check=False)
        if result.returncode != 0:
            lowered = result.stderr.lower()
            if "directory not found" in lowered or "not found" in lowered or result.returncode == 3:
                return []
            raise RcloneError(f"rclone lsjson failed ({result.returncode}): {result.stderr.strip()}")
        text = result.stdout.strip()
        return json.loads(text) if text else []

    def exists(self, relpath: str) -> bool:
        return bool(self.lsjson(relpath))

    def upload_file(self, local_path: Path, relpath: str) -> None:
        self._run(["copyto", "--no-check-dest", str(local_path), self.target(relpath)])

    def upload_bytes(self, data: bytes, relpath: str, *, gzip_compress: bool = False) -> None:
        payload = gzip.compress(data, compresslevel=6) if gzip_compress else data
        with tempfile.NamedTemporaryFile(prefix="autospire-upload-", delete=False) as tmp:
            tmp.write(payload)
            tmp_path = Path(tmp.name)
        try:
            self.upload_file(tmp_path, relpath)
        finally:
            tmp_path.unlink(missing_ok=True)

    def upload_json(self, value: Any, relpath: str, *, gzip_compress: bool = False) -> None:
        raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.upload_bytes(raw, relpath, gzip_compress=gzip_compress)

    def upload_dir(self, local_dir: Path, relpath: str) -> None:
        self._run(["copy", str(local_dir), self.target(relpath)])

    def download_file(self, relpath: str, local_path: Path) -> None:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self._run(["copyto", self.target(relpath), str(local_path)])

    def download_dir(self, relpath: str, local_dir: Path) -> None:
        local_dir.mkdir(parents=True, exist_ok=True)
        self._run(["copy", self.target(relpath), str(local_dir)])

    def delete_file(self, relpath: str) -> None:
        result = self._run(["deletefile", self.target(relpath)], check=False)
        if result.returncode != 0:
            lowered = result.stderr.lower()
            if "not found" not in lowered and result.returncode != 3:
                raise RcloneError(f"rclone deletefile failed ({result.returncode}): {result.stderr.strip()}")

    def purge(self, relpath: str) -> None:
        result = self._run(["purge", self.target(relpath)], check=False)
        if result.returncode != 0:
            lowered = result.stderr.lower()
            if "not found" not in lowered and result.returncode != 3:
                raise RcloneError(f"rclone purge failed ({result.returncode}): {result.stderr.strip()}")


def _remote_checkpoint_prefix(experiment: str) -> str:
    return f"experiments/{experiment}/checkpoints"


def _remote_round_numbers(backend: RcloneBackend, prefix: str) -> list[int]:
    rounds: list[int] = []
    for entry in backend.lsjson(prefix, dirs_only=True):
        name = str(entry.get("Name", "")).strip("/")
        match = _ROUND_DIR_RE.fullmatch(name)
        if match:
            rounds.append(int(match.group(1)))
    return sorted(rounds, reverse=True)


def _remote_round_complete(backend: RcloneBackend, prefix: str, round_number: int) -> bool:
    files = {
        str(entry.get("Name", ""))
        for entry in backend.lsjson(f"{prefix}/round-{round_number}", files_only=True)
    }
    return all(name in files for name in (_WEIGHTS, _OPTIMIZER, _MANIFEST))


def remote_experiment_exists(backend: RcloneBackend, experiment: str) -> bool:
    return backend.exists(_remote_checkpoint_prefix(experiment))


class RcloneCheckpointStore:
    """Mirror completed round-N/ checkpoints to an rclone remote and retain the last two complete copies."""

    def __init__(self, backend: RcloneBackend, experiment: str, training: JSONObject) -> None:
        self.backend = backend
        self.experiment = experiment
        self.prefix = _remote_checkpoint_prefix(experiment)
        self.directory = backend.target(self.prefix)
        self.training = training
        self._config_uploaded = False

    def sync(self, checkpoint: CheckpointMetadata) -> bool:
        round_prefix = f"{self.prefix}/round-{checkpoint.completed_rounds}"
        # Upload large tensor files first, configuration next, and checkpoint.json last
        # so interrupted uploads are ignored on restore.
        for name in (_WEIGHTS, _OPTIMIZER):
            self.backend.upload_file(checkpoint.directory / name, f"{round_prefix}/{name}")
        if not self._config_uploaded:
            self.backend.upload_json(checkpoint.model_configuration, f"{self.prefix}/model.json")
            self.backend.upload_json(self.training, f"{self.prefix}/training.json")
            self._config_uploaded = True
        self.backend.upload_file(checkpoint.directory / _MANIFEST, f"{round_prefix}/{_MANIFEST}")
        self._prune_older(checkpoint.completed_rounds)
        return True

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


def restore_remote_checkpoint(backend: RcloneBackend, experiment: str, local_dir: Path) -> CheckpointMetadata:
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
        for name in (_WEIGHTS, _OPTIMIZER, _MANIFEST):
            backend.download_file(f"{prefix}/round-{chosen}/{name}", target / name)
        root_files = {str(entry.get("Name", "")) for entry in backend.lsjson(prefix, files_only=True)}
        for config_name in ("model.json", "training.json"):
            if config_name in root_files:
                backend.download_file(f"{prefix}/{config_name}", stage / config_name)
        metadata = read_checkpoint_metadata(stage / "checkpoints", chosen)
        os.replace(stage, local_dir)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    _sync_directory(local_dir.parent)
    return replace(metadata, directory=_round_directory(local_dir / "checkpoints", chosen))


def archive_run_to_remote(backend: RcloneBackend, experiment: str, run_id: str, directory: Path) -> None:
    """Compress full events.jsonl and archive run artifacts to R2."""
    archive_prefix = f"experiments/{experiment}/runs/{run_id}"
    events = directory / "events.jsonl"
    if events.is_file():
        with tempfile.NamedTemporaryFile(prefix="autospire-events-", suffix=".jsonl.gz", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            with events.open("rb") as src, gzip.open(tmp_path, "wb", compresslevel=6) as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            backend.upload_file(tmp_path, f"{archive_prefix}/events.jsonl.gz")
        finally:
            tmp_path.unlink(missing_ok=True)
    for filename in ("gpu-summary.json", "version.json"):
        path = directory / filename
        if path.is_file():
            backend.upload_file(path, f"{archive_prefix}/{filename}")


def publish_benchmark_snapshot(backend: RcloneBackend, name: str, directory: Path) -> None:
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
    backend.upload_json(summary, f"dashboard/meta/{key}.json")
    backend.upload_json(series, f"dashboard/runs/{key}.json.gz", gzip_compress=True)


class DashboardPublisher:
    """Non-blocking background publisher that mirrors compact columnar dashboard snapshots to R2."""

    def __init__(
        self,
        backend: RcloneBackend,
        experiment: str,
        run_id: str,
        directory: Path,
        *,
        min_interval_seconds: float = 30.0,
    ) -> None:
        self.backend = backend
        self.experiment = experiment
        self.run_id = run_id
        self.key = dashboard_run_key(experiment, run_id)
        self.directory = directory
        self.min_interval = max(1.0, float(min_interval_seconds))
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop = False
        self._dirty = False
        self._force = False
        self._last_publish = 0.0
        self._thread: threading.Thread | None = None
        self._cache: Any = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="dashboard-publisher", daemon=True)
        self._thread.start()

    def notify(self, *, force: bool = False) -> None:
        with self._lock:
            self._dirty = True
            if force:
                self._force = True
        self._wakeup.set()

    def close(self) -> None:
        with self._lock:
            self._stop = True
            self._dirty = True
            self._force = True
        self._wakeup.set()
        if self._thread is not None:
            self._thread.join(timeout=60.0)
            self._thread = None
        else:
            self._publish_once()

    def _loop(self) -> None:
        while True:
            self._wakeup.wait(timeout=self.min_interval)
            self._wakeup.clear()
            with self._lock:
                stopping = self._stop
                dirty = self._dirty
                force = self._force
            if not dirty and not stopping:
                continue
            elapsed = time.monotonic() - self._last_publish
            if not force and not stopping and elapsed < self.min_interval:
                continue
            with self._lock:
                self._dirty = False
                self._force = False
            try:
                self._publish_once()
            except (OSError, RcloneError, ValueError, subprocess.TimeoutExpired) as error:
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
        now = time.time()
        summary = self._cache.summary_payload(now)
        summary["name"] = f"{self.experiment}/{self.run_id}"
        summary["experiment"] = self.experiment
        summary["path"] = self.backend.target(f"experiments/{self.experiment}/runs/{self.run_id}")
        series = self._cache.series_payload(max_points=None)
        self.backend.upload_json(series, f"dashboard/runs/{self.key}.json.gz", gzip_compress=True)
        self.backend.upload_json(summary, f"dashboard/meta/{self.key}.json")
        self._last_publish = time.monotonic()


def list_storage(location: StorageLocation) -> dict[str, Any]:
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

    backend = RcloneBackend(location)
    experiments = []
    for entry in backend.lsjson("experiments", dirs_only=True):
        exp_name = str(entry.get("Name", "")).strip("/")
        if not exp_name:
            continue
        rounds = _remote_round_numbers(backend, _remote_checkpoint_prefix(exp_name))
        latest = next((r for r in rounds if _remote_round_complete(backend, _remote_checkpoint_prefix(exp_name), r)), None)
        experiments.append({"name": exp_name, "latest_round": latest})
    benchmarks = sorted(
        str(entry.get("Name", "")).strip("/")
        for entry in backend.lsjson("bench", dirs_only=True)
        if str(entry.get("Name", "")).strip("/")
    )
    panel = sorted(
        str(entry.get("Name", "")).removesuffix(".json")
        for entry in backend.lsjson("dashboard/meta", files_only=True)
        if str(entry.get("Name", "")).endswith(".json")
    )
    return {"storage": location.display(), "experiments": experiments, "benchmarks": benchmarks, "panel": panel}


def remove_panel_entry(location: StorageLocation, key: str) -> None:
    if not location.is_remote:
        raise ValueError("rm-panel is only applicable to remote storage (e.g. r2:autospire)")
    cleaned = key.removesuffix(".json").strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned:
        raise ValueError(f"Invalid panel key: {key!r}")
    backend = RcloneBackend(location)
    backend.delete_file(f"dashboard/meta/{cleaned}.json")
    backend.delete_file(f"dashboard/runs/{cleaned}.json.gz")
    backend.delete_file(f"dashboard/runs/{cleaned}.json")


def remove_experiment(location: StorageLocation, experiment: str) -> list[str]:
    cleaned = experiment.strip()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", cleaned) or cleaned in ("bench", "colab-cache", "dashboard"):
        raise ValueError(f"Invalid experiment name: {experiment!r}")
    if not location.is_remote:
        assert location.path is not None
        target = location.path / cleaned
        if target.exists():
            shutil.rmtree(target)
        return [str(target)]
    backend = RcloneBackend(location)
    removed = [backend.target(f"experiments/{cleaned}")]
    backend.purge(f"experiments/{cleaned}")
    prefix = f"{cleaned}--"
    for entry in backend.lsjson("dashboard/meta", files_only=True):
        name = str(entry.get("Name", ""))
        if name.startswith(prefix) and name.endswith(".json"):
            key = name.removesuffix(".json")
            remove_panel_entry(location, key)
            removed.append(f"panel:{key}")
    return removed


def remove_benchmark(location: StorageLocation, name: str) -> list[str]:
    cleaned = name.strip()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", cleaned):
        raise ValueError(f"Invalid benchmark name: {name!r}")
    if not location.is_remote:
        assert location.path is not None
        target = location.path / "bench" / cleaned
        if target.exists():
            shutil.rmtree(target)
        return [str(target)]
    backend = RcloneBackend(location)
    backend.purge(f"bench/{cleaned}")
    key = dashboard_run_key("bench", cleaned)
    remove_panel_entry(location, key)
    return [backend.target(f"bench/{cleaned}"), f"panel:{key}"]

"""Lightweight local and S3-compatible (Cloudflare R2 / AWS S3) object storage primitives."""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import shutil
import tempfile
import time
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_S3_BUCKET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,61}[A-Za-z0-9]$")
_SAFE_RUN_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
_ROUND_DIR_RE = re.compile(r"^round-(\d+)$")
_CHECKPOINT_MANIFEST = "checkpoint.json"
_CHECKPOINT_FILES_SET = frozenset({"model.pt", "optimizer.pt", _CHECKPOINT_MANIFEST})
_RUN_STATUS_FILE = "status.json"
_RUN_EVENTS_FILE = "events.jsonl.gz"
_RUN_EVENT_MARKERS = (
    b'"rloo_started"',
    b'"rloo_round_committed"',
    b'"rloo_completed"',
    b'"rloo_stopping"',
    b'"rloo_checkpoint_saved"',
    b'"rloo_checkpoint_archive_incomplete"',
)
_DEFAULT_BATCH_WORKERS = 4


def _s3_sdk_errors() -> tuple[type[Exception], ...]:
    from boto3.exceptions import Boto3Error
    from botocore.exceptions import BotoCoreError, ClientError
    from s3transfer.exceptions import (
        FatalError,
        RetriesExceededError,
        S3CopyFailedError,
        S3DownloadFailedError,
        S3UploadFailedError,
        S3ValidationError,
        TransferNotDoneError,
    )

    return (
        Boto3Error,
        BotoCoreError,
        ClientError,
        S3UploadFailedError,
        S3DownloadFailedError,
        S3CopyFailedError,
        RetriesExceededError,
        TransferNotDoneError,
        FatalError,
        S3ValidationError,
    )


def run_batch(tasks: Sequence[Callable[[], None]], *, max_workers: int = _DEFAULT_BATCH_WORKERS) -> None:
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


_BENCH_PANEL_PREFIX = "bench--"
_EXP_PANEL_ESCAPE_PREFIX = "exp--"


def _sanitize_panel_segment(raw: str) -> str:
    sanitized = re.sub(r"[^a-zA-Z0-9._-]", "_", raw)
    while ".." in sanitized:
        sanitized = sanitized.replace("..", "_")
    if not sanitized or not sanitized[0].isalnum():
        sanitized = f"r{sanitized}"
    return sanitized


def dashboard_run_key(experiment: str, run_id: str = "") -> str:
    """Flat, URL-safe key under dashboard/meta/ and dashboard/runs/.

    Benchmarks live in the ``bench--`` namespace while non-benchmark keys
    whose sanitized form starts with ``bench--`` or ``exp--`` are prefixed
    with ``exp--`` so training experiments and benchmarks never collide.
    """
    if experiment == "bench" and run_id:
        return f"{_BENCH_PANEL_PREFIX}{_sanitize_panel_segment(run_id)}"
    if experiment and run_id:
        raw = f"{experiment}--{run_id}"
    else:
        raw = experiment or run_id
    sanitized = _sanitize_panel_segment(raw)
    if sanitized.startswith((_BENCH_PANEL_PREFIX, _EXP_PANEL_ESCAPE_PREFIX)):
        return f"{_EXP_PANEL_ESCAPE_PREFIX}{sanitized}"
    return sanitized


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

    def list_prefixes(self, relpath: str = "") -> list[str]:
        sdk_errors = _s3_sdk_errors()

        base = self.key(relpath)
        prefix = f"{base}/" if base else ""
        names: set[str] = set()
        try:
            paginator = self.client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix, Delimiter="/"):
                for item in page.get("CommonPrefixes", ()):
                    name = str(item.get("Prefix", "")).removeprefix(prefix).strip("/")
                    if name:
                        names.add(name)
        except sdk_errors as error:
            raise StorageError(f"S3 list failed for {self.target(relpath)}: {error}") from error
        return sorted(names)

    def list_files(self, relpath: str = "") -> list[str]:
        sdk_errors = _s3_sdk_errors()

        base = self.key(relpath)
        prefix = f"{base}/" if base else ""
        names: set[str] = set()
        try:
            paginator = self.client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix, Delimiter="/"):
                for obj in page.get("Contents", ()):
                    raw_key = str(obj.get("Key", ""))
                    if raw_key == prefix:
                        continue
                    name = raw_key.removeprefix(prefix)
                    if name and "/" not in name:
                        names.add(name)
        except sdk_errors as error:
            raise StorageError(f"S3 list failed for {self.target(relpath)}: {error}") from error
        return sorted(names)

    def exists(self, relpath: str) -> bool:
        from botocore.exceptions import ClientError

        sdk_errors = _s3_sdk_errors()

        base = self.key(relpath)
        if not base:
            return True
        try:
            self.client.head_object(Bucket=self.bucket, Key=base)
            return True
        except ClientError as error:
            code = str(error.response.get("Error", {}).get("Code", ""))
            status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if code not in ("404", "NoSuchKey", "NotFound") and status != 404:
                raise StorageError(f"S3 exists check failed for {self.target(relpath)}: {error}") from error
        except sdk_errors as error:
            raise StorageError(f"S3 exists check failed for {self.target(relpath)}: {error}") from error
        try:
            listed = self.client.list_objects_v2(Bucket=self.bucket, Prefix=f"{base}/", MaxKeys=1)
            return bool(listed.get("Contents"))
        except sdk_errors as error:
            raise StorageError(f"S3 exists check failed for {self.target(relpath)}: {error}") from error

    def prefix_exists(self, relpath: str) -> bool:
        sdk_errors = _s3_sdk_errors()

        base = self.key(relpath)
        if not base:
            return True
        try:
            listed = self.client.list_objects_v2(Bucket=self.bucket, Prefix=f"{base}/", MaxKeys=1)
            return bool(listed.get("Contents"))
        except sdk_errors as error:
            raise StorageError(f"S3 prefix check failed for {self.target(relpath)}: {error}") from error

    def upload_file(self, local_path: Path, relpath: str) -> None:
        sdk_errors = _s3_sdk_errors()

        try:
            self.client.upload_file(str(local_path), self.bucket, self.key(relpath), Config=self.transfer_config)
        except (*sdk_errors, OSError) as error:
            raise StorageError(f"S3 upload failed for {self.target(relpath)}: {error}") from error

    def upload_bytes(self, data: bytes, relpath: str, *, gzip_compress: bool = False) -> None:
        sdk_errors = _s3_sdk_errors()

        payload = gzip.compress(data, compresslevel=6) if gzip_compress else data
        content_type = "application/gzip" if gzip_compress else "application/octet-stream"
        if not gzip_compress and relpath.endswith(".json"):
            content_type = "application/json"
        try:
            self.client.put_object(Bucket=self.bucket, Key=self.key(relpath), Body=payload, ContentType=content_type)
        except sdk_errors as error:
            raise StorageError(f"S3 put_object failed for {self.target(relpath)}: {error}") from error

    def upload_json(self, value: Any, relpath: str, *, gzip_compress: bool = False) -> None:
        raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.upload_bytes(raw, relpath, gzip_compress=gzip_compress)

    def upload_files(
        self, items: Sequence[tuple[Path, str]], *, max_workers: int = _DEFAULT_BATCH_WORKERS,
    ) -> None:
        run_batch(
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
        sdk_errors = _s3_sdk_errors()

        local_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.client.download_file(self.bucket, self.key(relpath), str(local_path), Config=self.transfer_config)
        except (*sdk_errors, OSError) as error:
            raise StorageError(f"S3 download failed for {self.target(relpath)}: {error}") from error

    def read_bytes(self, relpath: str) -> bytes:
        sdk_errors = _s3_sdk_errors()

        try:
            with closing(self.client.get_object(Bucket=self.bucket, Key=self.key(relpath))["Body"]) as body:
                return body.read()
        except (*sdk_errors, OSError) as error:
            raise StorageError(f"S3 get_object failed for {self.target(relpath)}: {error}") from error

    def read_bytes_optional(self, relpath: str) -> bytes | None:
        from botocore.exceptions import ClientError

        sdk_errors = _s3_sdk_errors()

        try:
            with closing(self.client.get_object(Bucket=self.bucket, Key=self.key(relpath))["Body"]) as body:
                return body.read()
        except ClientError as error:
            code = str(error.response.get("Error", {}).get("Code", ""))
            status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if code in ("404", "NoSuchKey", "NotFound") or status == 404:
                return None
            raise StorageError(f"S3 get_object failed for {self.target(relpath)}: {error}") from error
        except (*sdk_errors, OSError) as error:
            raise StorageError(f"S3 get_object failed for {self.target(relpath)}: {error}") from error

    def download_files(
        self, items: Sequence[tuple[str, Path]], *, max_workers: int = _DEFAULT_BATCH_WORKERS,
    ) -> None:
        run_batch(
            [lambda rp=relpath, lp=local_path: self.download_file(rp, lp) for relpath, local_path in items],
            max_workers=max_workers,
        )

    def delete_file(self, relpath: str) -> None:
        sdk_errors = _s3_sdk_errors()

        try:
            self.client.delete_object(Bucket=self.bucket, Key=self.key(relpath))
        except sdk_errors as error:
            raise StorageError(f"S3 delete failed for {self.target(relpath)}: {error}") from error

    def _delete_keys(self, keys: Sequence[str], *, operation: str, target: str) -> None:
        sdk_errors = _s3_sdk_errors()

        if not keys:
            return
        failed: list[str] = []
        try:
            for start in range(0, len(keys), 1000):
                batch = [{"Key": k} for k in keys[start:start + 1000]]
                response = self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": batch, "Quiet": True})
                if isinstance(response, dict):
                    for err in response.get("Errors") or ():
                        if isinstance(err, dict):
                            key = str(err.get("Key", "<unknown>"))
                            code = str(err.get("Code", ""))
                            msg = str(err.get("Message", ""))
                            detail = ": ".join(part for part in (code, msg) if part)
                            failed.append(f"{key} ({detail})" if detail else key)
                        else:
                            failed.append(str(err))
        except sdk_errors as error:
            raise StorageError(f"{operation} failed for {target}: {error}") from error
        if failed:
            sample = ", ".join(failed[:10])
            suffix = f" (+{len(failed) - 10} more)" if len(failed) > 10 else ""
            raise StorageError(f"{operation} reported {len(failed)} error(s) for {target}: {sample}{suffix}")

    def delete_files(self, relpaths: Sequence[str]) -> None:
        keys: list[str] = []
        seen: set[str] = set()
        for relpath in relpaths:
            full_key = self.key(relpath)
            if full_key and full_key not in seen:
                seen.add(full_key)
                keys.append(full_key)
        self._delete_keys(keys, operation="S3 batch delete", target=self.target())

    def purge(self, relpath: str) -> None:
        sdk_errors = _s3_sdk_errors()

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
        except sdk_errors as error:
            raise StorageError(f"S3 purge failed for {self.target(relpath)}: {error}") from error
        self._delete_keys(keys, operation="S3 purge", target=self.target(relpath))


def _summarize_run_events(lines: Iterable[bytes]) -> dict[str, Any]:
    started_round: int | None = None
    target_rounds: int | None = None
    latest_round: int | None = None
    policy_id: str | None = None
    run_id: str | None = None
    explicit_completed = False
    interrupted = False
    error_event = False
    for line in lines:
        if not any(marker in line for marker in _RUN_EVENT_MARKERS):
            continue
        try:
            event = json.loads(line)
        except (UnicodeDecodeError, ValueError):
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "rloo_started":
            raw_completed = event.get("completed_rounds")
            if type(raw_completed) is int and raw_completed >= 0:
                started_round = raw_completed
                latest_round = raw_completed if latest_round is None else max(latest_round, raw_completed)
            raw_rounds = event.get("rounds")
            if type(raw_rounds) is int and raw_rounds > 0:
                target_rounds = raw_rounds
            raw_pid = event.get("policy_id")
            if isinstance(raw_pid, str) and raw_pid:
                policy_id = raw_pid
            raw_rid = event.get("run_id")
            if isinstance(raw_rid, str) and raw_rid:
                run_id = raw_rid
        elif kind == "rloo_round_committed":
            raw_round = event.get("round")
            if type(raw_round) is int and raw_round >= 0:
                latest_round = raw_round if latest_round is None else max(latest_round, raw_round)
            raw_pid = event.get("policy_id")
            if isinstance(raw_pid, str) and raw_pid:
                policy_id = raw_pid
        elif kind == "rloo_completed":
            explicit_completed = True
            raw_round = event.get("round")
            if type(raw_round) is int and raw_round >= 0:
                latest_round = raw_round if latest_round is None else max(latest_round, raw_round)
            raw_target = event.get("target_rounds")
            if type(raw_target) is int and raw_target > 0:
                target_rounds = raw_target
            raw_pid = event.get("policy_id")
            if isinstance(raw_pid, str) and raw_pid:
                policy_id = raw_pid
            raw_rid = event.get("run_id")
            if isinstance(raw_rid, str) and raw_rid:
                run_id = raw_rid
        elif kind == "rloo_stopping":
            interrupted = True
        elif kind == "rloo_checkpoint_saved":
            reason = event.get("reason")
            raw_round = event.get("round")
            if type(raw_round) is int and raw_round >= 0:
                latest_round = raw_round if latest_round is None else max(latest_round, raw_round)
            raw_pid = event.get("policy_id")
            if isinstance(raw_pid, str) and raw_pid:
                policy_id = raw_pid
            if reason == "interrupt":
                interrupted = True
            elif reason == "evaluation_error":
                error_event = True
        elif kind == "rloo_checkpoint_archive_incomplete":
            error_event = True
    completed = explicit_completed and not interrupted and not error_event
    return {
        "run_id": run_id,
        "completed": completed,
        "explicit_completed": explicit_completed,
        "interrupted": interrupted,
        "error": error_event,
        "started_round": started_round,
        "latest_round": latest_round,
        "target_rounds": target_rounds,
        "policy_id": policy_id,
    }


def archive_run_to_remote(backend: S3Backend, experiment: str, run_id: str, directory: Path) -> None:
    """Compress full events.jsonl and archive run artifacts + completion status to S3/R2."""
    archive_prefix = f"experiments/{experiment}/runs/{run_id}"
    events = directory / "events.jsonl"
    tmp_path: Path | None = None
    uploads: list[tuple[Path, str]] = []
    status_payload: dict[str, Any] | None = None
    try:
        if events.is_file():
            with tempfile.NamedTemporaryFile(prefix="autospire-events-", suffix=".jsonl.gz", delete=False) as tmp:
                tmp_path = Path(tmp.name)

            def _compress_and_iter(src_stream: Any, dst_stream: Any) -> Iterator[bytes]:
                for line in src_stream:
                    dst_stream.write(line)
                    yield line

            with events.open("rb") as src, gzip.open(tmp_path, "wb", compresslevel=6) as dst:
                summary = _summarize_run_events(_compress_and_iter(src, dst))
            status_payload = {
                "schema_version": 1,
                "experiment": experiment,
                "run_id": run_id,
                "completed": bool(summary["completed"]),
                "explicit_completed": bool(summary["explicit_completed"]),
                "interrupted": bool(summary["interrupted"]),
                "error": bool(summary["error"]),
                "started_round": summary["started_round"],
                "latest_round": summary["latest_round"],
                "target_rounds": summary["target_rounds"],
                "policy_id": summary["policy_id"],
                "archived_at": time.time(),
            }
            uploads.append((tmp_path, f"{archive_prefix}/{_RUN_EVENTS_FILE}"))
        for filename in ("gpu-summary.json", "version.json"):
            path = directory / filename
            if path.is_file():
                uploads.append((path, f"{archive_prefix}/{filename}"))
        backend.upload_files(uploads)
        if status_payload is not None:
            backend.upload_json(status_payload, f"{archive_prefix}/{_RUN_STATUS_FILE}")
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _latest_complete_checkpoint_round(round_files: Mapping[int, set[str]]) -> int | None:
    complete = [r for r, files in round_files.items() if _CHECKPOINT_FILES_SET.issubset(files)]
    return max(complete) if complete else None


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
                round_files: dict[int, set[str]] = {}
                if ckpts.is_dir():
                    for sub in ckpts.iterdir():
                        m = _ROUND_DIR_RE.fullmatch(sub.name)
                        if m and sub.is_dir():
                            present = {name for name in _CHECKPOINT_FILES_SET if (sub / name).is_file()}
                            if present:
                                round_files[int(m.group(1))] = present
                experiments.append({
                    "name": entry.name,
                    "latest_round": _latest_complete_checkpoint_round(round_files),
                })
        return {"storage": location.display(), "experiments": experiments, "benchmarks": benchmarks, "panel": []}

    s3 = backend or S3Backend(location)
    sdk_errors = _s3_sdk_errors()

    exp_prefix = s3.key("experiments")
    scan_prefix = f"{exp_prefix}/" if exp_prefix else ""
    exp_rounds: dict[str, dict[int, set[str]]] = {}
    exp_names: set[str] = set()
    try:
        paginator = s3.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=s3.bucket, Prefix=scan_prefix):
            for obj in page.get("Contents", ()):
                rel = str(obj.get("Key", "")).removeprefix(scan_prefix)
                parts = rel.split("/")
                if not parts or not parts[0]:
                    continue
                exp_name = parts[0]
                exp_names.add(exp_name)
                if len(parts) == 4 and parts[1] == "checkpoints" and (m := _ROUND_DIR_RE.fullmatch(parts[2])):
                    exp_rounds.setdefault(exp_name, {}).setdefault(int(m.group(1)), set()).add(parts[3])
    except sdk_errors as error:
        raise StorageError(f"S3 list failed for {s3.target('experiments')}: {error}") from error
    experiments = [
        {"name": exp_name, "latest_round": _latest_complete_checkpoint_round(exp_rounds.get(exp_name, {}))}
        for exp_name in sorted(exp_names)
    ]
    benchmarks = s3.list_prefixes("bench")
    panel = sorted(
        name.removesuffix(".json")
        for name in s3.list_files("dashboard/meta")
        if name.endswith(".json")
    )
    return {"storage": location.display(), "experiments": experiments, "benchmarks": benchmarks, "panel": panel}


def _panel_files(key: str) -> tuple[str, str, str]:
    return (
        f"dashboard/meta/{key}.json",
        f"dashboard/runs/{key}.json.gz",
        f"dashboard/models/{key}.json",
    )


def remove_panel_entry(location: StorageLocation, key: str, *, backend: S3Backend | None = None) -> None:
    if not location.is_remote:
        raise ValueError("rm-panel is only applicable to remote storage (e.g. s3://autospire)")
    cleaned = key.strip()
    if not _SAFE_RUN_ID_RE.fullmatch(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid panel key: {key!r}")
    s3 = backend or S3Backend(location)
    s3.delete_files(_panel_files(cleaned))


def validate_experiment_name(name: str) -> str:
    cleaned = name.strip()
    if (
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", cleaned)
        or ".." in cleaned
        or cleaned in ("bench", "colab-cache", "dashboard")
    ):
        raise ValueError(f"Invalid experiment name: {name!r}")
    return cleaned


def remove_experiment(location: StorageLocation, experiment: str, *, backend: S3Backend | None = None) -> list[str]:
    cleaned = validate_experiment_name(experiment)
    if not location.is_remote:
        assert location.path is not None
        target = location.path / cleaned
        if target.exists():
            shutil.rmtree(target)
        return [str(target)]
    s3 = backend or S3Backend(location)
    key = dashboard_run_key(cleaned)
    s3.purge(f"experiments/{cleaned}")
    s3.delete_files(_panel_files(key))
    return [s3.target(f"experiments/{cleaned}"), f"panel:{key}"]


def remove_benchmark(location: StorageLocation, name: str, *, backend: S3Backend | None = None) -> list[str]:
    cleaned = name.strip()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", cleaned) or ".." in cleaned:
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


def _extract_run_id(path_value: Any) -> str | None:
    if not isinstance(path_value, str) or "/runs/" not in path_value:
        return None
    tail = path_value.rsplit("/runs/", 1)[1].strip("/")
    if not tail or "/" in tail or ".." in tail:
        return None
    return tail


def _read_optional_json_dict(backend: S3Backend, relpath: str) -> dict[str, Any] | None:
    raw = backend.read_bytes_optional(relpath)
    if raw is None:
        return None
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _read_run_archive_status(
    backend: S3Backend,
    experiment: str,
    run_id: str,
    files: set[str],
    *,
    parse_events: bool = True,
) -> dict[str, Any]:
    prefix = f"experiments/{experiment}/runs/{run_id}"
    if _RUN_STATUS_FILE in files:
        parsed = _read_optional_json_dict(backend, f"{prefix}/{_RUN_STATUS_FILE}")
        if parsed is not None:
            raw_latest = parsed.get("latest_round")
            raw_target = parsed.get("target_rounds")
            raw_pid = parsed.get("policy_id")
            raw_archived_at = parsed.get("archived_at")
            archived_at = (
                float(raw_archived_at)
                if isinstance(raw_archived_at, (int, float))
                and not isinstance(raw_archived_at, bool)
                and math.isfinite(float(raw_archived_at))
                else None
            )
            explicit_completed = bool(parsed.get("explicit_completed", False))
            interrupted = bool(parsed.get("interrupted", False))
            error_event = bool(parsed.get("error", False))
            return {
                "run_id": run_id,
                "completed": explicit_completed and not interrupted and not error_event,
                "explicit_completed": explicit_completed,
                "interrupted": interrupted,
                "error": error_event,
                "latest_round": raw_latest if type(raw_latest) is int and raw_latest >= 0 else None,
                "target_rounds": raw_target if type(raw_target) is int and raw_target > 0 else None,
                "policy_id": raw_pid if isinstance(raw_pid, str) and raw_pid else None,
                "archived_at": archived_at,
                "source": "status",
            }
    if parse_events and _RUN_EVENTS_FILE in files:
        raw = backend.read_bytes_optional(f"{prefix}/{_RUN_EVENTS_FILE}")
        if raw is not None:
            try:
                decompressed = gzip.decompress(raw)
            except (gzip.BadGzipFile, EOFError, OSError, zlib.error):
                decompressed = None
            if decompressed is not None:
                summary = _summarize_run_events(decompressed.splitlines())
                return {
                    "run_id": run_id,
                    "completed": bool(summary["completed"]),
                    "explicit_completed": bool(summary["explicit_completed"]),
                    "interrupted": bool(summary["interrupted"]),
                    "error": bool(summary["error"]),
                    "latest_round": summary["latest_round"],
                    "target_rounds": summary["target_rounds"],
                    "policy_id": summary["policy_id"],
                    "archived_at": None,
                    "source": "events",
                }
    return {
        "run_id": run_id,
        "completed": False,
        "explicit_completed": False,
        "interrupted": False,
        "error": False,
        "latest_round": None,
        "target_rounds": None,
        "policy_id": None,
        "archived_at": None,
        "source": "present",
    }


def _read_run_archive_status_cached(
    backend: S3Backend,
    experiment: str,
    run_id: str,
    files: set[str],
    *,
    parse_events: bool,
    cache: dict[tuple[str, frozenset[str]], dict[str, Any]] | None,
) -> dict[str, Any]:
    cache_key = (run_id, frozenset(files))
    if cache is not None and cache_key in cache:
        cached = cache[cache_key]
        if not parse_events or cached["source"] != "present":
            return cached
    info = _read_run_archive_status(backend, experiment, run_id, files, parse_events=parse_events)
    if cache is not None and (info["source"] != "present" or not parse_events):
        cache[cache_key] = info
    return info


def _archive_matches_checkpoint(
    info: dict[str, Any],
    *,
    latest_checkpoint_round: int | None,
    checkpoint_policy_id: str | None,
) -> bool:
    archive_pid = info["policy_id"]
    if checkpoint_policy_id is not None and archive_pid != checkpoint_policy_id:
        return False
    archive_round = info["latest_round"]
    return not (
        latest_checkpoint_round is not None
        and archive_round is not None
        and archive_round < latest_checkpoint_round
    )


def _select_matching_archive(
    archives: Sequence[dict[str, Any]],
    *,
    latest_checkpoint_round: int | None,
    checkpoint_policy_id: str | None,
) -> dict[str, Any] | None:
    compatible = [
        info for info in archives
        if _archive_matches_checkpoint(
            info,
            latest_checkpoint_round=latest_checkpoint_round,
            checkpoint_policy_id=checkpoint_policy_id,
        )
    ]
    if not compatible:
        return None
    return max(
        compatible,
        key=lambda info: (
            1 if (info["explicit_completed"] and not info["interrupted"] and not info["error"]) else 0,
            1 if (info["interrupted"] or info["error"]) else 0,
            info["latest_round"] if info["latest_round"] is not None else -1,
            info["archived_at"] if info["archived_at"] is not None else -1.0,
            info["run_id"],
        ),
    )


def inspect_remote_experiment(
    backend: S3Backend,
    experiment: str,
    *,
    archive_cache: dict[tuple[str, frozenset[str]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Read live S3 dashboard metadata, complete checkpoints, and archived run completion evidence."""
    cleaned = validate_experiment_name(experiment)
    key = dashboard_run_key(cleaned)
    raw_meta = backend.read_bytes_optional(f"dashboard/meta/{key}.json")
    meta: dict[str, Any] | None = None
    if raw_meta is not None:
        try:
            parsed = json.loads(raw_meta.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise StorageError(f"Malformed dashboard metadata for {cleaned}: {error}") from error
        if not isinstance(parsed, dict):
            raise StorageError(f"Expected JSON object in dashboard metadata for {cleaned}")
        meta = parsed

    sdk_errors = _s3_sdk_errors()

    exp_prefix = backend.key(f"experiments/{cleaned}")
    scan_prefix = f"{exp_prefix}/" if exp_prefix else ""
    round_files: dict[int, set[str]] = {}
    run_files: dict[str, set[str]] = {}
    has_training_json = False
    try:
        paginator = backend.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=backend.bucket, Prefix=scan_prefix):
            for obj in page.get("Contents", ()):
                rel = str(obj.get("Key", "")).removeprefix(scan_prefix)
                parts = rel.split("/")
                if len(parts) == 2 and parts[0] == "checkpoints" and parts[1] == "training.json":
                    has_training_json = True
                elif len(parts) == 3 and parts[0] == "checkpoints" and (m := _ROUND_DIR_RE.fullmatch(parts[1])):
                    round_files.setdefault(int(m.group(1)), set()).add(parts[2])
                elif len(parts) == 3 and parts[0] == "runs" and parts[1]:
                    run_files.setdefault(parts[1], set()).add(parts[2])
    except sdk_errors as error:
        raise StorageError(f"S3 list failed for {backend.target(f'experiments/{cleaned}')}: {error}") from error

    latest_checkpoint_round = _latest_complete_checkpoint_round(round_files)
    archived_run_ids = sorted(
        rid for rid, files in run_files.items() if _RUN_STATUS_FILE in files or _RUN_EVENTS_FILE in files
    )

    checkpoint_policy_id: str | None = None
    checkpoint_target_rounds: int | None = None
    if latest_checkpoint_round is not None:
        manifest = _read_optional_json_dict(
            backend, f"experiments/{cleaned}/checkpoints/round-{latest_checkpoint_round}/{_CHECKPOINT_MANIFEST}",
        )
        if manifest is not None:
            raw_pid = manifest.get("online_policy_id")
            if isinstance(raw_pid, str) and raw_pid:
                checkpoint_policy_id = raw_pid
            raw_training_cfg = manifest.get("trainingConfiguration")
            if isinstance(raw_training_cfg, dict):
                raw_cfg_rounds = raw_training_cfg.get("rounds")
                if type(raw_cfg_rounds) is int and raw_cfg_rounds > 0:
                    checkpoint_target_rounds = raw_cfg_rounds

    training_target_rounds: int | None = checkpoint_target_rounds
    if training_target_rounds is None and has_training_json:
        training_cfg = _read_optional_json_dict(backend, f"experiments/{cleaned}/checkpoints/training.json")
        if training_cfg is not None:
            raw_rounds = training_cfg.get("rounds")
            if type(raw_rounds) is int and raw_rounds > 0:
                training_target_rounds = raw_rounds

    meta_run_id = _extract_run_id(meta.get("path")) if meta is not None else None
    meta_run_files = run_files.get(meta_run_id, set()) if meta_run_id is not None else set()
    meta_run_archived = (
        _RUN_STATUS_FILE in meta_run_files or _RUN_EVENTS_FILE in meta_run_files
    ) if meta_run_id is not None else False

    meta_stale = False
    meta_archive: dict[str, Any] | None = None
    if meta is not None and meta_run_id is not None and meta_run_archived:
        meta_latest = meta.get("latest_round") if isinstance(meta.get("latest_round"), int) else None
        meta_archive = _read_run_archive_status_cached(
            backend,
            cleaned,
            meta_run_id,
            meta_run_files,
            parse_events=(_RUN_STATUS_FILE not in meta_run_files),
            cache=archive_cache,
        )
        if latest_checkpoint_round is not None:
            archive_round = meta_archive["latest_round"]
            archive_pid = meta_archive["policy_id"]
            if (
                (meta_latest is not None and latest_checkpoint_round > meta_latest)
                or (archive_round is not None and latest_checkpoint_round > archive_round)
                or (
                    checkpoint_policy_id is not None
                    and archive_pid is not None
                    and (archive_round is None or archive_round == latest_checkpoint_round)
                    and checkpoint_policy_id != archive_pid
                )
            ):
                meta_stale = True

    if meta is not None and not meta_stale:
        raw_meta_target = meta.get("target_rounds")
        resolved_target = (
            raw_meta_target
            if isinstance(raw_meta_target, int) and raw_meta_target > 0
            else training_target_rounds
        )
        return {
            "experiment": cleaned,
            "meta_present": True,
            "meta_stale": False,
            "run_id": meta_run_id,
            "latest_round": meta.get("latest_round"),
            "synced_round": meta.get("synced_round"),
            "target_rounds": resolved_target,
            "latest_checkpoint_round": latest_checkpoint_round,
            "checkpoint_policy_id": checkpoint_policy_id,
            "run_archived": meta_run_archived,
            "archive_completed": bool(meta_archive["completed"]) if meta_archive is not None else False,
            "archive_explicit_completed": (
                bool(meta_archive["explicit_completed"]) if meta_archive is not None else False
            ),
            "archive_interrupted": bool(meta_archive["interrupted"]) if meta_archive is not None else False,
            "archive_error": bool(meta_archive["error"]) if meta_archive is not None else False,
            "archive_policy_id": meta_archive["policy_id"] if meta_archive is not None else None,
            "archive_latest_round": meta_archive["latest_round"] if meta_archive is not None else None,
            "archived_runs": archived_run_ids,
            "training_config_present": has_training_json or checkpoint_target_rounds is not None,
            "updated_at": meta.get("updated_at"),
            "file_bytes": meta.get("file_bytes"),
            "eval_count": meta.get("eval_count"),
            "kpi": meta.get("kpi"),
            "latest_eval": meta.get("latest_eval"),
        }

    status_run_ids = [rid for rid in reversed(archived_run_ids) if _RUN_STATUS_FILE in run_files[rid]]
    events_only_run_ids = [rid for rid in reversed(archived_run_ids) if _RUN_STATUS_FILE not in run_files[rid]]

    archived_infos = [
        _read_run_archive_status_cached(
            backend, cleaned, rid, run_files[rid], parse_events=False, cache=archive_cache,
        )
        for rid in status_run_ids
    ]
    matched_archive = _select_matching_archive(
        archived_infos,
        latest_checkpoint_round=latest_checkpoint_round,
        checkpoint_policy_id=checkpoint_policy_id,
    )
    need_events_scan = matched_archive is None or not (
        matched_archive["completed"]
        and (
            latest_checkpoint_round is None
            or (
                matched_archive["latest_round"] is not None
                and matched_archive["latest_round"] >= latest_checkpoint_round
            )
        )
    )
    if need_events_scan and events_only_run_ids:
        for rid in events_only_run_ids:
            info = _read_run_archive_status_cached(
                backend, cleaned, rid, run_files[rid], parse_events=True, cache=archive_cache,
            )
            archived_infos.append(info)
            if (
                info["completed"]
                and info["explicit_completed"]
                and _archive_matches_checkpoint(
                    info,
                    latest_checkpoint_round=latest_checkpoint_round,
                    checkpoint_policy_id=checkpoint_policy_id,
                )
                and (
                    latest_checkpoint_round is None
                    or (info["latest_round"] is not None and info["latest_round"] >= latest_checkpoint_round)
                )
            ):
                break
        matched_archive = _select_matching_archive(
            archived_infos,
            latest_checkpoint_round=latest_checkpoint_round,
            checkpoint_policy_id=checkpoint_policy_id,
        )
    resolved_target = training_target_rounds
    if resolved_target is None and matched_archive is not None:
        resolved_target = matched_archive["target_rounds"]

    return {
        "experiment": cleaned,
        "meta_present": meta is not None,
        "meta_stale": meta_stale,
        "run_id": matched_archive["run_id"] if matched_archive is not None else None,
        "latest_round": matched_archive["latest_round"] if matched_archive is not None else None,
        "synced_round": None,
        "target_rounds": resolved_target,
        "latest_checkpoint_round": latest_checkpoint_round,
        "checkpoint_policy_id": checkpoint_policy_id,
        "run_archived": matched_archive is not None,
        "archive_completed": bool(matched_archive["completed"]) if matched_archive is not None else False,
        "archive_explicit_completed": (
            bool(matched_archive["explicit_completed"]) if matched_archive is not None else False
        ),
        "archive_interrupted": bool(matched_archive["interrupted"]) if matched_archive is not None else False,
        "archive_error": bool(matched_archive["error"]) if matched_archive is not None else False,
        "archive_policy_id": matched_archive["policy_id"] if matched_archive is not None else None,
        "archive_latest_round": matched_archive["latest_round"] if matched_archive is not None else None,
        "archived_runs": archived_run_ids,
        "training_config_present": has_training_json or checkpoint_target_rounds is not None,
        "updated_at": None,
        "file_bytes": None,
        "eval_count": None,
        "kpi": None,
        "latest_eval": None,
    }


def watch_remote_experiment(
    location: StorageLocation,
    experiment: str,
    *,
    target_rounds: int | None = None,
    interval_seconds: float = 60.0,
    stall_timeout_seconds: float = 900.0,
    once: bool = False,
    max_consecutive_errors: int = 5,
    backend: S3Backend | None = None,
    on_poll: Callable[[dict[str, Any]], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    wall_time: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Poll remote S3 storage until an experiment completes, exits early, stalls, or remains unknown."""
    if not location.is_remote:
        raise ValueError("watch is only applicable to remote storage (e.g. s3://autospire)")
    cleaned = validate_experiment_name(experiment)
    if not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("--interval must be a finite number > 0")
    if not math.isfinite(stall_timeout_seconds) or stall_timeout_seconds <= 0:
        raise ValueError("--stall-timeout must be a finite number > 0")
    if max_consecutive_errors < 1:
        raise ValueError("max_consecutive_errors must be >= 1")
    if target_rounds is not None and target_rounds <= 0:
        raise ValueError("--target-rounds must be > 0")

    s3 = backend or S3Backend(location)
    start_mono = monotonic()
    last_change_mono = start_mono
    last_fp: tuple[Any, ...] | None = None
    initial_stale = False
    consecutive_errors = 0
    archive_cache: dict[tuple[str, frozenset[str]], dict[str, Any]] = {}

    def _result(
        status: str,
        exit_code: int,
        reason: str,
        snap: dict[str, Any] | None = None,
        goal: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": status,
            "exit_code": exit_code,
            "reason": reason,
            "experiment": cleaned,
            "elapsed_seconds": max(0.0, monotonic() - start_mono),
        }
        if snap is not None:
            payload.update(snap)
        payload["target_rounds"] = goal if goal is not None else (snap.get("target_rounds") if snap else target_rounds)
        return payload

    while True:
        try:
            snap = inspect_remote_experiment(s3, cleaned, archive_cache=archive_cache)
        except (StorageError, OSError) as error:
            consecutive_errors += 1
            if on_poll is not None:
                on_poll({"event": "error", "error": str(error), "consecutive_errors": consecutive_errors})
            if once or consecutive_errors >= max_consecutive_errors:
                return _result("error", 1, f"S3 inspection failed ({consecutive_errors}x): {error}")
            sleep(interval_seconds)
            continue

        consecutive_errors = 0
        now_mono = monotonic()
        meta_present = bool(snap["meta_present"])
        meta_stale = bool(snap.get("meta_stale", False))
        meta_effective = meta_present and not meta_stale

        snap_target = snap.get("target_rounds")
        own_goal = int(snap_target) if isinstance(snap_target, int) and snap_target > 0 else None
        raw_goal = target_rounds if target_rounds is not None else own_goal
        goal = int(raw_goal) if isinstance(raw_goal, int) and raw_goal > 0 else None
        latest_round = snap["latest_round"] if isinstance(snap["latest_round"], int) else None
        latest_ckpt = snap["latest_checkpoint_round"] if isinstance(snap["latest_checkpoint_round"], int) else None
        run_archived = bool(snap["run_archived"])
        archive_explicit_completed = bool(snap.get("archive_explicit_completed", False))
        archive_interrupted = bool(snap.get("archive_interrupted", False))
        archive_error = bool(snap.get("archive_error", False))
        raw_archive_round = snap.get("archive_latest_round")
        archive_latest_round = raw_archive_round if isinstance(raw_archive_round, int) else None
        checkpoint_policy_id = snap.get("checkpoint_policy_id")
        archive_policy_id = snap.get("archive_policy_id")
        policy_matched = checkpoint_policy_id is None or archive_policy_id == checkpoint_policy_id
        is_intermediate_goal = target_rounds is not None and own_goal is not None and target_rounds < own_goal

        archive_proves_completion = (
            run_archived
            and archive_explicit_completed
            and not archive_interrupted
            and not archive_error
            and policy_matched
            and (archive_latest_round is None or (goal is not None and archive_latest_round >= goal))
        )

        if (
            goal is not None
            and latest_ckpt is not None
            and latest_ckpt >= goal
            and archive_proves_completion
            and (not meta_effective or (latest_round is not None and latest_round >= goal))
        ):
            return _result(
                "completed",
                0,
                f"Reached target {goal} rounds with complete checkpoint and explicit rloo_completed archive",
                snap,
                goal,
            )

        if meta_effective and run_archived:
            completed_earlier_goal = (
                own_goal is not None
                and goal is not None
                and goal > own_goal
                and archive_explicit_completed
                and not archive_interrupted
                and not archive_error
                and latest_round is not None
                and latest_ckpt is not None
                and latest_round >= own_goal
                and latest_ckpt >= own_goal
            )
            if not completed_earlier_goal:
                if archive_error:
                    detail = "error event recorded in archive"
                elif archive_interrupted:
                    detail = "interrupted before completion"
                else:
                    detail = "archive uploaded without explicit rloo_completed event"
                return _result(
                    "stopped_early",
                    2,
                    f"Run exited without completion ({detail}; round={latest_round or 0}, ckpt={latest_ckpt or 0}, target={goal})",
                    snap,
                    goal,
                )
            meta_effective = False

        if not meta_effective and run_archived and policy_matched and (archive_interrupted or archive_error):
            detail = "error event recorded in archive" if archive_error else "interrupted before completion"
            return _result(
                "stopped_early",
                2,
                f"Current policy run exited without completion ({detail}; ckpt={latest_ckpt or 0}, target={goal})",
                snap,
                goal,
            )

        if (
            is_intermediate_goal
            and goal is not None
            and latest_ckpt is not None
            and latest_ckpt >= goal
            and (not meta_effective or (latest_round is not None and latest_round >= goal))
        ):
            return _result(
                "target_reached",
                0,
                f"Reached intermediate target {goal} rounds (run target={own_goal}) with complete checkpoint",
                snap,
                goal,
            )

        nothing_present = (
            not meta_present
            and latest_ckpt is None
            and not snap.get("archived_runs")
            and not snap.get("training_config_present", False)
        )
        updated_at = snap["updated_at"] if meta_effective else None
        is_wall_stale = (
            isinstance(updated_at, (int, float))
            and (wall_time() - float(updated_at)) >= stall_timeout_seconds
        )

        if once:
            if nothing_present:
                return _result("missing", 3, "Experiment metadata and checkpoints not found in storage", snap, goal)
            if not meta_effective:
                return _result(
                    "unknown",
                    3,
                    "Dashboard metadata unavailable or stale; insufficient archive evidence to confirm completion",
                    snap,
                    goal,
                )
            if is_wall_stale:
                return _result("stalled", 3, f"No dashboard update for >= {stall_timeout_seconds:.0f}s", snap, goal)
            return _result("running", 0, "Experiment is actively running", snap, goal)

        fp = (
            meta_effective,
            snap["run_id"],
            snap["latest_round"],
            snap["synced_round"],
            snap["latest_checkpoint_round"],
            snap["eval_count"],
            snap["updated_at"],
            snap["file_bytes"],
            tuple(snap.get("archived_runs") or ()),
            archive_latest_round,
            archive_explicit_completed,
            archive_interrupted,
            archive_error,
            checkpoint_policy_id,
            archive_policy_id,
        )
        if last_fp is None:
            last_fp = fp
            last_change_mono = now_mono
            initial_stale = is_wall_stale
            if on_poll is not None:
                on_poll({"event": "progress", **snap, "target_rounds": goal})
        elif fp != last_fp:
            last_fp = fp
            last_change_mono = now_mono
            initial_stale = False
            if on_poll is not None:
                on_poll({"event": "progress", **snap, "target_rounds": goal})
        elif initial_stale or (now_mono - last_change_mono) >= stall_timeout_seconds:
            if nothing_present:
                return _result("missing", 3, f"Experiment did not appear within {stall_timeout_seconds:.0f}s", snap, goal)
            if not meta_effective:
                return _result(
                    "unknown",
                    3,
                    f"Dashboard metadata unavailable or stale and no completion archive confirmed within {stall_timeout_seconds:.0f}s (ckpt={latest_ckpt}, target={goal})",
                    snap,
                    goal,
                )
            return _result(
                "stalled",
                3,
                f"No S3 progress for >= {stall_timeout_seconds:.0f}s (round={latest_round or 0}, ckpt={latest_ckpt or 0})",
                snap,
                goal,
            )

        sleep(interval_seconds)

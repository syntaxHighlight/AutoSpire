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
from collections.abc import Callable, Sequence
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
_DEFAULT_BATCH_WORKERS = 4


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


def dashboard_run_key(experiment: str, run_id: str = "") -> str:
    """Flat, URL-safe key under dashboard/meta/ and dashboard/runs/."""
    if experiment and run_id:
        raw = f"{experiment}--{run_id}"
    else:
        raw = experiment or run_id
    sanitized = re.sub(r"[^a-zA-Z0-9._-]", "_", raw)
    while ".." in sanitized:
        sanitized = sanitized.replace("..", "_")
    if not sanitized or not sanitized[0].isalnum():
        sanitized = f"r{sanitized}"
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
        from botocore.exceptions import BotoCoreError, ClientError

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
        except (BotoCoreError, ClientError) as error:
            raise StorageError(f"S3 list failed for {self.target(relpath)}: {error}") from error
        return sorted(names)

    def list_files(self, relpath: str = "") -> list[str]:
        from botocore.exceptions import BotoCoreError, ClientError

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
        except (BotoCoreError, ClientError) as error:
            raise StorageError(f"S3 list failed for {self.target(relpath)}: {error}") from error
        return sorted(names)

    def exists(self, relpath: str) -> bool:
        from botocore.exceptions import BotoCoreError, ClientError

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
        except BotoCoreError as error:
            raise StorageError(f"S3 exists check failed for {self.target(relpath)}: {error}") from error
        try:
            listed = self.client.list_objects_v2(Bucket=self.bucket, Prefix=f"{base}/", MaxKeys=1)
            return bool(listed.get("Contents"))
        except (BotoCoreError, ClientError) as error:
            raise StorageError(f"S3 exists check failed for {self.target(relpath)}: {error}") from error

    def prefix_exists(self, relpath: str) -> bool:
        from botocore.exceptions import BotoCoreError, ClientError

        base = self.key(relpath)
        if not base:
            return True
        try:
            listed = self.client.list_objects_v2(Bucket=self.bucket, Prefix=f"{base}/", MaxKeys=1)
            return bool(listed.get("Contents"))
        except (BotoCoreError, ClientError) as error:
            raise StorageError(f"S3 prefix check failed for {self.target(relpath)}: {error}") from error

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

    def read_bytes_optional(self, relpath: str) -> bytes | None:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            with closing(self.client.get_object(Bucket=self.bucket, Key=self.key(relpath))["Body"]) as body:
                return body.read()
        except ClientError as error:
            code = str(error.response.get("Error", {}).get("Code", ""))
            status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if code in ("404", "NoSuchKey", "NotFound") or status == 404:
                return None
            raise StorageError(f"S3 get_object failed for {self.target(relpath)}: {error}") from error
        except (BotoCoreError, OSError) as error:
            raise StorageError(f"S3 get_object failed for {self.target(relpath)}: {error}") from error

    def download_files(
        self, items: Sequence[tuple[str, Path]], *, max_workers: int = _DEFAULT_BATCH_WORKERS,
    ) -> None:
        run_batch(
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
                        if m and sub.is_dir() and (sub / _CHECKPOINT_MANIFEST).is_file():
                            rounds.append(int(m.group(1)))
                experiments.append({"name": entry.name, "latest_round": max(rounds) if rounds else None})
        return {"storage": location.display(), "experiments": experiments, "benchmarks": benchmarks, "panel": []}

    s3 = backend or S3Backend(location)
    from botocore.exceptions import BotoCoreError, ClientError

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
    except (BotoCoreError, ClientError) as error:
        raise StorageError(f"S3 list failed for {s3.target('experiments')}: {error}") from error
    experiments = []
    for exp_name in sorted(exp_names):
        rounds = exp_rounds.get(exp_name, {})
        complete = [r for r, files in rounds.items() if _CHECKPOINT_FILES_SET.issubset(files)]
        experiments.append({"name": exp_name, "latest_round": max(complete) if complete else None})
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
    cleaned = key.removesuffix(".json").strip()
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


def inspect_remote_experiment(backend: S3Backend, experiment: str) -> dict[str, Any]:
    """Read live S3 dashboard metadata, latest complete checkpoint round, and run archive status."""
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

    from botocore.exceptions import BotoCoreError, ClientError

    ckpt_prefix = backend.key(f"experiments/{cleaned}/checkpoints")
    scan_prefix = f"{ckpt_prefix}/" if ckpt_prefix else ""
    round_files: dict[int, set[str]] = {}
    try:
        paginator = backend.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=backend.bucket, Prefix=scan_prefix):
            for obj in page.get("Contents", ()):
                rel = str(obj.get("Key", "")).removeprefix(scan_prefix)
                parts = rel.split("/")
                if len(parts) == 2 and (m := _ROUND_DIR_RE.fullmatch(parts[0])):
                    round_files.setdefault(int(m.group(1)), set()).add(parts[1])
    except (BotoCoreError, ClientError) as error:
        raise StorageError(f"S3 list failed for {backend.target(f'experiments/{cleaned}/checkpoints')}: {error}") from error

    complete_rounds = [r for r, files in round_files.items() if _CHECKPOINT_FILES_SET.issubset(files)]
    latest_checkpoint_round = max(complete_rounds) if complete_rounds else None

    run_id = _extract_run_id(meta.get("path")) if meta is not None else None
    run_archived = (
        backend.exists(f"experiments/{cleaned}/runs/{run_id}/events.jsonl.gz")
        if run_id is not None
        else False
    )

    return {
        "experiment": cleaned,
        "meta_present": meta is not None,
        "run_id": run_id,
        "latest_round": meta.get("latest_round") if meta is not None else None,
        "synced_round": meta.get("synced_round") if meta is not None else None,
        "target_rounds": meta.get("target_rounds") if meta is not None else None,
        "latest_checkpoint_round": latest_checkpoint_round,
        "run_archived": run_archived,
        "updated_at": meta.get("updated_at") if meta is not None else None,
        "file_bytes": meta.get("file_bytes") if meta is not None else None,
        "eval_count": meta.get("eval_count") if meta is not None else None,
        "kpi": meta.get("kpi") if meta is not None else None,
        "latest_eval": meta.get("latest_eval") if meta is not None else None,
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
    """Poll remote S3 storage until an experiment completes, exits early, or stalls."""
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
            snap = inspect_remote_experiment(s3, cleaned)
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
        raw_goal = target_rounds if target_rounds is not None else snap.get("target_rounds")
        goal = int(raw_goal) if isinstance(raw_goal, int) and raw_goal > 0 else None
        latest_round = snap["latest_round"] if isinstance(snap["latest_round"], int) else 0
        latest_ckpt = snap["latest_checkpoint_round"] if isinstance(snap["latest_checkpoint_round"], int) else 0
        run_archived = bool(snap["run_archived"])

        completed = (
            goal is not None
            and latest_round >= goal
            and latest_ckpt >= goal
            and (run_archived or snap["run_id"] is None)
        )
        if completed:
            return _result(
                "completed",
                0,
                f"Reached target {goal} rounds with complete checkpoint and archive",
                snap,
                goal,
            )

        if run_archived:
            return _result(
                "stopped_early",
                2,
                f"Run archive uploaded before reaching target (round={latest_round}, ckpt={latest_ckpt}, target={goal})",
                snap,
                goal,
            )

        updated_at = snap["updated_at"]
        is_wall_stale = (
            isinstance(updated_at, (int, float))
            and (wall_time() - float(updated_at)) >= stall_timeout_seconds
        )

        if once:
            if not snap["meta_present"] and snap["latest_checkpoint_round"] is None:
                return _result("missing", 3, "Experiment metadata and checkpoints not found in storage", snap, goal)
            if is_wall_stale:
                return _result("stalled", 3, f"No dashboard update for >= {stall_timeout_seconds:.0f}s", snap, goal)
            return _result("running", 0, "Experiment is actively running", snap, goal)

        fp = (
            snap["run_id"],
            snap["latest_round"],
            snap["synced_round"],
            snap["latest_checkpoint_round"],
            snap["eval_count"],
            snap["updated_at"],
            snap["file_bytes"],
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
            if not snap["meta_present"] and snap["latest_checkpoint_round"] is None:
                return _result("missing", 3, f"Experiment did not appear within {stall_timeout_seconds:.0f}s", snap, goal)
            return _result(
                "stalled",
                3,
                f"No S3 progress for >= {stall_timeout_seconds:.0f}s (round={latest_round}, ckpt={latest_ckpt})",
                snap,
                goal,
            )

        sleep(interval_seconds)

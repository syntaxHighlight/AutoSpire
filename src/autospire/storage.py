"""Lightweight local and S3-compatible (Cloudflare R2 / AWS S3) object storage primitives."""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autospire.training.checkpoint import (
    CHECKPOINT_FILES_SET,
    EMA_WEIGHTS_NAME,
    MANIFEST_NAME,
    ROUND_DIR_RE,
)

_S3_BUCKET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,61}[A-Za-z0-9]$")
_SAFE_RUN_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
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


_CHECKPOINT_SCAN_FILES = CHECKPOINT_FILES_SET | {EMA_WEIGHTS_NAME}


def _parse_manifest_bytes(raw: bytes | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _manifest_ema_satisfied(manifest: Mapping[str, Any] | None) -> bool:
    """Return True only when a readable checkpoint manifest confirms ema_model.pt is not required."""
    if not isinstance(manifest, Mapping):
        return False
    if manifest.get("has_ema") is True:
        return False
    if "ema" in manifest:
        return manifest["ema"] is None
    return True


def _latest_complete_checkpoint_round(
    round_files: Mapping[int, set[str]],
    *,
    read_manifest: Callable[[int], Mapping[str, Any] | None] | None = None,
) -> int | None:
    for round_number in sorted(round_files, reverse=True):
        files = round_files[round_number]
        if not CHECKPOINT_FILES_SET.issubset(files):
            continue
        if EMA_WEIGHTS_NAME in files:
            return round_number
        if read_manifest is None or _manifest_ema_satisfied(read_manifest(round_number)):
            return round_number
    return None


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
                        m = ROUND_DIR_RE.fullmatch(sub.name)
                        if m and sub.is_dir():
                            present = {name for name in _CHECKPOINT_SCAN_FILES if (sub / name).is_file()}
                            if present:
                                round_files[int(m.group(1))] = present

                def _read_local_manifest(round_number: int, *, ckpts_dir: Path = ckpts) -> dict[str, Any] | None:
                    try:
                        raw = (ckpts_dir / f"round-{round_number}" / MANIFEST_NAME).read_bytes()
                    except OSError:
                        return None
                    return _parse_manifest_bytes(raw)

                experiments.append({
                    "name": entry.name,
                    "latest_round": _latest_complete_checkpoint_round(
                        round_files, read_manifest=_read_local_manifest,
                    ),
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
                if len(parts) == 4 and parts[1] == "checkpoints" and (m := ROUND_DIR_RE.fullmatch(parts[2])):
                    exp_rounds.setdefault(exp_name, {}).setdefault(int(m.group(1)), set()).add(parts[3])
    except sdk_errors as error:
        raise StorageError(f"S3 list failed for {s3.target('experiments')}: {error}") from error

    def _remote_manifest_reader(exp: str) -> Callable[[int], dict[str, Any] | None]:
        def _read(round_number: int) -> dict[str, Any] | None:
            return _parse_manifest_bytes(
                s3.read_bytes_optional(f"experiments/{exp}/checkpoints/round-{round_number}/{MANIFEST_NAME}"),
            )

        return _read

    experiments = [
        {
            "name": exp_name,
            "latest_round": _latest_complete_checkpoint_round(
                exp_rounds.get(exp_name, {}),
                read_manifest=_remote_manifest_reader(exp_name),
            ),
        }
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

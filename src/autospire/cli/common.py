"""Shared CLI helpers for event emission, run paths, and storage backend wiring."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from autospire.config import PROJECT_CONFIG
from autospire.json_types import JSONValue
from autospire.training import DASHBOARD_EVENT_TYPES

if TYPE_CHECKING:
    from autospire.storage import S3Backend, StorageLocation


def emit(event: JSONValue) -> None:
    line = json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    sys.stdout.buffer.write(line + b"\n")
    sys.stdout.buffer.flush()


def live_event(event: JSONValue) -> None:
    if isinstance(event, dict) and event.get("type") in DASHBOARD_EVENT_TYPES:
        emit(event)


def environment_integer(name: str) -> int | None:
    value = os.environ.get(name)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error


def _run_directory(category: str, value: str) -> Path:
    path = Path(value)
    # Compare with the original argument so that a leading ./ still selects an explicit path.
    if path.name == value and value not in {"", ".."}:
        return Path(".local/runs") / category / path
    return path


@dataclass(frozen=True, slots=True)
class StorageContext:
    storage: StorageLocation | None
    dashboard_location: StorageLocation | None
    archive_remote: S3Backend | None
    dashboard_remote: S3Backend | None
    local_root: Path | None


def resolve_storage_backends(
    storage_arg: str | None,
    dashboard_storage_arg: str | None,
) -> StorageContext:
    from autospire.storage import S3Backend, parse_storage, resolve_dashboard_storage

    storage = parse_storage(storage_arg)
    dashboard_location = resolve_dashboard_storage(dashboard_storage_arg, storage)
    archive_remote = S3Backend(storage) if (storage is not None and storage.is_remote) else None
    local_root = storage.path if (storage is not None and not storage.is_remote) else None
    if archive_remote is not None and dashboard_location == storage:
        dashboard_remote: S3Backend | None = archive_remote
    elif dashboard_location is not None:
        dashboard_remote = S3Backend(dashboard_location)
    else:
        dashboard_remote = None
    return StorageContext(
        storage=storage,
        dashboard_location=dashboard_location,
        archive_remote=archive_remote,
        dashboard_remote=dashboard_remote,
        local_root=local_root,
    )


def add_config_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config", type=Path, default=PROJECT_CONFIG,
        help=f"project defaults file (default: {PROJECT_CONFIG})",
    )


def add_storage_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--storage",
        default=os.environ.get("AUTOSPIRE_STORAGE") or None,
        help="persistent local directory or S3 URI (e.g. s3://autospire)",
    )


def add_dashboard_storage_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dashboard-storage",
        default=os.environ.get("AUTOSPIRE_DASHBOARD_STORAGE") or None,
        help="S3 URI for live online dashboard snapshots (defaults to --storage if S3; use 'none' to disable)",
    )


def add_upload_interval_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dashboard-every-rounds",
        type=int,
        default=None,
        help="upload S3 dashboard snapshot every N rounds (default: 32; 0 disables periodic round uploads)",
    )
    parser.add_argument(
        "--checkpoint-every-rounds",
        type=int,
        default=None,
        help="save and async-sync checkpoint every N rounds (default: 64; 0 disables periodic checkpoints)",
    )
    parser.add_argument(
        "--checkpoint-archive-every-rounds",
        type=int,
        default=None,
        help="retain permanent S3 milestone checkpoints every N rounds (default: 512; 0 disables)",
    )


def add_allocation_options(target: Any, *, use_defaults: bool) -> None:
    target.add_argument(
        "--max-retries", type=int, default=15 if use_defaults else None,
        help="total Colab GPU request limit (default: 15)",
    )
    target.add_argument(
        "--retry-delay", type=float, default=5.0 if use_defaults else None,
        help="seconds between failed GPU rounds (default: 5)",
    )
    target.add_argument(
        "--request-timeout", type=float, default=None,
        help="seconds per Colab allocation request (default: 180)",
    )


def add_device_options(parser: argparse.ArgumentParser) -> None:
    from autospire.launcher import parse_gpu_targets

    group = parser.add_argument_group("device dispatch")
    device = group.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=parse_gpu_targets, help="local or ordered Colab GPUs (e.g. G4,A100,L4)")
    device.add_argument("-s", "--session", help="reuse an existing Colab session without stopping it")
    group.add_argument("--keep-session", action="store_true", help="keep a newly allocated Colab session running")
    group.add_argument("--ref", default=None, help="pushed Git ref for Colab (default: main)")
    add_allocation_options(group, use_defaults=False)


@cache
def _device_flag_sets() -> tuple[frozenset[str], frozenset[str]]:
    probe = argparse.ArgumentParser(add_help=False)
    add_device_options(probe)
    value_flags: set[str] = set()
    bool_flags: set[str] = set()
    for action in probe._actions:
        target = bool_flags if action.nargs == 0 else value_flags
        target.update(action.option_strings)
    return frozenset(value_flags), frozenset(bool_flags)


def strip_device_options(argv: Sequence[str]) -> list[str]:
    """Remove device-dispatch flags from argv so the subcommand can be forwarded to Colab/local."""
    value_flags, bool_flags = _device_flag_sets()
    cleaned: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            cleaned.extend(argv[i:])
            break
        if tok in value_flags:
            i += 2
            continue
        if (
            tok in bool_flags
            or any(tok.startswith(flag + "=") for flag in value_flags)
            or (tok.startswith("-s") and len(tok) > 2)
        ):
            i += 1
            continue
        cleaned.append(tok)
        i += 1
    return cleaned

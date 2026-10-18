"""Locate optional native regression inputs outside the repository."""

import json
import os
from pathlib import Path
from typing import Any

import pytest


def external_file(relative: str) -> Path:
    """Skip before reading when an optional replay input is unavailable."""
    configured = os.environ.get("AUTOSPIRE_REPLAY_SOURCES")
    if not configured:
        pytest.skip("requires AUTOSPIRE_REPLAY_SOURCES; see tests/fixtures/replay/README.md")
    path = Path(configured).expanduser() / relative
    if not path.is_file():
        pytest.skip(f"optional replay input is missing: {path}")
    return path


def external_source(run_hash: str) -> dict[str, Any]:
    """Read complete source admission metadata from the external manifest."""
    manifest = external_file("manifest.json")
    payload = json.loads(manifest.read_text())
    if not isinstance(payload, dict) or not isinstance(payload.get("runs"), list):
        raise ValueError(f"{manifest} must contain a runs list")
    for row in payload["runs"]:
        if not isinstance(row, dict) or row.get("run_hash") != run_hash:
            continue
        raw_path = row.get("path")
        if not isinstance(raw_path, str):
            raise ValueError(f"{manifest}: source {run_hash} requires a path")
        path = Path(raw_path)
        if not path.is_absolute():
            path = manifest.parent / path
        if not path.is_file():
            pytest.skip(f"optional replay source is missing: {path}")
        return dict(row, path=str(path.resolve()))
    pytest.skip(f"optional replay manifest has no source {run_hash}: {manifest}")


def external_package(run_hash: str) -> dict[str, Any]:
    """Read an optional package containing a longer restoration trajectory."""
    path = external_file(f"packages/{run_hash}.json")
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict) or not isinstance(payload.get("program"), dict):
        raise ValueError(f"{path} must contain a program object")
    return payload


def external_baseline(name: str) -> Path:
    """Locate a separately retained native engine for a regression comparison."""
    path = optional_baseline(name)
    if path is None:
        pytest.skip(f"requires AUTOSPIRE_REPLAY_SOURCES/baselines/{name}")
    return path


def optional_baseline(name: str) -> Path | None:
    """Keep current-engine checks runnable when a historical engine is absent."""
    configured = os.environ.get("AUTOSPIRE_REPLAY_SOURCES")
    if not configured:
        return None
    path = Path(configured).expanduser() / "baselines" / name
    return path if path.is_dir() else None

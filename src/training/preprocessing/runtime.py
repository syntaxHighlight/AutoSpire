"""Reuse replay's frozen runtime, checking any explicit local runtime assertions."""

import os
from pathlib import Path
from typing import Any

from replay.runtime import identities, prepare_snapshot
from training.preprocessing.config import PreprocessConfig
from training.preprocessing.worker import file_hash, validate_snapshot


def export_runtime(config: PreprocessConfig, original: dict[str, Any]) -> dict[str, Any]:
    """Plan without writes; local engine/environment identities must match replay."""
    if config.engine is None and config.dotnet is None:
        return original
    engine = (config.engine or Path(original['snapshot']) / 'engine').resolve()
    dotnet = (config.dotnet or Path(original['dotnet'])).resolve()
    if not os.access(dotnet, os.X_OK):
        raise ValueError('preprocessing dotnet executable is unavailable')
    versions = identities(engine, dotnet=dotnet)
    mismatched = ['engine'] if versions['engine'] != original['identities']['engine'] else []
    expected_dotnet = original.get('dotnet_sha256')
    if expected_dotnet is None:
        expected_dotnet = file_hash(Path(original['dotnet']))
    if file_hash(dotnet) != expected_dotnet:
        mismatched.append('environment')
    if mismatched:
        raise ValueError(
            f'preprocessing {", ".join(mismatched)} identity differs from replay frozen runtime; '
            'rebuild replay with the current local engine and environment before preprocessing'
        )
    return original


def freeze_export_runtime(runtime: dict[str, Any]) -> None:
    """Publish exactly the bytes selected during planning; never replace old snapshots."""
    if runtime.get('mode') not in ('export', 'reverify'):
        return
    expected = Path(runtime['snapshot'])
    actual = prepare_snapshot(expected.parent.parent, Path(runtime['engine_source']))
    if actual != expected or validate_snapshot(actual) != runtime['snapshot_identity']:
        raise ValueError('export runtime changed during preprocessing; restart with fixed inputs')
    if identities(actual / 'engine', dotnet=Path(runtime['dotnet'])) != runtime['identities']:
        raise ValueError('export runtime identity changed during freezing')

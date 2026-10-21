"""Read pinned replay sources without opening the acquisition writer.

SQL source rows use ``storage='sqlite'``, ``path`` (the database), ``run_hash``
(the journals/index/source_state key), and ``sha256`` (uncompressed journal
bytes). Paths returned by SQL manifests are absolute. Legacy rows keep their
file path and may omit ``storage``. Relative paths are resolved by the caller.
Only ready v7 candidates or archived v7 sources screened ready are selectable.
No ingestion modules are needed in a frozen replay runtime.
"""

import gzip
import hashlib
import json
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from replay.source.admission import admit_replay


def is_database(path: Path) -> bool:
    """Recognize SQLite inputs, including missing databases (never create them)."""
    if path.suffix.lower() in {".sqlite3", ".sqlite", ".db"}:
        return True
    with path.open("rb") as stream:
        return stream.read(16) == b"SQLite format 3\x00"


@contextmanager
def _database(path: Path) -> Iterator[sqlite3.Connection]:
    try:
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    except sqlite3.Error as error:
        raise ValueError(f"cannot read acquisition database {path}: {error}") from error
    try:
        connection.execute("PRAGMA query_only = ON")
        connection.execute("BEGIN")
        if connection.execute("PRAGMA user_version").fetchone()[0] != 1:
            raise ValueError("unsupported_acquisition_schema_version")
        marker = connection.execute(
            "SELECT value FROM settings WHERE key = 'state_name'"
        ).fetchone()
        if marker is None or marker[0] not in {"screening.json", "archive-state.json"}:
            raise ValueError("invalid_acquisition_policy")
        yield connection
    except sqlite3.Error as error:
        raise ValueError(f"invalid acquisition database {path}: {error}") from error
    finally:
        connection.close()


def _object(value: str) -> dict[str, Any]:
    decoded = json.loads(value)
    if not isinstance(decoded, dict) or any(not isinstance(key, str) for key in decoded):
        raise ValueError("invalid_acquisition_object")
    return decoded


def _eligible(state: dict[str, Any], index: dict[str, Any]) -> bool:
    if state.get("status") == "ready":
        if (type(state.get("replay_version")) is not int or state["replay_version"] != 7
                or state.get("screening_version") != 2):
            return False
        metadata = state
    else:
        header, screening = state.get("header"), state.get("screening")
        if (state.get("status") != "archived" or not isinstance(header, dict)
                or type(header.get("replay_version")) is not int or header["replay_version"] != 7
                or not isinstance(screening, dict) or screening.get("status") != "ready"
                or screening.get("screening_version") != 2):
            return False
        # A single stored header can disqualify a source, but cannot prove its
        # complete journal eligible. Full-log checks remain per-source at loading.
        if admit_replay([header], index.get("build_id")).reason != "incomplete_capture":
            return False
        metadata = header
    if "mods" in metadata:
        mods = metadata["mods"]
        if not isinstance(mods, list) or any(
            not isinstance(mod, dict) or type(mod.get("affects_gameplay")) is not bool
            or mod["affects_gameplay"] for mod in mods
        ):
            return False
    if "modifiers" in metadata and metadata["modifiers"] != []:
        return False
    if state.get("console_events", 0) != 0 or state.get("has_end") is False:
        return False
    return "capture_status" not in state or state["capture_status"] == "complete"


def _source_row(path: Path, key: str, indexed: str, screened: str) -> dict[str, Any]:
    index, state = _object(indexed), _object(screened)
    if index.get("run_hash") != key:
        raise ValueError(f"source_identity_mismatch: {key}")
    if not _eligible(state, index):
        raise ValueError(f"source screening rejected: {key}")
    sha = state.get("sha256")
    if (not isinstance(sha, str) or len(sha) != 64
            or any(c not in "0123456789abcdef" for c in sha)):
        raise ValueError(f"invalid source hash: {key}")
    # Keep cohort identity independent of acquisition progress/counters.
    # Public run metadata supplies grouping labels.
    row = {name: value for name, value in index.items() if name not in {"path", "storage", "sha256"}}
    header = state.get("header")
    metadata = header if isinstance(header, dict) else state
    for name in ("replay_version", "build_id_full", "mods", "modifiers", "capture_status"):
        if name in metadata:
            row[name] = metadata[name]
    row.update(storage="sqlite", path=str(path.resolve()), run_hash=key, sha256=sha)
    return row


def read_manifest(path: Path) -> dict[str, Any]:
    """Read legacy JSON or select screened v7 rows from acquisition.sqlite3.

    Selection is ordered by run_hash and does not read journal BLOBs. Consumers
    must call read_source/load_source to verify the pinned bytes before use.
    """
    if not is_database(path):
        manifest = _object(path.read_text(encoding="utf-8"))
        if not isinstance(manifest.get("runs"), list):
            raise ValueError(f"来源清单缺少 runs：{path}")
        return manifest
    with _database(path) as connection:
        rows = connection.execute(
            "SELECT i.run_hash, i.value, s.value FROM index_runs i "
            "JOIN source_state s ON s.run_hash = i.run_hash ORDER BY i.run_hash"
        )
        return {"runs": [_source_row(path, key, indexed, screened)
                         for key, indexed, screened in rows
                         if _eligible(_object(screened), _object(indexed))]}


def manifest_fingerprint(manifest: dict[str, Any]) -> str:
    """Fingerprint the selected manifest, never the mutable download database.

    Pass the result of read_manifest to bind exactly the cohort already read.
    Unselected sources and acquisition progress do not enter this identity.
    """
    content = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(content).hexdigest()


def read_source(source: Mapping[str, object]) -> bytes:
    """Return uncompressed, hash-checked journal bytes from a file or SQL row."""
    path_value, expected = source.get("path"), source.get("sha256")
    if not isinstance(path_value, (str, Path)) or not isinstance(expected, str):
        raise ValueError("source path and sha256 are required")
    path = Path(path_value)
    storage = source.get("storage")
    if storage not in (None, "sqlite", "gzip"):
        raise ValueError(f"unsupported source storage: {storage}")
    if storage == "sqlite" or (storage is None and is_database(path)):
        key = source.get("run_hash")
        if not isinstance(key, str) or not key:
            raise ValueError("SQL source run_hash is required")
        with _database(path) as connection:
            row = connection.execute(
                "SELECT i.value, s.value, j.compressed FROM index_runs i "
                "LEFT JOIN source_state s ON s.run_hash = i.run_hash "
                "LEFT JOIN journals j ON j.run_hash = i.run_hash WHERE i.run_hash = ?", (key,)
            ).fetchone()
            if row is None or row[1] is None:
                raise ValueError(f"missing SQL source: {key}")
            current = _source_row(path, key, row[0], row[1])
            if current["sha256"] != expected:
                raise ValueError(f"source hash mismatch: {key}")
            if row[2] is None:
                raise ValueError(f"missing stored journal: {key}")
            content = bytes(row[2])
    else:
        content = path.read_bytes()
    raw = gzip.decompress(content) if content.startswith(b"\x1f\x8b") else content
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("source hash mismatch")
    return raw

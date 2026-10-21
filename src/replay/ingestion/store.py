"""Transactional acquisition metadata and compressed replay storage.

Callers own the dataset lock. Journal bodies and source state commit together.
"""

import json
import sqlite3
from collections.abc import Iterable, Mapping
from copy import deepcopy
from pathlib import Path
from typing import cast

DATABASE_NAME = "acquisition.sqlite3"
SCHEMA_VERSION = 1
type Row = dict[str, object]
type State = dict[str, Row]


def _row(value: object) -> Row:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("invalid_acquisition_object")
    # The runtime check establishes string keys; values intentionally stay object.
    return cast(Row, value)


def _decode(value: str) -> Row:
    decoded: object = json.loads(value)
    return _row(decoded)


class Store:
    """One writer, incremental page/source commits, no permanent WAL copy."""

    def __init__(self, path: Path) -> None:
        self.connection = sqlite3.connect(path)
        version = self.connection.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            self.connection.close()
            raise ValueError("unsupported_acquisition_schema_version")
        self.connection.execute("PRAGMA foreign_keys = ON")
        with self.connection:
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS index_metadata "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS index_runs "
                "(run_hash TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS source_state "
                "(run_hash TEXT PRIMARY KEY REFERENCES index_runs(run_hash), value TEXT NOT NULL)"
            )
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS journals "
                "(run_hash TEXT PRIMARY KEY REFERENCES index_runs(run_hash), compressed BLOB NOT NULL)"
            )
            self.connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self._metadata: Row = {}

    def close(self) -> None:
        self.connection.close()

    @property
    def initialized(self) -> bool:
        return (
            self.connection.execute("SELECT 1 FROM settings WHERE key = 'state_name'").fetchone()
            is not None
        )

    def check_policy(self, state_name: str) -> None:
        found = self.connection.execute(
            "SELECT value FROM settings WHERE key = 'state_name'"
        ).fetchone()
        if found is not None and found[0] != state_name:
            raise ValueError("dataset_policy_mismatch_use_separate_output")

    def load(self, state_name: str) -> tuple[Row, State]:
        self.check_policy(state_name)
        index: Row = {
            key: json.loads(value)
            for key, value in self.connection.execute("SELECT key, value FROM index_metadata")
        }
        self._metadata = deepcopy(index)
        index["runs"] = {
            key: _decode(value)
            for key, value in self.connection.execute("SELECT run_hash, value FROM index_runs")
        }
        state = {
            key: _decode(value)
            for key, value in self.connection.execute("SELECT run_hash, value FROM source_state")
        }
        return index, state

    def initialize(
        self,
        index: Mapping[str, object],
        state: State,
        state_name: str,
        *,
        journals: Iterable[tuple[str, bytes]] = (),
    ) -> None:
        """Initialize rows, supplied bodies and marker in one transaction."""
        if self.initialized:
            raise ValueError("acquisition_store_already_initialized")
        runs = _row(index["runs"])
        if state.keys() - runs.keys():
            raise ValueError("state_sources_missing_from_index")
        with self.connection:
            self._upsert_rows("index_runs", runs, runs)
            self._upsert_rows("source_state", state, state)
            for key, compressed in journals:
                self._put_journal(key, compressed)
            metadata = self._write_metadata(index)
            self.connection.execute("INSERT INTO settings VALUES ('state_name', ?)", (state_name,))
        self._metadata = metadata

    def commit(
        self,
        index: Mapping[str, object],
        *,
        index_keys: Iterable[str] = (),
        state: Mapping[str, Row] | None = None,
        state_keys: Iterable[str] = (),
        journals: Mapping[str, bytes] | None = None,
    ) -> None:
        """Commit touched rows, pagination and completed bodies atomically."""
        with self.connection:
            self._upsert_rows("index_runs", _row(index["runs"]), index_keys)
            if state is not None:
                self._upsert_rows("source_state", state, state_keys)
            for key, compressed in (journals or {}).items():
                self._put_journal(key, compressed)
            metadata = self._write_metadata(index)
        self._metadata = metadata

    def _upsert_rows(self, table: str, rows: Mapping[str, object], keys: Iterable[str]) -> None:
        # Table names are private constants; values always use bound parameters.
        self.connection.executemany(
            f"INSERT INTO {table} (run_hash, value) VALUES (?, ?) "
            "ON CONFLICT(run_hash) DO UPDATE SET value = excluded.value",
            ((key, json.dumps(rows[key])) for key in keys),
        )

    def _write_metadata(self, index: Mapping[str, object]) -> Row:
        metadata = {
            key: value for key, value in index.items() if key != "runs" and not key.startswith("_")
        }
        for key in self._metadata.keys() - metadata.keys():
            self.connection.execute("DELETE FROM index_metadata WHERE key = ?", (key,))
        for key, value in metadata.items():
            if key not in self._metadata or value != self._metadata[key]:
                self.connection.execute(
                    "INSERT INTO index_metadata VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, json.dumps(value)),
                )
        return deepcopy(metadata)

    def _put_journal(self, key: str, compressed: bytes) -> None:
        self.connection.execute(
            "INSERT INTO journals VALUES (?, ?) "
            "ON CONFLICT(run_hash) DO UPDATE SET compressed = excluded.compressed",
            (key, compressed),
        )

    def has_journal(self, key: str) -> bool:
        return (
            self.connection.execute("SELECT 1 FROM journals WHERE run_hash = ?", (key,)).fetchone()
            is not None
        )

    def read_journal(self, key: str) -> bytes:
        row = self.connection.execute(
            "SELECT compressed FROM journals WHERE run_hash = ?", (key,)
        ).fetchone()
        if row is None:
            raise KeyError(key)
        return bytes(row[0])

    def journal_count(self) -> int:
        return int(self.connection.execute("SELECT count(*) FROM journals").fetchone()[0])

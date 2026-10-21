"""SQLite acquisition storage preserves legacy bytes and commits atomically."""

import gzip
import hashlib
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Literal, NoReturn

import pytest

from replay.ingestion.store import DATABASE_NAME, SCHEMA_VERSION, Row, State, Store

FIRST = "0000000000000001"
SECOND = "0000000000000002"
ORPHAN = "0000000000000003"
POLICY = "screening.json"


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    with closing(Store(tmp_path / DATABASE_NAME)) as instance:
        yield instance


def run_rows(*keys: str) -> State:
    return {key: {"run_hash": key, "build_id": "v0.111.0"} for key in keys}


def make_index(runs: State) -> Row:
    return {
        "filters": {"build_id": "v0.111.0", "players": 1},
        "runs": runs,
        "page": 1,
        "pass": 2,
        "complete": True,
    }


@pytest.mark.parametrize(
    "compressed",
    [gzip.compress(b"not a parsed journal\n", mtime=123456), b"\x1f\x8btruncated gzip"],
    ids=["gzip-non-journal", "invalid-gzip"],
)
@pytest.mark.parametrize(
    "state_name,status", [(POLICY, "ready"), ("archive-state.json", "archived")]
)
def test_initialize_preserves_legacy_gzip_verbatim_without_decoding_or_hashing(
    store: Store,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    compressed: bytes,
    state_name: str,
    status: str,
) -> None:
    path = tmp_path / "legacy.jsonl.gz"
    path.write_bytes(compressed)
    index = make_index(run_rows(FIRST))
    state: State = {
        FIRST: {
            "status": status,
            "sha256": "deliberately-not-the-content-hash",
            "bytes": 123,
        }
    }

    def unexpected_processing(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("legacy import must only copy compressed bytes")

    with monkeypatch.context() as patch:
        patch.setattr(gzip, "decompress", unexpected_processing)
        patch.setattr(gzip, "open", unexpected_processing)
        patch.setattr(hashlib, "sha256", unexpected_processing)
        store.initialize(
            index, state, state_name, journals=((key, path.read_bytes()) for key in (FIRST,))
        )

    assert store.initialized
    assert store.load(state_name) == (index, state)
    assert store.journal_count() == 1
    assert store.read_journal(FIRST) == compressed
    assert path.read_bytes() == compressed
    path.unlink()
    with closing(Store(tmp_path / DATABASE_NAME)) as reopened:
        assert reopened.load(state_name) == (index, state)
        assert reopened.read_journal(FIRST) == compressed


def test_initialize_retains_state_when_no_journal_is_provided(store: Store) -> None:
    index = make_index(run_rows(FIRST, SECOND))
    state: State = {
        FIRST: {"status": "ready", "sha256": "saved-hash"},
        SECOND: {"status": "pending", "reason": "retry_later"},
    }

    store.initialize(index, state, POLICY, journals=iter(()))

    assert store.initialized
    assert store.load(POLICY) == (index, state)
    assert store.journal_count() == 0
    assert not store.has_journal(FIRST)


@pytest.mark.parametrize("error_type", [OSError, PermissionError])
def test_legacy_read_failure_rolls_back_marker_rows_and_blobs_then_can_retry(
    store: Store,
    tmp_path: Path,
    error_type: type[OSError],
) -> None:
    first_path = tmp_path / "first.gz"
    second_path = tmp_path / "second.gz"
    first_bytes = gzip.compress(b"first legacy journal", mtime=0)
    second_bytes = gzip.compress(b"second legacy journal", mtime=0)
    first_path.write_bytes(first_bytes)
    second_path.write_bytes(second_bytes)
    index = make_index(run_rows(FIRST, SECOND))
    state: State = {
        FIRST: {"status": "ready"},
        SECOND: {"status": "ready"},
    }
    reads: list[Path] = []
    statements: list[str] = []

    def journals(*, fail: bool) -> Iterator[tuple[str, bytes]]:
        for key, path in ((FIRST, first_path), (SECOND, second_path)):
            reads.append(path)
            if fail and path == second_path:
                raise error_type("legacy_read_failed")
            yield key, path.read_bytes()

    store.connection.set_trace_callback(statements.append)
    try:
        with pytest.raises(error_type, match="legacy_read_failed"):
            store.initialize(index, state, POLICY, journals=journals(fail=True))
    finally:
        store.connection.set_trace_callback(None)

    assert reads == [first_path, second_path]
    assert any(sql.startswith("INSERT INTO journals ") for sql in statements)
    assert "ROLLBACK" in statements
    assert not store.initialized
    assert not store.connection.in_transaction
    for table in ("settings", "index_metadata", "index_runs", "source_state", "journals"):
        assert store.connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
    assert first_path.read_bytes() == first_bytes
    assert second_path.read_bytes() == second_bytes

    store.initialize(index, state, POLICY, journals=journals(fail=False))

    assert store.initialized
    assert store.load(POLICY) == (index, state)
    assert store.journal_count() == 2
    assert store.read_journal(FIRST) == first_bytes
    assert store.read_journal(SECOND) == second_bytes


def test_commit_writes_only_updated_keys_and_skips_unchanged_metadata(store: Store) -> None:
    runs = run_rows(FIRST, SECOND)
    index = make_index(runs)
    state: State = {FIRST: {"status": "pending"}, SECOND: {"status": "pending"}}
    store.initialize(index, state, POLICY)
    runs[FIRST]["floors_reached"] = 42
    runs[SECOND]["floors_reached"] = 99
    state[FIRST] = {"status": "ready"}
    state[SECOND] = {"status": "rejected", "reason": "not_committed"}
    index["_updated_keys"] = [FIRST]
    statements: list[str] = []
    before = store.connection.total_changes
    store.connection.set_trace_callback(statements.append)
    try:
        store.commit(index, index_keys=[FIRST], state=state, state_keys=[FIRST])
    finally:
        store.connection.set_trace_callback(None)

    assert store.connection.total_changes - before == 2
    for table in ("index_runs", "source_state"):
        writes = [sql for sql in statements if sql.startswith(f"INSERT INTO {table} ")]
        assert len(writes) == 1
        assert FIRST in writes[0]
        assert SECOND not in writes[0]
    assert not any("INSERT INTO index_metadata " in sql for sql in statements)
    assert not any("INSERT INTO journals " in sql for sql in statements)
    expected_runs = run_rows(FIRST, SECOND)
    expected_runs[FIRST]["floors_reached"] = 42
    assert store.load(POLICY) == (
        make_index(expected_runs),
        {FIRST: {"status": "ready"}, SECOND: {"status": "pending"}},
    )

    before = store.connection.total_changes
    store.commit(index, state=state)
    assert store.connection.total_changes == before


@pytest.mark.parametrize("failure", ["state", "journal"])
def test_commit_fk_failure_rolls_back_index_state_and_blob_together(
    store: Store, failure: Literal["state", "journal"]
) -> None:
    runs = run_rows(FIRST)
    index = make_index(runs)
    state: State = {FIRST: {"status": "pending"}}
    store.initialize(index, state, POLICY)
    old_body = gzip.compress(b"original", mtime=0)
    store.commit(index, journals={FIRST: old_body})
    baseline = store.load(POLICY)
    runs[FIRST]["floors_reached"] = 42
    runs.update(run_rows(SECOND))
    index["page"] = 2
    index["complete"] = False
    state[FIRST] = {"status": "ready"}
    state[SECOND] = {"status": "ready"}
    journals = {FIRST: gzip.compress(b"replacement", mtime=0), SECOND: b"new blob"}
    if failure == "state":
        state[ORPHAN] = {"status": "ready"}
    else:
        journals[ORPHAN] = b"orphan blob"

    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY constraint failed"):
        store.commit(
            index,
            index_keys=[FIRST, SECOND],
            state=state,
            state_keys=list(state),
            journals=journals,
        )

    assert store.initialized
    assert not store.connection.in_transaction
    assert store.load(POLICY) == baseline
    assert store.read_journal(FIRST) == old_body
    assert store.journal_count() == 1
    assert not store.has_journal(SECOND)
    assert not store.has_journal(ORPHAN)

    state.pop(ORPHAN, None)
    journals.pop(ORPHAN, None)
    store.commit(
        index,
        index_keys=[FIRST, SECOND],
        state=state,
        state_keys=list(state),
        journals=journals,
    )
    assert store.load(POLICY) == (index, state)
    assert store.journal_count() == 2
    assert store.read_journal(FIRST) == journals[FIRST]
    assert store.read_journal(SECOND) == journals[SECOND]


def test_read_journal_raises_key_error_for_missing_body(store: Store) -> None:
    store.initialize(make_index(run_rows(FIRST)), {FIRST: {"status": "pending"}}, POLICY)

    for key in (FIRST, ORPHAN):
        assert not store.has_journal(key)
        with pytest.raises(KeyError) as caught:
            store.read_journal(key)
        assert caught.value.args == (key,)


@pytest.mark.parametrize("operation", ["check_policy", "load"])
def test_other_policy_is_rejected_without_modifying_existing_data(
    store: Store, operation: Literal["check_policy", "load"]
) -> None:
    index = make_index(run_rows(FIRST))
    state: State = {FIRST: {"status": "pending"}}
    store.initialize(index, state, POLICY)
    before = store.connection.total_changes

    with pytest.raises(ValueError, match="^dataset_policy_mismatch_use_separate_output$"):
        if operation == "check_policy":
            store.check_policy("archive-state.json")
        else:
            store.load("archive-state.json")

    assert store.connection.total_changes == before
    assert store.load(POLICY) == (index, state)


def test_future_schema_version_is_rejected_without_changing_database(tmp_path: Path) -> None:
    path = tmp_path / DATABASE_NAME
    future_version = SCHEMA_VERSION + 1
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(f"PRAGMA user_version = {future_version}")
        connection.execute("CREATE TABLE future_data (value TEXT)")
        connection.execute("INSERT INTO future_data VALUES ('preserve me')")
        connection.commit()

    with pytest.raises(ValueError, match="^unsupported_acquisition_schema_version$"):
        Store(path)

    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == future_version
        assert connection.execute("SELECT value FROM future_data").fetchall() == [("preserve me",)]
        assert connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall() == [("future_data",)]

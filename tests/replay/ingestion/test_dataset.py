"""DB-only acquisition contracts exercised through the public local commands."""

import gzip
import json
import sqlite3
import sys
from collections.abc import Callable, Iterable, Mapping
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, Protocol
from urllib.parse import parse_qs, urlparse

import pytest

from replay.ingestion import acquisition, archive, dataset, download, journal
from replay.ingestion.store import DATABASE_NAME, Row, State, Store

type Mode = Literal["download", "archive"]
type Payload = bytes | Exception


class Checker(Protocol):
    reason: str | None

    def feed(self, data: bytes) -> None: ...

    def finish(self) -> str | None: ...


@dataclass
class SourceAPI:
    rows: State
    payloads: list[Payload]
    page_size: int = 100
    requests: list[str] = field(default_factory=list)
    interrupt_page: int | None = None


def source(version: int = 7, **extra: object) -> bytes:
    header: Row = dict(
        t="header",
        build_id="v0.111.0",
        build_id_full="v0.111.0+test",
        replay_version=version,
        player_count=1,
        mods=[],
        modifiers=[],
        game_mode="standard",
        floor=0,
    )
    header.update(extra)
    return json.dumps(header).encode() + b'\n{"t":"end","capture_status":"complete"}\n'


def policy_name(mode: Mode) -> str:
    return "archive-state.json" if mode == "archive" else "screening.json"


def setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payloads: list[Payload],
    *,
    mode: Mode = "download",
    indexed: int | None = None,
    complete: bool = True,
    page_size: int = 100,
    reverse_index: bool = False,
) -> SourceAPI:
    rows: State = {
        f"{i:016x}": {
            "run_hash": f"{i:016x}",
            "build_id": "v0.111.0",
            "submitted_at": (datetime(2026, 10, 20, tzinfo=UTC) - timedelta(days=i)).isoformat(),
        }
        for i in range(1, len(payloads) + 1)
    }
    api = SourceAPI(rows, payloads, page_size)
    selected = list(rows.items())
    if indexed is not None:
        selected = selected[-indexed:] if indexed else []
    if reverse_index:
        selected.reverse()
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        if not store.initialized:
            store.initialize(
                dict(
                    filters={"build_id": "v0.111.0", "players": 1},
                    runs=dict(selected),
                    complete=complete,
                    page=1,
                    **{"pass": 2 if complete else 0},
                ),
                {},
                policy_name(mode),
            )

    class Client:
        rate = 15
        api_key = None

        def __init__(
            self,
            *args: object,
            journal_factory: Callable[[str | None], Checker],
            **kwargs: object,
        ) -> None:
            self.factory = journal_factory

        def request(
            self,
            route: str,
            **kwargs: object,
        ) -> tuple[bytes, Checker | None, dict[str, str], bool]:
            api.requests.append(route)
            if route.startswith("/api/replays?"):
                page = int(parse_qs(urlparse(route).query)["page"][0])
                if page == api.interrupt_page:
                    raise KeyboardInterrupt
                offset = (page - 1) * api.page_size
                return (
                    json.dumps(
                        dict(
                            runs=list(rows.values())[offset : offset + api.page_size],
                            total=len(rows),
                            per_page=api.page_size,
                        )
                    ).encode(),
                    None,
                    {},
                    False,
                )
            body = payloads[int(route.split("/")[-2], 16) - 1]
            if isinstance(body, Exception):
                raise body
            build = kwargs["listed_build"]
            assert isinstance(build, str)
            checker = self.factory(build)
            checker.feed(gzip.decompress(body) if body.startswith(b"\x1f\x8b") else body)
            checker.reason = checker.reason or checker.finish()
            return body, checker, {}, bool(checker.reason)

    monkeypatch.setattr(acquisition, "Client", Client)
    return api


def run(monkeypatch: pytest.MonkeyPatch, path: Path, mode: Mode = "download", *extra: str) -> None:
    argv = [mode, "--output", str(path)]
    if mode == "archive":
        argv += ["--game-version", "v0.111.0"]
    monkeypatch.setattr(sys, "argv", [*argv, *extra])
    (download if mode == "download" else archive).main()


def read(path: Path, mode: Mode = "download") -> tuple[Row, State]:
    with closing(Store(path / DATABASE_NAME)) as store:
        return store.load(policy_name(mode))


def object_row(value: object) -> Row:
    assert isinstance(value, dict)
    result: Row = {}
    for key, item in value.items():
        assert isinstance(key, str)
        result[key] = item
    return result


def summary(capsys: pytest.CaptureFixture[str]) -> Row:
    value: object = json.loads(capsys.readouterr().out)
    return object_row(value)


def assert_db_only(path: Path, mode: Mode = "download") -> None:
    allowed = {
        DATABASE_NAME,
        "ingestion.lock",
        "archive.lock" if mode == "archive" else "download.lock",
    }
    assert {entry.name for entry in path.iterdir()} <= allowed
    assert all(
        "path" not in value and "_compressed" not in value for value in read(path, mode)[1].values()
    )


def forbidden_parse(*args: object, **kwargs: object) -> None:
    pytest.fail("resume must not parse a completed stored journal")


@pytest.mark.parametrize("mode", ["download", "archive"])
@pytest.mark.parametrize("compressed", [False, True])
def test_download_stores_gzip_blob_and_state_without_raw_or_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: Mode,
    compressed: bool,
) -> None:
    raw = source()
    body = gzip.compress(raw, mtime=123) if compressed else raw
    api = setup(tmp_path, monkeypatch, [body], mode=mode)
    run(monkeypatch, tmp_path, mode)
    key = next(iter(api.rows))
    state = read(tmp_path, mode)[1]
    assert state[key]["status"] == ("archived" if mode == "archive" else "ready")
    assert state[key]["bytes"] == len(raw)
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        saved = store.read_journal(key)
        assert gzip.decompress(saved) == raw
        if compressed:
            assert saved == body
    assert_db_only(tmp_path, mode)


def test_archive_screens_sources_in_database_without_training_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good = source()
    console = good.replace(b'{"t":"end"', b'{"t":"console"}\n{"t":"end"')
    incomplete = good.replace(b'"complete"', b'"truncated"')
    payloads: list[Payload] = [good, console, incomplete, source(mods=[{}])]
    api = setup(tmp_path, monkeypatch, payloads, mode="archive")
    run(monkeypatch, tmp_path, "archive", "--recorder-version", "7")
    state = read(tmp_path, "archive")[1]
    keys = list(api.rows)
    assert all(value["status"] == "archived" for value in state.values())
    assert object_row(state[keys[0]]["screening"])["status"] == "ready"
    assert object_row(state[keys[1]]["screening"])["reason"] == "excluded_console_commands"
    assert object_row(state[keys[2]]["screening"])["reason"] == "incomplete_capture"
    assert object_row(state[keys[3]]["screening"])["status"] == "pending"
    assert all(value["training_eligible"] is False for value in state.values())
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        for key, raw in zip(keys, payloads, strict=True):
            assert gzip.decompress(store.read_journal(key)) == raw
    api.requests.clear()
    monkeypatch.setattr(journal, "stored_journal", forbidden_parse)
    run(monkeypatch, tmp_path, "archive", "--recorder-version", "7")
    assert api.requests == []
    assert read(tmp_path, "archive")[1] == state
    assert_db_only(tmp_path, "archive")


@pytest.mark.parametrize("mode", ["download", "archive"])
def test_resume_redownloads_missing_blob_and_does_not_parse_existing_blob(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: Mode,
) -> None:
    api = setup(tmp_path, monkeypatch, [source(), source()], mode=mode)
    first, second = api.rows
    status = "archived" if mode == "archive" else "ready"
    state: State = {
        key: dict(
            status=status,
            bytes=123,
            header={"replay_version": 7},
            screening={"status": "ready", "screening_version": 2},
        )
        for key in api.rows
    }
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        index, _ = store.load(policy_name(mode))
        store.commit(
            index, state=state, state_keys=state, journals={second: b"invalid gzip, trusted"}
        )
    monkeypatch.setattr(journal, "stored_journal", forbidden_parse)
    run(monkeypatch, tmp_path, mode)
    assert api.requests == [f"/api/runs/{first}/replay"]
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        assert gzip.decompress(store.read_journal(first)) == source()
        assert store.read_journal(second) == b"invalid gzip, trusted"
    api.requests.clear()
    run(monkeypatch, tmp_path, mode)
    assert api.requests == []
    assert_db_only(tmp_path, mode)


def test_archive_scope_can_narrow_and_expand_without_losing_blobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = setup(tmp_path, monkeypatch, [source(6), source(7)], mode="archive")
    first, second = api.rows
    run(monkeypatch, tmp_path, "archive")
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        bodies = {key: store.read_journal(key) for key in api.rows}
    api.requests.clear()
    run(monkeypatch, tmp_path, "archive", "--recorder-version", "7")
    state = read(tmp_path, "archive")[1]
    assert state[first]["status"] == "out_of_scope"
    assert state[first]["reason"] == "outside_recorder_versions"
    assert state[second]["status"] == "archived"
    run(monkeypatch, tmp_path, "archive")
    assert api.requests == []
    assert all(value["status"] == "archived" for value in read(tmp_path, "archive")[1].values())
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        assert {key: store.read_journal(key) for key in api.rows} == bodies
    assert_db_only(tmp_path, "archive")


def test_archive_backfills_screening_from_blob_without_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = setup(tmp_path, monkeypatch, [source()], mode="archive")
    run(monkeypatch, tmp_path, "archive")
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        index, state = store.load(policy_name("archive"))
        for value in state.values():
            value.pop("screening")
        store.commit(index, state=state, state_keys=state)
    api.requests.clear()
    run(monkeypatch, tmp_path, "archive")
    assert api.requests == []
    state = read(tmp_path, "archive")[1]
    assert all(object_row(value["screening"])["status"] == "ready" for value in state.values())


def test_download_budget_keeps_completed_database_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    api = setup(tmp_path, monkeypatch, [source()] * 4)
    last = list(api.rows)[-1]
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        index, _ = store.load(policy_name("download"))
        store.commit(
            index,
            state={last: {"status": "ready", "bytes": len(source())}},
            state_keys=[last],
            journals={last: gzip.compress(source())},
        )
    run(monkeypatch, tmp_path, "download", "--workers", "2", "--max-downloads", "1")
    assert len(api.requests) == 1
    assert sum(value["status"] == "ready" for value in read(tmp_path)[1].values()) == 2
    assert summary(capsys)["phase"] == "download_budget_reached"
    assert_db_only(tmp_path)


def test_archive_refresh_discovers_new_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = setup(tmp_path, monkeypatch, [source(), source()], mode="archive", indexed=1)
    run(monkeypatch, tmp_path, "archive", "--refresh-index", "--recorder-version", "7")
    assert len(read(tmp_path, "archive")[1]) == 2
    assert sum(route.startswith("/api/replays?") for route in api.requests) == 1
    assert "refresh_known" not in read(tmp_path, "archive")[0]


def test_unavailable_is_terminal_and_errors_remain_retryable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    setup(tmp_path, monkeypatch, [ValueError("http_404_curl_0"), ValueError("missing_end")])
    run(monkeypatch, tmp_path)
    state = read(tmp_path)[1]
    assert state["0000000000000001"]["status"] == "unavailable"
    assert state["0000000000000002"]["status"] == "pending"
    assert summary(capsys)["phase"] == "finished_with_pending"
    api = setup(tmp_path, monkeypatch, [source(), source()])
    run(monkeypatch, tmp_path)
    assert api.requests == ["/api/runs/0000000000000002/replay"]


def test_consecutive_errors_preserve_all_completed_batch_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    setup(tmp_path, monkeypatch, [ValueError("missing_end")] * 8)
    with pytest.raises(RuntimeError, match="Five consecutive"):
        run(monkeypatch, tmp_path, "download", "--workers", "4")
    assert len(read(tmp_path)[1]) == 8
    assert "连续失败，已暂停" in capsys.readouterr().err
    assert_db_only(tmp_path)


def test_dataset_modes_cannot_overwrite_each_other(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup(tmp_path, monkeypatch, [source()])
    run(monkeypatch, tmp_path)
    before = read(tmp_path)
    with pytest.raises(ValueError, match="dataset_policy_mismatch"):
        run(monkeypatch, tmp_path, "archive")
    assert read(tmp_path) == before


def test_stored_index_hash_is_validated_before_requests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = setup(tmp_path, monkeypatch, [])
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        index, _ = store.load(policy_name("download"))
        index["runs"] = {"../escape": {"run_hash": "../escape", "build_id": "v0.111.0"}}
        store.commit(index, index_keys=["../escape"])
    with pytest.raises(ValueError, match="invalid_run_hash"):
        run(monkeypatch, tmp_path)
    assert api.requests == []


def dated_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payloads: list[Payload]
) -> SourceAPI:
    return setup(tmp_path, monkeypatch, payloads, mode="archive", reverse_index=True)


def test_old_version_streak_stops_and_resume_can_disable_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    api = dated_setup(tmp_path, monkeypatch, [source(7), source(6), source(5), source(7)])
    args = ("--recorder-version", "7", "--workers", "1", "--old-version-streak", "2")
    run(monkeypatch, tmp_path, "archive", *args)
    assert len(api.requests) == 3
    assert "0000000000000004" not in read(tmp_path, "archive")[1]
    report = summary(capsys)
    assert report["phase"] == "old_version_boundary_reached"
    assert object_row(report["early_stop"])["unprocessed"] == 1
    acquisition_state = object_row(read(tmp_path, "archive")[0]["acquisition"])
    assert object_row(acquisition_state["early_stop"])["exhaustive"] is False
    api.requests.clear()
    run(monkeypatch, tmp_path, "archive", *args)
    assert not api.requests
    run(monkeypatch, tmp_path, "archive", "--recorder-version", "7", "--old-version-streak", "0")
    assert api.requests == ["/api/runs/0000000000000004/replay"]
    assert object_row(read(tmp_path, "archive")[0]["acquisition"])["early_stop"] is None


@pytest.mark.parametrize(
    "middle", [source(7), source(8), ValueError("http_404_curl_0"), ValueError("missing_end")]
)
def test_newer_version_or_unknown_outcome_breaks_old_streak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    middle: Payload,
) -> None:
    api = dated_setup(tmp_path, monkeypatch, [source(6), middle, source(6), source(7)])
    run(
        monkeypatch,
        tmp_path,
        "archive",
        "--recorder-version",
        "7",
        "--workers",
        "1",
        "--old-version-streak",
        "2",
    )
    assert len(api.requests) == 4
    assert object_row(read(tmp_path, "archive")[0]["acquisition"])["early_stop"] is None


def test_missing_dates_cannot_trigger_early_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = setup(tmp_path, monkeypatch, [source(6), source(6), source(7)], mode="archive")
    for value in api.rows.values():
        value.pop("submitted_at")
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        index, _ = store.load(policy_name("archive"))
        index["runs"] = api.rows
        store.commit(index, index_keys=api.rows)
    run(
        monkeypatch,
        tmp_path,
        "archive",
        "--recorder-version",
        "7",
        "--workers",
        "1",
        "--old-version-streak",
        "2",
    )
    assert len(api.requests) == 3


def test_new_v7_in_same_inflight_batch_resets_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = dated_setup(
        tmp_path, monkeypatch, [source(6), source(6), source(6), source(7), source(7)]
    )
    run(
        monkeypatch,
        tmp_path,
        "archive",
        "--recorder-version",
        "7",
        "--workers",
        "4",
        "--old-version-streak",
        "2",
    )
    assert len(api.requests) == 5
    assert (
        sum(value["status"] == "archived" for value in read(tmp_path, "archive")[1].values()) == 2
    )


def test_index_checkpoints_write_only_current_page_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    api = setup(tmp_path, monkeypatch, [source(), source()], indexed=0, complete=False, page_size=1)
    statements: list[str] = []

    class TracedStore(Store):
        def __init__(self, path: Path) -> None:
            super().__init__(path)
            self.connection.set_trace_callback(statements.append)

    monkeypatch.setattr(dataset, "Store", TracedStore)
    run(monkeypatch, tmp_path, "download", "--max-downloads", "0")
    writes = [sql for sql in statements if sql.startswith("INSERT INTO index_runs ")]
    assert len(writes) == 4
    for sql, key in zip(writes, list(api.rows) * 2, strict=True):
        assert key in sql
        assert all(other not in sql for other in api.rows if other != key)
    assert not any(sql.startswith("INSERT INTO source_state ") for sql in statements)
    assert not any(sql.startswith("INSERT INTO journals ") for sql in statements)
    index, state = read(tmp_path)
    assert "_updated_keys" not in index
    assert index["complete"] is True
    assert state == {}
    assert summary(capsys)["index_pass"] == 2
    assert_db_only(tmp_path)


@pytest.mark.parametrize("completed", [True, False])
def test_interrupted_refresh_preserves_original_boundary_until_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    completed: bool,
) -> None:
    api = setup(
        tmp_path,
        monkeypatch,
        [source()] * 4,
        mode="archive",
        indexed=1,
        complete=completed,
        page_size=1,
    )
    expected = list(object_row(read(tmp_path, "archive")[0]["runs"])) if completed else None
    api.interrupt_page = 2
    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            run(monkeypatch, tmp_path, "archive", "--refresh-index", "--max-downloads", "0")
        index, state = read(tmp_path, "archive")
        assert index.get("refresh_known") == expected
        assert index["complete"] is False
        assert index["page"] == 2
        assert len(object_row(index["runs"])) == 2
        assert state == {}
    api.interrupt_page = None
    api.requests.clear()
    run(monkeypatch, tmp_path, "archive", "--refresh-index", "--max-downloads", "0")
    pages = [int(parse_qs(urlparse(route).query)["page"][0]) for route in api.requests]
    assert pages == [1, 2, 3, 4] * (1 if completed else 2)
    index = read(tmp_path, "archive")[0]
    assert index["complete"] is True
    assert "refresh_known" not in index


def test_body_commit_fk_failure_does_not_publish_success_and_is_retryable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = setup(tmp_path, monkeypatch, [source()])
    original_commit = Store.commit

    def fail_blob_commit(
        self: Store,
        index: Mapping[str, object],
        *,
        index_keys: Iterable[str] = (),
        state: Mapping[str, Row] | None = None,
        state_keys: Iterable[str] = (),
        journals: Mapping[str, bytes] | None = None,
    ) -> None:
        bodies = dict(journals or {})
        if bodies:
            bodies["00000000000000ff"] = b"orphan body"
        original_commit(
            self, index, index_keys=index_keys, state=state, state_keys=state_keys, journals=bodies
        )

    with monkeypatch.context() as patch:
        patch.setattr(Store, "commit", fail_blob_commit)
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            run(monkeypatch, tmp_path)
    assert read(tmp_path)[1] == {}
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        assert store.journal_count() == 0
    assert_db_only(tmp_path)
    api.requests.clear()
    run(monkeypatch, tmp_path)
    assert api.requests == [f"/api/runs/{next(iter(api.rows))}/replay"]
    assert next(iter(read(tmp_path)[1].values()))["status"] == "ready"


def test_fresh_dataset_creates_database_without_legacy_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = setup(tmp_path, monkeypatch, [source()])
    (tmp_path / DATABASE_NAME).unlink()
    run(monkeypatch, tmp_path)
    assert len(read(tmp_path)[1]) == 1
    assert sum(route.startswith("/api/replays?") for route in api.requests) == 2
    assert_db_only(tmp_path)


@pytest.mark.parametrize(
    "legacy_name",
    [
        "index.json",
        "screening.json",
        "archive-state.json",
        "manifest.json",
        "archive-manifest.json",
        "candidates-manifest.json",
    ],
)
def test_legacy_directory_requires_explicit_migration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    legacy_name: str,
) -> None:
    api = setup(tmp_path, monkeypatch, [source()])
    (tmp_path / DATABASE_NAME).unlink()
    legacy = tmp_path / legacy_name
    legacy.write_text(json.dumps({"legacy": "must be migrated explicitly"}))
    before = legacy.read_bytes()
    with pytest.raises(ValueError, match="legacy_dataset_migration_required"):
        run(monkeypatch, tmp_path)
    assert api.requests == []
    assert legacy.read_bytes() == before
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        assert not store.initialized
        assert store.journal_count() == 0


def test_failed_page_checkpoint_retains_rows_when_interrupt_checkpoint_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = setup(tmp_path, monkeypatch, [source(), source()], indexed=0, complete=False, page_size=1)
    original_commit = Store.commit
    failed = False

    def commit(
        self: Store,
        index: Mapping[str, object],
        *,
        index_keys: Iterable[str] = (),
        state: Mapping[str, Row] | None = None,
        state_keys: Iterable[str] = (),
        journals: Mapping[str, bytes] | None = None,
    ) -> None:
        nonlocal failed
        keys = tuple(index_keys)
        if keys and not failed:
            failed = True
            raise sqlite3.OperationalError("temporary_commit_failure")
        original_commit(
            self, index, index_keys=keys, state=state, state_keys=state_keys, journals=journals
        )

    monkeypatch.setattr(Store, "commit", commit)
    with pytest.raises(sqlite3.OperationalError, match="temporary_commit_failure"):
        run(monkeypatch, tmp_path)
    index, state = read(tmp_path)
    assert index["page"] == 2
    assert list(object_row(index["runs"])) == [next(iter(api.rows))]
    assert state == {}


@pytest.mark.parametrize("compressed", [False, True])
def test_archive_retains_invalid_json_evidence_without_pending_or_training_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    compressed: bool,
) -> None:
    from replay.source.storage import read_manifest

    good = source(character="IRONCLAD")
    # A real source contained a complete line of 8669 NUL bytes after valid events.
    # json.loads(bytes) misidentifies this line as truncated UTF-32.
    raw = good.replace(b'{"t":"end"', bytes(8669) + b'\n{"t":"end"')
    payload = gzip.compress(raw) if compressed else raw
    api = setup(tmp_path, monkeypatch, [payload, good], mode="archive")
    run(monkeypatch, tmp_path, "archive", "--recorder-version", "7")
    bad_key, good_key = api.rows
    state = read(tmp_path, "archive")[1]
    assert state[bad_key]["status"] == "archived"
    screening = object_row(state[bad_key]["screening"])
    assert screening["status"] == "rejected"
    assert screening["reason"] == "invalid_journal_json"
    assert screening["invalid_json_lines"] == 1
    assert screening["first_invalid_json_line"] == 2
    assert summary(capsys)["phase"] == "finished"
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        assert gzip.decompress(store.read_journal(bad_key)) == raw
    manifest = read_manifest(tmp_path / DATABASE_NAME)
    assert [row["run_hash"] for row in manifest["runs"]] == [good_key]
    with pytest.raises(ValueError):
        journal.stored_journal(
            gzip.compress(raw), "v0.111.0", journal_factory=journal.TrainingJournal
        )

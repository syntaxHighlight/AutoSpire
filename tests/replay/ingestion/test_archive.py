"""Raw archives preserve evidence without expanding training admission."""

import gzip
import hashlib
import json
import sys
from contextlib import closing

import pytest

from replay.ingestion import archival, archive
from replay.ingestion.dataset import apply_time_window
from replay.ingestion.journal import ArchiveJournal, stored_journal
from replay.ingestion.store import DATABASE_NAME, Store


def journal(version=6, game="v0.111.0", **extra):
    return dict(
        t="header",
        replay_version=version,
        build_id=game,
        build_id_full=game + "+test",
        player_count=1,
        **extra,
    )


@pytest.mark.parametrize("version", [6, 7])
@pytest.mark.parametrize("game", ["v0.110.0", "v0.111.0"])
def test_archive_retains_mods_console_and_incomplete_capture(version, game):
    h = journal(version, game, mods=[{"affects_gameplay": True}])
    events = [h, {"t": "console"}, {"t": "end", "capture_status": "truncated"}]
    raw = b"\n".join(json.dumps(e).encode() for e in events)
    checker = ArchiveJournal(game)
    for start in range(0, len(raw), 11):
        checker.feed(raw[start : start + 11])
    assert checker.finish() is None
    assert checker.digest.hexdigest() == hashlib.sha256(raw).hexdigest()
    metadata = archival.source_metadata(checker)
    assert metadata["console_events"] == 1
    assert metadata["capture_status"] == "truncated"
    assert metadata["training_eligible"] is False
    assert metadata["eligibility_assessed"] is False


@pytest.mark.parametrize(
    "version,game,reason",
    [
        (5, "v0.111.0", "outside_recorder_versions"),
        (7, "v0.110.0", "outside_game_version"),
    ],
)
def test_archive_stops_outside_requested_scope(version, game, reason):
    checker = ArchiveJournal("v0.111.0")
    checker.feed(json.dumps(journal(version, game)).encode() + b"\n")
    assert checker.reason == reason


def test_missing_environment_and_end_are_explicit_unassessed_archive():
    checker = ArchiveJournal("v0.111.0")
    checker.feed(json.dumps(journal()).encode())
    assert checker.finish() is None
    assert "mods" not in checker.header
    assert archival.source_metadata(checker)["has_end"] is False


@pytest.mark.parametrize(
    "extra,events,status,reason",
    [
        ({}, [{"t": "end", "capture_status": "complete"}], "ready", None),
        ({"mods": [{"affects_gameplay": True}]}, [], "rejected", "declared_gameplay_mod"),
        ({"modifiers": ["test"]}, [], "rejected", "unsupported_run_modifiers"),
        ({"floor": 1}, [], "rejected", "excluded_missing_run_start"),
        ({}, [{"t": "resume"}], "rejected", "excluded_missing_run_start"),
        ({}, [], "pending", "missing_end"),
        ({}, [{"t": "end"}], "pending", "missing_capture_status"),
    ],
)
def test_archive_screening_with_chunked_input(extra, events, status, reason):
    header = journal(7, mods=[], modifiers=[], floor=0, game_mode="standard")
    header.update(extra)
    raw = b"\n".join(json.dumps(event).encode() for event in [header, *events])
    checker = ArchiveJournal("v0.111.0", recorder_versions=(7,))
    for offset in range(0, len(raw), 11):
        checker.feed(raw[offset : offset + 11])
    assert checker.finish() is None
    assert checker.screening["status"] == status
    assert checker.screening.get("reason") == reason
    assert checker.size == len(raw)
    assert checker.digest.hexdigest() == hashlib.sha256(raw).hexdigest()


def test_stored_archive_rescreens_original_compressed_content() -> None:
    raw = json.dumps(journal()).encode() + b"\n"
    assert (
        stored_journal(gzip.compress(raw), "v0.111.0", journal_factory=ArchiveJournal).header[
            "replay_version"
        ]
        == 6
    )


def test_out_of_scope_stored_journal_keeps_header_reason() -> None:
    raw = json.dumps(journal(5)).encode() + b'\n{"t":"map"}\n{"t":"end"}\n'
    assert (
        stored_journal(gzip.compress(raw), "v0.111.0", journal_factory=ArchiveJournal).reason
        == "outside_recorder_versions"
    )


def test_time_window_checks_each_date_not_position_or_first_v5():
    index = {
        "runs": {
            "old": {"submitted_at": "2026-09-26T23:59:59"},
            "boundary": {"submitted_at": "2026-09-27T00:00:00Z"},
            "late_append": {"submitted_at": "2026-10-06T12:00:00+00:00"},
            "unknown": {},
        }
    }
    state = {}
    apply_time_window(index, state, "2026-09-27T00:00:00Z")
    assert set(state) == {"old"}
    assert state["old"]["status"] == "outside_time_window"
    apply_time_window(index, state, "2026-09-26T00:00:00Z")
    assert state["old"]["status"] == "pending"


def test_archive_database_does_not_promote_sources_to_training(tmp_path, monkeypatch):
    raw = json.dumps(journal()).encode() + b'\n{"t":"end"}\n'
    key = "1234567890abcdef"
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        store.initialize(
            {
                "filters": {"build_id": "v0.111.0", "players": 1},
                "complete": True,
                "page": 1,
                "pass": 2,
                "runs": {key: {"run_hash": key, "build_id": "v0.111.0"}},
            },
            {
                key: dict(
                    status="archived",
                    bytes=len(raw),
                    header=journal(),
                    training_eligible=False,
                    eligibility_assessed=False,
                    screening={"status": "rejected", "screening_version": 2},
                )
            },
            "archive-state.json",
            journals=[(key, gzip.compress(raw))],
        )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "archive",
            "--output",
            str(tmp_path),
            "--game-version",
            "v0.111.0",
        ],
    )
    archive.main()
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        _, state = store.load("archive-state.json")
        assert state[key]["status"] == "archived"
        assert state[key]["training_eligible"] is False
        assert state[key]["eligibility_assessed"] is False
        assert gzip.decompress(store.read_journal(key)) == raw
    assert not list(tmp_path.glob("*.json"))
    assert not (tmp_path / "raw").exists()


def test_rejected_stored_archive_still_checks_gzip_suffix_and_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from replay.ingestion import journal as scanner

    raw = json.dumps(journal(5)).encode() + b'\n{"t":"map"}\n'
    compressed = gzip.compress(raw)
    with pytest.raises(gzip.BadGzipFile):
        stored_journal(compressed[:-8] + bytes(8), "v0.111.0", journal_factory=ArchiveJournal)
    monkeypatch.setattr(scanner, "LIMIT", len(raw) - 1)
    with pytest.raises(ValueError, match="stored_size_limit"):
        stored_journal(compressed, "v0.111.0", journal_factory=ArchiveJournal)

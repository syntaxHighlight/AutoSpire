"""Raw archives preserve evidence without expanding training admission."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

from autospire.replay.ingestion import archival, archive
from autospire.replay.ingestion.dataset import apply_time_window
from autospire.replay.ingestion.journal import ArchiveJournal, cached_journal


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


def test_cached_archive_checks_original_content_hash(tmp_path):
    raw = json.dumps(journal()).encode() + b"\n"
    path = tmp_path / "source.gz"
    path.write_bytes(gzip.compress(raw))
    row = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
    assert (
        cached_journal(
            Path(row["path"]), row["sha256"], "v0.111.0", journal_factory=ArchiveJournal
        ).header["replay_version"]
        == 6
    )
    row["sha256"] = "wrong"
    with pytest.raises(ValueError, match="checksum_mismatch"):
        cached_journal(Path(row["path"]), row["sha256"], "v0.111.0", journal_factory=ArchiveJournal)


def test_out_of_scope_cached_journal_keeps_header_reason(tmp_path):
    raw = json.dumps(journal(5)).encode() + b'\n{"t":"map"}\n{"t":"end"}\n'
    path = tmp_path / "source.gz"
    path.write_bytes(gzip.compress(raw))
    row = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
    assert (
        cached_journal(
            Path(row["path"]), row["sha256"], "v0.111.0", journal_factory=ArchiveJournal
        ).reason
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


def test_archive_manifest_cannot_be_confused_with_training_manifest(tmp_path, monkeypatch):
    raw = json.dumps(journal()).encode() + b'\n{"t":"end"}\n'
    source = tmp_path / "source.gz"
    source.write_bytes(gzip.compress(raw))
    key = "1234567890abcdef"
    index = tmp_path / "source-index.json"
    index.write_text(
        json.dumps(
            {
                "filters": {"build_id": "v0.111.0", "players": 1},
                "complete": True,
                "runs": {key: {"run_hash": key, "build_id": "v0.111.0"}},
            }
        )
    )
    cache = tmp_path / "cache.json"
    cache.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "run_hash": key,
                        "path": str(source),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                ]
            }
        )
    )
    output = tmp_path / "archive"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "archive",
            "--output",
            str(output),
            "--game-version",
            "v0.111.0",
            "--source-index",
            str(index),
            "--cache-manifest",
            str(cache),
        ],
    )
    archive.main()
    result = json.loads((output / "archive-manifest.json").read_text())
    assert result["purpose"] == "raw_archive_only"
    assert result["runs"][0]["cache_hit"] is True
    assert result["runs"][0]["training_eligible"] is False
    assert not (output / "manifest.json").exists()


def test_rejected_archive_cache_checks_suffix_integrity_and_size(tmp_path, monkeypatch):
    from autospire.replay.ingestion import journal as scanner

    raw = json.dumps(journal(5)).encode() + b'\n{"t":"map"}\n'
    path = tmp_path / "source.gz"
    path.write_bytes(gzip.compress(raw))
    digest = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="cached_checksum_mismatch"):
        cached_journal(path, "wrong", "v0.111.0", journal_factory=ArchiveJournal)
    monkeypatch.setattr(scanner, "LIMIT", len(raw) - 1)
    with pytest.raises(ValueError, match="cached_size_limit"):
        cached_journal(path, digest, "v0.111.0", journal_factory=ArchiveJournal)

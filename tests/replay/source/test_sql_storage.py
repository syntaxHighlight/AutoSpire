"""Screened acquisition sources remain pinned across read-only SQL consumers."""

import gzip
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from replay.config import load_config
from replay.ingestion.store import Row, State, Store
from replay.source.loading import load_source
from replay.source.manifest import check_inputs
from replay.source.storage import manifest_fingerprint, read_manifest, read_source

FIRST = "0000000000000001"
SECOND = "0000000000000002"


def journal(version: int = 7, **updates: object) -> bytes:
    header = dict(t="header", replay_version=version, build_id="v0.111.0",
                  build_id_full="v0.111.0+test", player_count=1, character="IRONCLAD",
                  seed="seed", ascension=0, floor=0, mods=[], modifiers=[], game_mode="standard")
    header.update(updates)
    return b"\n".join(json.dumps(event).encode() for event in (
        header, dict(t="act", name="Overgrowth"), dict(t="end", capture_status="complete")))


def create_database(path: Path, *, archive: bool = True, raw: bytes | None = None) -> None:
    content = journal() if raw is None else raw
    header = json.loads(content.splitlines()[0])
    state: Row = dict(sha256=hashlib.sha256(content).hexdigest(), body_bytes=123)
    if archive:
        state.update(status="archived", header=header,
                     screening=dict(status="ready", screening_version=2),
                     training_eligible=False, eligibility_assessed=False)
    else:
        state.update(status="ready", replay_version=header["replay_version"], screening_version=2)
    index: Row = dict(filters=dict(build_id="v0.111.0", players=1), complete=True,
                      runs={FIRST: dict(run_hash=FIRST, build_id="v0.111.0", player_token="player",
                                        win=1, path="stale-legacy-file.gz")})
    with closing(Store(path)) as store:
        store.initialize(index, {FIRST: state}, "archive-state.json" if archive else "screening.json",
                         journals=[(FIRST, gzip.compress(content))])


def change_state(path: Path, **updates: object) -> None:
    with closing(sqlite3.connect(path)) as connection, connection:
        state = json.loads(connection.execute("SELECT value FROM source_state WHERE run_hash = ?",
                                             (FIRST,)).fetchone()[0])
        state.update(updates)
        connection.execute("UPDATE source_state SET value = ? WHERE run_hash = ?",
                           (json.dumps(state), FIRST))


@pytest.mark.parametrize("archive", [False, True])
def test_sql_manifest_flows_to_loading_without_legacy_files(tmp_path: Path, archive: bool) -> None:
    path = tmp_path / "acquisition.sqlite3"
    create_database(path, archive=archive)
    before = path.read_bytes()
    manifest = read_manifest(path)
    source = manifest["runs"][0]
    assert source["storage"] == "sqlite"
    assert source["path"] == str(path.resolve())
    assert source["run_hash"] == FIRST
    assert source["player_token"] == "player" and source["win"] == 1
    assert source["replay_version"] == 7
    assert read_source(source) == journal()
    assert load_source(source)[-1] == dict(t="end", capture_status="complete")
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["acquisition.sqlite3"]


@pytest.mark.parametrize("state", [
    dict(status="pending", replay_version=7),
    dict(status="rejected", replay_version=7),
    dict(status="ready", replay_version=6),
    dict(status="archived", header=dict(replay_version=7), screening=None),
    dict(status="archived", header=dict(replay_version=7), screening=dict(status="pending")),
    dict(status="archived", header=dict(replay_version=6), screening=dict(status="ready")),
])
def test_selection_filters_unqualified_sources_and_pinned_rows_cannot_bypass_it(
    tmp_path: Path, state: dict[str, object],
) -> None:
    path = tmp_path / "acquisition.sqlite3"
    create_database(path)
    pinned = read_manifest(path)["runs"][0]
    change_state(path, **state)
    assert read_manifest(path) == {"runs": []}
    with pytest.raises(ValueError, match="screening rejected"):
        load_source(pinned)


@pytest.mark.parametrize("change,reason", [
    ("journal", "hash mismatch"), ("hash", "hash mismatch"),
    ("missing_journal", "missing stored journal"), ("missing_state", "missing SQL source"),
    ("missing_index", "missing SQL source"),
])
def test_pinned_sql_sources_reject_missing_or_changed_content(
    tmp_path: Path, change: str, reason: str,
) -> None:
    path = tmp_path / "acquisition.sqlite3"
    create_database(path)
    pinned = read_manifest(path)["runs"][0]
    with closing(sqlite3.connect(path)) as connection, connection:
        if change == "journal":
            connection.execute("UPDATE journals SET compressed = ?", (gzip.compress(journal(seed="other")),))
        elif change == "hash":
            change_state(path, sha256="a" * 64)
        else:
            table = {"missing_journal": "journals", "missing_state": "source_state",
                     "missing_index": "index_runs"}[change]
            connection.execute(f"DELETE FROM {table}")
    with pytest.raises(ValueError, match=reason):
        load_source(pinned)


def test_preflight_does_not_turn_later_header_rejection_into_batch_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "acquisition.sqlite3"
    events = [json.loads(line) for line in journal().splitlines()]
    events.insert(-1, dict(events[0], mods=[dict(affects_gameplay=True)]))
    create_database(path, raw=b"\n".join(json.dumps(event).encode() for event in events))
    inputs = preflight(tmp_path, monkeypatch, path)
    assert inputs["source_count"] == 1
    with pytest.raises(ValueError, match="declared_gameplay_mod"):
        load_source(inputs["manifests"]["v7"]["runs"][0])


def test_manifest_excludes_metadata_already_known_to_be_ineligible(tmp_path: Path) -> None:
    path = tmp_path / "acquisition.sqlite3"
    create_database(path, raw=journal(mods=[dict(affects_gameplay=True)]))
    assert read_manifest(path) == dict(runs=[])


def test_missing_database_is_never_created_and_future_schema_is_not_migrated(tmp_path: Path) -> None:
    path = tmp_path / "acquisition.sqlite3"
    with pytest.raises(ValueError, match="cannot read acquisition database"):
        read_manifest(path)
    assert not path.exists()
    create_database(path)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("PRAGMA user_version = 2")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="schema_version"):
        read_manifest(path)
    assert path.read_bytes() == before


def test_manifest_fingerprint_tracks_cohort_not_download_progress(tmp_path: Path) -> None:
    path = tmp_path / "acquisition.sqlite3"
    create_database(path)
    manifest = read_manifest(path)
    fingerprint = manifest_fingerprint(manifest)
    change_state(path, body_bytes=999, reason="diagnostic")
    with closing(Store(path)) as store:
        index, _ = store.load("archive-state.json")
        runs = index["runs"]
        assert isinstance(runs, dict)
        runs[SECOND] = dict(run_hash=SECOND, build_id="v0.111.0")
        state: State = {SECOND: dict(status="pending", replay_version=7)}
        store.commit(index, index_keys=[SECOND], state=state, state_keys=[SECOND])
    assert manifest_fingerprint(read_manifest(path)) == fingerprint
    change_state(path, sha256="b" * 64)
    assert manifest_fingerprint(read_manifest(path)) != fingerprint
    # A fixed JSON cohort stays pinned even when the downloader advances.
    pinned = tmp_path / "cohort.json"
    pinned.write_text(json.dumps(manifest))
    assert manifest_fingerprint(read_manifest(pinned)) == fingerprint


def preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manifest: Path) -> dict[str, Any]:
    dotnet = tmp_path / "dotnet"
    dotnet.write_text("executable stub")
    dotnet.chmod(0o755)
    dependency = tmp_path / "engine.dll"
    dependency.write_bytes(b"engine")
    monkeypatch.setattr("replay.source.manifest.runtime_files", lambda engine: {"engine.dll": dependency})
    config = tmp_path / "config.yaml"
    # JSON is valid YAML and avoids a separate YAML dependency in this fixture.
    config.write_text(json.dumps(dict(engine="engine", dotnet="dotnet", output="output",
                                     sources=[dict(name="v7", manifest=manifest.name)])))
    return check_inputs(load_config(config, {}, root=tmp_path), tmp_path)


@pytest.mark.parametrize("fixed", [False, True])
def test_preflight_supports_database_and_fixed_sql_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixed: bool,
) -> None:
    path = tmp_path / "acquisition.sqlite3"
    create_database(path)
    source_manifest = path
    if fixed:
        source_manifest = tmp_path / "cohort.json"
        row = read_manifest(path)["runs"][0]
        row["path"] = path.name
        source_manifest.write_text(json.dumps(dict(runs=[row])))
    inputs = preflight(tmp_path, monkeypatch, source_manifest)
    assert inputs["source_count"] == 1
    assert load_source(inputs["manifests"]["v7"]["runs"][0])[0]["replay_version"] == 7
    if not fixed:
        assert inputs["input_fingerprints"][str(path)] == manifest_fingerprint(read_manifest(path))
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("DELETE FROM journals")
    with pytest.raises(ValueError, match="missing stored journal"):
        preflight(tmp_path, monkeypatch, source_manifest)


def test_legacy_json_gzip_preflight_and_loading_are_compatible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.gz"
    source.write_bytes(gzip.compress(journal()))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(runs=[dict(run_hash=FIRST, path=source.name,
                                                  sha256=hashlib.sha256(journal()).hexdigest())])))
    inputs = preflight(tmp_path, monkeypatch, manifest)
    row = inputs["manifests"]["v7"]["runs"][0]
    assert load_source(row)[0]["replay_version"] == 7
    source.write_bytes(gzip.compress(journal(seed="changed")))
    with pytest.raises(ValueError, match="hash mismatch"):
        preflight(tmp_path, monkeypatch, manifest)

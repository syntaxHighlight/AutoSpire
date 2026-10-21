"""Training binds SQL journals and logical SQL package paths by their content."""

import gzip
import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from game.actions import ActionSpace
from replay.artifacts import content_hash, read_json, write_json
from replay.ingestion.store import Row, State, Store
from replay.playback.verification import digest
from replay.runtime import verification_key
from training.data.replay import prepare_trace_inputs


@dataclass
class Inputs:
    directory: Path
    database: Path
    rows: list[dict[str, Any]]

    def save_manifest(self) -> None:
        (self.directory / "trace-manifest.json").write_text(json.dumps(
            dict(format="autospire-traces-v1", runs=self.rows)))


def make_inputs(directory: Path, *, mapping: bool = True, archive: bool = True,
                file_source: bool = False, mods: list[dict[str, object]] | None = None) -> Inputs:
    directory.mkdir(exist_ok=True)
    fixture = Path(__file__).parents[2] / "fixtures/protocol/card-selection.json"
    raw = json.loads(fixture.read_text())
    command = ActionSpace.from_response(raw["before"]).command(tuple(raw["action"]),
        revision=raw["before"]["autospire"]["revision"])
    records = [dict(kind="action", order=0, executed=True, command={**command, "cmd": "replay_action"},
                    metadata={}, observation=raw["before"], after=raw["before"])]
    rows: list[dict[str, Any]] = []
    runs: State = {}
    state: State = {}
    journals: list[tuple[str, bytes]] = []
    database = directory / "acquisition.sqlite3"
    for name in ("a", "b"):
        header = dict(t="header", replay_version=7, build_id="v0.111.0", player_count=1,
                      character="IRONCLAD", seed=name, ascension=0, floor=0, modifiers=[],
                      game_mode="standard", mods=[] if mods is None else mods)
        source = b"\n".join(json.dumps(event).encode() for event in (
            header, dict(t="act", name="Overgrowth"), dict(t="end", capture_status="complete")))
        sha = hashlib.sha256(source).hexdigest()
        runs[name] = dict(run_hash=name, build_id="v0.111.0", player_token=name)
        state[name] = dict(sha256=sha)
        if archive:
            state[name].update(status="archived", header=header,
                               screening=dict(status="ready", screening_version=2))
        else:
            state[name].update(status="ready", replay_version=7, screening_version=2)
        journals.append((name, gzip.compress(source)))
        records_path = directory / f"{name}.records.json"
        records_path.write_text(json.dumps(records))
        binding: object = (dict(storage="sqlite", path=database.name, run_hash=name, sha256=sha)
                           if mapping else database.name)
        if file_source:
            external = directory / f"{name}.source.gz"
            external.write_bytes(gzip.compress(source))
            binding = external.name
        row: dict[str, Any] = dict(run_hash=name, player_group=hashlib.sha256(name.encode()).hexdigest(),
                   seed_hash=hashlib.sha256(name.encode()).hexdigest(), ascension=0,
                   records=records_path.name, sha256=hashlib.sha256(records_path.read_bytes()).hexdigest(),
                   source=binding, package=f"packages/{name}/key.json")
        program = dict(format="autospire-replay-ir-v5",
            start=dict(cmd="start_run", character="Ironclad", seed=name, ascension=0,
                       first_act="Overgrowth", unlock_profile="all", replay_checkpoints=True,
                       replay_evidence=True, replay_reconstruction=True, replay_reward_checkpoints=False),
            metadata=dict(source=dict(id=name, player=name, seed=name, character="IRONCLAD",
                                      ascension=0, sha256=sha)),
            instructions=[dict(op="action", action=command["action"], args=command["args"], metadata={})])
        package = dict(format="autospire-executed-ir-v3", program=program, ir_sha256=digest(program),
                       verification=dict(key=verification_key(program, {}), identity={},
                           guarantees=dict(structure=True, native_actions=True, independent_replay=False)))
        write_json(directory / row["package"], package)
        rows.append(row)
    index: Row = dict(filters=dict(build_id="v0.111.0", players=1), runs=runs, complete=True)
    with closing(Store(database)) as store:
        store.initialize(index, state, "archive-state.json" if archive else "screening.json",
                         journals=journals)
    inputs = Inputs(directory, database, rows)
    inputs.save_manifest()
    return inputs


@pytest.mark.parametrize("mapping,archive", [(True, True), (False, False)])
def test_training_reads_sql_sources_and_hashes_sql_packages_without_physical_files(
    tmp_path: Path, mapping: bool, archive: bool,
) -> None:
    inputs = make_inputs(tmp_path, mapping=mapping, archive=archive)
    package = tmp_path / inputs.rows[0]["package"]
    assert not package.exists()
    first = prepare_trace_inputs(tmp_path)
    assert [len(trajectory) for trajectory in first.trajectories] == [1, 1]
    assert first.train == (0, 1) and first.validation == ()
    # Altering package content outside IR is still part of admission/cache evidence.
    old_hash = content_hash(package)
    payload = read_json(package)
    payload["audit_note"] = "changed package bytes"
    write_json(package, payload)
    assert content_hash(package) != old_hash
    second = prepare_trace_inputs(tmp_path)
    assert second.fingerprint != first.fingerprint


@pytest.mark.parametrize("change,reason", [
    ("journal", "hash mismatch"), ("hash", "hash mismatch"),
    ("state", "screening rejected"), ("missing", "missing stored journal"),
])
def test_training_revalidates_sql_source_before_reusing_cached_trajectory(
    tmp_path: Path, change: str, reason: str,
) -> None:
    inputs = make_inputs(tmp_path)
    prepare_trace_inputs(tmp_path)
    with closing(sqlite3.connect(inputs.database)) as connection, connection:
        if change == "journal":
            connection.execute("UPDATE journals SET compressed = ? WHERE run_hash = 'a'",
                               (gzip.compress(b"changed journal"),))
        elif change == "missing":
            connection.execute("DELETE FROM journals WHERE run_hash = 'a'")
        else:
            value = json.loads(connection.execute(
                "SELECT value FROM source_state WHERE run_hash = 'a'").fetchone()[0])
            value.update({"sha256": "c" * 64} if change == "hash" else {"status": "out_of_scope"})
            connection.execute("UPDATE source_state SET value = ? WHERE run_hash = 'a'", (json.dumps(value),))
    with pytest.raises(ValueError, match=reason):
        prepare_trace_inputs(tmp_path)


@pytest.mark.parametrize("field,value,reason", [
    ("run_hash", "other", "run identity mismatch"),
    ("sha256", "f" * 64, "content hash mismatch"),
])
def test_training_rejects_sql_binding_to_different_source(
    tmp_path: Path, field: str, value: str, reason: str,
) -> None:
    inputs = make_inputs(tmp_path)
    inputs.rows[0]["source"][field] = value
    inputs.save_manifest()
    with pytest.raises(ValueError, match=reason):
        prepare_trace_inputs(tmp_path)


def test_sql_ready_flag_does_not_override_training_admission(tmp_path: Path) -> None:
    make_inputs(tmp_path, mods=[dict(affects_gameplay=True)])
    with pytest.raises(ValueError, match="screening rejected"):
        prepare_trace_inputs(tmp_path)


def test_training_keeps_external_gzip_input_with_sql_package(tmp_path: Path) -> None:
    make_inputs(tmp_path, file_source=True)
    prepared = prepare_trace_inputs(tmp_path)
    assert [len(trajectory) for trajectory in prepared.trajectories] == [1, 1]

"""Reward restore seams use fresh ordinary consumers and preserve default routing."""

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import autospire.replay.execution.artifacts as execution_artifacts
import autospire.replay.execution.command as execution_command
import autospire.replay.execution.converter as converter
import autospire.replay.execution.reconstruction as reconstruction
import autospire.replay.execution.reward_recovery as execution_reward_recovery
import autospire.replay.execution.segment as execution_segment
import autospire.replay.execution.workers as execution_workers
from autospire.game.actions import ActionSpace
from autospire.game.wire import decision_response
from autospire.replay.execution.segment_start import RewardRestore
from autospire.replay.recovery.reward_checkpoint import (
    validate_restored_reward_checkpoint,
    validate_saved_reward_checkpoint,
)
from autospire.replay.recovery.reward_checkpoint_execution import (
    RewardCheckpointExecution,
    RewardEpoch,
)
from tests.replay.recovery.test_reward_checkpoint_execution import (
    FRAMES,
    PLAN,
    RAW,
    branch,
    seal,
    session,
)

ROOT = Path(__file__).parents[3]


def resumed_client():
    execution, client = session()
    state = branch(execution)
    seal(execution, state)
    epoch = execution.restore(client, state)
    client.current = decision_response(client.current)
    calls = []

    def submit(tokens, *, revision):
        before = client.current
        space = ActionSpace.from_response(before)
        space.command(tokens, revision=revision)
        calls.append(tuple(tokens))
        reward = next(r for r in before["autospire"]["rewards"] if r["ref"] == tokens[1])
        if reward["kind"] == "card":
            raise ValueError("bounded synthetic stop before card prompt")
        after = deepcopy(before)
        after["autospire"]["revision"] += "-next"
        if reward["kind"] == "gold":
            after["player"]["gold"] = after["autospire"]["state"]["player"]["gold"] = 77
            row = deepcopy(FRAMES["source-672"]["replay_evidence"]["gold_changes"][-1])
            row.update(cursor=0, player_ref=after["replay_evidence"]["energy_player_ref"])
            after["replay_evidence"]["gold_changes"].append(row)
        else:
            relic = deepcopy(next(r for r in FRAMES["source-672"]["autospire"]["relics"]
                                  if r["kind"] == reward["model_id"]))
            relic["ref"] = "fresh-festive-relic"
            after["autospire"]["relics"].append(relic)
        after["autospire"]["rewards"] = [r for r in after["autospire"]["rewards"] if r["ref"] != reward["ref"]]
        for row in after["autospire"]["rewards"]:
            if row["index"] > reward["index"]:
                row["index"] -= 1
        after["autospire"]["legal_actions"] = [a for a in after["autospire"]["legal_actions"]
                                                if reward["ref"] not in a["tokens"]]
        for action in after["autospire"]["legal_actions"]:
            if action["tokens"][0] in {"take_reward", "skip_reward"}:
                actual = next(r for r in after["autospire"]["rewards"] if r["ref"] == action["tokens"][1])
                action["command"]["args"]["reward_index"] = actual["index"]
        client.current = after
        return after

    client.submit = submit
    return execution, epoch, client, calls


def test_ready_epoch_replays_gold_then_stops_at_missing_relic_input():
    execution, epoch, client, calls = resumed_client()
    result, samples = execution_segment._convert_segment([json.loads(line) for line in RAW.splitlines()], Path("unused"),
        include_noncombat=True, start=RewardRestore(execution, epoch, client,
            noncombat=[{"sequence": 500, "action": ["earlier"]}]))
    assert result["error"] == "relic reward completion without recorded input"
    assert result["last_sequence"] == 681
    assert result["checks"]["reward_checkpoint_fresh_deck_binding"] == 1
    assert [action["sequence"] for action in result["actions"]] == [679]
    assert len(calls) == 1 and calls[0][0] == "take_reward"
    assert result["gold_evidence"][0]["source_sequence"] == 678
    assert result["normalized_relic_rewards"] == []
    assert result["completed_combats"] == 0  # no duplicate old combat_start/end
    assert result["discarded_noncombat"] == 2  # earlier provisional + gold label
    assert samples == []
    assert len(client.calls) == 1  # no second restore/start/cancel


def test_raw_source_changes_cannot_enter_reward_recovery_before_native(monkeypatch):
    monkeypatch.setattr(execution_segment, "EngineClient", lambda *a, **k: pytest.fail("native must not start"))
    rows = [json.loads(line) for line in RAW.splitlines()]
    rows[100]["s"] = 999
    result, samples = execution_reward_recovery.convert_reward_checkpoint_replay(RAW, rows, Path("unused"),
                                                                 allow_unknown_environment=True)
    assert "raw source rows changed" in result["error"] and samples == []


@pytest.mark.parametrize("fault", ["unknown_environment", "declared_gameplay_mod", "console"])
def test_ordinary_fallback_cannot_bypass_source_admission(monkeypatch, fault):
    rows = [json.loads(line) for line in RAW.splitlines()][:673]
    if fault == "declared_gameplay_mod":
        rows[0]["mods"] = [{"affects_gameplay": True}]
    elif fault == "console":
        rows.insert(-1, {"t": "console"})
    raw = b"\n".join(json.dumps(row).encode() for row in rows)
    monkeypatch.setattr(reconstruction, "reconstruct", lambda *a, **k: pytest.fail("no admission bypass"))
    monkeypatch.setattr(execution_segment, "EngineClient", lambda *a, **k: pytest.fail("native must not start"))
    result, samples = execution_reward_recovery.convert_reward_checkpoint_replay(raw, rows, Path("unused"),
        allow_unknown_environment=fault != "unknown_environment")
    assert "source admission" in result["error"] and samples == []


def test_native_omitted_empty_potion_inventory_seeds_fresh_loop():
    # Native SaveIfNotCollectionEmptyOrNull omits this field for zero potions.
    frames = deepcopy(FRAMES)
    for frame in frames.values():
        potion_refs = {p["ref"] for p in frame["autospire"]["potions"]}
        frame["autospire"]["potions"] = []
        frame["autospire"]["legal_actions"] = [a for a in frame["autospire"]["legal_actions"]
            if not potion_refs.intersection(a["tokens"])]
        ev = frame["replay_evidence"]
        if ev.get("checkpoint"):
            ev["checkpoint"]["saved_projection"]["players"][0].pop("potions", None)
        if ev.get("restored_checkpoint"):
            for key in ("saved_projection", "reward_ready_projection"):
                ev["restored_checkpoint"][key]["players"][0].pop("potions", None)
    capture = frames["source-667"]["replay_evidence"]["checkpoint"]
    saved = validate_saved_reward_checkpoint(PLAN, RAW, frames["source-667"],
        expected_build_sha256=capture["build_sha256"],
        expected_capture_action_ordinal=capture["capture_action_ordinal"])
    ready = validate_restored_reward_checkpoint(saved, frames["source-672"], frames["after-restore"])
    execution = RewardCheckpointExecution(PLAN, RAW, build_sha256=capture["build_sha256"])
    epoch = RewardEpoch(ready, json.dumps(PLAN.saved_header), json.dumps(saved.saved_player),
                        PLAN.resume["s"], PLAN.new_offer["s"])
    calls = []

    def submit(tokens, **kwargs):
        calls.append(tokens)
        raise ValueError("bounded empty-inventory stop at first resumed input")

    client = SimpleNamespace(current=decision_response(frames["after-restore"]), submit=submit)
    ready = replace(ready, ready_state_json=json.dumps(client.current))
    epoch = replace(epoch, validation=ready)
    execution.client, execution.saved, execution.epoch = client, saved, epoch
    execution._last_source = PLAN.new_offer_index - 1
    result, _ = execution_segment._convert_segment([json.loads(line) for line in RAW.splitlines()], Path("unused"),
        start=RewardRestore(execution, epoch, client))
    assert result["error"] == "bounded empty-inventory stop at first resumed input"
    assert result["last_sequence"] == 679 and len(calls) == 1


def test_foreign_epoch_or_client_cannot_seed_a_new_loop():
    execution, epoch, client, _ = resumed_client()
    execution.client = object()
    with pytest.raises(ValueError, match="foreign reward checkpoint epoch or client"):
        execution_segment._convert_segment([PLAN.row(i) for i in range(len(PLAN.source_rows_json))],
            Path("unused"), start=RewardRestore(execution, epoch, client))


@pytest.mark.parametrize("enabled", [False, True])
def test_cli_binds_optin_raw_admission_and_all_dependency_fingerprints(monkeypatch, tmp_path, enabled):
    import gzip
    import sys

    path = tmp_path / "source.jsonl.gz"
    path.write_bytes(gzip.compress(RAW))
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": [{"run_hash": "54316", "path": str(path),
        "sha256": hashlib.sha256(RAW).hexdigest(), "win": False, "build_id": "v0.111.0"}]}))
    seen = []

    def convert(rows, engine, **kwargs):
        seen.append(kwargs)
        return {"samples": 0, "completed_combats": 0, "success": False}, []

    monkeypatch.setattr(converter, "convert", convert)
    monkeypatch.setattr(execution_artifacts, "engine_fingerprint", lambda engine: {"sts2.dll": "frozen"})
    monkeypatch.setattr(sys, "argv", ["convert", "--dataset", str(tmp_path), "--engine", str(tmp_path),
        "--run-hash", "54316", "--allow-unknown-environment", *(["--recovery", "auto"] if enabled else [])])
    execution_command.main()
    result = json.loads((tmp_path / "converted/54316.result.json").read_text())
    assert seen[0]["recovery_raw"] == (RAW if enabled else None)
    assert seen[0]["allow_unknown_environment"] is True
    assert seen[0]["listed_build"] == "v0.111.0"
    assert result["reward_checkpoint_recovery"] is enabled
    assert set(result["reward_checkpoint_execution_fingerprint"]) == {"execution", "validator", "plan", "remap_candidates", "chain", "client", "session", "cleanup", "saved_properties"}
    assert all(len(value) == 64 for value in result["reward_checkpoint_execution_fingerprint"].values())
    assert result["source_admission"]["environment"] == "unknown"


@pytest.mark.parametrize("flag", [
    "--checkpoint-recovery", "--reward-checkpoint-recovery",
    "--in-process-checkpoint-recovery", "--reward-checkpoint-reload-limit",
    "--external-combat-checkpoint-recovery", "--recovery-session",
    "--checkpoint-reload-limit",
])
def test_cli_rejects_retired_recovery_flags(monkeypatch, tmp_path, capsys, flag):
    import sys

    monkeypatch.setattr(sys, "argv", ["convert", "--dataset", str(tmp_path), "--engine", str(tmp_path),
        flag])
    with pytest.raises(SystemExit) as error:
        execution_command.main()
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


@pytest.mark.parametrize("component", ["execution", "validator", "plan", "remap_candidates", "chain", "client"])
@pytest.mark.parametrize("fault", ["missing", "stale"])
def test_cache_does_not_reuse_any_changed_reward_dependency(monkeypatch, tmp_path, component, fault):
    import gzip
    import sys

    path = tmp_path / "source.jsonl.gz"
    path.write_bytes(gzip.compress(RAW))
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": [{"run_hash": "54316", "path": str(path),
        "sha256": hashlib.sha256(RAW).hexdigest(), "win": False}]}))
    monkeypatch.setattr(converter, "convert", lambda *a, **k: ({"samples": 0, "success": False}, []))
    monkeypatch.setattr(execution_artifacts, "engine_fingerprint", lambda engine: {"sts2.dll": "frozen"})
    base = ["convert", "--dataset", str(tmp_path), "--engine", str(tmp_path),
            "--allow-unknown-environment", "--recovery", "auto"]
    monkeypatch.setattr(sys, "argv", [*base, "--run-hash", "54316"])
    execution_command.main()
    result_path = tmp_path / "converted/54316.result.json"
    result = json.loads(result_path.read_text())
    calls = []

    class Worker:
        returncode = 0

        def __init__(self, command, **kwargs):
            calls.append(command)

        def communicate(self, **kwargs):
            return "", ""

    monkeypatch.setattr(execution_workers.subprocess, "Popen", Worker)
    monkeypatch.setattr(sys, "argv", [*base, "--reuse"])
    execution_command.main()
    assert not calls  # exact same mode and package really reuse
    if fault == "missing":
        del result["reward_checkpoint_execution_fingerprint"][component]
    else:
        result["reward_checkpoint_execution_fingerprint"][component] = "0" * 64
    result_path.write_text(json.dumps(result))
    execution_command.main()
    assert len(calls) == 1 and calls[0][calls[0].index("--recovery") + 1] == "auto"
    assert "--checkpoint-recovery" not in calls[0]


@pytest.mark.parametrize("limit", [True, False, None, 0, -1, "2", 2.0])
def test_converter_rejects_invalid_reload_limit_before_any_native(limit, monkeypatch):
    monkeypatch.setattr(execution_segment, "EngineClient", lambda *a, **k: pytest.fail("native must not start"))
    with pytest.raises(ValueError, match="reload budget"):
        converter.convert([{"t": "header", "s": 0}], Path("unused"), reload_limit=limit)


@pytest.mark.parametrize("old_limit", [1, True, "2", None])
def test_cache_and_worker_bind_reload_limit(monkeypatch, tmp_path, old_limit):
    import gzip
    import sys

    path = tmp_path / "source.jsonl.gz"
    path.write_bytes(gzip.compress(RAW))
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": [{"run_hash": "54316", "path": str(path),
        "sha256": hashlib.sha256(RAW).hexdigest(), "win": False}]}))
    monkeypatch.setattr(converter, "convert", lambda *a, **k: ({"samples": 0, "success": False}, []))
    monkeypatch.setattr(execution_artifacts, "engine_fingerprint", lambda engine: {"sts2.dll": "frozen"})
    base = ["convert", "--dataset", str(tmp_path), "--engine", str(tmp_path),
            "--allow-unknown-environment", "--recovery", "auto", "--reload-limit", "2"]
    monkeypatch.setattr(sys, "argv", [*base, "--run-hash", "54316"])
    execution_command.main()
    result_path = tmp_path / "converted/54316.result.json"
    result = json.loads(result_path.read_text())
    assert result["reward_checkpoint_reload_limit"] == 2
    if old_limit is None:
        result.pop("reward_checkpoint_reload_limit")  # legacy default 1
    else:
        result["reward_checkpoint_reload_limit"] = old_limit
    result_path.write_text(json.dumps(result))
    calls = []

    class Worker:
        returncode = 0

        def __init__(self, command, **kwargs):
            calls.append(command)

        def communicate(self, **kwargs):
            return "", ""

    monkeypatch.setattr(execution_workers.subprocess, "Popen", Worker)
    monkeypatch.setattr(sys, "argv", [*base, "--reuse"])
    execution_command.main()
    assert len(calls) == 1
    position = calls[0].index("--reload-limit")
    assert calls[0][position + 1] == "2"

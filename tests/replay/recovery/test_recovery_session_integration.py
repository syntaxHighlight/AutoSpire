"""Converter seams for the shared session; no native execution is claimed."""

import gzip
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

import autospire.replay.execution.artifacts as execution_artifacts
import autospire.replay.execution.command as execution_command
import autospire.replay.execution.converter as converter
import autospire.replay.execution.segment as execution_segment
import autospire.replay.execution.workers as execution_workers
from autospire.replay.execution.segment_start import PreRoomRestore
from autospire.replay.recovery.recovery_session import RecoverySession
from tests.replay.recovery.test_external_combat_checkpoint import (
    RAW,
    entered,
    synthetic_restored_opening,
)
from tests.replay.recovery.test_reward_checkpoint_chain import capture

ROOT = Path(__file__).parents[3]


def test_combat_to_reward_segment_does_not_notify_preceding_source(monkeypatch):
    owner, chain, client, frames, labels = entered()
    before = frames["action1947-after-before-exit1954"]
    owner.prove_source_teardown(before, windows_idle=True, abandoned_attempt=dict(entry_room_sequence=owner.original_room["s"], boundary_sequence=owner.boundary_sequence, sample_sequences=[1947] * 5, committed_samples=0))
    after = synthetic_restored_opening(owner, frames)

    def restore(*args, **kwargs):
        client.current = deepcopy(after)
        return client.current

    client.restore_replay_checkpoint = restore
    epoch = owner.restore(client, before, noncombat=labels, discarded_pending=5, windows_idle=True)
    following = capture()
    completed, visited = [], []

    def complete(sequence):
        completed.append(sequence)
        raise ValueError("preceding source notified twice")

    def source_index(sequence):
        visited.append(sequence)
        raise ValueError("new reward owner reached segment start")

    following.completed_source = complete
    following.source_index = source_index
    monkeypatch.setattr(RecoverySession, "next_owner", lambda *args: following)
    context = RecoverySession(owner.raw, owner.build_sha256, limit=4)
    context.owners, context.chain = [owner], chain
    # Rehydrate the reservations belonging to these already validated fixture
    # owners; the restored origin must retain the same session budget.
    for step in chain.steps:
        context.reserve(step, step.plan.resume["s"], client)
    context.reserve(owner, epoch.resume_source_sequence, client)
    result, samples = execution_segment._convert_segment(owner.rows, Path("unused"),
        include_noncombat=True, start=PreRoomRestore(owner, epoch, client, noncombat=labels, continuation=context))
    assert result["error"] == "new reward owner reached segment start"
    assert visited == [epoch.start_source_sequence]
    assert completed == [] and samples == []


@pytest.mark.parametrize("fault", [None, "integer_mode", "bool_limit", "missing_session_hash", "missing_saved_properties_hash"])
def test_unified_cli_worker_and_cache_share_mode_budget_and_helpers(monkeypatch, tmp_path, fault):
    raw = RAW
    source = tmp_path / "source.gz"
    source.write_bytes(gzip.compress(raw))
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": [{"run_hash": "test", "path": str(source),
        "win": False, "sha256": hashlib.sha256(raw).hexdigest()}]}))
    monkeypatch.setattr(execution_artifacts, "engine_fingerprint", lambda _: {"engine": "fixture"})
    calls = []

    def convert(*args, **kwargs):
        calls.append(kwargs)
        return {"samples": 0, "success": False}, []

    monkeypatch.setattr(converter, "convert", convert)
    argv = ["convert", "--dataset", str(tmp_path), "--engine", "unused", "--recovery", "auto", "--reload-limit", "5"]
    monkeypatch.setattr(sys, "argv", argv + ["--run-hash", "test"])
    execution_command.main()
    assert calls[0]["recovery_raw"] == raw and calls[0]["reload_limit"] == 5
    output = tmp_path / "converted/test.result.json"
    result = json.loads(output.read_text())
    assert result["recovery_session"] is True and result["checkpoint_reload_limit"] == 5
    if fault == "integer_mode":
        result["recovery_session"] = 1
    elif fault == "bool_limit":
        result["checkpoint_reload_limit"] = True
    elif fault == "missing_session_hash":
        result["external_combat_checkpoint_execution_fingerprint"].pop("session")
    elif fault == "missing_saved_properties_hash":
        result["external_combat_checkpoint_execution_fingerprint"].pop("saved_properties")
    output.write_text(json.dumps(result))
    workers = []

    class Worker:
        returncode = 1

        def __init__(self, command, **kwargs):
            workers.append(command)

        def communicate(self, **kwargs):
            return "", "fixture worker"

    monkeypatch.setattr(execution_workers.subprocess, "Popen", Worker)
    monkeypatch.setattr(sys, "argv", argv + ["--reuse"])
    execution_command.main()
    assert len(workers) == (0 if fault is None else 1)
    if workers:
        assert workers[0][workers[0].index("--recovery") + 1] == "auto"
        pos = workers[0].index("--reload-limit")
        assert workers[0][pos + 1] == "5"


def test_native_entry_always_uses_unified_session_budget(monkeypatch):
    import autospire.replay.execution.recovery_source as recovery_source
    import autospire.replay.execution.reward_recovery as reward_recovery
    import autospire.replay.recovery.reward_restart_plan as reward_plan

    rows = [{'t': 'header', 's': 0}, {'t': 'resume', 's': 10}, {'t': 'resume', 's': 20}]
    raw = b'\n'.join(json.dumps(row).encode() for row in rows)
    monkeypatch.setattr(recovery_source, 'validate_recovery_source', lambda *a, **kw: rows)
    monkeypatch.setattr(execution_artifacts, 'engine_fingerprint', lambda _: {'sts2.dll': 'fixture'})

    def unsupported(*args, **kwargs):
        raise ValueError('not a reward resume')

    monkeypatch.setattr(reward_plan, 'plan_reward_restart', unsupported)
    observed = []

    def execute(logs, engine, **kwargs):
        session = kwargs['start'].session
        observed.append(session)
        assert session.limit == 2
        assert session.resumes == (10, 20) and session.plans == []
        return {'success': False, 'samples': 0, 'completed_combats': 0}, []

    monkeypatch.setattr(execution_segment, '_convert_segment', execute)
    result, samples = reward_recovery.convert_reward_checkpoint_replay(
        raw, rows, Path('unused'), reload_limit=2
    )
    assert len(observed) == 1 and samples == []
    assert result['reward_checkpoint_execution']['status'] == 'no_reward_owner'

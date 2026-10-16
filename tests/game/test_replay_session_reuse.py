"""Real private checkpoint sessions, including a local reward failure boundary."""

import json
import os
from pathlib import Path

import pytest

from autospire.game.engine import EngineClient
from autospire.replay_next.verification import canonical_state, digest


@pytest.mark.integration
def test_private_reward_sessions_reuse_process_without_changing_trace():
    configured = os.environ.get("AUTOSPIRE_ENGINE")
    if not configured:
        pytest.skip("requires the patched native engine")
    engine = Path(configured)
    fixtures = Path(__file__).parents[2] / ".scratch/replay-performance/evidence/baseline"
    paths = [json.loads((fixtures / (name + "-actual-failure.json")).read_text())
             for name in ("54850ea03e29d405", "56eb049997c0e633", "54850ea03e29d405")]

    def run(client, program):
        frame = client.request(program["start"])
        trace = [digest(canonical_state(frame))]
        for instruction in program["instructions"]:
            if instruction["op"] == "capture":
                continue
            assert instruction["op"] == "action"
            frame = client.request(dict(cmd="replay_action", action=instruction["action"],
                                        args=instruction["args"]))
            trace.append(digest([canonical_state(frame), frame["replay_operation"]]))
        assert frame["decision"] == "reward_screen"
        return trace

    with EngineClient(engine, allow_replay_checkpoints=True, allow_replay_reconstruction=True,
                      allow_replay_session_reuse=True) as reused:
        pids, identities = [], []
        for program in paths:
            actual = run(reused, program)
            identities.append(reused.current["replay_session_id"])
            ended = reused.end_replay_session()
            assert ended["reusable"] is True
            assert ended["reason"] == "local_reward_view"
            pids.append(ended["pid"])
            with EngineClient(engine, allow_replay_checkpoints=True,
                              allow_replay_reconstruction=True) as fresh:
                assert actual == run(fresh, program)
        assert len(set(pids)) == 1
        assert len(set(identities)) == 3


@pytest.mark.integration
def test_host_retires_pending_choice_and_rejects_released_session():
    from autospire.game.wire import ProtocolError
    from autospire.replay_next.host import ReplayEngineHost

    configured = os.environ.get("AUTOSPIRE_ENGINE")
    if not configured:
        pytest.skip("requires the patched native engine")
    fixture = Path(__file__).parents[2] / ".scratch/replay-performance/evidence/baseline/54850ea03e29d405-actual-failure.json"
    program = json.loads(fixture.read_text())
    with ReplayEngineHost(Path(configured), reuse=True) as host:
        with host.session(program["start"]) as session:
            with pytest.raises(ProtocolError, match="exclusive"):
                host.session(program["start"])
            for instruction in program["instructions"]:
                if instruction["op"] != "action":
                    continue
                if instruction["action"] == "select_cards":
                    break
                session.request(dict(cmd="replay_action", action=instruction["action"],
                                     args=instruction["args"]))
            assert session.current["decision"] == "card_select"
            old_pid = session.pid
        with pytest.raises(ProtocolError, match="released"):
            session.request({"cmd": "get_map"})
        with host.session(program["start"]) as replacement:
            assert replacement.pid != old_pid
            assert replacement.current["decision"] == "event_choice"
        assert host.retirements == 2


@pytest.mark.integration
def test_executor_reuses_host_and_preserves_checkpoint_transcript():
    from autospire.replay_next.execution import Executor
    from autospire.replay_next.host import ReplayEngineHost
    from autospire.replay_next.verification import Transcript

    configured = os.environ.get("AUTOSPIRE_ENGINE")
    if not configured:
        pytest.skip("requires the patched native engine")
    engine = Path(configured)
    fixture = Path(__file__).parents[2] / ".scratch/replay-performance/evidence/baseline/54850ea03e29d405-actual-failure.json"
    program = json.loads(fixture.read_text())

    def execute(host=None):
        transcript = Transcript()
        executor = Executor(engine, program["start"], host=host, observer=transcript.observe)
        try:
            for index, instruction in enumerate(program["instructions"]):
                executor.execute(instruction)
                cap = executor.frame.get("replay_evidence", {}).get("reconstruction_checkpoint")
                if cap:
                    executor.execute(dict(op="capture", name=f"save-{index}",
                                          mode={"pre_room": "room", "pre_finished_combat": "reward",
                                                "pre_finished_event": "event"}[cap["stage"]]))
            assert any(record["kind"] == "capture" for record in executor.records)
            return transcript.positions, executor.result()
        finally:
            executor.close()

    expected, result = execute()
    with ReplayEngineHost(engine, reuse=True) as host:
        for _ in range(2):
            positions, actual = execute(host)
            assert positions == expected
            assert actual["actions"] == result["actions"]
            assert actual["operation_completed"] == result["operation_completed"]
        assert host.launches == 1 and host.hits == 1


@pytest.mark.integration
def test_compilation_attempts_share_host_but_keep_search_budget():
    from autospire.replay_next.compiler import compile_replay
    from autospire.replay_next.host import ReplayEngineHost

    configured = os.environ.get("AUTOSPIRE_ENGINE")
    source_file = Path(__file__).parents[2] / ".scratch/replay-performance/evidence/baseline/identity.json"
    identity = json.loads(source_file.read_text())
    source = next(row for batch in identity["sources"].values() for row in batch["runs"]
                  if row["run_hash"] == "54850ea03e29d405")
    if not configured or not Path(source["path"]).exists():
        pytest.skip("requires local native engine and frozen source")
    # Preserve the complete source admission metadata from the frozen manifest.
    manifest = json.loads((Path(identity["snapshot"]) / "inputs/screening-treasure-2026-10-16/run.json").read_text())
    source = next(row for batch in manifest["inputs"]["manifests"].values()
                  for row in batch["runs"] if row["run_hash"] == source["run_hash"])
    engine = Path(configured)
    options = dict(initialization="infer", search_limit=2, time_budget=60, reload_limit=40)
    with ReplayEngineHost(engine, reuse=True) as host:
        actual = compile_replay(source, engine, host=host, **options)
        assert host.hits > 0
    expected = compile_replay(source, engine, **options)
    for field in ("program", "digest", "actions", "search_attempts", "failure_kind", "error"):
        assert actual[field] == expected[field]


@pytest.mark.integration
def test_checkpoint_from_previous_session_is_rejected():
    from autospire.game.engine import EngineError

    configured = os.environ.get("AUTOSPIRE_ENGINE")
    if not configured:
        pytest.skip("requires the patched native engine")
    fixture = Path(__file__).parents[2] / ".scratch/replay-performance/evidence/baseline/54850ea03e29d405-actual-failure.json"
    program = json.loads(fixture.read_text())
    with EngineClient(Path(configured), allow_replay_checkpoints=True,
                      allow_replay_reconstruction=True, allow_replay_session_reuse=True) as client:
        frame = client.request(program["start"])
        saved = None
        for instruction in program["instructions"]:
            if instruction["op"] == "action":
                frame = client.request(dict(cmd="replay_action", action=instruction["action"],
                                            args=instruction["args"]))
            saved = frame["replay_evidence"].get("reconstruction_checkpoint") or saved
        assert saved is not None
        client.end_replay_session()
        client.request(program["start"])
        with pytest.raises(EngineError, match="Unknown or stale"):
            client.reload_reconstruction_checkpoint(saved["id"], expected_epoch=saved["epoch"])


@pytest.mark.integration
def test_new_session_preserves_turn_end_card_execution():
    from autospire.replay_next.execution import Executor
    from autospire.replay_next.host import ReplayEngineHost
    from autospire.replay_next.verification import Transcript

    configured = os.environ.get("AUTOSPIRE_ENGINE")
    if not configured:
        pytest.skip("requires the patched native engine")
    root = Path(__file__).parents[2]
    first = json.loads((root / ".scratch/replay-performance/evidence/baseline/54850ea03e29d405-actual-failure.json").read_text())
    following = json.loads((root / "tests/fixtures/replay/defect-turn-end-session.json").read_text())
    engine = Path(configured)

    def run(program, host=None):
        transcript = Transcript()
        executor = Executor(engine, program["start"], host=host, observer=transcript.observe)
        try:
            for instruction in program["instructions"]:
                executor.execute(instruction)
            return transcript.positions
        finally:
            executor.close()

    expected = run(following)
    with ReplayEngineHost(engine, reuse=True) as host:
        run(first, host)
        assert run(following, host) == expected
        assert host.hits == 1


@pytest.mark.integration
def test_core_evidence_preserves_native_trace_and_save_contents():
    from autospire.replay_next.execution import Executor
    from autospire.replay_next.verification import Transcript

    configured = os.environ.get('AUTOSPIRE_ENGINE')
    if not configured:
        pytest.skip('requires the patched native engine')
    root = Path(__file__).parents[2]
    program = json.loads((root/'tests/fixtures/replay/defect-turn-end-session.json').read_text())

    def run(profile):
        start = dict(program['start'], replay_evidence_profile=profile)
        transcript = Transcript()
        executor = Executor(Path(configured), start, observer=transcript.observe)
        wire = 0
        try:
            for index, instruction in enumerate(program['instructions']):
                executor.execute(instruction)
                wire += len(json.dumps(executor.frame))
                cap = executor.frame.get('replay_evidence', {}).get('reconstruction_checkpoint')
                if cap:
                    executor.execute(dict(op='capture', name=f'save-{index}',
                        mode={'pre_room': 'room', 'pre_finished_combat': 'reward',
                              'pre_finished_event': 'event'}[cap['stage']]))
            return transcript.positions, wire
        finally:
            executor.close()

    full, full_bytes = run('full')
    core, core_bytes = run('core_v1')
    assert core == full
    assert core_bytes < full_bytes


@pytest.mark.integration
def test_warm_compiler_preserves_fresh_crystal_candidate_order():
    from autospire.replay_next.compiler import compile_replay
    from autospire.replay_next.host import ReplayEngineHost

    configured = os.environ.get('AUTOSPIRE_ENGINE')
    root = Path(__file__).parents[2]
    baseline = root/'.local/data/replay/process-reuse-baseline-2026-10-16'
    if not configured or not baseline.exists():
        pytest.skip('requires native engine and frozen crystal source')
    name = 'screening-treasure-regression40-2026-10-16'
    run = json.loads((baseline/'inputs'/name/'run.json').read_text())
    source = next(row for manifest in run['inputs']['manifests'].values() for row in manifest['runs']
                  if row['run_hash']=='4e53b3cc8d60a0b7')
    package = json.loads((baseline/'packages'/name/'4e53b3cc8d60a0b7.json').read_text())
    options = dict(run['options'], verify=False, cache_adjacent=True, replay_evidence_profile='core_v1')
    with ReplayEngineHost(Path(configured), reuse=True) as host:
        for _ in range(2):
            result = compile_replay(source, Path(configured), host=host, **options)
            assert result['actions'] == package['verification']['actions']
            assert result['digest'] == package['verification']['digest']
            assert result['program']['metadata']['crystal_spheres'] == package['program']['metadata']['crystal_spheres']


@pytest.mark.integration
def test_restore_transfer_keeps_host_ownership_and_deadline(monkeypatch):
    import time

    from autospire.game.wire import ProtocolError
    from autospire.replay_next.budget import BudgetExceeded
    from autospire.replay_next.execution import Executor
    from autospire.replay_next.host import ReplayEngineHost

    configured = os.environ.get('AUTOSPIRE_ENGINE')
    root = Path(__file__).parents[2]
    fixture = root/'.local/data/replay/process-reuse-baseline-2026-10-16/packages/screening-treasure-2026-10-16/463829e06db4e8b6.json'
    if not configured or not fixture.exists():
        pytest.skip('requires engine and frozen restoration path')
    program = json.loads(fixture.read_text())['program']
    deadline = time.monotonic()+60
    with ReplayEngineHost(Path(configured), reuse=True) as host:
        executor = Executor(Path(configured), program['start'], host=host, deadline=deadline)
        old = executor.client
        try:
            for instruction in program['instructions']:
                executor.execute(instruction)
                if executor.client.pid != old.pid:
                    break
            assert executor.client.pid != old.pid
            assert host.launches == 2
            with pytest.raises(ProtocolError, match='exclusive'):
                host.session(program['start'])
            with pytest.raises(ProtocolError, match='released'):
                old.request({'cmd':'get_map'})
            with monkeypatch.context() as patch:
                patch.setattr('autospire.replay_next.host.time.monotonic', lambda: deadline+1)
                with pytest.raises(BudgetExceeded):
                    executor.client.request({'cmd':'get_map'})
        finally:
            executor.close()
        assert host.retirements == 2

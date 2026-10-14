"""Diagnostics survive interrupted execution and never affect policy transport."""

import json
from types import SimpleNamespace

import pytest

from autospire.game import diagnostics
from autospire.game.engine import EngineClient


def records(directory):
    return [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]


def test_off_mode_does_not_create_artifacts(tmp_path):
    directory = tmp_path / "off"
    with diagnostics.diagnostic_session(directory, "off"):
        assert not diagnostics.enabled()
        diagnostics.emit("source_start")
        assert diagnostics.snapshot("test", {"state": 1}) is None
        assert diagnostics.request_started({"cmd": "action"}) is None
    assert not directory.exists()


def test_last_request_is_readable_before_response_and_scope_is_restored(tmp_path):
    with diagnostics.diagnostic_session(tmp_path, source_id="source"):
        with diagnostics.scope(strategy="native", attempt_id=2):
            token = diagnostics.request_started({"cmd": "restore_replay_checkpoint"})
            request = json.loads((tmp_path / "latest-request.json").read_text())
            assert request["payload"]["cmd"] == "restore_replay_checkpoint"
            assert request["context"]["attempt_id"] == 2
            assert records(tmp_path)[-1]["event"] == "engine_request"
            diagnostics.request_finished(token, response={"decision": "combat_play"})
        diagnostics.event("after_scope")
    assert "attempt_id" not in records(tmp_path)[-1]
    assert records(tmp_path)[-2]["duration_ns"] >= 0
    assert not diagnostics.enabled()


def test_failure_preserves_state_window_and_does_not_repr_native_objects(tmp_path):
    class Native:
        def __repr__(self):
            raise AssertionError("must not inspect opaque object")

    rows = [{"s": i, "t": "draw"} for i in range(20)]
    execution = SimpleNamespace(
        index=10, seq=10, logs=rows, raw_logs=rows, state={"replay_evidence": {"cursor": 12}},
        client=SimpleNamespace(current={"decision": "combat_play"}, stderr=["native stderr"]),
        deck=SimpleNamespace(bindings={1: "native-ref"}), generated_cursor=2,
        pending_special_reward={"opaque": Native()}, cm={2: "card-ref"},
    )
    with diagnostics.diagnostic_session(tmp_path) as sink:
        try:
            raise ValueError("identity mismatch")
        except ValueError as exc:
            reference = diagnostics.failure(exc, execution=execution)
        payload = json.loads((tmp_path / reference).read_text())["payload"]
        assert payload["raw_source_window"][0]["s"] == 5
        assert payload["execution"]["deck"]["bindings"] == {"1": "native-ref"}
        assert payload["execution"]["generated_cursor"] == 2
        assert "ValueError: identity mismatch" in payload["traceback"]
        assert payload["state"]["replay_evidence"]["cursor"] == 12
        assert sink.summary()["capture_errors"] == []


@pytest.mark.parametrize("mode", ["off", "failures", "full"])
def test_engine_transport_same_with_each_capture_mode(tmp_path, mode):
    client = EngineClient.__new__(EngineClient)
    client.stderr = []
    commands = []
    response = {"decision": "map_select"}

    def transport(command):
        commands.append(command)
        return response

    client._request = transport
    with diagnostics.diagnostic_session(tmp_path / mode, mode):
        assert client.request({"cmd": "get_map"}) is response
    assert commands == [{"cmd": "get_map"}]
    if mode == "full":
        assert len(list((tmp_path / mode).glob("*-wire-*.json"))) == 2


def test_capture_io_error_does_not_change_engine_error(tmp_path):
    invalid_directory = tmp_path / "file"
    invalid_directory.write_text("file")
    client = EngineClient.__new__(EngineClient)
    client.stderr = ["stderr"]

    def transport(command):
        raise RuntimeError("engine failed")

    client._request = transport
    with diagnostics.diagnostic_session(invalid_directory) as sink:
        with pytest.raises(RuntimeError, match="engine failed"):
            client.request({"cmd": "get_map"})
        assert sink.summary()["capture_errors"]


def test_reopening_preserves_snapshots_and_counts_existing_failures(tmp_path):
    with diagnostics.diagnostic_session(tmp_path) as sink:
        first = diagnostics.snapshot("same", {"version": 1})
        diagnostics.failure(ValueError("bad"))
        count = sink.events
    with diagnostics.diagnostic_session(tmp_path) as sink:
        second = diagnostics.snapshot("same", {"version": 2})
        diagnostics.emit("worker_timeout")
        assert sink.events == count + 1
        assert sink.failures == 1
    assert first != second
    assert json.loads((tmp_path / first).read_text())["payload"] == {"version": 1}


def test_large_history_keeps_failure_end_and_reports_omissions():
    result = diagnostics.structured(list(range(20003)))
    assert result[-1] == 20002
    assert result[10000] == {"diagnostic_truncated_middle": 3}




def test_reopen_after_partial_write_retains_parseable_worker_outcome(tmp_path):
    (tmp_path / "events.jsonl").write_text('{"event":"done"}\n{"event":"engine_')
    with diagnostics.diagnostic_session(tmp_path) as sink:
        diagnostics.emit("worker_outcome", timed_out=True)
        assert sink.events == 2
    lines = (tmp_path / "events.jsonl").read_text().splitlines()
    assert json.loads(lines[-1])['event'] == "worker_outcome"


@pytest.mark.parametrize("mode", ["off", "failures"])
def test_partial_client_protocol_error_is_preserved(tmp_path, mode):
    client = EngineClient.__new__(EngineClient)

    def transport(command):
        raise ValueError("protocol validation")

    client._request = transport
    with diagnostics.diagnostic_session(tmp_path / mode, mode):
        with pytest.raises(ValueError, match="protocol validation"):
            client.request({"cmd": "action"})


def test_reopen_after_partial_utf8_still_records_worker_outcome(tmp_path):
    (tmp_path / "events.jsonl").write_bytes(b'{"event":"done"}\n{"message":"\xe4\xb8')
    with diagnostics.diagnostic_session(tmp_path) as sink:
        diagnostics.emit("worker_outcome", timed_out=True)
        assert sink.events == 2
        assert sink.errors == []
    last_line = (tmp_path / "events.jsonl").read_bytes().splitlines()[-1]
    assert json.loads(last_line)["event"] == "worker_outcome"


def test_audit_has_only_versioned_reporting_events_and_valid_close_marker(tmp_path):
    with diagnostics.diagnostic_session(tmp_path):
        diagnostics.emit("source_stage", stage="dispatch_source")
        diagnostics.emit("attempt_started", attempt_id=1)
        diagnostics.emit("attempt_finished", success=False)
    audit = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert audit[0] == {"event": "audit_header", "schema_version": 1}
    assert [record["event"] for record in audit[1:]] == ["attempt_started", "attempt_finished"]
    assert len(records(tmp_path)) == 3
    manifest = json.loads((tmp_path / "audit-manifest.json").read_text())
    assert manifest == {"schema_version": 1, "complete": True,
                        "events_size": (tmp_path / "events.jsonl").stat().st_size,
                        "audit_size": (tmp_path / "audit.jsonl").stat().st_size}


def test_reopen_appends_valid_audit_without_losing_original_events(tmp_path):
    with diagnostics.diagnostic_session(tmp_path):
        diagnostics.emit("attempt_finished", success=False)
    with diagnostics.diagnostic_session(tmp_path) as sink:
        assert sink.events == 1
        assert sink.summary()["counts_exact"]
        diagnostics.emit("worker_outcome", timed_out=False)
    audit = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert [record["event"] for record in audit] == [
        "audit_header", "attempt_finished", "worker_outcome",
    ]
    assert json.loads((tmp_path / "counts.json").read_text())["events"] == 2


@pytest.mark.parametrize("partial", [b'{"event":"unfinished', b'{"message":"\xe4\xb8'])
def test_interrupted_audit_cannot_be_made_complete_by_reopening(tmp_path, partial):
    with diagnostics.diagnostic_session(tmp_path):
        diagnostics.emit("attempt_finished")
    with (tmp_path / "events.jsonl").open("ab") as stream:
        stream.write(partial)
    with diagnostics.diagnostic_session(tmp_path):
        diagnostics.emit("worker_outcome", timed_out=True)
    manifest = json.loads((tmp_path / "audit-manifest.json").read_text())
    assert manifest["events_size"] != (tmp_path / "events.jsonl").stat().st_size
    assert json.loads((tmp_path / "events.jsonl").read_bytes().splitlines()[-1])["event"] == "worker_outcome"


def test_legacy_events_are_not_given_false_complete_audit(tmp_path):
    (tmp_path / "events.jsonl").write_text('{"event":"attempt_finished"}\n')
    with diagnostics.diagnostic_session(tmp_path):
        diagnostics.emit("worker_outcome")
    assert not (tmp_path / "audit-manifest.json").exists()
    assert not (tmp_path / "audit.jsonl").exists()


def test_audit_io_failure_preserves_full_event_and_invalidates_marker(tmp_path):
    class BrokenAudit:
        def write(self, line):
            raise OSError("audit disk error")

        def close(self):
            pass

    with diagnostics.diagnostic_session(tmp_path):
        diagnostics.emit("attempt_started")
    with diagnostics.diagnostic_session(tmp_path) as sink:
        sink._audit_stream.close()
        sink._audit_stream = BrokenAudit()
        diagnostics.emit("attempt_finished")
        assert any("audit disk error" in error for error in sink.errors)
    assert [row["event"] for row in records(tmp_path)] == ["attempt_started", "attempt_finished"]
    assert not (tmp_path / "audit-manifest.json").exists()


def test_large_legacy_reopen_only_counts_bounded_tail(monkeypatch, tmp_path):
    (tmp_path / "events.jsonl").write_text('{"event":"source_stage"}\n' * 100000)
    calls = 0
    original = diagnostics.json.loads

    def counted_loads(value):
        nonlocal calls
        calls += 1
        return original(value)

    monkeypatch.setattr(diagnostics.json, "loads", counted_loads)
    with diagnostics.diagnostic_session(tmp_path) as sink:
        assert not sink.summary()["counts_exact"]
        assert 0 < sink.events < 3000
    assert calls < 3000


@pytest.mark.parametrize("mode,stages", [("failures", 2), ("full", 1001)])
def test_failure_capture_samples_stages_and_preserves_exact_failure(monkeypatch, tmp_path,
                                                                  mode, stages):
    now = 10**9
    monkeypatch.setattr(diagnostics.time, "monotonic_ns", lambda: now)
    with diagnostics.diagnostic_session(tmp_path, mode):
        with diagnostics.scope(source_sequence=435):
            diagnostics.emit("source_start")
            for _ in range(1000):
                diagnostics.emit("source_stage", stage="source_decisions")
            now += 10**9
            diagnostics.emit("source_stage", stage="dispatch_source")
            diagnostics.failure(ValueError("mismatch"), stage="source_inventory")
            diagnostics.emit("source_end")
    events = records(tmp_path)
    assert sum(e["event"] == "source_stage" for e in events) == stages
    if mode == "full":
        assert events[0]["event"] == "source_start"
        assert events[-1]["event"] == "source_end"
    else:
        progress = [e for e in events if e["event"] == "source_progress"]
        assert progress[0]["counts"] == {"source_start": 1}
        assert progress[-1]["counts"] == {"source_end": 1}
        assert all(e["first"]["source_sequence"] == e["last"]["source_sequence"] == 435
                   for e in progress)
    failure = next(e for e in events if e["event"] == "execution_failure")
    payload = json.loads((tmp_path / failure["snapshot"]).read_text())["payload"]
    assert payload["stage"] == "source_inventory"
    assert all(e["source_sequence"] == 435 for e in events if e["event"] != "source_progress")


def test_failure_source_progress_has_exact_counts_coordinates_and_physical_event_count(monkeypatch,
                                                                                    tmp_path):
    now = 10**9
    monkeypatch.setattr(diagnostics.time, 'monotonic_ns', lambda: now)
    with diagnostics.diagnostic_session(tmp_path, strategy='ordinary', attempt_id='one') as sink:
        for sequence, source_type in [(7, 'room'), (8, 'draw'), (9, 'draw')]:
            with diagnostics.scope(source_sequence=sequence, source_index=sequence - 7):
                diagnostics.emit('source_start', source_type=source_type)
                diagnostics.emit('source_end', outcome='NoneType')
        assert records(tmp_path) == []
        now += 10**9
        diagnostics.emit('source_stage', stage='dispatch_source')
        progress = records(tmp_path)[0]
        assert progress['counts'] == {'source_start': 3, 'source_end': 3}
        assert progress['source_types'] == {'room': 1, 'draw': 2}
        assert progress['first']['source_sequence'] == 7
        assert progress['last']['source_sequence'] == 9
        assert progress['first']['source_index'] == 0
        assert progress['last']['source_index'] == 2
        assert sink.events == 2
    assert json.loads((tmp_path / 'counts.json').read_text())['events'] == 2


def test_source_progress_flushes_before_context_and_lifecycle_boundaries(tmp_path):
    with diagnostics.diagnostic_session(tmp_path):
        with diagnostics.scope(strategy='ordinary', attempt_id=1, segment_id='a', source_sequence=7):
            diagnostics.emit('source_start', source_type='room')
        with diagnostics.scope(strategy='recovery', attempt_id=2, segment_id='b', source_sequence=9):
            diagnostics.emit('source_start', source_type='draw')
            diagnostics.emit('restore_started')
            diagnostics.emit('source_end')
            diagnostics.emit('engine_error')
            diagnostics.emit('source_start', source_type='power')
            diagnostics.emit('segment_end')
            diagnostics.emit('source_end')  # close also persists the remaining aggregate.
    events = records(tmp_path)
    assert [e['event'] for e in events] == [
        'source_progress', 'source_progress', 'restore_started', 'source_progress',
        'engine_error', 'source_progress', 'segment_end', 'source_progress',
    ]
    assert events[0]['attempt_id'] == 1 and events[0]['strategy'] == 'ordinary'
    assert all(e['attempt_id'] == 2 and e['strategy'] == 'recovery' for e in events[1:])
    audit = [json.loads(line) for line in (tmp_path / 'audit.jsonl').read_text().splitlines()]
    assert [e['event'] for e in audit] == ['audit_header', 'restore_started']


def test_engine_duration_excludes_response_capture(monkeypatch, tmp_path):
    now = 100
    monkeypatch.setattr(diagnostics.time, "monotonic_ns", lambda: now)
    with diagnostics.diagnostic_session(tmp_path) as sink:
        original_wire = sink.wire

        def slow_wire(*args):
            nonlocal now
            now += 200
            return original_wire(*args)

        monkeypatch.setattr(sink, "wire", slow_wire)
        diagnostics.request_finished((1, 50), response={"decision": "combat_play"})
    event = records(tmp_path)[-1]
    assert event["duration_ns"] == 50
    assert event["capture_duration_ns"] == 200

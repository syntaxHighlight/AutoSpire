"""Bounded playback messages and process supervision under stalled consumers."""

import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from training.preprocessing import worker


def make_job(root: Path, **program_options: object) -> Path:
    files = {
        'replay/__init__.py': '',
        'replay/playback/__init__.py': '',
        'replay/runtime.py': (
            'def identities(*args, **kwargs): return {}\n'
            'def verification_identity(versions): return versions\n'
        ),
        'replay/package.py': (
            'import json\n'
            'def read_package(path): return json.loads(path.read_bytes())\n'
        ),
        'replay/playback/execution.py': '''import os, subprocess, sys, time
from pathlib import Path

def visible(frame):
    return {'value': frame['value']}

def replay_program(program, engine, *, timeout, retain_observations, observer):
    assert retain_observations is False, 'executor must not retain observations'
    if program.get('descendant'):
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
        Path('descendant.pid').write_text(str(child.pid))
    Path('playback.started').write_text(str(os.getpid()))
    if program.get('hang'):
        time.sleep(60)
    if program.get('forbidden_import'):
        __import__('training')
    if program.get('source_read'):
        Path('forbidden.jsonl').read_text()
    records = []
    instructions = program.get('instructions', [{'op': 'action'}] * program.get('count', 1))
    for order, instruction in enumerate(instructions):
        record = dict(kind=instruction['op'], order=order, continuity=0,
                      completed=True, executed=True, metadata={})
        records.append(record)
        value = 'x' * program.get('observation_size', 0) or order
        frame = {'value': value} if instruction['op'] == 'action' else {}
        observer(instruction, frame, frame, record)
        assert 'observation' not in record and 'after' not in record
        if instruction['op'] == 'restore':
            for previous in records[:-1]:
                previous['abandoned'] = True
    if program.get('error'):
        raise ValueError('playback exploded')
    return dict(records=records, operation_completed=True,
                actions=sum(record['kind'] == 'action' for record in records))
''',
    }
    hashes = {'snapshot/src/' + name: hashlib.sha256(content.encode()).hexdigest()
              for name, content in files.items()}
    identity = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode())
    snapshot = root / identity.hexdigest()
    for relative, content in files.items():
        path = snapshot / 'snapshot/src' / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    (snapshot / 'snapshot.json').write_text(json.dumps(hashes))
    package = root / 'package.json'
    package.write_text(json.dumps(dict(program=program_options,
                                      verification=dict(key='source', identity={}))))
    dotnet = Path(sys.executable).resolve()
    job = root / 'job.json'
    job.write_text(json.dumps(dict(snapshot=str(snapshot), snapshot_identity=snapshot.name,
        dotnet=str(dotnet), dotnet_sha256=worker.file_hash(dotnet), identities={},
        package=str(package), package_sha256=worker.file_hash(package), timeout=10)))
    return job


def read_messages(reader: socket.socket) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    with reader.makefile('rb') as incoming:
        while line := incoming.readline(worker.MAX_STREAM_MESSAGE_BYTES + 1):
            assert len(line) <= worker.MAX_STREAM_MESSAGE_BYTES
            assert line.endswith(b'\n')
            messages.append(json.loads(line))
    return messages


def collect(job: Path, *, failed: bool = False) -> list[dict[str, Any]]:
    sender, reader = socket.socketpair()
    reader.settimeout(10)
    with sender, reader, ThreadPoolExecutor(max_workers=1) as pool:
        incoming = pool.submit(read_messages, reader)
        if failed:
            with pytest.raises(ValueError, match='worker exited 1'):
                worker.run_worker(job, timeout=10, stopping=threading.Event(), stream=sender)
        else:
            worker.run_worker(job, timeout=10, stopping=threading.Event(), stream=sender)
        return incoming.result(timeout=10)


def test_streams_records_without_retaining_observations_or_result_files(tmp_path: Path) -> None:
    job = make_job(tmp_path, instructions=[{'op': 'capture'}, {'op': 'action'},
                                           {'op': 'restore'}, {'op': 'action'}])
    # A stale legacy destination must be neither consulted nor overwritten.
    legacy = tmp_path / 'result.json'
    legacy.write_text('untouched')
    control = json.loads(job.read_bytes())
    control['result'] = str(legacy)
    job.write_text(json.dumps(control))
    messages = collect(job)
    assert [message['type'] for message in messages] == ['record'] * 4 + ['result']
    records = [message['record'] for message in messages[:-1]]
    assert [record['order'] for record in records] == [0, 1, 2, 3]
    assert records[1]['observation'] == records[1]['after'] == {'value': 1}
    assert records[3]['observation'] == records[3]['after'] == {'value': 3}
    assert all('observation' not in records[index] and 'after' not in records[index]
               for index in (0, 2))
    # Restore may alter metadata in the executor, after earlier records were sent.
    assert all('abandoned' not in record for record in records)
    payload = messages[-1]['payload']
    assert payload['status'] == 'passed'
    assert payload['result'] == dict(actions=2, operation_completed=True,
                                    replay_status='completed', verification_status='not_run')
    assert legacy.read_text() == 'untouched'
    assert not list(tmp_path.rglob('*.jsonl*'))
    assert not (tmp_path / 'stderr.log').read_bytes()


def test_failure_after_records_is_reported_as_final_failed_payload(tmp_path: Path) -> None:
    messages = collect(make_job(tmp_path, count=3, error=True), failed=True)
    assert [message['type'] for message in messages] == ['record'] * 3 + ['result']
    assert messages[-1]['payload'] == dict(status='failed', error='ValueError: playback exploded')
    assert not (tmp_path / 'result.json').exists()


def test_oversize_record_fails_before_emitting_partial_line(tmp_path: Path) -> None:
    messages = collect(make_job(tmp_path, observation_size=worker.MAX_STREAM_MESSAGE_BYTES),
                       failed=True)
    assert len(messages) == 1 and messages[0]['type'] == 'result'
    assert messages[0]['payload']['status'] == 'failed'
    assert f'exceeds {worker.MAX_STREAM_MESSAGE_BYTES} bytes' in messages[0]['payload']['error']
    assert not (tmp_path / 'result.json').exists()


def test_message_limit_includes_json_envelope_encoding_and_newline(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    message = dict(type='record', record={'value': '汉字\n'})
    encoded = (json.dumps(message, allow_nan=False, separators=(',', ':')) + '\n').encode()
    monkeypatch.setattr(worker, 'MAX_STREAM_MESSAGE_BYTES', len(encoded))
    worker.emit_message(message)
    assert capsys.readouterr().out.encode() == encoded
    monkeypatch.setattr(worker, 'MAX_STREAM_MESSAGE_BYTES', len(encoded) - 1)
    with pytest.raises(ValueError, match='exceeds'):
        worker.emit_message(message)
    assert not capsys.readouterr().out


@pytest.mark.parametrize('damage,reason', [
    ('snapshot_identity', 'snapshot identity mismatch'),
    ('dotnet_sha256', 'dotnet identity changed'),
    ('package_sha256', 'pinned SQL package bytes'),
    ('identities', 'identities differ'),
])
def test_failed_identity_checks_emit_result_and_no_records(
    tmp_path: Path, damage: str, reason: str,
) -> None:
    job = make_job(tmp_path)
    control = json.loads(job.read_bytes())
    control[damage] = {'changed': True} if damage == 'identities' else 'changed'
    job.write_text(json.dumps(control))
    messages = collect(job, failed=True)
    assert len(messages) == 1 and messages[0]['type'] == 'result'
    assert messages[0]['payload']['status'] == 'failed'
    assert reason in messages[0]['payload']['error']
    assert not (tmp_path / 'playback.started').exists()


@pytest.mark.parametrize('option,reason', [
    ('forbidden_import', 'forbidden playback import'),
    ('source_read', 'source log access'),
])
def test_streaming_preserves_playback_loading_guards(
    tmp_path: Path, option: str, reason: str,
) -> None:
    messages = collect(make_job(tmp_path, **{option: True}), failed=True)
    assert len(messages) == 1
    assert messages[0]['payload']['status'] == 'failed'
    assert reason in messages[0]['payload']['error']


@pytest.mark.parametrize('cancel', [False, True])
def test_stalled_consumer_can_be_timed_out_or_cancelled(tmp_path: Path, cancel: bool) -> None:
    job = make_job(tmp_path, count=10000, observation_size=65536)
    stopping = threading.Event()
    sender, reader = socket.socketpair()
    sender.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
    reader.settimeout(5)
    with sender, reader, ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(worker.run_worker, job, timeout=5 if cancel else 1,
                             stopping=stopping, stream=sender)
        # Data becomes readable only once replay reaches its first streaming write.
        assert reader.recv(1, socket.MSG_PEEK) == b'{'
        assert not future.done()
        if cancel:
            stopping.set()
        expected = RuntimeError if cancel else TimeoutError
        with pytest.raises(expected, match='interrupted' if cancel else 'timeout'):
            future.result(timeout=5)
        # run_worker keeps its sender object open; shutdown must still deliver EOF.
        data = bytearray()
        while block := reader.recv(65536):
            data.extend(block)
        assert len(data) < 2 * 1024 * 1024
    assert not (tmp_path / 'result.json').exists()


@pytest.mark.parametrize('hang', [False, True])
def test_worker_reaps_child_and_kills_descendants_on_exit_or_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hang: bool,
) -> None:
    job = make_job(tmp_path, descendant=True, hang=hang)
    processes: list[subprocess.Popen[bytes]] = []
    groups: list[tuple[int, int]] = []
    original_popen = subprocess.Popen
    original_killpg = os.killpg

    def launch(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    def kill_group(pid: int, sig: int) -> None:
        groups.append((pid, sig))
        original_killpg(pid, sig)

    monkeypatch.setattr(subprocess, 'Popen', launch)
    monkeypatch.setattr(os, 'killpg', kill_group)
    sender, reader = socket.socketpair()
    reader.settimeout(5)
    with sender, reader, ThreadPoolExecutor(max_workers=1) as pool:
        incoming = pool.submit(read_messages, reader)
        if hang:
            with pytest.raises(TimeoutError, match='timeout'):
                worker.run_worker(job, timeout=1, stopping=threading.Event(), stream=sender)
        else:
            worker.run_worker(job, timeout=5, stopping=threading.Event(), stream=sender)
        incoming.result(timeout=5)
    assert len(processes) == 1 and processes[0].returncode is not None
    assert groups == [(processes[0].pid, signal.SIGKILL)]
    descendant = int((tmp_path / 'descendant.pid').read_text())
    # A killed descendant can briefly remain a zombie until adopted/reaped by init.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(descendant, 0)
        except ProcessLookupError:
            break
        time.sleep(.02)
    else:
        pytest.fail('worker descendant survived process-group cleanup')


def test_startup_failure_still_signals_eof(tmp_path: Path) -> None:
    job = tmp_path / 'job.json'
    job.write_text('{broken')
    sender, reader = socket.socketpair()
    with sender, reader:
        reader.settimeout(1)
        with pytest.raises(ValueError):
            worker.run_worker(job, timeout=1, stopping=threading.Event(), stream=sender)
        assert reader.recv(1) == b''

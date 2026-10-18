"""A failed isolated worker is a reported outcome, not a lost cohort report."""

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from replay.jobs import audit
from replay.playback import isolated as playback


class ReplayError(ValueError):
    def __init__(self, cause, verified_instructions, at):
        super().__init__(str(cause))
        self.verified_instructions, self.at = verified_instructions, at


def test_audit_keeps_successes_and_failure_location_and_publishes_incrementally(tmp_path, monkeypatch):
    raw = b'\n'
    sha = hashlib.sha256(raw).hexdigest()
    source = tmp_path / 'source.jsonl.gz'
    source.write_bytes(gzip.compress(raw))
    ids = [f'source-{n}' for n in range(3)]
    rows = [dict(run_hash=key, compile_status='partial', completed_combats=2,
                 verification_status='passed', native_result=None, end='prefix',
                 elapsed_seconds=1, compile_seconds=.5, verification_seconds=.5)
            for key in ids]
    for row in rows[:2]:
        row['package'] = str(tmp_path / row['run_hash'])
    for name, payload in {
        'run.json': dict(snapshot=str(tmp_path), config={'dotnet': 'dotnet'}, identities={}),
        'status.json': dict(rows=rows, summary={'sources': 3}, elapsed_seconds=2),
        'manifest.json': dict(runs=[dict(run_hash=key, path=str(source), sha256=sha) for key in ids]),
    }.items():
        (tmp_path / name).write_text(json.dumps(payload))

    class Process:
        def __init__(self, command, **kwargs):
            self.failed = Path(command[command.index('--play') + 1]).name == ids[0]
            self.returncode = 1 if self.failed else 0

        def communicate(self, timeout=None):
            result = dict(status='failed' if self.failed else 'passed', seconds=.1,
                          completed_combats=2, actions=[], boundaries=[])
            if self.failed:
                result.update(error='action semantic binding mismatch',
                              at={'sequence': 2570}, verified_instructions=450)
            return json.dumps(result), ''

    monkeypatch.setattr(subprocess, 'Popen', Process)
    for key in ids[:2]:
        (tmp_path / key).write_text(json.dumps(dict(ir_sha256='ir',
            program={'metadata': {'source': {'id': key, 'sha256': sha}}})))
    output = tmp_path / 'regression.json'
    seen = []

    def progress(event):
        if event.get('completed', 0):
            saved = json.loads(output.read_text())
            assert len(saved['rows']) == event['completed']
            seen.append(event['completed'])

    # Standalone audit uses pinned metadata and does not need source logs.
    run = json.loads((tmp_path / 'run.json').read_text())
    run['inputs'] = {'manifests': {'v7': json.loads((tmp_path / 'manifest.json').read_text())}}
    (tmp_path / 'run.json').write_text(json.dumps(run))
    source.unlink()
    (tmp_path / 'manifest.json').unlink()
    report = audit.audit(argparse.Namespace(run=tmp_path, initial=None, workers=2, timeout=1,
        manifest=None, output=output), on_progress=progress)
    assert report['audit_complete'] is True
    assert report['audit_errors'] == 1
    assert report['isolated_replay_statuses'] == {'failed': 1, 'passed': 1, 'not_published': 1}
    assert [row['run_hash'] for row in report['rows']] == ids
    failure = report['rows'][0]
    assert failure['isolated_replay']['at'] == {'sequence': 2570}
    assert failure['isolated_replay']['verified_instructions'] == 450
    assert seen[0] == 1 and seen[-1] == 3


def test_worker_serializes_replay_location_and_returns_failure(monkeypatch, capsys):
    def fail(*args):
        raise ReplayError(ValueError('action semantic binding mismatch'), 450, {'sequence': 2570})
    monkeypatch.setattr(playback, 'isolated_replay', fail)
    monkeypatch.setattr(sys, 'argv', ['worker', '--play', 'package', '--engine', 'engine'])
    assert playback._play_main() == 1
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'failed'
    assert result['at'] == {'sequence': 2570}
    assert result['verified_instructions'] == 450
    assert 'action semantic binding mismatch' in result['error']


def test_timeout_kills_worker_group_and_returns_diagnostic(tmp_path, monkeypatch):
    calls = []

    class Process:
        pid = 123

        def __init__(self, *args, **kwargs):
            pass

        def communicate(self, timeout=None):
            if timeout:
                raise subprocess.TimeoutExpired('worker', timeout)
            calls.append('reaped')
            return '', ''

    monkeypatch.setattr(subprocess, 'Popen', Process)
    monkeypatch.setattr(playback.os, 'killpg', lambda pid, signal: calls.append(pid))
    result = playback.run_isolated_replay(tmp_path / 'package', tmp_path, dotnet='dotnet', timeout=1)
    assert result['status'] == 'failed'
    assert result['error'] == 'isolated replay timeout'
    assert calls == [123, 'reaped']


@pytest.mark.parametrize('forbidden', [None, 'replay.compilation.compiler', 'replay.source.loading', 'z3', 'source'])
def test_isolated_audit_keeps_current_records_and_guards(forbidden: str | None, tmp_path: Path) -> None:
    # Permanent audit guards run in a child, just as production playback does.
    script = '''
import importlib, json, sys
from pathlib import Path
from unittest.mock import patch
from replay.playback import package as artifacts
from replay.playback.isolated import isolated_replay
records = [dict(kind='action', command={'cmd': 'choose'}, order=0),
           dict(kind='automatic', order=1), dict(kind='checkpoint', order=2)]
def replay_package(path, engine, *, retain_observations):
    assert retain_observations is False
    if sys.argv[1] not in ('None', 'source'):
        importlib.import_module(sys.argv[1])
    if sys.argv[1] == 'source':
        Path(sys.argv[2]).read_text()
    return dict(replay_status='passed', replay_seconds=0, digest='digest',
                completed_combats=0, actions=2, external_actions=1, automatic_actions=1,
                native_result=None, records=records)
with patch.object(artifacts, 'replay_package', replay_package):
    try:
        print(json.dumps(isolated_replay(Path('package.json'), Path('engine'))))
    except RuntimeError as exc:
        print(json.dumps({'error': str(exc)}))
'''
    source = tmp_path / 'source.jsonl'
    source.write_text('forbidden')
    child = subprocess.run([sys.executable, '-c', script, str(forbidden), str(source)],
                           capture_output=True, text=True, timeout=20, check=True)
    result = json.loads(child.stdout)
    if forbidden:
        assert ('forbidden playback import' if forbidden != 'source' else 'source log access') in result['error']
    else:
        assert result['record_protocol'] == 'autospire-replay-records-v3'
        assert [record['kind'] for record in result['records']] == ['action', 'automatic', 'checkpoint']
        assert result['automatic_actions'] == 1
        assert result['actual_actions'] == 2
        assert result['actions'] == []
        assert result['boundaries'] == []

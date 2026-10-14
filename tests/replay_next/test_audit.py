"""A failed isolated worker is a reported outcome, not a lost cohort report."""

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from autospire.replay_next import audit
from autospire.replay_next import audit_playback as playback


class ReplayError(ValueError):
    def __init__(self, cause, verified_instructions, at):
        super().__init__(str(cause))
        self.verified_instructions, self.at = verified_instructions, at


@pytest.mark.parametrize('historical', [False, True])
def test_audit_keeps_successes_and_failure_location_and_publishes_incrementally(tmp_path, monkeypatch, historical):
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
        'baseline.json': dict(origin=str(tmp_path), runs=[dict(run_hash=key, source_sha256=sha,
            success=n < 1, samples=0) for n, key in enumerate(ids)]),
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
            program={'source': {'id': key, 'sha256': sha}}, compilation={'failure_at': None})))
    monkeypatch.setattr(audit, 'compare_legacy', lambda *args: {'legacy_actions': 0})
    output = tmp_path / 'regression.json'
    seen = []

    def progress(event):
        if event.get('completed', 0):
            saved = json.loads(output.read_text())
            assert len(saved['rows']) == event['completed']
            seen.append(event['completed'])

    if not historical:
        # Standalone audit uses pinned metadata and must not need source logs or a legacy cohort.
        run = json.loads((tmp_path / 'run.json').read_text())
        run['inputs'] = {'manifests': {'v7': json.loads((tmp_path / 'manifest.json').read_text())}}
        (tmp_path / 'run.json').write_text(json.dumps(run))
        source.unlink()
        (tmp_path / 'baseline.json').unlink()
        (tmp_path / 'manifest.json').unlink()
    report = audit.audit(argparse.Namespace(run=tmp_path, initial=None, workers=2, timeout=1,
        baseline=tmp_path / 'baseline.json' if historical else None,
        manifest=tmp_path / 'manifest.json' if historical else None, output=output),
        on_progress=progress)
    assert report['audit_complete'] is True
    assert report['audit_errors'] == 1
    assert report['isolated_replay_statuses'] == {'failed': 1, 'passed': 1, 'not_published': 1}
    assert [row['run_hash'] for row in report['rows']] == ids
    failure = report['rows'][0]
    assert failure['isolated_replay']['at'] == {'sequence': 2570}
    assert failure['isolated_replay']['verified_instructions'] == 450
    assert failure['comparison']['status'] == ('not_run' if historical else 'not_requested')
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


@pytest.mark.parametrize('historical', [False, True])
def test_isolated_audit_uses_record_metadata_after_fused_automatic_steps(historical, tmp_path):
    # The isolated worker installs permanent source/import audit guards; exercise
    # it in a child just as production does, without contaminating pytest.
    script = '''
import json, sys
from pathlib import Path
from unittest.mock import patch
from autospire.replay_next import artifacts
from autospire.replay_next.audit_playback import isolated_replay
historical = sys.argv[1] == 'True'
facts = dict(act=1, floor=1, hp=80, max_hp=80, gold=99,
             decision='map_select', combat_result=None, victory=None)
action = dict(kind='action', order=0, at={}, command={}, supervised=True, guard='first')
checkpoint = dict(kind='checkpoint', order=1 if historical else 2, at={},
                  facts=facts, expected={'hp': 80}, uncompared=['gold'])
instructions = [dict(guard='first'), dict(expected={'hp': 80}, uncompared=['gold'])]
records = [action, checkpoint] if historical else [action, dict(kind='automatic'), checkpoint]
program = dict(instructions=instructions)
if historical:
    action.pop('guard')
    checkpoint.pop('expected')
    checkpoint.pop('uncompared')
else:
    program['automatic_policy'] = 1
def replay_package(path, engine, retain_observations=False):
    return dict(replay_status='passed', replay_seconds=0, digest='digest',
                completed_combats=0, actions=len(records)-1,
                external_actions=1, automatic_actions=0 if historical else 1, records=records)
with patch.object(Path, 'read_text', return_value='{}'), patch.object(artifacts, 'read_package', return_value={'program': program}), \
     patch.object(artifacts, 'replay_package', replay_package):
    print(json.dumps(isolated_replay(Path('package.json'), Path('engine'))))
'''
    child = subprocess.run([sys.executable, '-c', script, str(historical)],
                           capture_output=True, text=True, timeout=20, check=True)
    result = json.loads(child.stdout)
    assert result['actions'][0]['guard'] == 'first'
    assert result['boundaries'][0]['compared'] == ['hp']
    assert result['boundaries'][0]['uncompared'] == ['gold']
    assert result['automatic_actions'] == (0 if historical else 1)
    assert result['actual_actions'] == (1 if historical else 2)

"""Legacy frozen audit compatibility never enables sources or search execution."""

import hashlib
import json
from pathlib import Path

import pytest

from autospire.replay_next.audit_playback import run_isolated_replay


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _legacy_snapshot(tmp_path: Path, behavior: str = '', *, exception_body: str = 'pass') -> tuple[Path, Path]:
    source = tmp_path / 'source.jsonl'
    source.write_text('private source must never be read')
    artifacts = '''
import hashlib, json
from pathlib import Path
from autospire.replay_next.budget import BudgetExceeded

def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def identities(engine):
    # IDENTITY_BEHAVIOR
    values = {str(p.relative_to(engine)): file_hash(p) for p in engine.rglob('*') if p.is_file()}
    return dict(engine=hashlib.sha256(json.dumps(values, sort_keys=True, separators=(',', ':')).encode()).hexdigest())

def read_package(path):
    return json.loads(path.read_text())

def replay_package(path, engine, retain_observations=False):
    assert identities(engine) == read_package(path)['verification']['identity']
    assert issubclass(BudgetExceeded, ValueError)
    # PLAY_BEHAVIOR
    return dict(replay_status='passed', replay_seconds=0, digest='same', completed_combats=1,
                actions=1, external_actions=1, automatic_actions=0, native_result='victory', records=[])
'''
    actions = {
        'identity_log': "(engine / 'logs/history.jsonl').read_text()",
        'play_log': "(engine / 'logs/history.jsonl').read_text()",
        'source': f'Path({str(source)!r}).read_text()',
        'compiler': 'import autospire.replay_next.compiler',
        'search': 'import autospire.replay_next.scheduling',
        'budget': 'from autospire.replay_next.budget import Budget',
    }
    artifacts = artifacts.replace('# IDENTITY_BEHAVIOR', actions.get(behavior, '') if behavior == 'identity_log' else '')
    artifacts = artifacts.replace('# PLAY_BEHAVIOR', actions.get(behavior, '') if behavior != 'identity_log' else '')
    budget = '''"""Old compilation budget: only the exception is needed by replay."""
class BudgetExceeded(ValueError):
    pass
class Budget:
    def consume(self):
        raise RuntimeError('search budget must not run')
raise RuntimeError('old budget module must not execute')
'''
    budget = budget.replace('    pass', '    ' + exception_body)
    payloads = {
        'snapshot/src/autospire/__init__.py': '',
        'snapshot/src/autospire/replay_next/__init__.py': '',
        'snapshot/src/autospire/replay_next/artifacts.py': artifacts,
        'snapshot/src/autospire/replay_next/budget.py': budget,
        'snapshot/src/autospire/replay_next/compiler.py': '',
        'snapshot/src/autospire/replay_next/scheduling.py': '',
        'engine/lib/game.dll': 'native fixture',
        'engine/logs/history.jsonl': 'old declared runtime input',
    }
    fingerprints = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in payloads.items()}
    snapshot = tmp_path / 'snapshots' / _digest(fingerprints)
    for name, text in payloads.items():
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (snapshot / 'snapshot.json').write_text(json.dumps(fingerprints))
    engine_hashes = {name.removeprefix('engine/'): sha for name, sha in fingerprints.items() if name.startswith('engine/')}
    package = tmp_path / 'package.json'
    package.write_text(json.dumps(dict(format='autospire-executed-ir-v3',
        verification=dict(identity=dict(engine=_digest(engine_hashes))))))
    return package, snapshot


def test_legacy_frozen_package_audits_without_executing_search_budget(tmp_path: Path) -> None:
    package, snapshot = _legacy_snapshot(tmp_path)
    result = run_isolated_replay(package, snapshot, dotnet='unused', timeout=15)
    assert result['status'] == 'passed', result
    assert result['digest'] == 'same'


@pytest.mark.parametrize('behavior', ['identity_log', 'play_log', 'source', 'compiler', 'search', 'budget'])
def test_legacy_compatibility_does_not_enable_sources_or_search(tmp_path: Path, behavior: str) -> None:
    package, snapshot = _legacy_snapshot(tmp_path, behavior)
    result = run_isolated_replay(package, snapshot, dotnet='unused', timeout=15)
    assert result['status'] == 'failed', result
    assert any(fragment in result['error'] for fragment in (
        'source log access', 'forbidden playback import', "cannot import name 'Budget'")), result


@pytest.mark.parametrize('name', ['engine/logs/history.jsonl', 'engine/lib/game.dll',
                                 'snapshot/src/autospire/replay_next/budget.py', 'snapshot.json'])
def test_changed_legacy_inputs_fail_audit(tmp_path: Path, name: str) -> None:
    package, snapshot = _legacy_snapshot(tmp_path)
    path = snapshot / name
    path.write_text(path.read_text() + 'changed')
    result = run_isolated_replay(package, snapshot, dotnet='unused', timeout=15)
    assert result['status'] == 'failed', result


def test_undeclared_engine_log_is_never_read(tmp_path: Path) -> None:
    package, snapshot = _legacy_snapshot(tmp_path)
    (snapshot / 'engine/logs/new.jsonl').write_text('not in frozen manifest')
    result = run_isolated_replay(package, snapshot, dotnet='unused', timeout=15)
    assert result['status'] == 'failed'
    assert 'source log access' in result['error']

@pytest.mark.parametrize('exception_body', ["raise RuntimeError('must not execute')", 'value = 1'])
def test_nontrivial_legacy_exception_is_rejected(tmp_path: Path, exception_body: str) -> None:
    package, snapshot = _legacy_snapshot(tmp_path, exception_body=exception_body)
    result = run_isolated_replay(package, snapshot, dotnet='unused', timeout=15)
    assert result['status'] == 'failed'
    assert 'unsupported legacy budget exception' in result['error']


def test_current_manifest_cannot_enable_legacy_budget_compatibility(tmp_path: Path) -> None:
    package, snapshot = _legacy_snapshot(tmp_path)
    raw = json.loads(package.read_text())
    raw['verification']['identity']['engine_manifest'] = 'autospire-native-runtime-v1'
    package.write_text(json.dumps(raw))
    result = run_isolated_replay(package, snapshot, dotnet='unused', timeout=15)
    assert result['status'] == 'failed'
    assert 'forbidden playback import: autospire.replay_next.budget' in result['error']

"""Native worker failure cannot erase an already validated reconstruction."""

import gzip
import json
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest

import autospire.replay.execution.artifacts as execution_artifacts
import autospire.replay.execution.bundles as execution_bundles
import autospire.replay.execution.command as execution_command
import autospire.replay.execution.profiles as execution_profiles
import autospire.replay.execution.source_run as execution_source_run
import autospire.replay.execution.workers as execution_workers
from autospire.replay.execution import converter


def worker_program(directory, *, finish=False, crash=False):
    # Real subprocess writes a complete baseline before hanging in native work.
    return '''import gzip, hashlib, json, pathlib, time
out = pathlib.Path(%r)
data = gzip.compress((json.dumps({'sequence': 3, 'value': 'ordinary'}) + '\\n').encode())
result = {'run_hash': 'source', 'samples': 1, 'completed_combats': 1,
          'success': False, 'error': 'original_boundary',
          'recovery_strategy': {'selected': 'reconstruction', 'reason': 'native_pending',
                                'incomplete_attempt': True},
          'samples_sha256': hashlib.sha256(data).hexdigest()}
(out / 'source.samples.jsonl.gz').write_bytes(data)
(out / 'source.result.json').write_text(json.dumps(result))
''' % str(directory) + ('''data = gzip.compress(b'{"sequence":3,"value":"ordinary"}\\n{"sequence":4,"value":"native"}\\n')
result.update(samples=2, completed_combats=2)
result['recovery_strategy'] = {'selected': 'native_checkpoint', 'reason': 'validated_prefix_preserved'}
result['samples_sha256'] = hashlib.sha256(data).hexdigest()
(out / 'source.samples.jsonl.gz').write_bytes(data)
(out / 'source.result.json').write_text(json.dumps(result))
''' if finish else 'raise SystemExit(9)\n' if crash else 'time.sleep(10)\n')


@pytest.mark.parametrize('crash', [False, True])
def test_worker_timeout_or_error_keeps_own_baseline_not_stale_final(tmp_path, crash):
    output, worker = tmp_path / 'final', tmp_path / 'nonce'
    output.mkdir()
    worker.mkdir()
    execution_bundles.write_conversion_bundle(output, 'source', {'run_hash': 'source', 'samples': 1}, [{'sequence': 999}])
    result = execution_workers.run_conversion_worker([sys.executable, '-c', worker_program(worker, crash=crash)],
                                              worker, output, 'source', timeout=1)
    actual, samples = execution_bundles.read_conversion_bundle(output, 'source')
    assert actual == result and samples == [{'sequence': 3, 'value': 'ordinary'}]
    assert result['completed_combats'] == 1 and result['error'] == 'original_boundary'
    strategy = result['recovery_strategy']
    assert strategy['selected'] == 'reconstruction' and strategy['incomplete_attempt']
    assert strategy['native_attempt']['status'] == ('worker_error' if crash else 'timeout')
    assert not execution_bundles.conversion_bundle_reusable(output, 'source', result)


def test_worker_without_baseline_never_reads_previous_result(tmp_path):
    output, worker = tmp_path / 'final', tmp_path / 'nonce'
    output.mkdir()
    worker.mkdir()
    old = execution_bundles.write_conversion_bundle(output, 'source', {'run_hash': 'source', 'samples': 1}, [{'sequence': 999}])
    result = execution_workers.run_conversion_worker([sys.executable, '-c', 'raise SystemExit(9)'],
                                              worker, output, 'source', timeout=1)
    assert result['samples'] == 0 and result['error'].startswith('worker_error')
    assert execution_bundles.read_conversion_bundle(output, 'source')[0] == old


def test_finished_native_replaces_whole_baseline_and_is_reusable(tmp_path):
    output, worker = tmp_path / 'final', tmp_path / 'nonce'
    worker.mkdir()
    result = execution_workers.run_conversion_worker([sys.executable, '-c', worker_program(worker, finish=True)],
                                              worker, output, 'source', timeout=1)
    actual, samples = execution_bundles.read_conversion_bundle(output, 'source')
    assert actual == result and len(samples) == 2
    assert result['recovery_strategy']['selected'] == 'native_checkpoint'
    assert execution_bundles.conversion_bundle_reusable(output, 'source', result)
    (output / 'source.samples.jsonl.gz').write_bytes(gzip.compress(b'{}\n'))
    assert not execution_bundles.conversion_bundle_reusable(output, 'source', result)


def test_cli_sink_enriches_owned_copy_before_native_failure(tmp_path, monkeypatch):
    header = {'t': 'header', 's': 0, 'character': 'IRONCLAD', 'ascension': 0, 'seed': 'test', 'replay_version': 7}
    data = json.dumps(header).encode()
    raw = tmp_path / 'source.gz'
    raw.write_bytes(gzip.compress(data))
    import hashlib
    row = {'run_hash': 'source', 'path': str(raw), 'sha256': hashlib.sha256(data).hexdigest(), 'win': False}
    (tmp_path / 'manifest.json').write_text(json.dumps({'runs': [row]}))
    profile = {'unlock_profile': 'all'}
    monkeypatch.setattr(execution_artifacts, 'engine_fingerprint', lambda engine: {'native': 'sha'})
    monkeypatch.setattr(execution_profiles, 'replay_profile', lambda row: profile)
    monkeypatch.setattr(execution_source_run, 'admit_replay', lambda *a, **kw: SimpleNamespace(
        reason=None, environment='known', unknown_environment_headers=(), recorder_versions=(7,), eligibility_version=1))
    result = {'samples': 1, 'completed_combats': 1, 'success': False,
              'recovery_strategy': {'selected': 'reconstruction', 'reason': 'native_not_needed'}}
    samples = [{'sequence': 3, 'observation': {'nested': [1, 2]}}]
    original = deepcopy((result, samples))
    def convert(*args, recovery_baseline_sink, **kwargs):
        recovery_baseline_sink((result, samples))
        raise RuntimeError('native worker died')
    monkeypatch.setattr(converter, 'convert', convert)
    monkeypatch.setattr(sys, 'argv', ['converter', '--dataset', str(tmp_path), '--engine', str(tmp_path),
                                    '--run-hash', 'source', '--recovery', 'auto'])
    with pytest.raises(RuntimeError, match='native worker died'):
        execution_command.main()
    actual, saved = execution_bundles.read_conversion_bundle(tmp_path / 'converted', 'source')
    assert (result, samples) == original
    assert actual['source_sha256'] == row['sha256'] and actual['engine_fingerprint'] == {'native': 'sha'}
    assert actual['recovery_strategy']['reason'] == 'native_pending'
    assert saved[0]['replay_profile'] == profile and saved[0]['source_admission'] == actual['source_admission']


@pytest.mark.parametrize('selected', ['reconstruction'])
def test_interrupted_native_publication_retains_separate_committed_baseline(tmp_path, selected):
    worker = tmp_path / 'nonce'
    baseline = {'run_hash': 'source', 'samples': 1, 'completed_combats': 1,
                'recovery_strategy': {'selected': selected, 'reason': 'native_pending',
                                      'incomplete_attempt': True}}
    execution_bundles.write_conversion_bundle(worker / 'validated-baseline', 'source', baseline, [{'sequence': 3}])
    execution_bundles.write_conversion_bundle(worker, 'source', baseline, [{'sequence': 3}])
    # Native sample replace happened, result replace did not: current is mixed.
    (worker / 'source.samples.jsonl.gz').write_bytes(gzip.compress(b'{"sequence":4}\n'))
    result = execution_workers.run_conversion_worker([sys.executable, '-c', 'raise SystemExit(9)'],
                                              worker, tmp_path / 'final', 'source', timeout=1)
    assert result['samples'] == 1 and result['recovery_strategy']['incomplete_attempt']
    assert result['recovery_strategy']['selected'] == selected
    assert execution_bundles.read_conversion_bundle(tmp_path / 'final', 'source')[1] == [{'sequence': 3}]

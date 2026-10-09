"""Search budgets survive CLI, worker and reuse provenance boundaries."""

import gzip
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from autospire.replay.execution import artifacts, command, profiles, source_run, workers


@pytest.mark.parametrize('limit', [0, 7, 32])
def test_conversion_cli_accepts_nonnegative_search_limit(monkeypatch, limit):
    monkeypatch.setattr(sys, 'argv', ['convert', '--dataset', '.', '--engine', '.',
                                     '--search-limit', str(limit)])
    assert command._conversion_arguments().search_limit == limit


def test_conversion_cli_rejects_negative_limit(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['convert', '--dataset', '.', '--engine', '.',
                                     '--search-limit', '-1'])
    with pytest.raises(SystemExit) as error:
        command._conversion_arguments()
    assert error.value.code == 2
    assert '--search-limit must be a nonnegative integer' in capsys.readouterr().err


def test_default_search_limit_and_artifact_identity(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['convert', '--dataset', '.', '--engine', '.'])
    args = command._conversion_arguments()
    monkeypatch.setattr(artifacts, 'engine_fingerprint', lambda path: {'engine': 'frozen'})
    default = artifacts._conversion_artifacts(args)
    args.search_limit = 0
    disabled = artifacts._conversion_artifacts(args)
    assert default['search_limit'] == 32 and disabled['search_limit'] == 0
    assert default | {'search_limit': 0} == disabled
    row = {'sha256': 'source'}
    profile = profiles.replay_profile(row)
    previous = default | {'source_sha256': 'source', 'replay_profile': profile,
                          'source_admission': {'policy_sha256': 'admission'}}
    assert workers._cached_conversion_matches(previous, row, default, 'admission')
    assert not workers._cached_conversion_matches(previous, row, disabled, 'admission')
    previous.pop('search_limit')
    assert not workers._cached_conversion_matches(previous, row, default, 'admission')


@pytest.mark.parametrize('limit', [0, 11])
def test_worker_forwards_search_limit(monkeypatch, tmp_path, limit):
    args = SimpleNamespace(reuse=False, dataset=tmp_path, engine=tmp_path, profiles=None,
                           include_noncombat=False, allow_unknown_environment=False,
                           recovery='off', reload_limit=8, search_limit=limit,
                           workers=1, worker_timeout=20)
    calls = []

    def worker(command, worker_output, output, run_hash, **kwargs):
        calls.append(command)
        return {'run_hash': run_hash, 'samples': 0}

    monkeypatch.setattr(workers, 'run_conversion_worker', worker)
    workers._convert_batch(args, {'runs': [{'run_hash': 'test', 'path': 'raw.gz'}]},
                           tmp_path, {}, 'admission')
    assert len(calls) == 1
    assert calls[0][calls[0].index('--search-limit') + 1] == str(limit)
    assert json.loads((tmp_path / 'conversion-summary.json').read_text())[0]['run_hash'] == 'test'


def test_source_run_passes_disabled_search_to_converter(monkeypatch, tmp_path):
    raw = json.dumps({'t': 'header', 's': 0, 'character': 'IRONCLAD', 'ascension': 0,
                      'seed': 'fixture'}).encode()
    path = tmp_path / 'raw.gz'
    path.write_bytes(gzip.compress(raw))
    calls = []

    def convert(logs, engine, **options):
        calls.append(options)
        return {'success': False, 'samples': 0, 'completed_combats': 0}, []

    monkeypatch.setattr(source_run.converter, 'convert', convert)
    monkeypatch.setattr(source_run, 'admit_replay', lambda *a, **kw: SimpleNamespace(
        environment='known', unknown_environment_headers=[], recorder_versions=[],
        eligibility_version=1, reason=None))
    args = SimpleNamespace(run_hash='test', engine=tmp_path, include_noncombat=False,
                           recovery='off', allow_unknown_environment=False,
                           reload_limit=8, search_limit=0)
    manifest = {'runs': [{'run_hash': 'test', 'path': str(path), 'win': False,
                         'sha256': hashlib.sha256(raw).hexdigest()}]}
    source_run._convert_source_run(args, manifest, tmp_path, {'search_limit': 0}, 'admission')
    assert calls[0]['search_limit'] == 0


@pytest.mark.parametrize('limit', [0, -1])
def test_runner_cli_search_override_is_validated(monkeypatch, tmp_path, capsys, limit):
    from autospire.cli import replay
    path = tmp_path / 'run.yaml'
    path.write_text('engine: engine\ndotnet: dotnet\noutput: output\n'
                    'sources:\n  - name: v6\n    manifest: manifest.json\n')
    monkeypatch.setattr(replay, 'check_inputs', lambda config, root: {'source_count': 0})
    monkeypatch.setattr(replay, 'check_output', lambda config, inputs: None)
    argv = ['check', '--config', str(path), '--search-limit', str(limit)]
    if limit < 0:
        with pytest.raises(SystemExit) as error:
            replay.main(argv)
        assert error.value.code == 2
        assert 'search_limit must be an integer >= 0' in capsys.readouterr().err
    else:
        assert replay.main(argv) == 0
        assert json.loads(capsys.readouterr().out)['config']['search_limit'] == 0

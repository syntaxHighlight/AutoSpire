"""Explicit preprocessing selection, limits and CLI result contracts."""

import json
from pathlib import Path
from typing import Any

import pytest

from training.preprocessing.config import PreprocessConfig, load_config


def config_file(root: Path) -> Path:
    path = root / 'preprocess.yaml'
    path.write_text('batches: [input]\noutput: prepared\ncatalog: catalog.json\n')
    return path


def test_config_resolves_paths_and_explicit_overrides(tmp_path: Path) -> None:
    config = load_config(config_file(tmp_path), {'workers': 5, 'reuse': False}, root=tmp_path)
    assert config.batches == (tmp_path / 'input',)
    assert config.output == tmp_path / 'prepared'
    assert config.catalog == tmp_path / 'catalog.json'
    assert config.workers == 5 and not config.reuse
    assert config.include_prefixes
    assert config.to_dict()['catalog'] == str(tmp_path / 'catalog.json')


@pytest.mark.parametrize('override', [
    {'workers': 0}, {'workers': True}, {'timeout': -1}, {'timeout': float('nan')},
    {'include_prefixes': 'false'}, {'reuse': 1}, {'batches': []},
    {'batches': ['input', 'input']}, {'output': 'input/derived'}, {'output': '.'},
    {'run_hashes': ['../escape']}, {'run_hashes': ['a', 'a']}, {'unsupported': True},
])
def test_invalid_config_fails_before_any_output(tmp_path: Path, override: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        load_config(config_file(tmp_path), override, root=tmp_path)
    assert not (tmp_path / 'prepared').exists()


def test_duplicate_yaml_fields_are_rejected(tmp_path: Path) -> None:
    path = config_file(tmp_path)
    path.write_text(path.read_text() + 'workers: 2\nworkers: 5\n')
    with pytest.raises(ValueError, match='duplicate'):
        load_config(path, {}, root=tmp_path)


@pytest.mark.parametrize('resume', [False, True])
def test_cli_passes_selection_and_reports_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], resume: bool,
) -> None:
    from cli import preprocess
    from training.preprocessing import batch

    monkeypatch.setattr(preprocess, 'ROOT', tmp_path)

    def execute(config: PreprocessConfig, **options: Any) -> dict[str, Any]:
        assert config.run_hashes == ('source',)
        assert config.workers == 5
        assert options['resume'] is resume
        return dict(summary=dict(succeeded=1, failed=1), rows=[{'run_hash': 'source'}])

    monkeypatch.setattr(batch, 'run', execute)
    assert preprocess.main([
        'resume' if resume else 'run', '--config', str(config_file(tmp_path)),
        '--workers', '5', '--run-hash', 'source', '--no-progress',
    ]) == 1
    result = capsys.readouterr()
    assert json.loads(result.out)['summary']['failed'] == 1
    assert 'rows' not in json.loads(result.out)
    assert result.err == ''


def test_cli_status_does_not_check_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from cli import preprocess
    from training.preprocessing import batch, store

    monkeypatch.setattr(preprocess, 'ROOT', tmp_path)

    def forbidden(*args: object) -> None:
        raise AssertionError('status must not load source data')

    monkeypatch.setattr(batch, 'check', forbidden)
    monkeypatch.setattr(store, 'status', lambda output: dict(summary=dict(succeeded=2), rows=[]))
    assert preprocess.main(['status', '--config', str(config_file(tmp_path))]) == 0
    assert json.loads(capsys.readouterr().out)['summary'] == {'succeeded': 2}


def test_cli_check_returns_failure_for_rejected_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from cli import preprocess
    from training.preprocessing import batch

    monkeypatch.setattr(preprocess, 'ROOT', tmp_path)
    monkeypatch.setattr(batch, 'check', lambda config, **kwargs: dict(summary=dict(failed=1), rows=[]))
    assert preprocess.main(['check', '--config', str(config_file(tmp_path))]) == 1
    assert json.loads(capsys.readouterr().out)['summary']['failed'] == 1


def test_derived_only_config_drops_replay_settings_without_reading_inputs(tmp_path: Path) -> None:
    path = config_file(tmp_path)
    config = load_config(path, {'derived_only': True, 'data_jit': 'numba'}, root=tmp_path)
    assert config.derived_only and config.data_jit == 'numba'
    assert config.batches == () and config.catalog is None
    assert config.to_dict()['data_jit'] == 'numba'
    with pytest.raises(ValueError, match='data_jit'):
        load_config(path, {'data_jit': 'unknown'}, root=tmp_path)


def test_cli_derived_only_passes_existing_output_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from cli import preprocess
    from training.preprocessing import batch

    def execute(config: PreprocessConfig, **options: Any) -> dict[str, Any]:
        assert config.derived_only and config.data_jit == 'off'
        assert config.output == tmp_path / 'existing'
        assert config.batches == () and config.catalog is None
        return dict(summary=dict(succeeded=2, failed=0), derived=dict(built=2), rows=[])

    monkeypatch.setattr(preprocess, 'ROOT', tmp_path)
    monkeypatch.setattr(batch, 'run', execute)
    assert preprocess.main(['run', '--config', str(config_file(tmp_path)),
                            '--output', 'existing', '--derived-only', '--data-jit', 'off',
                            '--no-progress']) == 0
    assert json.loads(capsys.readouterr().out)['derived'] == dict(built=2)

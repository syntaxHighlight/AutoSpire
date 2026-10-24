"""The single replay entry point keeps live progress separate from JSON results."""

import json
from pathlib import Path

import pytest

from cli.replay import main
from replay.artifacts import write_json
from replay.jobs import audit, batch


@pytest.mark.parametrize('progress', [True, False])
def test_run_uses_ir_default_and_keeps_stdout_machine_readable(monkeypatch, capsys, tmp_path, progress):
    def run(config, root, *, on_progress):
        assert config['sources'][0]['manifest'].endswith('replays-v7/acquisition.sqlite3')
        assert config['output'] == str(tmp_path)
        assert config['workers'] == 3
        assert not config['reuse']
        on_progress(dict(phase='running', total=2, completed=1, verified=1, combats=18))
        on_progress(dict(phase='complete', total=2, completed=2, verified=1, unpublished=1, combats=18))
        return dict(summary={'sources': 2, 'completed_combats': 18})

    monkeypatch.setattr(batch, 'run_batch', run)
    args = ['run', '--output', str(tmp_path), '--workers', '3', '--no-reuse']
    if not progress:
        args.append('--no-progress')
    assert main(args) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == dict(output=str(tmp_path), sources=2, completed_combats=18)
    if progress:
        assert '2/2' in output.err
        assert '战斗 18' in ' '.join(output.err.split())
    else:
        assert output.err == ''


@pytest.mark.parametrize('errors', [0, 1])
def test_audit_uses_same_output_and_progress_interface(monkeypatch, capsys, tmp_path, errors):
    write_json(tmp_path / 'run.json', {})
    write_json(tmp_path / 'status.json', {})
    def inspect(args, *, on_progress):
        assert args.run == tmp_path
        assert args.output == tmp_path / 'regression.json'
        assert args.workers == 4
        assert args.timeout == 120
        assert args.initial == tmp_path / 'before'
        assert args.manifest is None
        on_progress(dict(phase='complete', total=135, completed=135, verified=111))
        return dict(summary={'sources': 135}, audit_errors=errors, rows=[], conditions={})

    monkeypatch.setattr(audit, 'audit', inspect)
    assert main(['audit', '--output', str(tmp_path), '--initial', str(tmp_path / 'before'),
                 '--workers', '4', '--worker-timeout', '120']) == errors
    output = capsys.readouterr()
    assert json.loads(output.out) == {'summary': {'sources': 135}, 'audit_errors': errors}
    assert '135/135' in output.err


def test_status_reads_existing_ir_output_without_running_workers(tmp_path, capsys):
    write_json(tmp_path / 'run.json', {'format': batch.RUN_FORMAT})
    write_json(tmp_path / 'status.json', {'summary': {'sources': 2}, 'rows': []})
    assert main(['status', '--output', str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out) == {'sources': 2}


def test_run_error_cleans_up_live_display(monkeypatch, capsys, tmp_path):
    def run(config, root, *, on_progress):
        on_progress(dict(phase='checking'))
        raise ValueError('invalid cohort')

    monkeypatch.setattr(batch, 'run_batch', run)
    with pytest.raises(SystemExit) as error:
        main(['run', '--output', str(tmp_path)])
    assert error.value.code == 2
    output = capsys.readouterr()
    assert output.out == ''
    assert 'invalid cohort' in output.err


@pytest.mark.parametrize('args', [['--backend', 'legacy', 'run'], ['compile']])
def test_removed_compatibility_arguments_are_rejected(args):
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


@pytest.mark.parametrize('command', ['audit', 'status', 'report'])
def test_missing_batch_explains_how_to_start_without_creating_output(command, tmp_path, capsys):
    output = tmp_path / 'not-started'
    with pytest.raises(SystemExit) as error:
        main([command, '--output', str(output), '--no-progress'])
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert 'python -m cli.replay run --output' in captured.err
    assert 'check 只做预检查' in captured.err
    assert str(output) in captured.err
    assert captured.out == ''
    assert not output.exists()


@pytest.mark.parametrize('override', [False, True])
@pytest.mark.parametrize('records', [False, True])
def test_single_package_uses_config_runtime_without_batch_output(monkeypatch, tmp_path, override, records):
    import os

    from cli import replay

    monkeypatch.setattr(replay, 'ROOT', tmp_path)
    monkeypatch.setenv('AUTOSPIRE_DOTNET', 'previous-runtime')
    config = tmp_path / 'run.yaml'
    config.write_text(json.dumps(dict(engine='engine', dotnet='dotnet', output='batch-output',
        sources=[dict(name='fixed', manifest='sources.json')],
        session_reuse=True, replay_evidence_profile='core_v1')))
    package = tmp_path / 'package.json'
    package.write_text('original package')
    expected_engine = tmp_path / ('override-engine' if override else 'engine')
    expected_dotnet = tmp_path / ('override-dotnet' if override else 'dotnet')

    def execute(path, engine, **kwargs):
        assert path == package
        assert engine == expected_engine
        assert os.environ['AUTOSPIRE_DOTNET'] == str(expected_dotnet)
        assert kwargs == {'retain_observations': records}
        return {'verification_status': 'passed', 'records': []}

    monkeypatch.setattr(replay, 'replay_package', execute)
    args = ['replay', '--config', 'run.yaml', '--package', str(package)]
    if records:
        args += ['--records', str(tmp_path / 'records.json')]
    if override:
        args += ['--engine', 'override-engine', '--dotnet', 'override-dotnet']
    assert main(args) == 0
    assert package.read_text() == 'original package'
    assert (tmp_path / 'records.json').exists() is records
    assert not (tmp_path / 'batch-output').exists()


def test_batch_optimization_flags_override_shared_config(monkeypatch, tmp_path):
    def check(config, root):
        assert not config['session_reuse']
        assert not config['cache_adjacent']
        assert config['replay_evidence_profile'] == 'full'
        assert config['probe_cache'] == str(tmp_path / 'probe')
        return {'source_count': 40}

    monkeypatch.setattr(batch, 'check_batch', check)
    assert main(['check', '--config', 'configs/replays/ir-sql.yaml',
                 '--no-session-reuse', '--no-cache-adjacent', '--replay-evidence-profile', 'full',
                 '--probe-cache', str(tmp_path / 'probe')]) == 0


def test_runs_and_reports_select_latest_or_explicit_run(tmp_path, capsys):
    config = tmp_path / 'run.yaml'
    output = tmp_path / 'results'
    config.write_text(json.dumps(dict(engine='engine', dotnet='dotnet', output=str(output),
        output_mode='runs', sources=[dict(name='empty', manifest='sources.json')])))
    for name, count in [('20261016-a', 1), ('20261016-b', 2)]:
        run = output / 'runs' / name
        run.mkdir(parents=True)
        write_json(run / 'run.json', dict(format=batch.RUN_FORMAT, snapshot='shared'))
        write_json(run / 'status.json', dict(summary=dict(sources=count), rows=[]))
    assert main(['runs', '--config', str(config)]) == 0
    assert [r['run_id'] for r in json.loads(capsys.readouterr().out)] == ['20261016-b', '20261016-a']
    assert main(['status', '--config', str(config)]) == 0
    assert json.loads(capsys.readouterr().out) == {'sources': 2}
    assert main(['report', '--config', str(config), '--run-id', '20261016-a']) == 0
    assert json.loads(capsys.readouterr().out)['summary'] == {'sources': 1}


def test_resume_uses_saved_configuration_and_same_directory(monkeypatch, tmp_path, capsys):
    config = tmp_path/'config.yaml'
    config.write_text(json.dumps(dict(output=str(tmp_path/'root'), output_mode='runs',
        engine='engine', dotnet='dotnet', sources=[dict(name='new', manifest='new.json')])))
    run = tmp_path/'root/runs/saved'
    run.mkdir(parents=True)
    saved = dict(output=str(run), marker='original 399 source configuration')
    write_json(run / 'run.json', dict(format=batch.RUN_FORMAT, snapshot='snapshot', config=saved))

    def resume(config, root, *, on_progress, resume):
        assert resume and config == saved
        return dict(output=str(run), summary=dict(sources=399))

    monkeypatch.setattr(batch, 'run_batch', resume)
    assert main(['resume', '--config', str(config), '--run-id', 'saved', '--no-progress']) == 0
    assert json.loads(capsys.readouterr().out) == dict(output=str(run), sources=399)


@pytest.mark.parametrize('args', [['run', '--verify'], ['run', '--no-verify'], ['validate']])
def test_removed_batch_verification_options(args):
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


def test_sql_resume_uses_database_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    saved = dict(output=str(tmp_path), marker='SQL configuration')
    write_json(tmp_path / 'run.json', dict(format=batch.RUN_FORMAT, config=saved))

    def resume(config: dict[str, object], root: Path, **kwargs: object) -> dict[str, object]:
        assert config == saved and kwargs['resume'] is True
        return dict(output=str(tmp_path), summary=dict(sources=1))

    monkeypatch.setattr(batch, 'run_batch', resume)
    assert main(['resume', '--output', str(tmp_path), '--no-progress']) == 0
    assert json.loads(capsys.readouterr().out)['sources'] == 1


def test_resume_applies_explicit_cli_overrides_to_saved_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved = dict(output=str(tmp_path), marker='saved cohort', workers=3, worker_timeout=30)
    write_json(tmp_path / 'run.json', dict(format=batch.RUN_FORMAT, config=saved))

    def resume(config: dict[str, object], root: Path, **kwargs: object) -> dict[str, object]:
        assert config == dict(saved, workers=1, worker_timeout=60)
        assert kwargs['resume'] is True
        return dict(output=str(tmp_path), summary=dict(sources=1))

    monkeypatch.setattr(batch, 'run_batch', resume)
    assert main(['resume', '--output', str(tmp_path), '--workers', '1',
                 '--worker-timeout', '60', '--no-progress']) == 0

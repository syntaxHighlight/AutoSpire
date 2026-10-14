"""The single replay entry point keeps live progress separate from JSON results."""

import json

import pytest

from autospire.cli.replay import main
from autospire.replay_next import audit, batch


@pytest.mark.parametrize('progress', [True, False])
def test_run_uses_ir_default_and_keeps_stdout_machine_readable(monkeypatch, capsys, tmp_path, progress):
    def run(config, root, *, on_progress):
        assert config['sources'][0]['manifest'].endswith('replay-regression-victories-v2/manifest.json')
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
        assert '战斗 18' in output.err
    else:
        assert output.err == ''


@pytest.mark.parametrize('errors', [0, 1])
def test_audit_uses_same_output_and_progress_interface(monkeypatch, capsys, tmp_path, errors):
    (tmp_path / 'run.json').write_text('{}')
    (tmp_path / 'status.json').write_text('{}')
    def inspect(args, *, on_progress):
        assert args.run == tmp_path
        assert args.output == tmp_path / 'regression.json'
        assert args.workers == 4
        assert args.timeout == 120
        assert args.initial == tmp_path / 'before'
        assert args.baseline is None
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
    (tmp_path / 'run.json').write_text(json.dumps({'format': batch.RUN_FORMAT}))
    (tmp_path / 'status.json').write_text(json.dumps({'summary': {'sources': 2}, 'rows': []}))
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
    assert 'python -m autospire.cli.replay run --output' in captured.err
    assert 'check 只做预检查' in captured.err
    assert str(output) in captured.err
    assert captured.out == ''
    assert not output.exists()

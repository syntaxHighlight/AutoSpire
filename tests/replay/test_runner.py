"""One immutable run identity, configurable scheduling, and maintained child CLIs."""
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from autospire.replay import batch as runner


def setup(tmp_path):
    root = tmp_path / 'project'
    root.mkdir()
    for name in ('src/autospire/module.py', 'src/autospire/replay/execution/converter.py',
                 'src/autospire/replay/validation/report.py'):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('# pinned code\n')
    engine = root / 'engine'
    for name in ('lib/sts2.dll', 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll',
                 'src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll'):
        path = engine / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'engine')
    dotnet = root / 'dotnet'
    dotnet.write_text('#!/bin/sh\nexit 0\n')
    dotnet.chmod(0o755)
    data = b'{"t":"header"}\n'
    source = root / 'raw.gz'
    source.write_bytes(gzip.compress(data))
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps({'runs': [{'run_hash': 'a', 'path': 'raw.gz',
                                             'sha256': hashlib.sha256(data).hexdigest()}]}))
    config = dict(engine=str(engine), dotnet=str(dotnet), output=str(root / 'output'),
                  sources=[dict(name='v6', manifest=str(manifest), allow_unknown_environment=True)],
                  workers=3, worker_timeout=90, recovery='auto', reload_limit=6,
                  include_noncombat=True, reuse=True)
    return root, config


def test_check_is_read_only_and_detects_modified_source(tmp_path):
    root, config = setup(tmp_path)
    assert runner.check_inputs(config, root)['source_count'] == 1
    assert not Path(config['output']).exists()
    (root / 'raw.gz').write_bytes(gzip.compress(b'changed'))
    with pytest.raises(ValueError, match='哈希'):
        runner.check_inputs(config, root)


def test_duplicate_sources_across_groups_rejected(tmp_path):
    root, config = setup(tmp_path)
    config['sources'].append({**config['sources'][0], 'name': 'v7'})
    with pytest.raises(ValueError, match='重复'):
        runner.check_inputs(config, root)


def test_freeze_resume_override_and_mutation_guards(tmp_path):
    root, config = setup(tmp_path)
    inputs = runner.check_inputs(config, root)
    Path(config['output']).mkdir()
    runner.prepare_run(config, root, inputs)
    (root / 'src/autospire/module.py').write_text('# changed working tree\n')
    scheduled = {**config, 'workers': 7, 'worker_timeout': 240, 'reuse': False}
    runner.validate_run(scheduled, inputs)
    assert (Path(config['output']) / 'snapshot/src/autospire/module.py').read_text() == '# pinned code\n'
    with pytest.raises(ValueError, match='不同'):
        runner.validate_run({**config, 'recovery': 'off'}, inputs)
    runner.validate_run({**config, 'search_limit': 32}, inputs)
    with pytest.raises(ValueError, match='不同'):
        runner.validate_run({**config, 'search_limit': 0}, inputs)
    frozen = Path(config['output']) / 'engine/lib/sts2.dll'
    frozen.write_bytes(b'changed')
    with pytest.raises(ValueError, match='固定运行文件'):
        runner.validate_run(config, inputs)


def test_run_uses_snapshot_options_reports_and_status(tmp_path, monkeypatch):
    root, config = setup(tmp_path)
    calls = []
    def run(args, **kwargs):
        calls.append((args, kwargs))
        if args[2] == 'autospire.replay.execution.command':
            dataset = Path(args[args.index('--dataset') + 1])
            (dataset / 'conversion-summary.json').write_text(json.dumps([
                dict(samples=3, completed_combats=1, success=True, victory=False)]))
        else:
            dataset = Path(args[args.index('--dataset') + 1])
            (dataset / 'replay-report.json').write_text(json.dumps({'counts': dict(samples=3, completed_combats=1, full_runs=1, full_victory_runs=0)}))
    monkeypatch.setattr(runner, 'run_with_progress', run)
    runner.execute(config, root)
    assert len(calls) == 2
    command, options = calls[0]
    assert command[command.index('--workers') + 1] == '3'
    assert command[command.index('--worker-timeout') + 1] == '90'
    assert command[command.index('--reload-limit') + 1] == '6'
    assert command[command.index('--search-limit') + 1] == '32'
    assert '--allow-unknown-environment' in command and '--reuse' in command
    assert options['env']['PYTHONPATH'].endswith('/snapshot/src')
    assert calls[1][0][1:3] == ['-m', 'autospire.replay.validation.report']
    assert runner.status(config)['groups'][0] == dict(name='v6', total=1, processed=1,
        samples=3, completed_combats=1, full_runs=1, complete_recording_runs=1, wins=0)
    runner.execute(config, root, report_only=True)
    assert len(calls) == 3


def test_off_recovery_and_no_reuse_do_not_forward_positive_flags(tmp_path):
    _, config = setup(tmp_path)
    config.update(recovery='off', reuse=False, include_noncombat=False, search_limit=0)
    args = runner.command(config, config['sources'][0], report=False)
    assert not {'--reuse', '--include-noncombat'}.intersection(args)
    assert args[args.index('--recovery') + 1] == 'off'
    assert args[args.index('--search-limit') + 1] == '0'


def test_old_snapshot_layout_is_rejected_before_starting_a_child(tmp_path, monkeypatch):
    root, config = setup(tmp_path)
    inputs = runner.check_inputs(config, root)
    output = Path(config['output'])
    output.mkdir()
    runner.prepare_run(config, root, inputs)
    path = output / 'run.json'
    old = json.loads(path.read_text())
    old['format_version'] = 1
    path.write_text(json.dumps(old))
    original = path.read_bytes()
    def forbidden(*args, **kwargs):
        pytest.fail('incompatible snapshots must not launch a child')
    monkeypatch.setattr(runner, 'run_with_progress', forbidden)
    with pytest.raises(ValueError, match='布局不兼容'):
        runner.execute(config, root, report_only=True)
    assert path.read_bytes() == original


def test_unknown_group_does_not_create_output(tmp_path):
    root, config = setup(tmp_path)
    with pytest.raises(ValueError, match='未知'):
        runner.execute(config, root, names=['missing'])
    assert not Path(config['output']).exists()


def test_engine_cannot_contain_output(tmp_path):
    root, config = setup(tmp_path)
    config['output'] = str(Path(config['engine']) / 'nested-output')
    with pytest.raises(ValueError, match='引擎目录内'):
        runner.check_inputs(config, root)
    assert not Path(config['output']).exists()


def test_concurrent_writer_is_rejected(tmp_path):
    import fcntl
    root, config = setup(tmp_path)
    output = Path(config['output'])
    output.mkdir()
    with (output / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match='运行中的任务'):
            runner.execute(config, root)
    assert not (output / 'run.json').exists()


def test_check_rejects_nonempty_unowned_output_without_writing(tmp_path):
    root, config = setup(tmp_path)
    output = Path(config['output'])
    output.mkdir()
    original = output / 'keep.txt'
    original.write_text('keep')
    with pytest.raises(ValueError, match='非空'):
        runner.check_output(config, runner.check_inputs(config, root))
    assert list(output.iterdir()) == [original] and original.read_text() == 'keep'

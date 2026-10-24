"""MPS options are validated and applied before PyTorch can cache them."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from training.config import parse_args, resolved_config
from training.runtime import (
    MPS_BOOLEAN_ENVIRONMENT,
    MPS_RATIO_ENVIRONMENT,
    apply_mps_environment,
)


def test_nullable_configuration_roundtrip_and_cli_precedence(tmp_path: Path) -> None:
    inherited = resolved_config(parse_args(['--set', f'data.dataset={tmp_path}']))['runtime']['mps']
    assert all(value is None for value in inherited.values())
    config = tmp_path / 'train.yaml'
    config.write_text('mps:\n  prefer_metal: true\n  fast_math: null\n'
                      '  fallback: false\n  high_watermark_ratio: null\n'
                      '  low_watermark_ratio: 0.9\n')
    args = parse_args(['--config', str(config), '--set', f'data.dataset={tmp_path}',
                       '--set', 'runtime.mps.prefer_metal=false',
                       '--set', 'runtime.mps.high_watermark_ratio=1.2'])
    assert args.mps_prefer_metal is False
    assert args.mps_fast_math is None
    assert args.mps_fallback is False
    assert args.mps_high_watermark_ratio == 1.2
    resolved = resolved_config(args)
    config.write_text(json.dumps(resolved))
    assert resolved_config(parse_args(['--config', str(config)])) == resolved


@pytest.mark.parametrize('value', ['-1', 'nan', 'inf', '2.01'])
@pytest.mark.parametrize('option', ['high-watermark-ratio', 'low-watermark-ratio'])
def test_invalid_cli_watermarks(value: str, option: str, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}',
            '--set', f'runtime.mps.{option.replace("-", "_")}={value}'])


@pytest.mark.parametrize('value', ['true', '"1"', '.nan', '-1', '3'])
def test_invalid_yaml_watermark(value: str, tmp_path: Path) -> None:
    config = tmp_path / 'train.yaml'
    config.write_text('mps:\n  high_watermark_ratio: ' + value + '\n')
    with pytest.raises(SystemExit):
        parse_args(['--config', str(config), '--set', f'data.dataset={tmp_path}'])


def test_low_must_not_exceed_nonzero_high(tmp_path: Path) -> None:
    base = ['--set', f'data.dataset={tmp_path}', '--set', 'runtime.mps.low_watermark_ratio=1.4']
    with pytest.raises(SystemExit):
        parse_args([*base, '--set', 'runtime.mps.high_watermark_ratio=1'])
    assert parse_args([*base,
        '--set', 'runtime.mps.high_watermark_ratio=0']).mps_high_watermark_ratio == 0


def test_cpu_and_cpu_analysis_leave_environment_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv('PYTORCH_MPS_PREFER_METAL', '0')
    for mode in (['--set', 'runtime.device=cpu'], ['--set', 'runtime.device=mps', '--analyze'],
                 ['--set', 'runtime.device=mps', '--inspect']):
        args = parse_args(['--set', f'data.dataset={tmp_path}',
            '--set', 'runtime.mps.prefer_metal=false', *mode])
        apply_mps_environment(args)
        assert os.environ['PYTORCH_MPS_PREFER_METAL'] == '0'


def _run_python(code: str, *arguments: str, environment: dict[str, str] | None = None) -> str:
    result = subprocess.run([sys.executable, '-c', code, *arguments], check=True,
                            capture_output=True, text=True, env=environment)
    return result.stdout.strip()


def test_false_removes_flags_null_inherits_and_late_override_is_rejected(tmp_path: Path) -> None:
    environment = dict(os.environ)
    for name in (*MPS_BOOLEAN_ENVIRONMENT.values(), *MPS_RATIO_ENVIRONMENT.values()):
        environment.pop(name, None)
    environment.update(PYTORCH_MPS_PREFER_METAL='0', PYTORCH_MPS_FAST_MATH='1',
                       PYTORCH_ENABLE_MPS_FALLBACK='1', PYTORCH_MPS_LOW_WATERMARK_RATIO='0.8')
    code = '''
import os, sys
from training.config import parse_args
from training.runtime import apply_mps_environment
args = parse_args(['--set', f'data.dataset={sys.argv[1]}', '--set', 'runtime.device=mps',
                   '--set', 'runtime.mps.prefer_metal=false',
                   '--set', 'runtime.mps.fast_math=false',
                   '--set', 'runtime.mps.fallback=false'])
effective = apply_mps_environment(args)
assert all(effective[name] is None for name in
           ('PYTORCH_MPS_PREFER_METAL', 'PYTORCH_MPS_FAST_MATH', 'PYTORCH_ENABLE_MPS_FALLBACK'))
assert effective['PYTORCH_MPS_LOW_WATERMARK_RATIO'] == '0.8'
import torch
assert apply_mps_environment(args) == effective
args.mps_prefer_metal = True
try:
    apply_mps_environment(args)
except RuntimeError as error:
    assert 'before importing torch' in str(error)
else:
    raise AssertionError('late runtime mutation accepted')
assert 'PYTORCH_MPS_PREFER_METAL' not in os.environ
print('ok')
'''
    assert _run_python(code, str(tmp_path), environment=environment) == 'ok'


def test_effective_watermarks_include_inherited_environment(tmp_path: Path) -> None:
    environment = dict(os.environ)
    environment['PYTORCH_MPS_LOW_WATERMARK_RATIO'] = '1.4'
    code = '''
import sys
from training.config import parse_args
from training.runtime import apply_mps_environment
args = parse_args(['--set', f'data.dataset={sys.argv[1]}', '--set', 'runtime.device=mps',
                   '--set', 'runtime.mps.high_watermark_ratio=1'])
try:
    apply_mps_environment(args)
except ValueError as error:
    assert 'low watermark exceeds' in str(error)
else:
    raise AssertionError('inherited low ratio ignored')
print('ok')
'''
    assert _run_python(code, str(tmp_path), environment=environment) == 'ok'


@pytest.mark.parametrize('entry', ['main', 'run', 'benchmark'])
@pytest.mark.parametrize('override', [False, True])
def test_entry_applies_environment_before_first_torch_import(
    entry: str, override: bool, tmp_path: Path,
) -> None:
    config = tmp_path / 'train.yaml'
    config.write_text('data:\n  dataset: missing\ntraining:\n  device: mps\nmps:\n'
                      '  prefer_metal: true\n  fast_math: false\n  fallback: false\n')
    benchmark = Path(__file__).resolve().parents[2] / 'scripts/benchmarks/training_performance.py'
    code = '''
import importlib.abc, os, runpy, sys
override = sys.argv[5] == 'true'
class StopAtTorch(Exception):
    pass
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == 'torch':
            assert os.environ.get('PYTORCH_MPS_PREFER_METAL') == (None if override else '1')
            assert 'PYTORCH_MPS_FAST_MATH' not in os.environ
            assert 'PYTORCH_ENABLE_MPS_FALLBACK' not in os.environ
            raise StopAtTorch()
sys.meta_path.insert(0, Guard())
try:
    if sys.argv[1] == 'benchmark':
        sys.argv = [sys.argv[3], '--config', sys.argv[2], '--output', sys.argv[4],
                    *(['--set', 'runtime.mps.prefer_metal=false'] if override else [])]
        runpy.run_path(sys.argv[0], run_name='__main__')
    else:
        from cli.train import main, run
        from training.config import parse_args
        from monitoring.terminal import TrainingUI
        options = ['--config', sys.argv[2], '--set', 'logging.trackio=false',
                   *(['--set', 'runtime.mps.prefer_metal=false'] if override else [])]
        if sys.argv[1] == 'main':
            main(options)
        else:
            run(parse_args(options), TrainingUI())
except StopAtTorch:
    print('runtime-before-torch-ok')
else:
    raise AssertionError('entry did not reach torch import')
'''
    result = _run_python(code, entry, str(config), str(benchmark), str(tmp_path / 'result.json'),
                         str(override).lower())
    assert 'runtime-before-torch-ok' in result
    assert not (tmp_path / 'result.json').exists()


def test_direct_run_rejects_configuration_after_torch_import(tmp_path: Path) -> None:
    code = '''
import torch, sys
from cli.train import run
from training.config import parse_args
from monitoring.terminal import TrainingUI
args = parse_args(['--set', f'data.dataset={sys.argv[1]}', '--set', 'runtime.device=mps',
                   '--set', 'runtime.mps.prefer_metal=true'])
try:
    run(args, TrainingUI())
except RuntimeError as error:
    assert 'before importing torch' in str(error)
else:
    raise AssertionError('late direct run accepted')
print('ok')
'''
    assert _run_python(code, str(tmp_path)) == 'ok'

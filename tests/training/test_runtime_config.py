"""Configuration and runtime imports stay independent from device initialization."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from training.config import parse_args, resolved_config
from training.runtime import initialize_runtime


def test_parse_and_runtime_import_do_not_initialize_mlx_or_torch(tmp_path: Path) -> None:
    code = '''
import sys
from training.config import parse_args, resolved_config
from training.runtime import initialize_runtime
args = parse_args(['--set', 'data.dataset=unused', '--set', 'runtime.device=gpu'])
resolved_config(args)
assert not any(name == 'mlx.core' or name.startswith('torch') for name in sys.modules)
print('lazy')
'''
    result = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True,
                            text=True, env=dict(os.environ, PYTHONPATH=str(Path('src').resolve())))
    assert result.stdout.strip() == 'lazy'


@pytest.mark.parametrize('device', ['cpu', 'gpu'])
@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
def test_device_and_precision_roundtrip(tmp_path: Path, device: str, precision: str) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}', '--set', f'runtime.device={device}',
                       '--set', f'runtime.precision={precision}'])
    config = resolved_config(args)
    assert (config['runtime']['device'], config['runtime']['precision']) == (device, precision)


@pytest.mark.parametrize('assignment', ['runtime.device=mps', 'runtime.device=cuda',
                                      'runtime.precision=fp16', 'runtime.precision=float32'])
def test_noncanonical_device_and_precision_rejected(tmp_path: Path, assignment: str) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--set', assignment])


@pytest.mark.parametrize('budget', [0, 0.5, 2.0])
def test_cache_budget_roundtrips(tmp_path: Path, budget: float) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}',
                       '--set', f'runtime.cache_limit_gib={budget}'])
    assert args.cache_limit_gib == budget
    path = tmp_path / 'budget.yaml'
    path.write_text(f'data:\n  dataset: {tmp_path}\nruntime:\n  cache_limit_gib: {budget}\n')
    assert resolved_config(parse_args(['--config', str(path)])) == resolved_config(args)


@pytest.mark.parametrize('value', ['-1', '.nan', '.inf', '-.inf', 'true', 'null', 'auto'])
def test_invalid_cache_budget_is_rejected(tmp_path: Path, value: str) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}',
                    '--set', f'runtime.cache_limit_gib={value}'])


@pytest.mark.parametrize(('device', 'budget', 'expected'), [
    ('gpu', 2.0, 2 * 1024**3), ('gpu', 0.5, 512 * 1024**2),
    ('gpu', 0.0, 0), ('cpu', 2.0, None),
])
def test_initialization_applies_only_gpu_cache_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    device: str, budget: float, expected: int | None,
) -> None:
    import mlx.core as mx

    applied: list[int] = []

    def set_cache_limit(limit: int) -> int:
        applied.append(limit)
        return 0

    monkeypatch.setattr(mx, 'is_available', lambda device: True)
    monkeypatch.setattr(mx, 'set_default_device', lambda device: None)
    monkeypatch.setattr(mx, 'set_cache_limit', set_cache_limit)
    monkeypatch.setattr(mx, 'enable_compile', lambda: None)
    monkeypatch.setattr(mx.random, 'seed', lambda seed: None)
    args = parse_args(['--set', f'data.dataset={tmp_path}', '--set', f'runtime.device={device}',
                       '--set', f'runtime.cache_limit_gib={budget}'])
    info = initialize_runtime(args)
    assert applied == ([] if expected is None else [expected])
    assert info['cache_limit_bytes'] == expected


@pytest.mark.parametrize('budget', [-1, float('nan'), float('inf'), True])
def test_runtime_rejects_invalid_cache_budget(tmp_path: Path, budget: object) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}'])
    args.cache_limit_gib = budget
    with pytest.raises(ValueError, match='cache_limit_gib'):
        initialize_runtime(args)

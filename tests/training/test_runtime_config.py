"""Configuration and runtime imports stay independent from device initialization."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from training.config import parse_args, resolved_config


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

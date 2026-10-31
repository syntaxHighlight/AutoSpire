"""The lightweight Scene query depth and GDN shared loops are independently configurable."""

from pathlib import Path

import pytest

from training.config import parse_args, resolved_config


@pytest.mark.parametrize(('path', 'destination'), [
    ('model.scene.layers', 'query_layers'), ('model.trace.layers', 'trace_layers'),
    ('model.scene.repeats', 'scene_repeats'),
    ('model.trace.repeats', 'trace_loops'),
])
def test_layer_and_loop_overrides(tmp_path: Path, path: str, destination: str) -> None:
    args = parse_args(['--config', 'configs/train/flow-iql.yaml',
                       '--set', f'data.dataset={tmp_path}', '--set', f'{path}=3'])
    assert getattr(args, destination) == 3
    exported = resolved_config(args)
    parts = path.split('.')
    assert exported[parts[0]][parts[1]][parts[2]] == 3


@pytest.mark.parametrize('path', ['model.scene.layers', 'model.scene.repeats', 'model.trace.layers',
                                  'model.trace.repeats'])
@pytest.mark.parametrize('value', ['0', '-1', 'true', '1.5'])
def test_invalid_layer_or_loop_count(tmp_path: Path, path: str, value: str) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--set', f'{path}={value}'])

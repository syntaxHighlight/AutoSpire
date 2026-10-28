"""Trace and Flow widths use the single MLX configuration contract."""

import json
from pathlib import Path

import pytest

from training.config import parse_args, resolved_config


def test_independent_trace_and_flow_dimensions_roundtrip(tmp_path: Path) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}', '--set', 'model.trace.width=48',
                       '--set', 'model.flow.width=16', '--set', 'model.flow.heads=4'])
    assert (args.trace_width, args.flow_dimension, args.flow_heads) == (48, 16, 4)
    path = tmp_path / 'widths.yaml'
    path.write_text(json.dumps(resolved_config(args)))
    assert resolved_config(parse_args(['--config', str(path)])) == resolved_config(args)


@pytest.mark.parametrize('path', ['model.trace.width', 'model.flow.width', 'model.flow.heads'])
@pytest.mark.parametrize('value', ['0', '-1', 'true', '1.5', 'auto'])
def test_invalid_dimensions_rejected(tmp_path: Path, path: str, value: str) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--set', f'{path}={value}'])

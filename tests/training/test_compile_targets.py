"""Compilation permission is recorded without claiming a whole-model compiled graph."""

import json
from pathlib import Path

import pytest

from training.config import compilation_signature, parse_args, resolved_config


@pytest.mark.parametrize('enabled', [False, True])
def test_compile_permission_roundtrip(tmp_path: Path, enabled: bool) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}', '--set',
                       f'runtime.compile.enabled={str(enabled).lower()}'])
    assert compilation_signature(args) == {'compile_enabled': enabled}
    assert resolved_config(args)['runtime']['compile'] == {'enabled': enabled}
    path = tmp_path / 'compile.yaml'
    path.write_text(json.dumps(resolved_config(args)))
    restored = parse_args(['--config', str(path)])
    assert compilation_signature(restored) == {'compile_enabled': enabled}
    assert resolved_config(restored) == resolved_config(args)

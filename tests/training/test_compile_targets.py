"""Compilation policy roundtrips without confusing mode selection with capture."""

import json
from pathlib import Path

import pytest

from training.config import compilation_signature, parse_args, resolved_config


@pytest.mark.parametrize('mode', ['off', 'modules', 'global'])
def test_compile_policy_roundtrip(tmp_path: Path, mode: str) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}', '--set',
                       f'runtime.compile.mode={mode}', '--set', 'runtime.compile.modules=trace,flow'])
    assert compilation_signature(args) == {'mode': mode, 'modules': ['trace', 'flow']}
    assert resolved_config(args)['runtime']['compile'] == {'mode': mode, 'modules': 'trace,flow'}
    path = tmp_path / 'compile.yaml'
    path.write_text(json.dumps(resolved_config(args)))
    restored = parse_args(['--config', str(path)])
    assert compilation_signature(restored) == compilation_signature(args)
    assert resolved_config(restored) == resolved_config(args)


@pytest.mark.parametrize('assignment', [
    'runtime.compile.mode=always', 'runtime.compile.modules=scene,scene',
    'runtime.compile.modules=scene,unknown', 'runtime.compile.modules=""',
    'runtime.compile.enabled=true',
])
def test_invalid_compile_policy_rejected(tmp_path: Path, assignment: str) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--set', assignment])

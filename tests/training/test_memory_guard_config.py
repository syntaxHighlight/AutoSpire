"""Memory guard configuration is opt-in outside the production Flow/IQL preset."""

import json
from pathlib import Path

import pytest

from training.config import parse_args, resolved_config


def test_guard_defaults_production_preset_and_canonical_roundtrip(tmp_path: Path) -> None:
    default = parse_args(['--set', f'data.dataset={tmp_path}'])
    assert default.memory_guard_max_restarts == 0
    assert (default.memory_guard_soft_gib, default.memory_guard_hard_gib) == (0, 0)
    args = parse_args(['--config', 'configs/train/flow-iql.yaml', '--dry-run'])
    assert (args.memory_guard_soft_gib, args.memory_guard_hard_gib) == (16, 20)
    guard = resolved_config(args)['runtime']['memory_guard']
    assert guard == {'soft_gib': 16., 'hard_gib': 20., 'cleanup_cooldown_updates': 50,
                     'max_restarts': 2}
    config = tmp_path / 'config.yaml'
    config.write_text(json.dumps(resolved_config(args)))
    assert resolved_config(parse_args(['--config', str(config), '--dry-run'])) == resolved_config(args)


@pytest.mark.parametrize(('soft', 'hard'), [('-1', '20'), ('0', '20'), ('20', '20'),
                                          ('21', '20'), ('.inf', '20'), ('16', '.nan')])
def test_guard_thresholds_require_finite_ordered_pair(soft: str, hard: str) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--config', 'configs/train/flow-iql.yaml', '--dry-run',
                    '--set', f'runtime.memory_guard.soft_gib={soft}',
                    '--set', f'runtime.memory_guard.hard_gib={hard}'])


def test_guard_can_be_disabled_and_negative_cooldown_is_rejected() -> None:
    base = ['--config', 'configs/train/flow-iql.yaml', '--dry-run',
            '--set', 'runtime.memory_guard.soft_gib=0', '--set', 'runtime.memory_guard.hard_gib=0']
    assert parse_args(base).memory_guard_hard_gib == 0
    with pytest.raises(SystemExit):
        parse_args([*base, '--set', 'runtime.memory_guard.cleanup_cooldown_updates=-1'])


@pytest.mark.parametrize('value', ['-1', 'true', '1.5'])
def test_invalid_restart_budget_is_rejected(value: str) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--config', 'configs/train/flow-iql.yaml', '--dry-run',
                    '--set', f'runtime.memory_guard.max_restarts={value}'])

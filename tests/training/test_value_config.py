"""The joint objective has one explicit, fixed value-loss weight."""

from pathlib import Path

import pytest

from training.config import parse_args, resolved_config


def test_value_weight_defaults_to_one_and_roundtrips_yaml(tmp_path: Path) -> None:
    assert parse_args(['--set', f'data.dataset={tmp_path}']).value_loss_weight == 1.0
    config = tmp_path / 'training.yaml'
    config.write_text('training:\n  value_loss_weight: 0.25\n')
    args = parse_args(['--config', str(config), '--set', f'data.dataset={tmp_path}'])
    assert args.value_loss_weight == 0.25
    assert resolved_config(args)['training']['loss']['value_weight'] == 0.25
    assert parse_args(['--config', str(config), '--set', f'data.dataset={tmp_path}',
                       '--set', 'training.loss.value_weight=0']).value_loss_weight == 0


@pytest.mark.parametrize('weight', ['-1', 'nan', 'inf'])
def test_invalid_value_weight_is_rejected(tmp_path: Path, weight: str) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}',
            '--set', f'training.loss.value_weight={weight}'])

"""Shared MC/IQL loss weights and advantage bounds retain their public configuration."""

from pathlib import Path

import pytest

from training.config import parse_args, resolved_config


def test_loss_weights_and_advantage_settings_roundtrip(tmp_path: Path) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}',
                       '--set', 'training.loss.value_weight=0.25',
                       '--set', 'training.loss.q_weight=0.5',
                       '--set', 'training.loss.flow_weight=0',
                       '--set', 'training.advantage.temperature=2',
                       '--set', 'training.advantage.min_weight=0.1',
                       '--set', 'training.advantage.max_weight=8'])
    assert resolved_config(args)['training']['loss'] == {
        'value_weight': .25, 'q_weight': .5, 'flow_weight': 0}
    assert resolved_config(args)['training']['advantage'] == {
        'temperature': 2, 'min_weight': .1, 'max_weight': 8}


@pytest.mark.parametrize('assignment', [
    'training.loss.value_weight=-1', 'training.loss.value_weight=.nan',
    'training.loss.q_weight=.inf', 'training.loss.flow_weight=-1',
    'training.advantage.temperature=0', 'training.advantage.min_weight=0',
    'training.advantage.min_weight=2', 'training.advantage.max_weight=0.5',
    'training.loss.value_kind=huber', 'training.advantage.enabled=true',
    'training.advantage.warmup_epochs=1', 'training.advantage.ramp_epochs=1',
])
def test_invalid_or_obsolete_value_settings_rejected(tmp_path: Path, assignment: str) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--set', assignment])

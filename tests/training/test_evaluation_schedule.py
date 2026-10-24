"""Evaluation fractions resolve only to complete optimizer update boundaries."""

from pathlib import Path

import pytest

from training.config import parse_args, resolved_config
from training.trainer import evaluation_boundaries


@pytest.mark.parametrize('updates,rounds,expected', [
    (0, 2, ()), (1, 2, (1,)), (2, 2, (1, 2)), (3, 2, (2, 3)),
    (5, 2, (3, 5)), (5, 3, (2, 4, 5)), (2, 5, (1, 2)), (4, 1, (4,)),
])
def test_evaluation_boundaries(updates: int, rounds: int, expected: tuple[int, ...]) -> None:
    assert evaluation_boundaries(updates, rounds) == expected


def test_rounds_config_defaults_and_roundtrip(tmp_path: Path) -> None:
    assert parse_args(['--set', f'data.dataset={tmp_path}']).eval_rounds_per_epoch == 1
    config = tmp_path / 'rounds.yaml'
    config.write_text('evaluation:\n  rounds_per_epoch: 2\n')
    args = parse_args(['--set', f'data.dataset={tmp_path}', '--config', str(config)])
    assert resolved_config(args)['evaluation']['rounds_per_epoch'] == 2
    assert parse_args(['--set', f'data.dataset={tmp_path}', '--config', str(config),
                       '--set', 'evaluation.rounds_per_epoch=3']).eval_rounds_per_epoch == 3


@pytest.mark.parametrize('value', ['0', '-1', 'true', '1.5'])
def test_invalid_yaml_rounds(tmp_path: Path, value: str) -> None:
    config = tmp_path / 'rounds.yaml'
    config.write_text(f'evaluation:\n  rounds_per_epoch: {value}\n')
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--config', str(config)])


@pytest.mark.parametrize('value', ['0', '-1', 'true', '1.5'])
def test_invalid_cli_rounds(tmp_path: Path, value: str) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}',
            '--set', f'evaluation.rounds_per_epoch={value}'])

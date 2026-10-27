"""The joint objective exposes validated value-loss kinds and weights."""

import json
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


def test_value_loss_kind_defaults_to_huber(tmp_path: Path) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}'])
    assert args.value_loss_kind == 'huber'
    assert resolved_config(args)['training']['loss']['value_kind'] == 'huber'


@pytest.mark.parametrize('document', [
    'training:\n  loss:\n    value_kind: mse\n',
    'training:\n  value_loss_kind: mse\n',
])
def test_value_loss_kind_roundtrips_yaml_and_cli_overrides(
    tmp_path: Path, document: str,
) -> None:
    config = tmp_path / 'value-kind.yaml'
    config.write_text(document)
    args = parse_args(['--config', str(config), '--set', f'data.dataset={tmp_path}'])
    assert args.value_loss_kind == 'mse'
    exported = resolved_config(args)
    assert exported['training']['loss']['value_kind'] == 'mse'
    config.write_text(json.dumps(exported))
    assert resolved_config(parse_args(['--config', str(config)])) == exported
    args = parse_args(['--config', str(config), '--set', 'training.loss.value_kind=huber'])
    assert args.value_loss_kind == 'huber'


@pytest.mark.parametrize('kind', ['mae', 'MSE', 'false', '1', 'null', '[]'])
@pytest.mark.parametrize('source', ['yaml', 'cli'])
def test_invalid_value_loss_kind_is_rejected(
    tmp_path: Path, kind: str, source: str,
) -> None:
    options = ['--set', f'data.dataset={tmp_path}']
    if source == 'yaml':
        config = tmp_path / 'invalid-value-kind.yaml'
        config.write_text(f'training:\n  loss:\n    value_kind: {kind}\n')
        options.extend(['--config', str(config)])
    else:
        options.extend(['--set', f'training.loss.value_kind={kind}'])
    with pytest.raises(SystemExit):
        parse_args(options)

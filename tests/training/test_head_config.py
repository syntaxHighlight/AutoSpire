"""Independent output widths survive configuration parsing and model construction."""

from pathlib import Path

import pytest
import yaml

from encoding.tensors import Vocabulary
from policy.scene_trace import SceneTracePolicy
from training.config import parse_args, resolved_config
from training.model_setup import model_config, parameter_report
from training.optimizers import build_optimizers


def test_head_widths_roundtrip_and_construct_model(tmp_path: Path) -> None:
    config_path = tmp_path / 'heads.yaml'
    config_path.write_text('model:\n  trace_width: 48\n  action_head_dimension: 16\n'
                           '  value_head_dimension: 7\n')
    args = parse_args(['--config', str(config_path), '--set', f'data.dataset={tmp_path}',
                       '--set', 'model.scene.width=16', '--set', 'model.scene.summary_tokens=2',
                       '--set', 'model.action_head.width=8'])
    config = model_config(args, Vocabulary.from_observations(()))
    assert config.trace_dimension == 48
    assert config.effective_action_head_dimension == 8
    assert config.effective_value_head_dimension == 7
    resolved = resolved_config(args)
    config_path.write_text(yaml.safe_dump(resolved))
    assert resolved_config(parse_args(['--config', str(config_path)])) == resolved
    model = SceneTracePolicy(config)
    report = parameter_report(model, build_optimizers(model, args))
    assert report['action_head_dimension'] == 8
    assert report['value_head_dimension'] == 7
    assert report['trace_dimension'] == 48
    assert 'owner_slots' not in report
    assert sum(report['modules'].values()) == report['total_parameters']


def test_zero_head_widths_follow_trace(tmp_path: Path) -> None:
    config_path = tmp_path / 'defaults.yaml'
    config_path.write_text('{}')
    args = parse_args(['--config', str(config_path), '--set', f'data.dataset={tmp_path}'])
    config = model_config(args, Vocabulary.from_observations(()))
    assert config.action_head_dimension == config.value_head_dimension == 0
    assert config.effective_action_head_dimension == config.trace_dimension
    assert config.effective_value_head_dimension == config.trace_dimension


@pytest.mark.parametrize('field', ['action_head_dimension', 'value_head_dimension', 'trace_width'])
@pytest.mark.parametrize('value', ['-1', 'true', '1.5'])
def test_invalid_head_widths_rejected(tmp_path: Path, field: str, value: str) -> None:
    config_path = tmp_path / 'invalid.yaml'
    config_path.write_text(f'model:\n  {field}: {value}\n')
    with pytest.raises(SystemExit):
        parse_args(['--config', str(config_path), '--set', f'data.dataset={tmp_path}'])


def test_action_width_requires_attention_head_divisibility(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--set', 'model.action_head.width=10',
                    '--set', 'model.trace.sdpa.heads=8'])


def test_old_owner_slots_configuration_is_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / 'old-layout.yaml'
    config_path.write_text('model:\n  owner_slots: 2\n')
    with pytest.raises(SystemExit):
        parse_args(['--config', str(config_path), '--set', f'data.dataset={tmp_path}'])


def test_trace_width_uses_only_backend_specific_attention_constraints(tmp_path: Path) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}', '--set', 'model.trace.backend=gdn2',
                       '--set', 'model.trace.width=15', '--set', 'model.action_head.width=16'])
    config = model_config(args, Vocabulary.from_observations(()))
    assert config.trace_dimension == 15
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--set', 'model.trace.backend=sdpa',
                    '--set', 'model.trace.width=15', '--set', 'model.action_head.width=16'])

"""MLX accounting is shared with training and does not require game data."""

import json
from pathlib import Path

import mlx.core as mx
import pytest

from encoding.vocabulary import Vocabulary
from policy.mlx_model import MLXPolicy
from training.config import load_config, parse_args
from training.model_setup import model_config, parameter_report
from training.optimizers import build_optimizers


def test_default_config_reads_current_training_and_evaluation_choices() -> None:
    args = parse_args([])
    configured = load_config(args.config)
    for field in ('dimension', 'query_layers', 'scene_repeats', 'trace_layers', 'trace_loops',
                  'bc_epochs', 'optimizer', 'eval_workers', 'eval_games', 'eval_ascensions',
                  'trackio'):
        assert getattr(args, field) == configured[field]


def test_parameter_accounting_for_explicit_canonical_model(tmp_path: Path) -> None:
    source = tmp_path / 'analysis.yaml'
    source.write_text('model:\n  scene:\n    width: 16\n    heads: 2\n    layers: 1\n'
                      '    summary_queries: 2\n  trace:\n    width: 32\n    layers: 1\n    repeats: 3\n'
                      '  flow:\n    width: 16\n    heads: 2\n'
                      'runtime:\n  device: cpu\noptimizer:\n  name: muon\n')
    args = parse_args(['--config', str(source), '--set', f'data.dataset={tmp_path}'])
    config = model_config(args)
    assert config.trace_dimension == 32 and config.query_layers == 1 and config.trace_loops == 3
    model = MLXPolicy(Vocabulary.from_observations(()), config)
    report = parameter_report(model, build_optimizers(model, args))
    assert sum(report['modules'].values()) == report['total_parameters']
    assert sum(group['parameters'] for group in report['optimizers']) == report['trainable_parameters']
    assert report['scene_queries'] == 2 and report['trace_effective_layers'] == 3
    assert report['scene_repeats'] == 2 and report['scene_effective_layers'] == 2
    assert report['gdn_heads'] == 16 and report['gdn_key_dimension'] == report['gdn_value_dimension'] == 128
    assert report['unfolded_logical_parameters'] > report['total_parameters']


def test_analysis_uses_catalog_without_a_dataset_and_never_saves_model(tmp_path: Path) -> None:
    from cli.train import main

    source = tmp_path / 'missing'
    output = tmp_path / 'report'
    previous = mx.default_device()
    try:
        assert main(['--set', f'data.dataset={source}',
            '--set', f'output.directory={output}', '--analyze']) == 0
    finally:
        mx.set_default_device(previous)
    report = json.loads((output / 'parameters.json').read_text())
    assert report['vocabulary_scope'] == 'protocol_and_catalog_only' and report['backend'] == 'mlx'
    assert report['total_parameters'] > 0
    assert not (output / 'model').exists() and not (output / 'checkpoints').exists()
    assert not source.exists()


@pytest.mark.parametrize('options', [
    ['--checkpoint', 'anything.pt'], ['--measure', '--resume'], ['--status', '--analyze'],
    ['--set', 'evaluation.engine_workers=0'], ['--set', 'model.trace.width=0'],
])
def test_invalid_operation_combinations_are_rejected(options: list[str], tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', *options])


def test_crystal_scene_report_counts_all_public_board_and_resource_subjects() -> None:
    from tests.policy.test_mlx_special_actions import crystal_decision, special_model
    from training.analysis import _scene_batch_report

    step = crystal_decision()
    model = special_model((step,))
    encoded = model.decision_features(step.observation, step.space).scene
    count = len(encoded.references)
    report = _scene_batch_report(model, (step,))
    assert report['crystal_scene_count'] == 1 and report['scene_count'] == 1
    assert report['interaction_token_count'] == report['packed_entities_max'] == count
    assert report['allocated_entity_slots_max'] >= count
    assert report['cross_attention_cells_max'] == model.policy_config.scene_heads * model.policy_config.summary_queries * count
    assert report['group_count'] == 1

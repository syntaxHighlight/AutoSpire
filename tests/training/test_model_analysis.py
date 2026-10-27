"""Parameter accounting is exhaustive and analysis does not require game data."""

import json
from pathlib import Path

import pytest

from cli.train import main
from encoding.tensors import Vocabulary
from policy.scene_trace import SceneTracePolicy
from training.config import load_config, parse_args
from training.model_setup import model_config, parameter_report
from training.optimizers import build_optimizers


def test_default_config_reads_current_training_and_evaluation_choices() -> None:
    args = parse_args([])
    configured = load_config(args.config)
    for field in ('dimension', 'scene_layers', 'trace_layers', 'scene_loops', 'trace_loops',
                  'epochs', 'optimizer', 'eval_workers', 'eval_games', 'eval_ascensions',
                  'trackio', 'tensorboard'):
        assert getattr(args, field) == configured[field]


def test_parameter_accounting_for_explicit_canonical_model(tmp_path: Path) -> None:
    source = tmp_path / 'analysis.yaml'
    source.write_text('model:\n  scene:\n    width: 16\n    heads: 2\n    layers: 1\n'
                      '    repeats: 2\n    summary_tokens: 2\n    crystal_channels: 3\n'
                      '  trace:\n    backend: sdpa\n    layers: 1\n    repeats: 3\n'
                      '    sdpa:\n      heads: 2\n'
                      'runtime:\n  device: cpu\noptimizer:\n  name: muon\n')
    args = parse_args(['--config', str(source), '--set', f'data.dataset={tmp_path}'])
    config = model_config(args, Vocabulary.from_observations(()))
    assert config.trace_dimension == 32
    assert (config.scene_layers, config.trace_layers) == (1, 1)
    assert (config.scene_loops, config.trace_loops) == (2, 3)
    model = SceneTracePolicy(config)
    report = parameter_report(model, build_optimizers(model, args))
    assert sum(report['modules'].values()) == report['total_parameters']
    assert sum(group['parameters'] for group in report['optimizers']) == report['trainable_parameters']
    assert report['scene_ffn_dimension'] == 48
    assert report['trace_ffn_dimension'] == 88
    assert report['crystal_channels'] == 3
    assert sum(parameter.numel() for parameter in model.crystal_encoder.parameters()) == 3047


def test_analysis_uses_catalog_without_a_dataset_and_never_saves_model(tmp_path: Path) -> None:
    source = tmp_path / 'missing'
    output = tmp_path / 'report'
    assert main(['--set', f'data.dataset={source}',
        '--set', f'output.directory={output}', '--analyze']) == 0
    report = json.loads((output / 'parameters.json').read_text())
    assert report['vocabulary_scope'] == 'protocol_and_catalog_only'
    assert report['total_parameters'] > 0
    assert not (output / 'model').exists()
    assert not (output / 'checkpoints').exists()
    assert not source.exists()


@pytest.mark.parametrize('options', [
    ['--checkpoint', 'anything.pt'], ['--measure', '--resume'],
    ['--status', '--analyze'], ['--set', 'evaluation.engine_workers=0'], ['--set', 'model.trace.sdpa.heads=3'],
])
def test_invalid_operation_combinations_are_rejected(options: list[str], tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', *options])


def test_crystal_scene_report_counts_actual_channel_resource_attention() -> None:
    from tests.policy.test_crystal_policy import crystal_step, model_for
    from training.analysis import _scene_batch_report

    step = crystal_step()
    model = model_for(step, channels=3)
    memory = model.encode([[step]])
    layout = memory.crystals[0]
    assert layout is not None
    count = layout.interaction_count(3)
    report = _scene_batch_report(model, (step,))
    assert report['ordinary_scene_count'] == 0 and report['crystal_scene_count'] == 1
    assert report['interaction_token_count'] == count
    assert report['crystal_interaction_token_count'] == count
    assert report['padded_entity_slots_max'] == count
    assert report['attention_cells_max'] == model.policy_config.heads * (count + 2) ** 2
    assert report['group_count'] == 1


@pytest.mark.parametrize('grid', [0, -1])
def test_crystal_channels_must_be_positive(grid: int, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}',
            '--set', f'model.scene.crystal_channels={grid}'])

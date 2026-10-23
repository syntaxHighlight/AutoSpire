"""Parameter accounting is exhaustive and analysis does not require game data."""

import json
from pathlib import Path

import pytest

from cli.train import main
from encoding.tensors import Vocabulary
from policy.scene_trace import SceneTracePolicy
from training.config import parse_args
from training.model_setup import model_config, parameter_report
from training.optimizers import build_optimizers


def test_default_config_has_explicit_training_and_evaluation_choices() -> None:
    args = parse_args([])
    config = model_config(args, Vocabulary.from_observations(()))
    assert config.trace_dimension == 256
    assert (config.scene_layers, config.trace_layers) == (2, 2)
    assert (config.scene_loops, config.trace_loops) == (2, 4)
    assert args.epochs == 1 and args.value_loss_weight == 1.0
    assert args.optimizer == 'muon'
    assert args.accumulation_steps == 4
    assert args.eval_workers == 4 and args.eval_games == 10 and args.eval_ascension == 0
    assert args.trackio and not args.tensorboard
    model = SceneTracePolicy(config)
    report = parameter_report(model, build_optimizers(model, args))
    assert sum(report['modules'].values()) == report['total_parameters']
    assert sum(group['parameters'] for group in report['optimizers']) == report['trainable_parameters']
    assert report['scene_ffn_dimension'] == 344
    assert report['trace_ffn_dimension'] == 688


def test_analysis_uses_catalog_without_a_dataset_and_never_saves_model(tmp_path: Path) -> None:
    source = tmp_path / 'missing'
    output = tmp_path / 'report'
    assert main(['--dataset', str(source), '--output', str(output), '--analyze']) == 0
    report = json.loads((output / 'parameters.json').read_text())
    assert report['vocabulary_scope'] == 'protocol_and_catalog_only'
    assert report['total_parameters'] > 0
    assert not (output / 'model').exists()
    assert not (output / 'checkpoints').exists()
    assert not source.exists()


@pytest.mark.parametrize('options', [
    ['--checkpoint', 'anything.pt'], ['--measure', '--resume'],
    ['--status', '--analyze'], ['--eval-workers', '0'], ['--trace-heads', '3'],
])
def test_invalid_operation_combinations_are_rejected(options: list[str], tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--dataset', str(tmp_path), *options])

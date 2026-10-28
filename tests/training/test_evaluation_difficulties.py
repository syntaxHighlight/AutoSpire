"""Difficulty suites preserve single-difficulty identity and separate reporting."""

import json
import random
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx
import pytest

import training.game_evaluation as game_evaluation
from cli.status import report as status_report
from monitoring.terminal import TrainingUI
from policy.mlx_model import MLXPolicy
from tests.training.test_autonomous_evaluation import mlx_global_key, mlx_policy
from tests.training.test_autonomous_metrics import RecordingTracking, metric_report
from training.config import parse_args, resolved_config
from training.evaluation import EvaluationConfig, EvaluationReport, GameResult
from training.monitoring import log_evaluation_progress, log_evaluation_summary


def test_difficulties_roundtrip_without_exporting_scalar_default(tmp_path: Path) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}',
                       '--set', 'evaluation.ascensions=[0,5,10]'])
    exported = resolved_config(args)
    assert exported['evaluation']['ascensions'] == [0, 5, 10]
    assert 'ascension' not in exported['evaluation']
    path = tmp_path / 'config.yaml'
    path.write_text(json.dumps(exported))
    assert resolved_config(parse_args(['--config', str(path)])) == exported
    legacy = resolved_config(parse_args(['--set', f'data.dataset={tmp_path}']))
    assert legacy['evaluation']['ascension'] == 0
    assert 'ascensions' not in legacy['evaluation']


@pytest.mark.parametrize('value', ['[]', '[0,0]', '[true]', '[false,5]', '[1.5]',
                                  '["5"]', '[-1]', '[11]', '0', 'null', '{}'])
@pytest.mark.parametrize('source', ['yaml', 'cli'])
def test_difficulties_reject_invalid_values(tmp_path: Path, value: str, source: str) -> None:
    options = ['--set', f'data.dataset={tmp_path}']
    if source == 'yaml':
        path = tmp_path / 'config.yaml'
        path.write_text(f'evaluation:\n  ascensions: {value}\n')
        options += ['--config', str(path)]
    else:
        options += ['--set', f'evaluation.ascensions={value}']
    with pytest.raises(SystemExit):
        parse_args(options)


@pytest.mark.parametrize('source', ['yaml', 'cli', 'mixed'])
def test_scalar_and_list_difficulties_are_mutually_exclusive(tmp_path: Path, source: str) -> None:
    options = ['--set', f'data.dataset={tmp_path}']
    path = tmp_path / 'config.yaml'
    if source == 'yaml':
        path.write_text('evaluation:\n  ascension: 0\n  ascensions: [0,5,10]\n')
        options += ['--config', str(path)]
    elif source == 'mixed':
        path.write_text('evaluation:\n  ascension: 0\n')
        options += ['--config', str(path), '--set', 'evaluation.ascensions=[0,5,10]']
    else:
        options += ['--set', 'evaluation.ascension=0', '--set', 'evaluation.ascensions=[0,5,10]']
    with pytest.raises(SystemExit):
        parse_args(options)


def test_suite_reuses_individual_destinations_and_reports_separate_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / 'trace-manifest.json').write_text(json.dumps({'runs': []}))
    args = parse_args(['--set', f'data.dataset={tmp_path}',
                       '--set', f'output.directory={tmp_path}'])
    model = mlx_policy()
    paths: dict[int, Path] = {}
    visits: list[int] = []
    progress_difficulties: list[int] = []

    def fake_evaluate(model: MLXPolicy, config: EvaluationConfig, *, engine: Path,
                      output_dir: Path, checkpoint_identity: str,
                      training_seed_hashes: frozenset[str], training_player_groups: frozenset[str],
                      engine_identity: str | None = None,
                      on_progress: Callable[[EvaluationReport], None] | None = None,
                      ) -> EvaluationReport:
        visits.append(config.ascension)
        assert paths.setdefault(config.ascension, output_dir) == output_dir
        report = EvaluationReport(str(config.ascension), tuple(
            GameResult(character, 'seed', 'victory' if config.ascension == 0 else 'death',
                       1, 1, 1, 1, 0, floor_reached=config.ascension)
            for character in config.characters), len(config.characters), config.characters)
        if on_progress is not None:
            on_progress(report)
        return report

    monkeypatch.setattr(game_evaluation, 'evaluate_games', fake_evaluate)
    ui = TrainingUI(manage_signals=False)
    # Historical callers construct a namespace without the plural option.
    del args.eval_ascensions
    individual = game_evaluation.run_games(args, model, ui, epoch=2, round_index=3,
                                          global_step=7, engine_identity='native')
    args.eval_ascensions = [0, 5, 10]
    suite = game_evaluation.run_games(
        args, model, ui, epoch=2, round_index=3, global_step=7, engine_identity='native',
        on_progress=lambda report, ascension: progress_difficulties.append(ascension))
    assert visits == [0, 0, 5, 10]
    assert progress_difficulties == [0, 5, 10]
    assert suite['evaluations'][0] == individual
    assert len(set(paths.values())) == 3
    assert suite['metrics']['a0/macro_win_rate'] == 1
    assert suite['metrics']['a5/macro_win_rate'] == suite['metrics']['a10/macro_win_rate'] == 0
    assert 'macro_win_rate' not in suite['metrics'] and 'games' not in suite['metrics']
    assert suite['complete']
    args.eval_workers += 1
    resumed = game_evaluation.run_games(args, model, ui, epoch=2, round_index=3,
                                       global_step=7, engine_identity='native')
    assert resumed == suite


def test_interrupted_difficulty_restores_training_randomness_and_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / 'trace-manifest.json').write_text(json.dumps({'runs': []}))
    args = parse_args(['--set', f'data.dataset={tmp_path}',
                       '--set', f'output.directory={tmp_path}',
                       '--set', 'evaluation.ascensions=[0,5,10]'])
    model = mlx_policy()
    model.train()
    python_rng = random.getstate()
    mlx_rng = mlx_global_key()
    visited: list[int] = []

    def interrupted(model: MLXPolicy, config: EvaluationConfig,
                    **kwargs: object) -> EvaluationReport:
        visited.append(config.ascension)
        random.random()
        mx.eval(mx.random.uniform())
        model.eval()
        if config.ascension == 5:
            raise KeyboardInterrupt
        return EvaluationReport('identity', (), 0, config.characters)

    monkeypatch.setattr(game_evaluation, 'evaluate_games', interrupted)
    with pytest.raises(KeyboardInterrupt):
        game_evaluation.run_games(args, model, TrainingUI(manage_signals=False),
                                  epoch=1, engine_identity='native')
    assert visited == [0, 5]
    assert model.training
    assert random.getstate() == python_rng
    assert bool(mx.array_equal(mlx_global_key(), mlx_rng))


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_model_identity_binds_parameter_bytes_and_excludes_random_streams(dtype: mx.Dtype) -> None:
    model = mlx_policy()
    model.set_dtype(dtype)
    identity = game_evaluation.model_identity(model)
    model.commit_training_key(mx.random.key(8271))
    mx.eval(mx.random.uniform())
    random.random()
    assert game_evaluation.model_identity(model) == identity
    weights = model.parameter_arrays()
    name = next(iter(weights))
    model.load_weights([(key, value + 1 if key == name else value)
                        for key, value in weights.items()])
    assert game_evaluation.model_identity(model) != identity


def test_monitoring_and_status_keep_difficulties_separate(tmp_path: Path) -> None:
    tracking = RecordingTracking(tmp_path)
    report = metric_report()
    metrics = {f'a{ascension}/{key}': value for ascension in (0, 5, 10)
               for key, value in report.metrics().items()}
    for ascension in (0, 5, 10):
        log_evaluation_progress(tracking, report, step=7, epoch=2, ascension=ascension)
    log_evaluation_summary(tracking, metrics, suite='suite', step=7, epoch=2, complete=True)
    assert len(tracking.curves) == len(tracking.reports) == 3
    for index, ascension in enumerate((0, 5, 10)):
        assert tracking.system[index][f'evaluation_progress/a{ascension}/games'] == 3
        assert tracking.curves[index][f'evaluation/suite/a{ascension}/macro_win_rate'] == 0.25
        assert f'A{ascension}' in tracking.reports[index]
    (tmp_path / 'bootstrap-metrics.json').write_text(json.dumps({'epochs': [{
        'epoch': 2, 'autonomous_evaluation': {'complete': True, 'metrics': metrics,
            'evaluations': [{'ascension': ascension, 'metrics': report.metrics()}
                            for ascension in (0, 5, 10)]},
    }]}))
    status = status_report(tmp_path)
    assert all(f'评估难度：A{ascension}' in status for ascension in (0, 5, 10))
    assert status.count('角色等权胜率：25.0%') == 3


@pytest.mark.parametrize('members', [None, 5, {}])
def test_status_accepts_legacy_metrics_with_malformed_members(
    tmp_path: Path, members: object,
) -> None:
    (tmp_path / 'bootstrap-metrics.json').write_text(json.dumps({'epochs': [{
        'epoch': 2, 'autonomous_evaluation': {
            'metrics': metric_report().metrics(), 'evaluations': members},
    }]}))
    assert '角色等权胜率：25.0%' in status_report(tmp_path)

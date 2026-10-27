"""Joint updates preserve each task's denominator across streamed microbatches."""

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from encoding.tensors import Vocabulary
from game.action_structure import ActionStructure, DemonstrationPath
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.scene_trace import (
    PolicyStep,
    SceneTraceConfig,
    SceneTracePolicy,
    TraceMemory,
    TraceStep,
    TraceSupervision,
    array_trace_step,
)
from training.trainer import evaluate, update


def _step(name: str, *, victory: bool | None = None) -> TraceStep:
    raw = json.loads((Path(__file__).parents[1] / f'fixtures/protocol/{name}.json').read_text())
    state = raw['state'] if name == 'terminal' else raw['before']
    if victory is not None:
        state['victory'] = victory
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(state)
    return TraceStep(observation, ActionSpace.from_response(state),
                     None if name == 'terminal' else tuple(raw['action']),
                     terminal_outcome=None if victory is None else float(victory))


def _case() -> tuple[SceneTracePolicy, tuple[tuple[TraceStep, ...], ...]]:
    torch.set_num_threads(1)
    torch.manual_seed(41)
    step = _step('card-selection')
    win = _step('terminal', victory=True)
    defeat = _step('terminal', victory=False)
    traces = ((step, win), (step, step, step, defeat), (step, step))
    vocabulary = Vocabulary.from_observations(s.observation for trace in traces for s in trace)
    model = SceneTracePolicy(SceneTraceConfig(vocabulary, dimension=8, heads=2, scene_layers=1,
                                             trace_layers=1, trace_heads=2, summary_tokens=2))
    return model, traces


def test_joint_update_is_invariant_to_microbatch_partition() -> None:
    model, traces = _case()
    divided = SceneTracePolicy(model.policy_config)
    divided.load_state_dict(model.state_dict())
    whole_result = update(model, [torch.optim.SGD(model.parameters(), lr=0.01)], [list(traces)])
    divided_result = update(divided, [torch.optim.SGD(divided.parameters(), lr=0.01)],
                            ([trace] for trace in traces))
    assert whole_result['effective_actions'] == 6
    assert whole_result['value_count'] == 2
    assert whole_result['value_position_count'] == 8
    assert whole_result['value_loss'] > 0
    for key in ('action_loss', 'value_loss', 'loss', 'grad_norm'):
        assert divided_result[key] == pytest.approx(whole_result[key], rel=2e-5, abs=1e-6)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(divided.state_dict()[name], value, rtol=2e-4, atol=2e-6)


@pytest.mark.parametrize('streamed', [False, True])
def test_stage_observation_preserves_complete_update(streamed: bool) -> None:
    model, traces = _case()
    observed = SceneTracePolicy(model.policy_config)
    observed.load_state_dict(model.state_dict())
    batches: list[list[tuple[PolicyStep, ...]]] = [[trace] for trace in traces]
    expected = update(model, [torch.optim.SGD(model.parameters(), lr=0.01)],
                      iter(batches) if streamed else batches)
    stages: list[str] = []
    actual = update(observed, [torch.optim.SGD(observed.parameters(), lr=0.01)],
                    iter(batches) if streamed else batches, stage_callback=stages.append)
    assert actual == expected
    assert {'forward', 'backward', 'optimizer', 'complete'} <= set(stages)
    for value, reference in zip(observed.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
        if reference.grad is not None:
            torch.testing.assert_close(value.grad, reference.grad, rtol=0, atol=0)


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
@pytest.mark.parametrize('value_weight', [0.0, 1.0, 2.5])
def test_sequence_uses_one_combined_backward_and_matches_streamed_gradients(
    monkeypatch: pytest.MonkeyPatch, precision: str, value_weight: float,
) -> None:
    model, traces = _case()
    streamed = SceneTracePolicy(model.policy_config)
    streamed.load_state_dict(model.state_dict())
    step, terminal = traces[0]
    assert step.action is not None
    forced = replace(step, space=ActionSpace('forced', {step.action: step.space.command(
        step.action, revision=step.space.revision)}))
    batches: tuple[list[tuple[PolicyStep, ...]], ...] = (
        [(forced, terminal)], [traces[2]], [traces[1]], [(forced,)])
    reference = update(streamed, [torch.optim.SGD(streamed.parameters(), lr=0.01)],
                       iter(batches), precision=precision, value_loss_weight=value_weight)
    backward = torch.autograd.backward
    backward_calls = 0

    def record_backward(tensors: torch.Tensor) -> None:
        nonlocal backward_calls
        backward_calls += 1
        backward(tensors)

    def forbidden_grad(*args: object, **kwargs: object) -> None:
        raise AssertionError('bounded updates must not traverse the same graph twice')

    monkeypatch.setattr(torch.autograd, 'backward', record_backward)
    monkeypatch.setattr(torch.autograd, 'grad', forbidden_grad)
    actual = update(model, [torch.optim.SGD(model.parameters(), lr=0.01)], batches,
                    precision=precision, value_loss_weight=value_weight)
    assert backward_calls == (2 if value_weight == 0 else 3)
    for key in ('loss', 'action_loss', 'value_loss', 'grad_norm'):
        assert actual[key] == pytest.approx(reference[key], rel=0.02 if precision == 'bf16' else 2e-5,
                                            abs=1e-6)
    assert actual['effective_actions'] == 5 and actual['value_count'] == 2
    assert actual['value_position_count'] == 8
    gradients = []
    errors = []
    for parameter, expected in zip(model.parameters(), streamed.parameters(), strict=True):
        assert (parameter.grad is None) == (expected.grad is None)
        if parameter.grad is not None and expected.grad is not None:
            gradients.append(expected.grad.flatten())
            errors.append((parameter.grad - expected.grad).flatten())
        torch.testing.assert_close(parameter, expected, rtol=0.02 if precision == 'bf16' else 2e-5,
                                   atol=2e-5 if precision == 'bf16' else 2e-7)
    relative_error = torch.cat(errors).norm() / torch.cat(gradients).norm()
    assert relative_error < (0.02 if precision == 'bf16' else 2e-5)


def test_forced_actions_can_train_value_and_unlabelled_actions_can_train_policy() -> None:
    model, traces = _case()
    step, terminal = traces[0]
    assert step.action is not None
    forced = replace(step, space=ActionSpace('forced', {step.action: step.space.command(
        step.action, revision=step.space.revision)}))
    result = update(model, [torch.optim.SGD(model.parameters(), lr=0.01)], [[(forced, terminal)]])
    assert result['updated'] == 1
    assert result['effective_actions'] == 0
    assert result['value_count'] == 1
    assert result['grad_norm'] > 0
    unlabelled = update(model, [torch.optim.SGD(model.parameters(), lr=0.01)], [[traces[2]]])
    assert unlabelled['updated'] == 1
    assert unlabelled['effective_actions'] == 2
    assert unlabelled['value_count'] == 0
    assert unlabelled['loss'] == unlabelled['action_loss']
    before = {name: value.clone() for name, value in model.state_dict().items()}
    skipped = update(model, [torch.optim.SGD(model.parameters(), lr=0.01)], [[(forced,)]])
    assert skipped['updated'] == 0
    assert skipped['loss'] == 0
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_bounded_array_updates_reuse_bound_paths_and_recover_terminal_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, traces = _case()
    batches: tuple[list[tuple[PolicyStep, ...]], ...] = tuple([tuple(array_trace_step(replace(step, terminal_outcome=None), model.vocabulary)
                           for step in trace)] for trace in traces)

    def forbidden_alignment(self: ActionStructure, action: tuple[str, ...]) -> DemonstrationPath:
        raise AssertionError('validated array demonstrations must not be realigned')

    monkeypatch.setattr(ActionStructure, 'align_demonstration', forbidden_alignment)
    result = update(model, [torch.optim.SGD(model.parameters(), lr=0.01)], batches)
    assert result['effective_actions'] == 6
    assert result['value_count'] == 2 and result['value_position_count'] == 8
    assert result['updated'] == 1


def test_value_evaluation_matches_trajectory_means_and_model_reload(tmp_path: Path) -> None:
    model, traces = _case()
    with torch.no_grad():
        short = model.supervise(model.encode([traces[0]]))
        long = model.supervise(model.encode([traces[1]]))
        expected = float((short.value_loss + long.value_loss) / 2)
    report = evaluate(model, traces)
    assert report['value_count'] == 2
    assert report['value_position_count'] == 8
    assert report['value_loss'] == pytest.approx(expected)
    assert report['loss'] == pytest.approx(report['action_loss'] + expected)
    assert set(report['value_metrics']) == {
        f'{kind}_{metric}' for kind in ('scene', 'action') for metric in (
            'huber', 'mae', 'mse', 'prediction_mean', 'target_mean', 'prediction_std',
            'target_std', 'bias', 'explained_variance', 'r2')}
    model.save_pretrained(tmp_path / 'model')
    restored = SceneTracePolicy.from_pretrained(tmp_path / 'model')
    assert evaluate(restored, traces) == report


def test_scalar_value_evaluation_reports_return_regression_errors() -> None:
    model, traces = _case()
    with torch.no_grad():
        model.value_head.output.weight.zero_()
        model.value_head.output.bias.fill_(0.5)
    report = evaluate(model, traces)
    for kind in ('scene', 'action'):
        metrics = report['value_metrics']
        assert metrics[f'{kind}_mae'] == pytest.approx(0.5)
        assert metrics[f'{kind}_mse'] == pytest.approx(0.25)
        assert metrics[f'{kind}_huber'] == pytest.approx(0.125)


def _evaluate_regression_rows(
    monkeypatch: pytest.MonkeyPatch, predictions: tuple[tuple[float, ...], ...],
    targets: tuple[tuple[float, ...], ...],
) -> dict[str, float]:
    model, traces = _case()
    original = model.supervise
    rows = {len(trace): (predicted, truth) for trace, predicted, truth in
            zip(traces[:2], predictions, targets, strict=True)}

    def supervise(memory: TraceMemory, *, value_loss_kind: str = 'huber') -> TraceSupervision:
        result = original(memory, value_loss_kind=value_loss_kind)
        predicted, truth = rows[len(memory.trajectories[0])]
        return replace(result, value_predictions=(torch.tensor(predicted),),
                       return_targets=(torch.tensor(truth),))

    monkeypatch.setattr(model, 'supervise', supervise)
    report = evaluate(model, traces[:2])
    metrics = report['value_metrics']
    assert isinstance(metrics, dict)
    result = {}
    for name, value in metrics.items():
        assert isinstance(name, str) and isinstance(value, float)
        result[name] = value
    return result


def test_value_diagnostics_weight_unequal_trajectories_equally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _evaluate_regression_rows(monkeypatch,
        ((0., 2.), (2., 4., 4., 6., 6., 8.)),
        ((1., 3.), (3., 5., 5., 7., 7., 9.)))
    # Each trajectory has half the mass, then its own positions share that mass.
    # Flattening positions would give Scene means (3, 4) instead of (2, 3).
    for kind, predicted_mean, target_mean in (('scene', 2., 3.), ('action', 4., 5.)):
        assert metrics[f'{kind}_prediction_mean'] == pytest.approx(predicted_mean)
        assert metrics[f'{kind}_target_mean'] == pytest.approx(target_mean)
        assert metrics[f'{kind}_prediction_std'] == pytest.approx(math.sqrt(16 / 3))
        assert metrics[f'{kind}_target_std'] == pytest.approx(math.sqrt(16 / 3))
        assert metrics[f'{kind}_bias'] == pytest.approx(-1)
        assert metrics[f'{kind}_explained_variance'] == pytest.approx(1)
        assert metrics[f'{kind}_r2'] == pytest.approx(13 / 16)


@pytest.mark.parametrize('perfect', [False, True])
def test_value_diagnostics_distinguish_constant_and_perfect_prediction(
    monkeypatch: pytest.MonkeyPatch, perfect: bool,
) -> None:
    targets = ((0., 1.), (2., 3., 4., 5., 6., 7.))
    predicted = targets if perfect else ((2., 2.), (2., 2., 2., 2., 2., 2.))
    metrics = _evaluate_regression_rows(monkeypatch, predicted, targets)
    for kind in ('scene', 'action'):
        assert metrics[f'{kind}_explained_variance'] == pytest.approx(float(perfect))
        assert metrics[f'{kind}_prediction_std'] == pytest.approx(
            math.sqrt(16 / 3) if perfect else 0.)
        assert metrics[f'{kind}_target_std'] == pytest.approx(math.sqrt(16 / 3))
    assert metrics['scene_r2'] == pytest.approx(float(perfect), abs=1e-6)
    assert metrics['action_r2'] == pytest.approx(1. if perfect else -3 / 16)


@pytest.mark.parametrize('prediction', ['perfect', 'biased', 'varying'])
def test_value_zero_target_variance_has_explicit_finite_diagnostics(
    monkeypatch: pytest.MonkeyPatch, prediction: str,
) -> None:
    targets = ((3., 5.), (3., 5., 3., 5., 3., 5.))
    if prediction == 'perfect':
        predicted = targets
    elif prediction == 'biased':
        predicted = ((4., 6.), (4., 6., 4., 6., 4., 6.))
    else:
        predicted = ((2., 4.), (4., 6., 4., 6., 4., 6.))
    metrics = _evaluate_regression_rows(monkeypatch, predicted, targets)
    for kind in ('scene', 'action'):
        assert metrics[f'{kind}_target_std'] == 0
        assert metrics[f'{kind}_explained_variance'] == float(prediction != 'varying')
        assert metrics[f'{kind}_r2'] == float(prediction == 'perfect')
    # Finite-score conventions also keep strict JSON output valid.
    json.dumps(metrics, allow_nan=False)


def test_value_diagnostics_without_labelled_trajectories_are_zero() -> None:
    model, traces = _case()
    report = evaluate(model, (traces[2],))
    assert report['value_count'] == 0
    assert all(value == 0 for value in report['value_metrics'].values())
    assert 'scene_r2' in report['value_metrics']


@pytest.mark.parametrize(('kind', 'expected'), [('huber', 2.0), ('mse', 3.25)])
def test_value_loss_kind_reaches_training_and_evaluation_without_changing_diagnostics(
    kind: str, expected: float,
) -> None:
    model, traces = _case()
    with torch.no_grad():
        model.value_head.output.weight.zero_()
        model.value_head.output.bias.fill_(3.)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    result = update(model, [torch.optim.SGD(model.parameters(), lr=0.)], [list(traces)],
                    value_loss_kind=kind)
    report = evaluate(model, traces, value_loss_kind=kind)
    assert result['value_loss'] == pytest.approx(expected)
    assert report['value_loss'] == pytest.approx(expected)
    assert report['value_metrics']['scene_huber'] == pytest.approx(2.)
    assert report['value_metrics']['action_huber'] == pytest.approx(2.)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)


@pytest.mark.parametrize('operation', ['update', 'evaluate'])
def test_invalid_value_loss_kind_is_rejected(operation: str) -> None:
    model, traces = _case()
    with pytest.raises(ValueError, match='value loss kind'):
        if operation == 'update':
            update(model, [torch.optim.SGD(model.parameters(), lr=0.)], [list(traces)],
                   value_loss_kind='unknown')
        else:
            evaluate(model, traces, value_loss_kind='unknown')


def test_joint_update_trains_the_shared_scalar_value_output() -> None:
    model, traces = _case()
    before = model.value_head.output.weight.detach().clone()
    biases = model.value_head.output.bias.detach().clone()
    result = update(model, [torch.optim.SGD(model.parameters(), lr=0.01)], [[traces[0]]])
    assert result['value_count'] == 1 and result['value_position_count'] == 2
    assert model.value_head.output.weight.shape[0] == 1
    assert (model.value_head.output.weight.detach() - before).abs().sum() > 0
    assert (model.value_head.output.bias.detach() - biases).abs().sum() > 0


def _training_options(tmp_path: Path) -> list[str]:
    return ['--set', f"data.dataset={tmp_path / 'data'}",
            '--set', 'data.catalog=""', '--set', 'runtime.device=cpu',
            '--set', 'model.scene.width=8', '--set', 'model.scene.heads=2',
            '--set', 'model.trace.sdpa.heads=2', '--set', 'model.scene.layers=1',
            '--set', 'model.trace.layers=1', '--set', 'model.scene.summary_tokens=2',
            '--set', 'runtime.cpu_threads=1', '--set', 'optimizer.name=adamw',
            '--set', 'training.batching.max_trajectories=2',
            '--set', 'evaluation.enabled=false', '--set', 'logging.tensorboard=false',
            '--set', 'logging.trackio=false']


@pytest.mark.parametrize('kind', ['huber', 'mse'])
@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
def test_joint_training_checkpoint_resumes_both_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, precision: str, kind: str,
) -> None:
    from monitoring.terminal import TrainingUI
    from training.config import parse_args
    from training.data.dataset import TraceDataset
    from training.trainer import train

    model, traces = _case()
    inputs = TraceDataset(traces, (0, 1, 2), (), model.vocabulary, 'joint-training-v1')

    def forbidden_validation(*args: object, **kwargs: object) -> dict[str, object]:
        raise AssertionError('training must not run offline trajectory validation')

    monkeypatch.setattr('training.trainer.evaluate', forbidden_validation)
    options = [*_training_options(tmp_path), '--set', f'runtime.precision={precision}',
               '--set', f'training.loss.value_kind={kind}']

    def run(directory: Path, epochs: int, *, resume: bool = False) -> dict[str, object]:
        args = parse_args([*options,
            '--set', f'output.directory={directory}',
            '--set', f'training.epochs={epochs}',
                           *(['--resume', 'latest'] if resume else [])])
        assert train(args, inputs, TrainingUI(manage_signals=False)) == 0
        checkpoint: object = torch.load(directory / 'checkpoints/trace-latest.pt',
                                        weights_only=True, map_location='cpu')
        assert isinstance(checkpoint, dict)
        return checkpoint

    uninterrupted = run(tmp_path / 'whole', 2)
    run(tmp_path / 'resumed', 1)
    resumed = run(tmp_path / 'resumed', 2, resume=True)
    assert resumed['signature'] == uninterrupted['signature']
    assert isinstance(resumed['signature'], dict)
    assert resumed['signature']['precision'] == precision
    assert resumed['signature']['value_loss_kind'] == kind
    objective = resumed['signature']['return_objective']
    assert isinstance(objective, dict)
    assert objective['loss'] == ('smooth-l1' if kind == 'huber' else 'half-mse')
    assert 'compile_query_head' not in resumed['signature']
    assert 'compile_targets' not in resumed['signature']
    for directory in ('whole', 'resumed'):
        report = json.loads((tmp_path / directory / 'bootstrap-metrics.json').read_text())
        assert 'validation_runs' not in report
        assert report['precision'] == precision
        assert report['value_loss_kind'] == kind
        assert report['compile_query_head'] is False
        for epoch in report['epochs']:
            assert epoch['effective_actions'] == 6
            assert epoch['value_count'] == 2
            assert epoch['value_position_count'] == 8
            assert epoch['action_loss'] > 0 and epoch['value_loss'] > 0
            assert 'validation' not in epoch
    restored = SceneTracePolicy.from_pretrained(tmp_path / 'resumed/model')
    assert all(parameter.dtype == torch.float32 for parameter in restored.parameters())
    config = json.loads((tmp_path / 'resumed/model/config.json').read_text())
    assert 'precision' not in config
    expected = SceneTracePolicy.from_pretrained(tmp_path / 'whole/model')
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, expected.state_dict()[name], rtol=0, atol=0)

    # Exercise an additional real joint update with a different runtime target.
    # Backend compilation has its own numerical tests; this checks resume state.
    compilation_calls: list[tuple[str, ...]] = []

    def set_targets(policy: SceneTracePolicy, targets: Sequence[str]) -> None:
        compilation_calls.append(tuple(targets))

    monkeypatch.setattr(SceneTracePolicy, 'set_compilation_targets', set_targets)
    changed = parse_args([*options, '--set', f"output.directory={tmp_path / 'resumed'}",
                          '--set', 'training.epochs=3', '--resume', 'latest',
                          '--set', 'runtime.compile_targets=[query_head]'])
    assert train(changed, inputs, TrainingUI(manage_signals=False)) == 0
    continued = torch.load(tmp_path / 'resumed/checkpoints/trace-latest.pt', weights_only=True)
    assert compilation_calls == [('query_head',)]
    assert continued['signature'] == resumed['signature']
    assert continued['global_updates'] > resumed['global_updates']
    assert continued['epoch'] == 3
    resumed_model = resumed['model']
    assert isinstance(resumed_model, dict)
    assert any(not torch.equal(value, resumed_model[name])
               for name, value in continued['model'].items())
    report = json.loads((tmp_path / 'resumed/bootstrap-metrics.json').read_text())
    assert report['compile_targets'] == ['query_head']
    assert report['compile_query_head'] is True
    assert report['epochs'][-1]['action_loss'] > 0
    assert report['epochs'][-1]['value_loss'] > 0


@pytest.mark.parametrize(('kind', 'legacy'), [('huber', False), ('huber', True), ('mse', False)])
def test_training_checkpoint_prevents_switching_value_loss(
    tmp_path: Path, kind: str, legacy: bool,
) -> None:
    from monitoring.terminal import TrainingUI
    from training.config import parse_args
    from training.data.dataset import TraceDataset
    from training.trainer import train

    model, traces = _case()
    inputs = TraceDataset(traces, (0, 1, 2), (), model.vocabulary, 'loss-kind-checkpoint-v1')
    options = [*_training_options(tmp_path), '--set', f'output.directory={tmp_path / "run"}',
               '--set', f'training.loss.value_kind={kind}', '--set', 'training.epochs=1']
    initial = parse_args(options)
    if legacy:
        # Hand-built Namespaces before this option also retain the Huber default.
        del initial.value_loss_kind
    assert train(initial, inputs, TrainingUI(manage_signals=False)) == 0
    checkpoint = tmp_path / 'run/checkpoints/trace-latest.pt'
    if legacy:
        saved = torch.load(checkpoint, weights_only=True)
        del saved['signature']['value_loss_kind']
        torch.save(saved, checkpoint)
        resume = parse_args([*options, '--resume', 'latest', '--set', 'training.epochs=2'])
        assert train(resume, inputs, TrainingUI(manage_signals=False)) == 0
    before = checkpoint.read_bytes()
    other = 'mse' if kind == 'huber' else 'huber'
    changed = parse_args([*options, '--resume', 'latest', '--set', 'training.epochs=3',
                          '--set', f'training.loss.value_kind={other}'])
    with pytest.raises(ValueError, match='incompatible trace training checkpoint'):
        train(changed, inputs, TrainingUI(manage_signals=False))
    assert checkpoint.read_bytes() == before


@pytest.mark.parametrize(('kind', 'legacy'), [('huber', True), ('mse', False)])
def test_independent_checkpoint_evaluation_uses_saved_value_loss_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, legacy: bool,
) -> None:
    from monitoring.terminal import TrainingUI
    from training.config import parse_args
    from training.data.dataset import TraceDataset
    from training.trainer import evaluate_checkpoint, train

    model, traces = _case()
    inputs = TraceDataset(traces, (0, 1, 2), (), model.vocabulary, 'loss-kind-evaluation-v1')
    options = [*_training_options(tmp_path), '--set', f'output.directory={tmp_path / "run"}',
               '--set', f'training.loss.value_kind={kind}', '--set', 'training.epochs=1']
    assert train(parse_args(options), inputs, TrainingUI(manage_signals=False)) == 0
    checkpoint = tmp_path / 'run/checkpoints/trace-latest.pt'
    if legacy:
        saved = torch.load(checkpoint, weights_only=True)
        del saved['signature']['value_loss_kind']
        torch.save(saved, checkpoint)
    before = checkpoint.read_bytes()
    observed: list[str] = []

    def run_games(args: argparse.Namespace, model: SceneTracePolicy, ui: TrainingUI,
                  **kwargs: object) -> dict[str, object]:
        observed.append(args.value_loss_kind)
        return dict(metrics=dict(games=0., victory=0., death=0., timeout=0., engine_error=0.),
                    suite='test', complete=True)

    monkeypatch.setattr('training.game_evaluation.prepare_engine', lambda args: 'test')
    monkeypatch.setattr('training.game_evaluation.run_games', run_games)
    other = 'mse' if kind == 'huber' else 'huber'
    current = parse_args([*options, '--evaluate', '--set', f'training.loss.value_kind={other}'])
    assert evaluate_checkpoint(current, inputs, TrainingUI(manage_signals=False)) == 0
    assert observed == [kind]
    assert current.value_loss_kind == kind
    assert checkpoint.read_bytes() == before

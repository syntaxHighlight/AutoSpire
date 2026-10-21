"""Joint updates preserve each task's denominator across streamed microbatches."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from encoding.tensors import Vocabulary
from game.action_structure import ActionStructure, DemonstrationPath
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep, array_trace_step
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
    batches = ([(forced, terminal)], [traces[2]], [traces[1]], [(forced,)])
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
    batches = tuple([tuple(array_trace_step(replace(step, terminal_outcome=None), model.vocabulary)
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
        'scene_loss', 'action_loss', 'scene_accuracy', 'action_accuracy', 'scene_brier', 'action_brier',
        'scene_probability_mean', 'action_probability_mean',
        'scene_probability_variance', 'action_probability_variance'}
    model.save_pretrained(tmp_path / 'model')
    restored = SceneTracePolicy.from_pretrained(tmp_path / 'model')
    assert evaluate(restored, traces) == report


def test_four_value_outputs_report_mean_and_population_variance_of_probabilities() -> None:
    model, traces = _case()
    # These probabilities have independently calculable mean .5 and variance .125.
    with torch.no_grad():
        model.value_head.output.weight.zero_()
        model.value_head.output.bias.copy_(torch.tensor([0.1, 0.2, 0.8, 0.9]).logit())
    report = evaluate(model, traces)
    for kind in ('scene', 'action'):
        metrics = report['value_metrics']
        assert metrics[f'{kind}_probability_mean'] == pytest.approx(0.5)
        assert metrics[f'{kind}_probability_variance'] == pytest.approx(0.125)
        assert metrics[f'{kind}_brier'] == pytest.approx(0.25)
        # Short victory and long defeat retain equal trajectory weight.
        assert metrics[f'{kind}_accuracy'] == pytest.approx(0.5)


def test_joint_update_trains_each_of_the_four_value_output_rows() -> None:
    model, traces = _case()
    before = model.value_head.output.weight.detach().clone()
    biases = model.value_head.output.bias.detach().clone()
    result = update(model, [torch.optim.SGD(model.parameters(), lr=0.01)], [[traces[0]]])
    assert result['value_count'] == 1 and result['value_position_count'] == 2
    assert model.value_head.output.weight.shape[0] == 4
    assert (model.value_head.output.weight.detach() - before).abs().sum(1).gt(0).all()
    assert (model.value_head.output.bias.detach() - biases).abs().gt(0).all()


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
def test_joint_training_checkpoint_resumes_both_tasks(tmp_path: Path, precision: str) -> None:
    from monitoring.terminal import TrainingUI
    from training.config import parse_args
    from training.data.dataset import TraceDataset
    from training.trainer import train

    model, traces = _case()
    inputs = TraceDataset(traces, (0, 2), (1,), model.vocabulary, 'joint-training-v1')
    options = ['--dataset', str(tmp_path / 'data'), '--catalog', '', '--device', 'cpu',
               '--dimension', '8', '--heads', '2', '--trace-heads', '2', '--scene-layers', '1',
               '--trace-layers', '1', '--summary-tokens', '2', '--threads', '1',
               '--optimizer', 'adamw', '--batch-size', '2', '--no-eval-enabled',
               '--no-tensorboard', '--no-trackio', '--precision', precision]

    def run(directory: Path, epochs: int, *, resume: bool = False) -> dict[str, object]:
        args = parse_args([*options, '--output', str(directory), '--epochs', str(epochs),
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
    assert resumed['signature']['compile_query_head'] is False
    changed = parse_args([*options, '--output', str(tmp_path / 'resumed'), '--epochs', '2',
                          '--resume', 'latest', '--compile-query-head'])
    with pytest.raises(ValueError, match='incompatible trace training checkpoint'):
        train(changed, inputs, TrainingUI(manage_signals=False))
    for directory in ('whole', 'resumed'):
        report = json.loads((tmp_path / directory / 'bootstrap-metrics.json').read_text())
        assert report['validation_runs'] == 1
        assert report['precision'] == precision
        assert report['compile_query_head'] is False
        for epoch in report['epochs']:
            assert epoch['effective_actions'] == 3
            assert epoch['value_count'] == 1
            assert epoch['value_position_count'] == 2
            assert epoch['action_loss'] > 0 and epoch['value_loss'] > 0
            assert epoch['validation']['value_count'] == 1
            assert epoch['validation']['value_position_count'] == 6
    restored = SceneTracePolicy.from_pretrained(tmp_path / 'resumed/model')
    assert all(parameter.dtype == torch.float32 for parameter in restored.parameters())
    config = json.loads((tmp_path / 'resumed/model/config.json').read_text())
    assert 'precision' not in config
    expected = SceneTracePolicy.from_pretrained(tmp_path / 'whole/model')
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, expected.state_dict()[name], rtol=0, atol=0)




@pytest.mark.parametrize('has_label', [False, True])
def test_epoch_validation_summary_reports_four_output_disagreement_only_with_labels(
    tmp_path: Path, has_label: bool,
) -> None:
    from collections.abc import Mapping

    from monitoring.terminal import TrainingUI
    from training.config import parse_args
    from training.data.dataset import TraceDataset
    from training.trainer import train

    model, traces = _case()
    validation_index = 1 if has_label else 2
    inputs = TraceDataset(traces, (0,), (validation_index,), model.vocabulary, 'value-summary-v1')
    args = parse_args(['--dataset', str(tmp_path / 'data'), '--output', str(tmp_path / 'run'),
                       '--catalog', '', '--device', 'cpu', '--dimension', '8', '--heads', '2',
                       '--trace-heads', '2', '--scene-layers', '1', '--trace-layers', '1',
                       '--summary-tokens', '2', '--threads', '1', '--epochs', '1',
                       '--optimizer', 'adamw', '--no-eval-enabled', '--no-tensorboard', '--no-trackio'])

    class RecordingUI(TrainingUI):
        def __init__(self) -> None:
            super().__init__(manage_signals=False)
            self.summaries: list[dict[str, object]] = []

        def summary(self, values: Mapping[str, object]) -> None:
            self.summaries.append(dict(values))
            super().summary(values)

    ui = RecordingUI()
    assert train(args, inputs, ui) == 0
    summary = next(row for row in ui.summaries if '验证动作 CE' in row)
    if has_label:
        assert '验证价值 BCE' in summary
        assert 'Scene 胜率均值' in summary and 'Action 胜率均值' in summary
        assert 'Scene 四输出分歧（方差）' in summary and 'Action 四输出分歧（方差）' in summary
    else:
        assert summary['验证价值'] == '无价值标签'
        assert '验证价值 BCE' not in summary
        assert 'Scene 胜率均值' not in summary and 'Action 胜率均值' not in summary

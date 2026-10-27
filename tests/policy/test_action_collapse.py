"""Collapse diagnostics preserve the teacher-forced training computation."""

from collections.abc import Callable
from copy import deepcopy

import pytest
import torch
from torch import Tensor

from encoding.tensors import Vocabulary
from policy.action_diagnostics import action_head_collapse_counts, action_head_collapse_metrics
from policy.complete_action import ActionRole
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep
from tests.policy.test_complete_actions import ordinary_target_step
from tests.policy.test_crystal_policy import crystal_step, model_for
from tests.training.test_value_training import _case
from training.trainer import update


def _model(step: TraceStep) -> SceneTracePolicy:
    torch.set_num_threads(1)
    return SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([step.observation]), dimension=8, heads=2,
        scene_layers=1, trace_layers=1, trace_heads=2, summary_tokens=2))


def test_uniform_logits_use_legal_width_and_per_row_chance() -> None:
    rows: list[Tensor | Callable[[], Tensor]] = [
        torch.zeros(2, requires_grad=True), torch.zeros(3, requires_grad=True),
        torch.zeros(5), torch.zeros(1), torch.zeros(4),
    ]
    roles: tuple[ActionRole, ...] = ('source', 'source', 'target', 'source', 'selected')
    counts = action_head_collapse_counts(rows, roles, torch.tensor([0, 2, 0, 0, 0]))
    metrics = action_head_collapse_metrics(counts)
    assert not counts.requires_grad and counts.grad_fn is None
    assert metrics['collapse/source/count'] == 2
    assert metrics['collapse/target/count'] == 1
    for role in ('source', 'target'):
        assert metrics[f'collapse/{role}/near_flat_fraction'] == 1
        assert metrics[f'collapse/{role}/first_argmax_fraction'] == 1
        assert metrics[f'collapse/{role}/normalized_entropy'] == pytest.approx(1)
        assert metrics[f'collapse/{role}/nonfinite_count'] == 0
    assert metrics['collapse/source/accuracy_above_chance'] == pytest.approx((0.5 - 1/3)/2)
    assert metrics['collapse/target/accuracy_above_chance'] == pytest.approx(0.8)


def test_confident_logits_and_update_sums_weight_choices() -> None:
    first = action_head_collapse_counts([torch.tensor([0., 30.])], ('source',), torch.tensor([1]))
    second = action_head_collapse_counts(
        [torch.zeros(3), torch.zeros(3), torch.zeros(3)],
        ('source', 'source', 'source'), torch.tensor([1, 1, 1]))
    metrics = action_head_collapse_metrics(first + second)
    assert metrics['collapse/source/count'] == 4
    assert metrics['collapse/source/near_flat_fraction'] == 0.75
    assert metrics['collapse/source/first_argmax_fraction'] == 0.75
    assert metrics['collapse/source/normalized_entropy'] == pytest.approx(0.75)
    assert metrics['collapse/source/accuracy_above_chance'] == pytest.approx(-0.125)
    assert metrics['collapse/target/count'] == 0
    assert len([key for key in metrics if key.startswith('collapse/target/')]) == 1


def test_near_flat_tolerance_is_absolute_and_padding_does_not_count() -> None:
    rows = [torch.tensor([0., 0.000005]), torch.tensor([0., 0.00002]), torch.zeros(3)]
    metrics = action_head_collapse_metrics(action_head_collapse_counts(
        rows, ('source', 'source', 'source'), torch.tensor([0, 0, 0])))
    assert metrics['collapse/source/near_flat_fraction'] == pytest.approx(2/3)


def test_nonfinite_legal_logits_are_visible_and_do_not_poison_ratios() -> None:
    rows = [torch.zeros(3), torch.tensor([0., float('nan')]),
            torch.tensor([float('inf'), 0.]), torch.tensor([0., -float('inf')])]
    counts = action_head_collapse_counts(rows, ('target',) * 4, torch.tensor([0, 0, 0, 0]))
    assert torch.isfinite(counts).all()
    metrics = action_head_collapse_metrics(counts)
    assert metrics['collapse/target/count'] == 4
    assert metrics['collapse/target/nonfinite_count'] == 3
    assert metrics['collapse/target/normalized_entropy'] == pytest.approx(1)
    assert metrics['collapse/target/near_flat_fraction'] == 1
    invalid = action_head_collapse_metrics(action_head_collapse_counts(
        rows[1:], ('target',) * 3, torch.tensor([0, 0, 0])))
    assert invalid == {'collapse/source/count': 0, 'collapse/target/count': 3,
                       'collapse/target/nonfinite_count': 3}


def test_lazy_specialized_scores_are_not_materialized() -> None:
    def forbidden() -> Tensor:
        raise AssertionError('diagnostics performed another forward')

    assert action_head_collapse_metrics(action_head_collapse_counts(
        [forbidden], ('source',), torch.tensor([0]))) == {
            'collapse/source/count': 0, 'collapse/target/count': 0}
    step = crystal_step()
    model = model_for(step)
    result = model.supervise(model.encode([[step]]))
    assert callable(result.score_rows[-1])
    assert result.action_head_collapse_counts.sum() == 0
    assert 'scores' not in result.__dict__


def test_semantic_roles_exclude_operation_and_multiselect() -> None:
    model, traces = _case()
    step = traces[2][0]
    result = model.supervise(model.encode([[step]]))
    assert 'selected' in result.choice_roles
    assert result.action_head_collapse_counts.sum() == 0
    ordinary, _, _, _, _ = ordinary_target_step()
    model = _model(ordinary)
    result = model.supervise(model.encode([[ordinary, ordinary]]))
    assert result.choice_roles == ('operation', 'source', 'target') * 2
    assert result.action_head_collapse_counts[:, 0].tolist() == [2, 2]


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
def test_sampling_preserves_loss_rng_gradients_and_weights(precision: str) -> None:
    step, _, _, _, _ = ordinary_target_step()
    model = _model(step)
    reference = deepcopy(model)
    before_rng = torch.get_rng_state().clone()
    expected = update(reference, [torch.optim.SGD(reference.parameters(), lr=0.01)],
                      [[(step,)], [(step, step)]], precision=precision)
    expected_rng = torch.get_rng_state().clone()
    torch.set_rng_state(before_rng)
    actual = update(model, [torch.optim.SGD(model.parameters(), lr=0.01)],
                    [[(step,)], [(step, step)]], precision=precision, track_collapse=True)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert actual['collapse/source/count'] == actual['collapse/target/count'] == 3
    assert {key: value for key, value in actual.items()
            if not key.startswith('collapse/')} == expected
    for parameter, other in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(parameter, other, rtol=0, atol=0)
        assert (parameter.grad is None) == (other.grad is None)
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, other.grad, rtol=0, atol=0)

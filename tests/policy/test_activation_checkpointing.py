"""Activation recomputation preserves public policy training and inference."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torch import Tensor

from encoding.tensors import Vocabulary
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep
from tests.policy.test_complete_actions import ordinary_target_step
from tests.policy.test_policy_session import _step


def _example() -> tuple[SceneTracePolicy, list[list[TraceStep]]]:
    torch.manual_seed(371)
    torch.set_num_threads(2)
    step, terminal = _step('card-selection'), _step('terminal')
    # Different sizes in the same bucket exercise padded object reads as well
    # as typed Scene relations and differently padded causal histories.
    card = next(entity for entity in step.observation.entities if entity.entity_type == 'card')
    larger = replace(step, observation=replace(step.observation, entities=(
        *step.observation.entities, replace(card, ref='checkpoint-extra-card'))))
    assert step.space.selection is not None
    candidates = tuple(step.space.selection.candidates)
    step = replace(step, action=('select_cards', candidates[0], 'finish'))
    larger = replace(larger, action=('select_cards', candidates[1], 'finish'))
    ordinary, _, _, _, _ = ordinary_target_step()
    trajectories = [[step, larger, ordinary, terminal], [larger, ordinary, terminal]]
    policy = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([step.observation, larger.observation, ordinary.observation]),
        dimension=16, heads=2, summary_tokens=2, trace_heads=2,
        scene_layers=2, scene_loops=2, trace_layers=2, trace_loops=2,
    ))
    return policy, trajectories


def _saved_objective(model: SceneTracePolicy, trajectories: list[list[TraceStep]]
                     ) -> tuple[Tensor, Tensor, int]:
    elements = 0

    def pack(tensor: Tensor) -> Tensor:
        nonlocal elements
        elements += tensor.numel()
        return tensor

    def unpack(tensor: Tensor) -> Tensor:
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        result = model.supervise(model.encode(trajectories))
        loss = result.loss + result.value_loss
    return result.scores.logits, loss, elements


@pytest.mark.parametrize('component', ['scene', 'trace', 'head', 'both'])
def test_checkpointed_policy_reduces_saved_tensors_and_preserves_all_training_gradients(
    component: str,
) -> None:
    original, trajectories = _example()
    recomputed = deepcopy(original)
    if component == 'both':
        recomputed.set_activation_checkpointing(True)
    recomputed.activation_checkpointing = component in {'head', 'both'}
    recomputed.scene.activation_checkpointing = component in {'scene', 'both'}
    recomputed.trace.activation_checkpointing = component in {'trace', 'both'}
    expected_scores, expected_loss, expected_saved = _saved_objective(original, trajectories)
    scores, loss, saved = _saved_objective(recomputed, trajectories)
    torch.testing.assert_close(scores, expected_scores, rtol=0, atol=0)
    torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
    assert saved < expected_saved
    expected = torch.autograd.grad(expected_loss, tuple(original.parameters()), allow_unused=True)
    actual = torch.autograd.grad(loss, tuple(recomputed.parameters()), allow_unused=True)
    for (name, _), left, right in zip(original.named_parameters(), expected, actual, strict=True):
        assert (left is None) == (right is None), name
        if left is not None and right is not None:
            torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-5,
                                       msg=lambda message: f'{name}: {message}')


def test_checkpoint_runtime_flags_leave_eval_cache_and_weights_unchanged() -> None:
    original, trajectories = _example()
    assert not original.scene.activation_checkpointing
    assert not original.trace.activation_checkpointing
    recomputed = deepcopy(original)
    recomputed.set_activation_checkpointing(True)
    assert original.state_dict().keys() == recomputed.state_dict().keys()
    original.eval()
    recomputed.eval()
    with torch.no_grad():
        expected = original.supervise(original.encode(trajectories))
        actual = recomputed.supervise(recomputed.encode(trajectories))
        torch.testing.assert_close(actual.scores.logits, expected.scores.logits, rtol=0, atol=0)
        for index in range(len(trajectories)):
            expected_actions = original.act_trajectory(original.encode(trajectories), index)
            assert recomputed.act_trajectory(recomputed.encode(trajectories), index) == expected_actions

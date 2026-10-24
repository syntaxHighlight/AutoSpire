"""Batch accuracy reuses supervised choices without decoding another action."""

import copy
from dataclasses import replace

import pytest
import torch

from game.actions import ActionSpace, CardSelection
from policy.scene_trace import SceneTracePolicy
from tests.policy.test_complete_actions import ordinary_target_step
from tests.policy.test_scene_trace import example, policy


def zero_parameters(model: SceneTracePolicy) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()


@pytest.mark.parametrize('device', ['cpu', 'mps'])
def test_teacher_forced_counts_separate_choices_actions_and_trajectories(device: str) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    original, _, _, _, _ = ordinary_target_step()
    sources = original.space.options(('play_card',))
    targets = original.space.options(('play_card', sources[0]))
    right = replace(original, action=('play_card', sources[0], targets[0]))
    partial = replace(original, action=('play_card', sources[0], targets[1]))
    wrong = replace(original, action=('play_card', sources[1], targets[1]))
    forced_space = ActionSpace('forced', {('end_turn',): {
        'cmd': 'action', 'action': 'end_turn', 'args': {}}})
    forced = replace(original, space=forced_space, action=('end_turn',))
    model = policy(original).to(device)
    zero_parameters(model)

    result = model.supervise(model.encode([[right, partial], [wrong, forced]]))

    # Uniform logits choose the first legal option. Operation tokens are forced;
    # the partial action gets its source right but its target wrong.
    assert result.teacher_forced_accuracy_counts.tolist() == [3, 6, 1, 3]
    assert result.teacher_forced_accuracy_counts.dtype == torch.long
    assert result.teacher_forced_accuracy_counts.device == result.choice_correct.device
    assert not result.teacher_forced_accuracy_counts.requires_grad
    assert 'scores' not in result.__dict__


def test_multiselect_counts_only_choices_and_preserves_demonstrated_order() -> None:
    original = example()
    assert original.space.selection is not None
    candidates = dict(sorted(original.space.selection.candidates.items())[:2])
    refs = tuple(candidates)
    space = ActionSpace('required', {}, CardSelection(candidates, 2, 2))
    forward = replace(original, space=space, action=('select_cards', *refs, 'finish'))
    reverse = replace(original, space=space,
                      action=('select_cards', *reversed(refs), 'finish'))
    model = policy(original)
    zero_parameters(model)

    result = model.supervise(model.encode([[forward], [reverse]]))

    # The first object is a choice; the remaining object and finish are forced.
    # Reversed selection order remains a different supervised action.
    assert result.teacher_forced_accuracy_counts.tolist() == [1, 2, 1, 2]


def test_fully_forced_actions_do_not_inflate_batch_accuracy() -> None:
    original = example()
    space = ActionSpace('forced', {('end_turn',): {
        'cmd': 'action', 'action': 'end_turn', 'args': {}}})
    step = replace(original, space=space, action=('end_turn',))
    model = policy(step)

    result = model.supervise(model.encode([[step, step], [step]]))

    assert result.teacher_forced_accuracy_counts.tolist() == [0, 0, 0, 0]


def test_reading_batch_accuracy_preserves_rng_gradients_and_parameter_update() -> None:
    step, _, _, _, _ = ordinary_target_step()
    model = policy(step)
    reference = copy.deepcopy(model)
    result = model.supervise(model.encode([[step, step]]))
    expected = reference.supervise(reference.encode([[step, step]]))
    rng = torch.random.get_rng_state().clone()

    counts = result.teacher_forced_accuracy_counts

    assert counts is result.teacher_forced_accuracy_counts
    assert torch.equal(rng, torch.random.get_rng_state())
    assert 'scores' not in result.__dict__
    torch.testing.assert_close(result.loss, expected.loss, atol=0, rtol=0)
    result.loss.backward()
    expected.loss.backward()
    torch.optim.SGD(model.parameters(), lr=0.01).step()
    torch.optim.SGD(reference.parameters(), lr=0.01).step()
    for (name, actual), (_, other) in zip(model.named_parameters(),
                                         reference.named_parameters(), strict=True):
        assert (actual.grad is None) == (other.grad is None), name
        if actual.grad is not None:
            torch.testing.assert_close(actual.grad, other.grad, atol=0, rtol=0)
        torch.testing.assert_close(actual, other, atol=0, rtol=0)

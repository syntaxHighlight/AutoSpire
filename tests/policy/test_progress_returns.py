"""Observed progress, real terminal evidence and detached complete-action weights."""

from dataclasses import replace

import pytest
import torch

from encoding.tensors import Vocabulary
from game.observation import Number, Observation
from game.wire import Availability
from policy.returns import trajectory_returns
from policy.scene_trace import TraceStep, array_trace_step
from tests.policy.test_complete_action_distribution import selection
from tests.policy.test_complete_action_value import terminal


def _at(step: TraceStep, *, act: int = 1, floor: int = 1,
        phase: str = 'combat_play', room: str = 'Monster') -> TraceStep:
    entities = tuple(replace(entity, categories={**entity.categories, 'phase': phase,
                                                'room_type': room},
                             numbers={**entity.numbers, 'act': Number(act), 'floor': Number(floor)})
                     if entity.entity_type == 'context' else entity
                     for entity in step.observation.entities)
    return replace(step, observation=replace(step.observation, entities=entities))


def test_returns_count_observed_floor_and_boss_once_and_subtract_existing_progress() -> None:
    _, step = selection()
    rows = (_at(step, floor=15, room='Boss'),
            _at(step, floor=15, room='Boss', phase='reward_screen'),
            _at(step, act=2, floor=1),
            _at(terminal(True), act=2, floor=1, phase='game_over'))
    vocabulary = Vocabulary.from_observations(row.observation for row in rows)
    assert trajectory_returns(rows, vocabulary) == pytest.approx((1.11, 1.01, 1.0))
    array_rows = (_at(step, floor=1, phase='card_select'),
                  _at(step, floor=2, phase='card_select'),
                  _at(terminal(True), floor=2, phase='game_over'))
    array_vocabulary = Vocabulary.from_observations(row.observation for row in array_rows)
    arrays = tuple(array_trace_step(row, array_vocabulary) for row in array_rows)
    assert trajectory_returns(arrays, array_vocabulary) == pytest.approx((1.01, 1.0))


def test_death_in_boss_fight_never_counts_boss_defeat() -> None:
    _, step = selection()
    rows = (_at(step, floor=15, room='Boss'),
            _at(terminal(False), floor=15, room='Boss', phase='game_over'))
    vocabulary = Vocabulary.from_observations(row.observation for row in rows)
    assert trajectory_returns(rows, vocabulary) == (0.0,)


def test_missing_progress_and_unfinished_suffix_have_no_fabricated_return() -> None:
    _, step = selection()
    win = terminal(True)
    missing = replace(step, observation=Observation(
        step.observation.game_build, step.observation.protocol,
        tuple(entity for entity in step.observation.entities if entity.entity_type != 'context'),
        step.observation.relations))
    vocabulary = Vocabulary.from_observations((step.observation, win.observation))
    assert trajectory_returns((step,), vocabulary) is None
    assert trajectory_returns((missing, win), vocabulary) is None
    # A chapter gap cannot establish how many floors were traversed.
    assert trajectory_returns((step, _at(win, act=3, phase='game_over')), vocabulary) is None


def test_action_weights_apply_once_per_complete_action_and_are_detached() -> None:
    model, step = selection()
    with torch.no_grad():
        model.value_head.output.weight.zero_()
        model.value_head.output.bias.zero_()
    rows = ((step, terminal(True)), (step, step, terminal(False)), (step,))
    memory = model.encode(rows)
    plain = model.supervise(memory)
    weighted = model.supervise(memory, advantage_strength=1, advantage_temperature=1)
    factor = torch.exp(torch.tensor(1.0))
    expected = plain.unweighted_loss_sum.new_zeros(())
    for probability, choice in zip(plain.choice_log_probs, plain.choices, strict=True):
        expected = expected - probability * (factor if choice[0] == 0 else 1)
    torch.testing.assert_close(weighted.loss_sum, expected)
    torch.testing.assert_close(weighted.action_weight_sum, factor + 3)
    assert not weighted.action_weight_sum.requires_grad
    gradients = torch.autograd.grad(weighted.loss, tuple(model.value_head.parameters()),
                                    allow_unused=True, retain_graph=True)
    assert all(gradient is None for gradient in gradients)
    assert plain.value_count == 2 and plain.action_count == 4
    torch.testing.assert_close(plain.loss_sum, plain.unweighted_loss_sum)


@pytest.mark.parametrize('kwargs', [dict(advantage_strength=1.1),
                                   dict(advantage_temperature=0),
                                   dict(advantage_min_weight=0),
                                   dict(advantage_max_weight=float('inf'))])
def test_advantage_settings_fail_at_supervision_boundary(kwargs: dict[str, float]) -> None:
    model, step = selection()
    with pytest.raises(ValueError, match='advantage'):
        model.supervise(model.encode([[step]]), **kwargs)


def test_transition_diagnostics_align_rewards_values_and_real_terminal() -> None:
    from policy.scene_trace import SceneTraceConfig, SceneTracePolicy

    _, step = selection()
    rows = [_at(step, floor=1, phase='card_select'),
            _at(step, floor=2, phase='card_select'),
            _at(terminal(True), floor=2, phase='game_over')]
    vocabulary = Vocabulary.from_observations(row.observation for row in rows)
    model = SceneTracePolicy(SceneTraceConfig(
        vocabulary, dimension=16, heads=2, trace_heads=2,
        scene_layers=1, trace_layers=1, scene_loops=1, trace_loops=1)).eval()
    with torch.no_grad():
        model.value_head.output.weight.zero_()
        model.value_head.output.bias.fill_(0.5)
        full = model.predict_transitions(model.encode([rows]))[0]
        partial = model.predict_transitions(model.encode([rows[:2]]))[0]
    assert len(full) == len(partial) == 2
    assert [transition.reward for transition in full] == pytest.approx([0.01, 1.0])
    assert full[0].value.item() == full[0].next_value.item() == 0.5
    assert full[0].td_error().item() == pytest.approx(0.01)
    assert full[1].terminated and not full[1].truncated
    assert full[1].next_value.item() == 0
    assert full[1].td_error().item() == pytest.approx(0.5)
    assert partial[0].reward == pytest.approx(0.01)
    assert not partial[1].terminated and partial[1].truncated
    assert partial[1].reward is partial[1].next_value is partial[1].td_error() is None


@pytest.mark.parametrize('damage', ['missing-terminal-context', 'missing-floor', 'act-gap',
                                    'floor-regression'])
def test_transition_rewards_preserve_known_prefix_before_unreliable_future(damage: str) -> None:
    from policy.scene_trace import SceneTraceConfig, SceneTracePolicy

    _, step = selection()
    prefix = [_at(step, floor=1, phase='card_select'),
              _at(step, floor=2, phase='card_select')]
    if damage == 'missing-terminal-context':
        final = _at(terminal(True), floor=2, phase='game_over')
        final = replace(final, observation=replace(final.observation, entities=tuple(
            entity for entity in final.observation.entities if entity.entity_type != 'context')))
        rows = [*prefix, final]
    else:
        future = _at(step, floor=3, phase='card_select')
        if damage == 'missing-floor':
            future = replace(future, observation=replace(future.observation, entities=tuple(
                replace(entity, numbers={**entity.numbers,
                                         'floor': Number(None, Availability.UNKNOWN)})
                if entity.entity_type == 'context' else entity
                for entity in future.observation.entities)))
        elif damage == 'act-gap':
            future = _at(future, act=3, floor=3, phase='card_select')
        else:
            future = _at(future, floor=1, phase='card_select')
        rows = [*prefix, future, _at(step, floor=4, phase='card_select'),
                _at(terminal(True), floor=4, phase='game_over')]
    vocabulary = Vocabulary.from_observations(row.observation for row in rows)
    model = SceneTracePolicy(SceneTraceConfig(
        vocabulary, dimension=16, heads=2, trace_heads=2,
        scene_layers=1, trace_layers=1, scene_loops=1, trace_loops=1)).eval()
    with torch.no_grad():
        before = model.predict_transitions(model.encode([prefix]))[0]
        memory = model.encode([rows])
        after = model.predict_transitions(memory)[0]
        supervision = model.supervise(memory)
    assert before[0].reward == pytest.approx(0.01)
    assert after[0].reward == pytest.approx(0.01)
    assert all(transition.reward is None for transition in after[1:])
    assert after[0].td_error() is not None
    assert all(transition.td_error() is None for transition in after[1:])
    assert trajectory_returns(rows, vocabulary) is None
    assert supervision.value_count == supervision.value_position_count == 0

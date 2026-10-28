"""Observed progress and unknown suffixes at the runtime-independent return seam."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import Number, Observation, ObservationAdapter
from game.wire import Availability, ProtocolError
from policy.returns import trajectory_returns, trajectory_rewards
from policy.trace_input import TraceStep, array_trace_step


def selection() -> TraceStep:
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/card-selection.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    return TraceStep(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))


def terminal(victory: bool) -> TraceStep:
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/terminal.json').read_text())['state']
    raw['victory'] = victory
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw)
    return TraceStep(observation, ActionSpace.from_response(raw), terminal_outcome=float(victory))

def _at(step: TraceStep, *, act: int = 1, floor: int = 1,
        phase: str = 'combat_play', room: str = 'Monster') -> TraceStep:
    entities = tuple(replace(entity, categories={**entity.categories, 'phase': phase,
                                                'room_type': room},
                             numbers={**entity.numbers, 'act': Number(act), 'floor': Number(floor)})
                     if entity.entity_type == 'context' else entity
                     for entity in step.observation.entities)
    return replace(step, observation=replace(step.observation, entities=entities))


def test_returns_count_observed_floor_and_boss_once_and_subtract_existing_progress() -> None:
    step = selection()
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
    step = selection()
    rows = (_at(step, floor=15, room='Boss'),
            _at(terminal(False), floor=15, room='Boss', phase='game_over'))
    vocabulary = Vocabulary.from_observations(row.observation for row in rows)
    assert trajectory_returns(rows, vocabulary) == (0.0,)


def test_missing_progress_and_unfinished_suffix_have_no_fabricated_return() -> None:
    step = selection()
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


@pytest.mark.parametrize('damage', ['missing-terminal-context', 'missing-floor', 'act-gap',
                                    'floor-regression'])
def test_transition_rewards_preserve_known_prefix_before_unreliable_future(damage: str) -> None:
    step = selection()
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
    assert trajectory_rewards(prefix, vocabulary) == pytest.approx((0.01, None))
    rewards = trajectory_rewards(rows, vocabulary)
    assert rewards[0] == pytest.approx(0.01)
    assert all(reward is None for reward in rewards[1:])
    assert trajectory_returns(rows, vocabulary) is None
    if damage == 'missing-terminal-context':
        with pytest.raises(ProtocolError, match='context'):
            array_trace_step(rows[-1], vocabulary)
        return
    arrays = tuple(array_trace_step(row, vocabulary) for row in rows)
    assert trajectory_rewards(arrays, vocabulary) == rewards
    assert trajectory_returns(arrays, vocabulary) is None

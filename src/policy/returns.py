"""Monte Carlo progress returns from retained public trajectory observations."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from encoding.arrays import ArrayNumber, ArraySceneInput
from encoding.tensors import LAYOUTS, Vocabulary
from game.observation import Observation
from game.wire import Availability
from policy.value import terminal_result

if TYPE_CHECKING:
    from policy.scene_trace import PolicyStep

FLOOR_REWARD = 0.01
BOSS_REWARD = 0.1
VICTORY_REWARD = 1.0


@dataclass(frozen=True)
class _Progress:
    act: int
    floor: int
    room: str
    phase: str


def _progress(observation: Observation | ArraySceneInput,
              vocabulary: Vocabulary) -> _Progress | None:
    if isinstance(observation, Observation):
        rows = [entity for entity in observation.entities if entity.entity_type == 'context']
        if len(rows) != 1:
            return None
        context = rows[0]
        numbers = [context.numbers.get(field) for field in ('act', 'floor')]
        if any(number is None or number.status != Availability.KNOWN
               or type(number.value) is not int for number in numbers):
            return None
        act, floor = numbers
        assert act is not None and floor is not None
        assert isinstance(act.value, int) and isinstance(floor.value, int)
        room, phase = context.categories.get('room_type'), context.categories.get('phase')
        if room is None or phase is None:
            return None
        result = _Progress(act.value, floor.value, room, phase)
    else:
        context_group = observation.groups.get('context')
        if context_group is None or len(context_group.locations) != 1:
            return None
        values = []
        for field in ('act', 'floor'):
            number = context_group.numbers.get(field)
            if not isinstance(number, ArrayNumber) or int(number.status[0]) != Availability.KNOWN:
                return None
            values.append(int(number.values[0]))
        categories = []
        for field in ('room_type', 'phase'):
            index = int(context_group.categories[0, LAYOUTS['context'].categories.index(field)])
            choices = vocabulary.categories.get(f'context:{field}', ())
            if not 0 <= index < len(choices):
                return None
            categories.append(choices[index])
        result = _Progress(values[0], values[1], categories[0], categories[1])
    return result if result.act >= 1 and result.floor >= 0 else None


def trajectory_returns(steps: Sequence['PolicyStep'], vocabulary: Vocabulary,
                       ) -> tuple[float, ...] | None:
    """Return one undiscounted future reward per nonterminal complete action.

    Only real victory/defeat evidence closes a return. Missing public progress
    masks the trajectory's return supervision, rather than pretending a missing
    floor or an interrupted suffix is zero. Floor progress uses observed per-act
    maxima, matching evaluation; unobserved automatic intermediate floors are
    not invented. Boss credit requires a visible live boss fight followed by a
    reward, a new location, or victory. Remaining returns subtract progress
    already present at each decision, so repeated decisions earn no new reward.
    """
    from policy.scene_trace import ArrayTraceStep

    if not steps or not steps[-1].space.terminal:
        return None
    observations = [step.array_scene if isinstance(step, ArrayTraceStep) else step.observation
                    for step in steps]
    outcome = terminal_result(observations[-1], vocabulary)
    if outcome is None:
        return None
    progress = [_progress(observation, vocabulary) for observation in observations]
    if any(row is None for row in progress):
        return None
    act_floors: dict[int, int] = {}
    defeated: set[tuple[int, int]] = set()
    boss_room: tuple[int, int] | None = None
    scores = []
    previous_act: int | None = None
    previous_floor: int | None = None
    for index, row in enumerate(progress):
        assert row is not None
        if previous_act is not None and (row.act < previous_act or row.act > previous_act + 1
                or (row.act == previous_act and previous_floor is not None
                    and row.floor < previous_floor)):
            return None
        previous_act, previous_floor = row.act, row.floor
        act_floors[row.act] = max(row.floor, act_floors.get(row.act, 0))
        position = row.act, row.floor
        victory = index == len(steps) - 1 and outcome == 1
        if boss_room is not None and (victory or (
                row.phase != 'game_over' and (position != boss_room or row.phase == 'reward_screen'))):
            defeated.add(boss_room)
            boss_room = None
        if row.room == 'Boss' and row.phase == 'combat_play':
            boss_room = position
        scores.append(FLOOR_REWARD * sum(act_floors.values()) + BOSS_REWARD * len(defeated))
    final = scores[-1] + VICTORY_REWARD * outcome
    return tuple(final - score for score, step in zip(scores, steps, strict=True)
                 if not step.space.terminal)

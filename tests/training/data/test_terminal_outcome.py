"""Real terminal evidence survives native and array cache workflows."""

import json
from pathlib import Path

import pytest

from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.trace_input import TraceStep, array_trace_step
from training.batching import trajectory_length
from training.data.binary_cache import decode_binary_trajectory, encode_binary_trajectory


@pytest.mark.parametrize('victory', [False, True])
def test_cached_terminal_recovers_real_outcome_without_replay(victory: bool) -> None:
    raw = json.loads((Path(__file__).parents[2] / 'fixtures/protocol/terminal.json').read_text())['state']
    raw['victory'] = victory
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw)
    step = TraceStep(observation, ActionSpace.from_response(raw))
    vocabulary = Vocabulary.from_observations([observation])
    arrays = (array_trace_step(step, vocabulary),)
    restored = decode_binary_trajectory(encode_binary_trajectory(arrays, (4,), vocabulary))
    assert restored[0].terminal_outcome == float(victory)
    assert trajectory_length(restored) == 0

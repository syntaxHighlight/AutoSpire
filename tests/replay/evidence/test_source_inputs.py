"""Recorder syntax does not confuse engine effects with human inputs."""

from dataclasses import FrozenInstanceError

import pytest

from autospire.replay.evidence.source_inputs import (
    SourceInput,
    classify_source,
    source_parameters,
)


@pytest.mark.parametrize('row,role,kind', [
    ({'t': 'play'}, 'input', 'manual_play'),
    ({'t': 'play', 'auto': True}, 'effect', 'automatic_play'),
    ({'t': 'play', 'play_index': 1}, 'effect', 'automatic_play'),
    ({'t': 'pick', 'selector': 'human'}, 'input', 'selection'),
    ({'t': 'pick', 'selector': 'automatic'}, 'effect', 'pick'),
    ({'t': 'decision', 'decision_type': 'event'}, 'offer', 'decision'),
    ({'t': 'decision', 'decision_type': 'deck_select_upgrade'}, 'offer', 'decision'),
    ({'t': 'outcome', 'decision_type': 'event', 'outcome': 'chosen'}, 'choice_result', 'event'),
    ({'t': 'outcome', 'decision_type': 'map_node', 'outcome': 'chosen'}, 'choice_result', 'map'),
    ({'t': 'outcome', 'decision_type': 'card_reward', 'outcome': 'skip'}, 'choice_result', 'reward_skip'),
    ({'t': 'outcome', 'decision_type': 'deck_select_upgrade', 'outcome': 'chosen'}, 'effect', 'outcome'),
    ({'t': 'end_turn', 'side': 'player'}, 'input', 'end_turn'),
    ({'t': 'end_turn', 'side': 'enemy'}, 'effect', 'end_turn'),
    ({'t': 'potion_start'}, 'input', 'potion'),
    ({'t': 'potion_used'}, 'effect', 'potion'),
    ({'t': 'potion_dropped'}, 'choice_result', 'potion_discard'),
    ({'t': 'buy'}, 'choice_result', 'buy'),
    ({'t': 'rest'}, 'choice_result', 'rest'),
    ({'t': 'resolve', 'reward_kind': 'GoldReward'}, 'choice_result', 'reward'),
    ({'t': 'resolve', 'reward_kind': 'CardReward'}, 'effect', 'resolve'),
    ({'t': 'acquire', 'source': 'reward'}, 'choice_result', 'card_reward'),
    ({'t': 'acquire', 'source': 'granted'}, 'effect', 'acquire'),
    ({'t': 'room'}, 'control', 'room'),
    ({'t': 'resume'}, 'control', 'resume'),
    ({'t': 'hit'}, 'effect', 'hit'),
])
def test_source_classification_preserves_original_type_and_position(row, role, kind):
    row['s'] = 17
    observed = dict(row)
    record = classify_source(row, 3)
    assert (record.role, record.kind) == (role, kind)
    assert (record.source_index, record.source_sequence, record.original_type) == (3, 17, row['t'])
    assert row == observed


def test_reward_context_is_explicit_for_acquisitions():
    row = {'t': 'acquire', 'source': 'granted'}
    assert classify_source(row, 0, card_reward=True).kind == 'card_reward'
    assert classify_source(row, 0, special_card_reward=True).kind == 'special_card'


def test_source_identity_and_parameters_are_immutable():
    params = {'cards': [{'c': 1, 'id': 'STRIKE'}]}
    source = SourceInput('selection', 0, 5, 0, 0, parameters_json=source_parameters(params))
    params['cards'][0]['c'] = 2
    copy = source.parameters
    copy['cards'][0]['c'] = 3
    assert source.parameters['cards'][0]['c'] == 1
    with pytest.raises(FrozenInstanceError):
        source.operation = 'other'


@pytest.mark.parametrize('params', [
    {'ref': 'native'}, {'cards': [{'card_ref': 'native'}]}, {'tokens': ['select_cards', 'native']},
])
def test_source_parameters_do_not_accept_native_refs_or_submitted_tokens(params):
    with pytest.raises(ValueError, match='native reference'):
        source_parameters(params)

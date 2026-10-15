"""Missing turn input needs terminal source evidence and an available native cause."""
from copy import deepcopy

import pytest

from autospire.replay_next.compilation.combat import terminal_turn_end_reason


def case():
    logs = [dict(t='combat_start'), dict(t='turn', side='player', round=3),
            dict(t='play', auto=False), dict(t='orb_passive', id='LIGHTNING_ORB'),
            dict(t='intent', id='REVIVE_MOVE'), dict(t='death', killed_by='LIGHTNING_ORB'),
            dict(t='combat_end', result='victory')]
    frame = dict(decision='combat_play', round=3, autospire=dict(
        orbs=[dict(kind='ORB.LIGHTNING_ORB')], effects=[], relics=[], cards=[]))
    return logs, frame


def test_terminal_orb_evidence_allows_interleaved_effects():
    logs, frame = case()
    assert terminal_turn_end_reason(logs, len(logs)-1, frame) == 'orb_passive:LIGHTNING_ORB'


def test_terminal_evidence_before_a_later_explicit_input_is_not_reused():
    logs, frame = case()
    logs.insert(-1, dict(t='play', auto=False))
    assert terminal_turn_end_reason(logs, len(logs)-1, frame) is None


def test_prevented_death_is_not_terminal_evidence():
    logs, frame = case()
    logs[-2]['removal_prevented'] = True
    assert terminal_turn_end_reason(logs, len(logs)-1, frame) is None


@pytest.mark.parametrize('mutation', ['explicit_end', 'gap', 'reload', 'room', 'loss', 'provider', 'round', 'already_finished', 'no_death'])
def test_no_unconditional_turn_end_on_missing_reward(mutation):
    logs, frame = case()
    if mutation in {'gap', 'reload', 'room', 'explicit_end'}:
        logs.insert(-1, {'t': {'gap': 'gap', 'reload': 'remap', 'room': 'room', 'explicit_end': 'end_turn'}[mutation], 'side': 'player'})
    elif mutation == 'loss':
        logs[-1]['result'] = 'loss'
    elif mutation == 'provider':
        frame['autospire']['orbs'] = []
    elif mutation == 'round':
        frame['round'] = 4
    elif mutation == 'already_finished':
        frame['decision'] = 'reward_screen'
    elif mutation == 'no_death':
        logs.pop(-2)
    assert terminal_turn_end_reason(logs, len(logs)-1, frame) is None


@pytest.mark.parametrize('cause', ['THE_BOMB_POWER', 'HAILSTORM_POWER', 'STONE_CALENDAR', 'SCREAMING_FLAGON'])
def test_named_terminal_effect_requires_native_provider(cause):
    logs, frame = case()
    logs[3:6] = [dict(t='hit'), dict(t='death', killed_by=cause)]
    category = 'effects' if cause.endswith('_POWER') else 'relics'
    frame['autospire'][category] = [dict(kind=('POWER.' if category=='effects' else 'RELIC.')+cause, owner='player', amount=1)]
    assert terminal_turn_end_reason(logs, len(logs)-1, frame) == cause
    frame['autospire'][category] = []
    assert terminal_turn_end_reason(logs, len(logs)-1, frame) is None


def test_autoplay_is_not_enough_without_turn_end_cause():
    logs, frame = case()
    logs[3:6] = [dict(t='play', auto=True, id='STRIKE_IRONCLAD'), dict(t='death', killed_by='ATTACK_COMMAND')]
    assert terminal_turn_end_reason(logs, len(logs)-1, frame) is None
    frame['autospire']['effects'] = [dict(kind='POWER.STAMPEDE_POWER', owner='player', amount=1)]
    # Havoc can generate the same source tail while Stampede is merely present.
    assert terminal_turn_end_reason(logs, len(logs)-1, frame) is None
    repeated = deepcopy(logs)
    repeated[3]['play_index'] = 1
    assert terminal_turn_end_reason(repeated, len(repeated)-1, frame) is None


@pytest.mark.parametrize('provider', ['plating', 'ethereal', 'howl'])
def test_indirect_turn_end_causes_need_both_halves_of_evidence(provider):
    logs, frame = case()
    x = frame['autospire']
    if provider == 'plating':
        logs[3:6] = [dict(t='block', src='player', reason='gained', n=2), dict(t='death', killed_by='JUGGERNAUT_POWER')]
        x['effects'] = [dict(kind='POWER.'+name, owner='player', amount=2)
                        for name in ['PLATING_POWER', 'JUGGERNAUT_POWER']]
    elif provider == 'ethereal':
        logs[3:6] = [dict(t='exhaust', ethereal=True), dict(t='death', killed_by='CHARONS_ASHES')]
        x['relics'] = [dict(kind='RELIC.CHARONS_ASHES')]
    else:
        logs[3:6] = [dict(t='play', auto=True, id='HOWL_FROM_BEYOND'), dict(t='death', killed_by='ATTACK_COMMAND')]
        x['cards'] = [dict(kind='CARD.HOWL_FROM_BEYOND', zone='exhaust')]
    assert terminal_turn_end_reason(logs, len(logs)-1, frame) is not None
    logs.pop(3)
    assert terminal_turn_end_reason(logs, len(logs)-1, frame) is None

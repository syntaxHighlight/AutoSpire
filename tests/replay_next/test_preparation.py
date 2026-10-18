"""Source preparation resolves ownership, not game state or arbitrary fields."""

from copy import deepcopy

import pytest

from autospire.replay_next.alignment import SourceAlignment
from autospire.replay_next.preparation import Acquisition, ParentAction, SourcePreparation


def rows(*events):
    return [dict(act=1, floor=2, s=i, **event) for i, event in enumerate(events)]


def offer(decision, cid, name='A'):
    return dict(t='decision', decision_type='card_reward', decision_id=decision,
                options=[dict(instance_id=cid, option_id=name, option_index=0,
                              option_kind='card', selectable=True, up=0)])


def test_late_end_turn_can_own_multiple_selections_without_reordering_source():
    logs = rows(dict(t='play', auto=False), dict(t='pick', selector='human'),
                dict(t='play', auto=True), dict(t='pick', selector='human'),
                dict(t='generate'), dict(t='pick', selector='human'),
                dict(t='flush'), dict(t='end_turn', side='player'))
    original = deepcopy(logs)
    assert SourcePreparation(logs).selection_end_turns == {1: 7, 3: 7, 5: 7}
    assert logs == original


def test_event_reward_lookup_keeps_same_floor_prior_visits_and_excludes_future() -> None:
    logs = rows(offer(1, 10), dict(t='room'), dict(t='acquire', c=10, id='A', source='event'),
                offer(2, 10))
    logs[1]['floor'] = 3
    prepared = SourcePreparation(logs)
    assert prepared.reward_offer(2) == logs[0]
    assert prepared.reward_offer(2) == logs[0]


@pytest.mark.parametrize('barrier', ['header', 'gap', 'remap'])
def test_event_reward_lookup_cannot_cross_source_boundaries(barrier: str) -> None:
    logs = rows(offer(1, 10), dict(t=barrier),
                dict(t='acquire', c=10, id='A', source='event'))
    assert SourcePreparation(logs).reward_offer(2) is None


def test_event_reward_lookup_preserves_ambiguity_across_same_floor_visits() -> None:
    logs = rows(offer(1, 10), dict(t='room'), offer(2, 10), dict(t='room'),
                dict(t='acquire', c=10, id='A', source='event'))
    logs[1]['floor'] = logs[3]['floor'] = 3
    with pytest.raises(ValueError, match='ambiguous source card reward offer'):
        SourcePreparation(logs).reward_offer(4)


@pytest.mark.parametrize('barrier', [dict(t='play', auto=False), dict(t='potion_start'),
                                    dict(t='room'), dict(t='remap'), dict(t='turn'),
                                    dict(t='end_turn', side='enemy')])
def test_late_end_turn_does_not_cross_another_input_or_turn(barrier):
    logs = rows(dict(t='pick', selector='human'), barrier,
                dict(t='end_turn', side='player'))
    assert not SourcePreparation(logs).selection_end_turns


def test_cleared_reward_cache_recovers_skip_type_without_inventing_identity():
    logs = rows(offer(1, 10), offer(2, 20),
                dict(t='acquire', c=20, id='A', decision_id=2), dict(t='room_exit'),
                dict(t='outcome', decision_id=0, outcome='skip'))
    original = deepcopy(logs)
    prepared = SourcePreparation(logs)
    assert prepared.outcome_types == {4: 'card_reward'}
    assert prepared.reward_offer(4) is None
    assert prepared.evidence(logs)[0]['rule'] == 'card_reward_skip_cleared_cache'
    assert logs == original


@pytest.mark.parametrize('barrier', [dict(t='room'), dict(t='header'), dict(t='gap'),
                                    dict(t='remap'), dict(t='end'), dict(t='room', floor=3)])
def test_skip_type_recovery_does_not_cross_visits(barrier):
    logs = rows(offer(1, 10), dict(t='outcome', decision_id=0, outcome='skip'))
    logs.insert(1, dict(act=1, floor=2) | barrier)
    assert SourcePreparation(logs).outcome_types == {}


@pytest.mark.parametrize('event', [dict(t='outcome', decision_id=7, outcome='skip'),
                                   dict(t='outcome', decision_id=0, outcome='chosen'),
                                   dict(t='outcome', decision_id=0, outcome='skip', decision_type='event')])
def test_only_known_cleared_cache_shape_is_prepared(event):
    assert SourcePreparation(rows(offer(1, 10), event)).outcome_types == {}


def test_purchase_receipt_owns_acquisition_despite_stale_reward_metadata():
    logs = rows(dict(t='room', kind='merchant'),
                dict(t='acquire', c=155, id='DEFY', source='reward', decision_id=24),
                dict(t='deck'), dict(t='shop'),
                dict(t='buy', kind='card', id='DEFY', slot=3, cost_current=48))
    original = deepcopy(logs)
    prepared = SourcePreparation(logs)
    assert prepared.acquisitions == {1: Acquisition('purchase', 4)}
    alignment = SourceAlignment(logs, prepared)
    assert prepared.parents == {1: [ParentAction('purchase', 4)]}
    assert alignment.decision(1) is None
    assert prepared.reward_offer(1) is None
    alignment.submit_parent(4)
    assert alignment.confirm_parent(4)
    alignment.boundary()
    assert prepared.evidence(logs)[0]['recorded'] == dict(source='reward', decision_id=24)
    assert logs == original


@pytest.mark.parametrize('barrier', [dict(t='room_exit'), dict(t='header'),
                                    dict(t='remap', in_process=True), dict(t='decision'),
                                    dict(t='pick', selector='human'), dict(t='potion_start')])
def test_purchase_does_not_join_across_another_choice_or_visit(barrier):
    logs = rows(dict(t='room', kind='merchant'), dict(t='acquire', c=2, id='A'),
                barrier, dict(t='buy', kind='card', id='A'))
    assert SourcePreparation(logs).acquisitions == {}


def test_purchase_does_not_guess_between_same_named_acquisitions():
    logs = rows(dict(t='room', kind='merchant'), dict(t='acquire', c=2, id='A'),
                dict(t='acquire', c=3, id='A'), dict(t='buy', kind='card', id='A'))
    assert SourcePreparation(logs).acquisitions == {}


def test_unique_instance_recovers_an_older_of_three_reward_offers():
    logs = rows(offer(55, 410), offer(56, 412, 'B'), offer(57, 415, 'C'),
                dict(t='acquire', c=410, id='A', source='event', decision_id=57))
    original = deepcopy(logs)
    prepared = SourcePreparation(logs)
    alignment = SourceAlignment(logs, prepared)
    assert prepared.acquisitions == {3: Acquisition('reward', 0)}
    assert prepared.reward_offer(3) is logs[0]
    assert alignment.decision(3) is alignment.decision(0)
    assert prepared.evidence(logs)[0]['recorded'] == dict(source='event', decision_id=57)
    assert logs == original


def test_relic_upgrade_refreshes_reward_instances_without_changing_original_offer():
    logs = rows(offer(55, 410), dict(t='relic', id='MOLTEN_EGG'),
                dict(t='upgrade', c=412, id='A'),
                dict(t='resolve', reward_kind='RelicReward'),
                dict(t='acquire', c=412, id='A', source='reward', decision_id=55, option_index=0))
    original = deepcopy(logs)
    prepared = SourcePreparation(logs)
    assert prepared.acquisitions[4] == Acquisition('reward', 0)
    assert prepared.reward_offer(0) is logs[0]
    updated = prepared.reward_offer(4)
    assert updated['options'][0]['instance_id'] == 412
    assert updated['options'][0]['up'] == 1
    assert logs == original


def test_deck_upgrade_cannot_refresh_a_same_named_reward():
    logs = rows(dict(t='deck', cards=[dict(c=412, id='A')]), offer(55, 410),
                dict(t='relic', id='WAR_PAINT'), dict(t='upgrade', c=412, id='A'),
                dict(t='resolve', reward_kind='RelicReward'),
                dict(t='acquire', c=410, id='A', source='reward', decision_id=55))
    assert SourcePreparation(logs).reward_offer(5) is logs[1]


@pytest.mark.parametrize('barrier', [dict(t='header'), dict(t='remap'), dict(t='room'),
                                    dict(t='room_exit'), dict(t='end'), dict(t='gap'),
                                    dict(t='outcome', decision_id=55, outcome='skip')])
def test_old_reward_does_not_claim_a_later_acquisition(barrier):
    logs = rows(offer(55, 410), barrier, dict(t='acquire', c=410, id='A'))
    assert SourcePreparation(logs).acquisitions == {}


def test_reward_requires_unique_matching_instance_and_unconsumed_offer():
    wrong_name = rows(offer(55, 410), dict(t='acquire', c=410, id='B'))
    assert SourcePreparation(wrong_name).acquisitions == {}
    duplicate = rows(offer(55, 410), offer(56, 410), dict(t='acquire', c=410, id='A'))
    assert SourcePreparation(duplicate).acquisitions == {}
    repeated = rows(offer(55, 410), dict(t='acquire', c=410, id='A'), dict(t='acquire', c=410, id='A'))
    assert SourcePreparation(repeated).acquisitions == {1: Acquisition('reward', 0)}
    rerolled = rows(offer(55, 410), offer(55, 412), dict(t='acquire', c=410, id='A'))
    assert SourcePreparation(rerolled).acquisitions == {}


@pytest.mark.parametrize('source', ['reward', 'granted'])
def test_special_receipt_precedes_stale_metadata_and_leaves_normal_offer_available(source):
    logs = rows(offer(39, 250, 'UNRELENTING'),
                dict(t='acquire', c=153, id='UNRELENTING', decision_id=39, source=source),
                dict(t='relic_counter', id='EGG', n=1),
                dict(t='resolve', reward_kind='SpecialCardReward'),
                dict(t='acquire', c=250, id='UNRELENTING', decision_id=39, source='reward'))
    original = deepcopy(logs)
    plan = SourcePreparation(logs)
    assert plan.acquisitions == {1: Acquisition('special_reward', 3), 4: Acquisition('reward', 0)}
    alignment = SourceAlignment(logs, plan)
    assert alignment.decision(1) is None
    assert plan.reward_offer(1) is None
    assert plan.reward_offer(4) is logs[0]
    assert plan.evidence(logs)[0]['rule'] == 'special_reward_receipt'
    assert logs == original


@pytest.mark.parametrize('barrier', [dict(t='room'), dict(t='header'), dict(t='remap'),
                                    dict(t='pick', selector='human'),
                                    dict(t='resolve', reward_kind='CardReward')])
def test_special_receipt_cannot_cross_another_input_or_completion(barrier):
    logs = rows(dict(t='acquire', c=1, id='A', source='reward'), barrier,
                dict(t='resolve', reward_kind='SpecialCardReward'))
    assert SourcePreparation(logs).acquisitions == {}

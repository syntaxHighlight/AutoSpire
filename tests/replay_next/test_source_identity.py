"""Reject source identity conflicts at the same seam used by compilation."""

import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from autospire.replay_next.alignment import SourceAlignment
from autospire.replay_next.candidates import (
    CompilationError,
)
from autospire.replay_next.compilation.combat import CombatInputs
from autospire.replay_next.preparation import ParentAction, SourcePreparation
from autospire.replay_next.source_names import normalize_names

ROOT = Path(__file__).resolve().parents[2]


def test_native_turn_advance_acknowledges_source_end_turn_without_submitting_twice():
    before = dict(round=2, autospire=dict(cards=[]),
                  replay_evidence=dict(energy_combat_ref='fight'))
    after = dict(before, round=3)
    alignment = SourceAlignment([])
    alignment.record_action('play_card', before, after, 10)
    actions = []
    tracker = CombatInputs(SimpleNamespace(executor=SimpleNamespace(frame=after),
        alignment=alignment, action=lambda name: actions.append(name)))
    tracker.process(dict(t='end_turn', side='player', n=2), 11)
    assert actions == []
    tracker.process(dict(t='end_turn', side='player', n=3), 20)
    assert actions == ['end_turn']


def test_automatic_turn_end_can_pause_on_an_enemy_choice_in_the_same_round():
    before = dict(round=2, replay_evidence=dict(energy_combat_ref='fight', combat_current_side='player'))
    pending = dict(round=2, decision='card_select',
                   replay_evidence=dict(energy_combat_ref='fight', combat_current_side='enemy'))
    alignment = SourceAlignment([])
    alignment.record_action('play_card', before, pending, 0)
    assert alignment.confirm_turn_end(dict(n=2), pending)
    after = dict(before, round=3)
    alignment.record_action('select_cards', pending, after, 1)
    assert not alignment.confirm_turn_end(dict(n=2), after)


@pytest.mark.parametrize('change', ['explicit', 'other_combat', 'still_player', 'missing_side'])
def test_enemy_prompt_needs_a_same_combat_automatic_side_transition(change):
    before = dict(round=2, replay_evidence=dict(energy_combat_ref='fight', combat_current_side='player'))
    after = dict(round=2, replay_evidence=dict(energy_combat_ref='fight', combat_current_side='enemy'))
    if change == 'other_combat':
        after['replay_evidence']['energy_combat_ref'] = 'other'
    elif change == 'still_player':
        after['replay_evidence']['combat_current_side'] = 'player'
    elif change == 'missing_side':
        del before['replay_evidence']['combat_current_side']
    alignment = SourceAlignment([])
    alignment.record_action('end_turn' if change == 'explicit' else 'play_card', before, after, 0)
    assert not alignment.confirm_turn_end(dict(n=2), after)


@pytest.mark.integration
def test_void_form_enemy_choice_confirms_recorded_end_turn():
    from autospire.game.engine import EngineClient

    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine:
        pytest.skip('requires local engine')
    with EngineClient(Path(engine), allow_debug=True) as client:
        client.request(dict(cmd='start_run', character='Regent', seed='void-choice', replay_evidence=True))
        client.request(dict(cmd='set_player', deck=['VOID_FORM', 'DEFEND_REGENT'], hp=100, max_hp=100))
        before = client.request(dict(cmd='enter_room', type='combat', encounter='KNOWLEDGE_DEMON_BOSS'))
        card = next(c for c in before['autospire']['cards']
                    if c['zone'] == 'hand' and c['kind'] == 'CARD.VOID_FORM')
        pending = client.request(dict(cmd='action', action='play_card', args=dict(card_index=card['index'])))
        assert pending['decision'] == 'card_select' and pending['round'] == before['round']
        alignment = SourceAlignment([])
        alignment.record_action('play_card', before, pending, 0)
        assert alignment.confirm_turn_end(dict(n=before['round']), pending)
        after = client.request(dict(cmd='action', action='select_cards', args=dict(indices='0')))
        assert after['decision'] == 'combat_play' and after['round'] == before['round'] + 1
        alignment.record_action('select_cards', pending, after, 1)
        assert not alignment.confirm_turn_end(dict(n=before['round']), after)


@pytest.mark.parametrize('change', ['explicit', 'explicit_selection', 'other_combat', 'unchanged', 'reset'])
def test_only_automatic_advance_in_the_same_combat_can_confirm_turn_end(change):
    before = dict(round=2, replay_evidence=dict(energy_combat_ref='fight'))
    after = dict(round=3, replay_evidence=dict(energy_combat_ref='fight'))
    if change == 'other_combat':
        after['replay_evidence']['energy_combat_ref'] = 'next-fight'
    if change == 'unchanged':
        after['round'] = 2
    alignment = SourceAlignment([])
    if change == 'explicit_selection':
        alignment.record_action('end_turn', before, before, 0)
    alignment.record_action('end_turn' if change == 'explicit' else 'play_card', before, after, 0)
    if change == 'reset':
        alignment.reset()
    assert not alignment.confirm_turn_end(dict(n=2), after)


def test_turn_end_selection_submits_parent_once_and_keeps_source_attribution():
    logs = [dict(t='pick', selector='human', s=10), dict(t='flush', s=11),
            dict(t='end_turn', side='player', s=12)]
    frame = dict(decision='card_select')
    submitted = []
    session = SimpleNamespace(executor=SimpleNamespace(frame=frame), logs=logs,
        alignment=SimpleNamespace(preparation=SourcePreparation(logs)), consumed=set(),
        at=dict(index=0, sequence=10, attempt=0), attempt=0)
    session.action = lambda name, *, source_index: submitted.append(
        (name, dict(index=source_index, sequence=logs[source_index]['s'], attempt=session.attempt)))
    tracker = CombatInputs(session)
    assert not tracker.open_turn_end_selection(0)  # Existing prompt belongs to the active action.
    frame['decision'] = 'combat_play'
    assert tracker.open_turn_end_selection(0)
    assert not tracker.open_turn_end_selection(0)
    assert submitted == [('end_turn', dict(index=2, sequence=12, attempt=0))]
    assert session.at == dict(index=0, sequence=10, attempt=0)
    assert session.consumed == {2}










def test_localized_titles_preserve_source_and_require_matching_catalog(tmp_path):
    table = ROOT / 'vendor/sts2-cli/localization_eng/relics.json'
    (tmp_path / 'localization_eng').mkdir()
    (tmp_path / 'localization_eng/relics.json').write_bytes(table.read_bytes())
    rows = [dict(t='decision', decision_type='event', options=[
        dict(option_id='바람의 딸', canonical_option_ids=['forged']),
        dict(option_id='unknown translation', canonical_option_ids=['forged']),
        dict(option_id='DAUGHTER_OF_THE_WIND.title'),
    ])]
    original = deepcopy(rows)
    result = normalize_names(rows, tmp_path)
    assert rows == original
    assert [o['canonical_option_ids'] for o in result[0]['options']] == [
        ['DAUGHTER_OF_THE_WIND.title'], ['unknown translation'], ['DAUGHTER_OF_THE_WIND.title']]
    assert result[0]['options'][0]['option_id'] == '바람의 딸'
    (tmp_path / 'localization_eng/relics.json').write_text('{}')
    with pytest.raises(CompilationError, match='catalog does not match'):
        normalize_names(rows, tmp_path)






def test_purchase_completion_cannot_repeat_or_cross_restore():
    rows = [dict(t='relic', id='KIFUDA'),
            dict(t='decision', decision_id=3, decision_type='deck_select_enchant'),
            dict(t='pick', decision_id=3, selector='human'),
            dict(t='buy', kind='relic', id='KIFUDA')]
    rows = [dict(r, act=1, floor=2) for r in rows]
    alignment = SourceAlignment(rows)
    assert alignment.preparation.parents == {0: [ParentAction('purchase', 3)]}
    alignment.submit_parent(3)
    with pytest.raises(CompilationError, match='submitted twice'):
        alignment.submit_parent(3)
    alignment.boundary()
    assert alignment.confirm_parent(3)
    with pytest.raises(CompilationError, match='submitted parent'):
        alignment.confirm_parent(3)
    with pytest.raises(CompilationError, match='submitted twice'):
        alignment.submit_parent(3)
    alignment.reset()
    with pytest.raises(CompilationError, match='submitted parent'):
        alignment.confirm_parent(3)
    for barrier in ('room_exit', 'remap', 'header', 'potion_start'):
        changed = rows[:1] + [dict(t=barrier, act=1, floor=2)] + rows[1:]
        assert SourcePreparation(changed).parents == {}
    assert SourcePreparation([rows[0], rows[-1]]).parents == {}


def test_incomplete_reward_offer_cannot_override_an_explicit_wrong_decision():
    offer = dict(t='decision', decision_id=1, decision_type='card_reward', options=[
        dict(instance_id=20, option_id='OFFERING')])
    acquired = dict(t='acquire', decision_id=99, source='reward', c=20, id='OFFERING')
    with pytest.raises(CompilationError, match='explicit source decision'):
        SourcePreparation([offer, acquired]).reward_offer(1)
    offer['options'][0]['selectable'] = True
    assert SourcePreparation([offer, acquired]).reward_offer(1) is offer
    rows = [offer, dict(t='header'), dict(acquired, decision_id=1)]
    with pytest.raises(CompilationError, match='explicit source decision'):
        SourcePreparation(rows).reward_offer(2)

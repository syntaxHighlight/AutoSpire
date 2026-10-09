"""Late recorded potion inputs reuse ordinary selection and effect consumers."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest

from autospire.replay.evidence.potion_marker import CURSOR_HISTORIES
from autospire.replay.evidence.potion_selection import selection_potion_completion
from tests.replay.evidence.test_v6_potion_selection import fixture
from tests.replay.execution.test_potion_inputs import at, run_for


def states(count):
    before, _, _, room, _ = fixture('UNNAMED_SELECTION_POTION')
    before['context'].update(act=1, floor=1)
    ev = before['replay_evidence']
    ev.update(potion_use_history_version=1, potion_use_owner_ref='owner',
              potion_use_player_ref='player', potion_use_run_ref='run', potion_uses=[],
              energy_player_ref='player', creature_combat_ref='combat',
              creature_events=[{'combat_ref': 'combat', 'act': 1, 'floor': 1}])
    for history in CURSOR_HISTORIES.values():
        ev.setdefault(history, [])
    hand = [c for c in before['autospire']['cards'] if c['zone'] == 'hand']
    prompt = deepcopy(before)
    prompt['decision'] = 'card_select'
    prompt['autospire']['potions'] = []
    prompt['autospire']['legal_actions'] = []
    prompt['autospire']['prompt'] = {
        'kind': 'card_select', 'source': 'POTION.UNNAMED_SELECTION_POTION',
        'min_select': 0, 'max_select': len(hand), 'cancelable': False,
        'candidates': [{'ref': c['ref'], 'index': i} for i, c in enumerate(hand)],
    }
    after = deepcopy(before)
    after['autospire']['potions'] = []
    after['replay_evidence']['selections'].append([
        {'ref': c['ref'], 'kind': c['kind'], 'upgrade': c['upgrade']}
        for c in hand[:count]
    ])
    after['replay_evidence']['potion_uses'].append({
        'cursor': 0, 'stage': 'after_potion_used_prefix', 'potion_ref': 'potion',
        'potion_kind': 'POTION.UNNAMED_SELECTION_POTION', 'owner_ref': 'owner',
        'player_ref': 'player', 'player_kind': 'CHARACTER.REGENT', 'run_ref': 'run',
        'owner_run_ref': 'run', 'target_ref': 'player', 'target_kind': 'CHARACTER.REGENT',
        'combat_ref': 'combat', 'history_combat_ref': 'combat', 'creature_combat_ref': 'combat',
        'act': 1, 'floor': 1, 'act_floor': 1, 'round': before['round'],
        'history_round': before['round'],
        **{key: len(after['replay_evidence'][history]) for key, history in CURSOR_HISTORIES.items()},
    })
    rows = [
        {'t': 'pick', 's': 20, 'act': 1, 'floor': 1, 'selector': 'human',
         'n_picked': count, 'cards': [
             {'c': i + 1, 'id': c['kind'].split('.', 1)[1], 'up': c['upgrade']}
             for i, c in enumerate(hand[:count])]},
        {'t': 'potion_used', 's': 20, 'act': 1, 'floor': 1, 'id': 'UNNAMED_SELECTION_POTION'},
    ]
    return before, prompt, after, room, rows


def prepared(count=1, *, fault=None):
    before, prompt, after, room, rows = states(count)
    run, scheduler, submitted = run_for(rows, version=6)
    run.state, run.current_room = before, room
    run.resources.expected_potions = Counter(UNNAMED_SELECTION_POTION=1)
    run.cm = {i + 1: c['ref'] for i, c in enumerate(before['autospire']['cards'])}
    run.deck = SimpleNamespace(bindings={}, retired={})
    run.drawn_cursor = len(before['replay_evidence']['drawn_cards'])

    def act(actual, prefix, *, source_input, **options):
        actual.input_order.mark_submitted(source_input, at_index=actual.index)
        submitted.append((prefix, source_input))
        actual.state = prompt

    run.inputs.act = act
    if fault == 'prompt':
        prompt['autospire']['prompt']['source'] = 'CARD.OTHER'
    at(run, 0)
    scheduler.submit_due(run)
    return run, scheduler, submitted, after


@pytest.mark.parametrize('count', [0, 1, 2])
def test_known_or_empty_pick_has_late_marker_parent_and_one_native_use(count):
    run, scheduler, submitted, after = prepared(count)
    parent = run.potions.selection_parent
    assert parent is submitted[0][1]
    assert (parent.source_index, parent.submit_before_index, parent.completion_index) == (1, 0, 1)
    child = run.input_order.prepare(0, operation='selection', parent=parent)
    run.input_order.mark_submitted(child, at_index=0)
    run.input_order.consume_source(child, at_index=0)
    run.input_order.finish_effects(child, at_index=0)
    run.state = after
    run.selection_cursor += 1  # The common selection consumer validated this native row.
    at(run, 1)
    run.potions.guard_source(run)
    scheduler.after_source(run)
    run.input_order.require_idle()
    assert run.potions.idle and run.potions.selection_parent is None
    assert run.resources.expected_potions['UNNAMED_SELECTION_POTION'] == 0
    assert len(submitted) == 1


@pytest.mark.parametrize('fault', ['missing_marker', 'late_callback', 'unconsumed_selection',
                                  'unowned_energy', 'retained_potion', 'extra_selection'])
def test_late_marker_cannot_accept_missing_or_unconsumed_native_proof(fault):
    run, scheduler, _, after = prepared()
    run.state = after
    run.selection_cursor = 1
    if fault == 'missing_marker':
        for state in (run.potions.recorded_selection['before'], after):
            state['replay_evidence'].pop('potion_use_history_version')
    elif fault == 'late_callback':
        after['replay_evidence']['creature_events'].append({'event': 'extra'})
    elif fault == 'unconsumed_selection':
        run.selection_cursor = 0
    elif fault == 'unowned_energy':
        after['replay_evidence']['energy_changes'].append({'event': 'unowned'})
        after['replay_evidence']['potion_uses'][0]['energy_cursor'] += 1
    elif fault == 'retained_potion':
        after['autospire']['potions'] = run.potions.recorded_selection['before']['autospire']['potions']
    else:
        after['replay_evidence']['selections'].append([])
        after['replay_evidence']['potion_uses'][0]['selection_cursor'] += 1
        run.selection_cursor += 1
    at(run, 1)
    run.potions.guard_source(run)
    with pytest.raises(ValueError):
        scheduler.after_source(run)
    assert not run.input_order.audit()[0]['source_consumed']


def test_native_prompt_must_identify_recorded_potion():
    with pytest.raises(ValueError, match='native prompt mismatch'):
        prepared(fault='prompt')


def test_duplicate_used_marker_cannot_reuse_a_completed_selection_potion():
    run, scheduler, _, after = prepared()
    run.state = after
    run.selection_cursor = 1
    at(run, 1)
    run.potions.guard_source(run)
    scheduler.after_source(run)
    run.logs.append(dict(run.e))  # Duplicate source sequence is not a new native input.
    at(run, 2)
    with pytest.raises(ValueError, match='duplicate legacy potion completion'):
        run.potions.guard_source(run)


@pytest.mark.parametrize('row', [
    {'t': 'room'}, {'t': 'turn'}, {'t': 'end_turn', 'side': 'player'},
    {'t': 'play'}, {'t': 'pick', 'selector': 'human'}, {'t': 'potion_start'},
    {'t': 'draw', 'floor': 2},
])
def test_completion_scan_does_not_cross_another_input_or_scope(row):
    before, _, _, room, rows = states(1)
    rows.insert(1, {'s': 21, 'act': 1, 'floor': 1, **row})
    assert selection_potion_completion(rows, 0, recorder_version=6, state=before, room=room) is None


def test_completion_scan_allows_ordinary_effects_and_automatic_play_by_position():
    before, _, _, room, rows = states(2)
    rows[1:1] = [
        {'t': t, 's': 20, 'act': 1, 'floor': 1, **fields}
        for t, fields in [('discard', {}), ('draw', {}), ('play', {'auto': True}),
                          ('hit', {}), ('shuffle', {})]
    ]
    assert selection_potion_completion(rows, 0, recorder_version=6, state=before, room=room) == 6
    assert selection_potion_completion(rows, 0, recorder_version=7, state=before, room=room) is None

"""Potion submission ownership is separate from source markers and native drains."""

from collections import Counter
from types import SimpleNamespace

import pytest

from autospire.replay.execution.boundaries import native_effects_drained
from autospire.replay.execution.input_order import InputOrder
from autospire.replay.execution.noncombat_inputs import InputCommand
from autospire.replay.execution.passive_hp import PassiveHpLifecycle
from autospire.replay.execution.potion_inputs import PotionInputs
from autospire.replay.execution.potions import PotionLifecycle


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run_for(rows, *, version=7):
    order = InputOrder(rows)
    potions = PotionLifecycle()
    submitted = []
    idle = SimpleNamespace(require_idle=lambda run: None, require_drained=lambda run: None)
    run = SimpleNamespace(
        logs=rows, input_order=order, potions=potions, recorder_version=version,
        state={'round': 1, 'decision': 'combat_play', 'autospire': {
            'schema': 'autospire-observation-v1', 'revision': 'r', 'cards': [], 'enemies': [],
            'legal_actions': [], 'potions': [
            {'ref': 'native-potion', 'kind': 'POTION.SKILL_POTION', 'index': 0},
        ]}}, resources=SimpleNamespace(expected_potions=Counter(SKILL_POTION=1), gold_ledger=None),
        current_room={'s': 0, 'act': 1, 'floor': 1}, checks=Counter(), check=require,
        creature_enabled=False,
        effect_potion=SimpleNamespace(pending=None, prepare_input=lambda run: iter(())),
        passive_turn=SimpleNamespace(pending=None), preplay=SimpleNamespace(pending=None),
        passive_hp=idle, blocked_auto=idle,
        turn_end_cards=SimpleNamespace(available=False, require_idle=lambda run: None),
        played_cursor=0, drawn_cursor=0, generated_cursor=0, selection_cursor=0,
        spawned_cursor=0, departure_cursor=0, flush_cursor=0,
    )

    def act(actual, prefix, *, source_input, **options):
        order.mark_submitted(source_input, at_index=actual.index)
        submitted.append((prefix, source_input))
        if prefix[0] == 'use_potion':
            actual.state['decision'] = 'card_select'

    run.inputs = SimpleNamespace(act=act)
    return run, PotionInputs(rows, order), submitted


def at(run, index):
    run.index = index
    run.e = run.logs[index]
    run.t, run.seq = run.e['t'], run.e['s']
    run.state['autospire']['legal_actions'] = [
        dict(tokens=[operation, potion['ref']], command=dict(
            cmd='action', action=operation, args={'potion_index': potion['index']},
        ))
        for potion in run.state['autospire']['potions']
        for operation in ('use_potion', 'discard_potion')
    ]


def test_explicit_potion_owns_nested_selection_and_completes_once():
    rows = [{'t': 'potion_start', 's': 0, 'id': 'SKILL_POTION', 'act': 1, 'floor': 1},
            {'t': 'pick', 's': 1, 'selector': 'human', 'act': 1, 'floor': 1},
            {'t': 'potion_used', 's': 2, 'id': 'SKILL_POTION', 'act': 1, 'floor': 1}]
    run, scheduler, submitted = run_for(rows)
    at(run, 0)
    assert scheduler.submit_due(run) is True
    parent = run.potions.selection_parent
    assert parent is submitted[0][1] and parent.source_index == 0 and parent.completion_index == 2
    assert scheduler.submit_due(run) is True and len(submitted) == 1
    child = run.input_order.prepare(1, parent=parent)
    run.input_order.mark_submitted(child, at_index=1)
    run.input_order.consume_source(child, at_index=1)
    run.input_order.finish_effects(child, at_index=1)
    run.state['decision'] = 'combat_play'
    at(run, 2)
    run.potions.guard_source(run)
    assert scheduler.submit_due(run) is None
    scheduler.after_source(run)
    run.input_order.require_idle()
    assert run.potions.selection_parent is None and len(submitted) == 1


@pytest.mark.parametrize('kind', ['power', 'selection', 'effect'])
def test_early_missing_start_uses_completion_attribution_and_one_submission(kind):
    rowtype = {'power': 'power', 'selection': 'pick', 'effect': 'hit'}[kind]
    rows = [{'t': rowtype, 's': 10, 'selector': 'human'}, {'t': 'generate', 's': 11},
            {'t': 'potion_used', 's': 12, 'id': 'SKILL_POTION'}]
    run, scheduler, submitted = run_for(rows, version=6)

    def prepare(actual):
        yield 2, 2, InputCommand(('use_potion', 'native-potion'))
        if kind == 'selection':
            actual.potions.selection = {'plan': 'proof', 'source_input': actual.potions.active_input}
        elif kind == 'power':
            actual.potions.power = {'source_input': actual.potions.active_input}
        else:
            actual.effect_potion.pending = {'source_input': actual.potions.active_input}

    if kind == 'effect':
        run.effect_potion.prepare_input = prepare
    elif kind == 'power':
        run.potions.prepare_power_input = prepare
    else:
        run.potions.prepare_selection_input = prepare
    at(run, 0)
    assert scheduler.submit_due(run) is None
    entry = submitted[0][1]
    assert (entry.source_index, entry.submit_before_index, entry.completion_index) == (2, 0, 2)
    if kind == 'selection':
        assert run.potions.selection_parent == entry
        child = run.input_order.prepare(0, operation='selection', parent=entry)
        run.input_order.mark_submitted(child, at_index=0)
        run.input_order.consume_source(child, at_index=0)
        run.input_order.finish_effects(child, at_index=0)
    at(run, 2)
    assert scheduler.submit_due(run) is None and len(submitted) == 1
    if kind != 'effect':
        setattr(run.potions, kind, None)  # Native ledger validated and consumed its marker.
        run.state['decision'] = 'combat_play'
    scheduler.after_source(run)
    if kind == 'effect':
        assert run.input_order.pending() == (entry,)
        # The result marker cannot stand in for drained native suffix callbacks.
        run.input_order.finish_effects(entry, at_index=2)
    run.input_order.require_idle()


def test_source_marker_cannot_close_unconsumed_native_power_window():
    rows = [{'t': 'power', 's': 0}, {'t': 'potion_used', 's': 1, 'id': 'SKILL_POTION'}]
    run, scheduler, _ = run_for(rows, version=6)

    def prepare(actual):
        yield 1, 1, InputCommand(('use_potion', 'native-potion'))
        actual.potions.power = {'unconsumed': True}

    run.potions.prepare_power_input = prepare
    at(run, 0)
    scheduler.submit_due(run)
    at(run, 1)
    scheduler.after_source(run)
    assert run.input_order.audit()[0]['source_consumed']
    assert not run.input_order.audit()[0]['effects_complete']
    assert run.input_order.pending()[0].source_index == 1


@pytest.mark.parametrize('native_removed', [False, True])
def test_combat_discard_submits_only_when_it_is_a_player_input(native_removed):
    rows = [{'t': 'potion_dropped', 's': 0, 'id': 'SKILL_POTION'}]
    run, scheduler, submitted = run_for(rows)
    if native_removed:
        run.state['autospire']['potions'] = []
    at(run, 0)
    assert scheduler.submit_due(run) is True
    scheduler.after_source(run)
    assert len(submitted) == (0 if native_removed else 1)
    assert run.resources.expected_potions['SKILL_POTION'] == 0
    run.input_order.require_idle()


def test_unpaired_explicit_start_keeps_known_input_pending_without_inventing_completion():
    run, scheduler, submitted = run_for([{'t': 'potion_start', 's': 0, 'id': 'SKILL_POTION'}])
    at(run, 0)
    assert scheduler.submit_due(run) is True
    scheduler.after_source(run)
    with pytest.raises(ValueError, match='unfinished source input'):
        run.input_order.require_idle()
    assert len(submitted) == 1 and run.input_order.pending() == (submitted[0][1],)


def test_explicit_start_pairing_uses_positions_when_sequences_repeat():
    rows = [{'t': 'potion_start', 's': 1, 'id': 'SKILL_POTION'},
            {'t': 'potion_used', 's': 1, 'id': 'SKILL_POTION'},
            {'t': 'potion_start', 's': 1, 'id': 'SKILL_POTION'},
            {'t': 'potion_used', 's': 1, 'id': 'SKILL_POTION'}]
    run, scheduler, submitted = run_for(rows)
    assert scheduler.explicit_completions == {0: 1, 2: 3}
    assert scheduler.ambiguous_starts == set()
    for begin, end in ((0, 1), (2, 3)):
        run.state['autospire']['potions'] = [
            {'ref': f'native-potion-{begin}', 'kind': 'POTION.SKILL_POTION', 'index': 0},
        ]
        run.resources.expected_potions['SKILL_POTION'] = 1
        at(run, begin)
        scheduler.submit_due(run)
        at(run, end)
        run.potions.guard_source(run)
        run.state['decision'] = 'combat_play'
        scheduler.after_source(run)
    assert [entry.source_index for _, entry in submitted] == [0, 2]
    assert [record['ordinal'] for record in run.input_order.audit()] == [0, 1]
    run.input_order.require_idle()


@pytest.mark.parametrize('boundary', ['room', 'room_exit', 'resume', 'replay_resume', 'act'])
def test_explicit_completion_cannot_reuse_start_from_another_scope(boundary):
    rows = [{'t': 'potion_start', 's': 1, 'id': 'SKILL_POTION'},
            {'t': boundary, 's': 2}, {'t': 'potion_used', 's': 1, 'id': 'SKILL_POTION'}]
    run, scheduler, _ = run_for(rows)
    assert scheduler.explicit_completions == {}
    at(run, 0)
    scheduler.submit_due(run)
    at(run, 2)
    scheduler.after_source(run)
    with pytest.raises(ValueError, match='unfinished source input'):
        run.input_order.require_idle()


def test_overlapping_same_kind_starts_do_not_arbitrarily_claim_first_completion():
    rows = [{'t': 'potion_start', 's': 1, 'id': 'SKILL_POTION'},
            {'t': 'potion_start', 's': 2, 'id': 'SKILL_POTION'},
            {'t': 'potion_used', 's': 3, 'id': 'SKILL_POTION'},
            {'t': 'potion_used', 's': 4, 'id': 'SKILL_POTION'}]
    run, scheduler, submitted = run_for(rows)
    assert scheduler.explicit_completions == {} and scheduler.ambiguous_starts == {0, 1}
    at(run, 0)
    with pytest.raises(ValueError, match='ambiguous explicit potion completion'):
        scheduler.submit_due(run)
    assert submitted == []


def test_location_change_without_control_row_still_cannot_bind_a_completion():
    rows = [{'t': 'potion_start', 's': 1, 'id': 'SKILL_POTION', 'floor': 1},
            {'t': 'potion_used', 's': 2, 'id': 'SKILL_POTION', 'floor': 2}]
    run, scheduler, submitted = run_for(rows)
    at(run, 0)
    with pytest.raises(ValueError, match='crossed source scope'):
        scheduler.submit_due(run)
    assert submitted == []


@pytest.mark.parametrize('between', [[], [{'t': 'power', 's': 2}]])
def test_one_explicit_start_cannot_arbitrarily_claim_one_of_two_completions(between):
    rows = [{'t': 'potion_start', 's': 1, 'id': 'SKILL_POTION'},
            {'t': 'potion_used', 's': 2, 'id': 'SKILL_POTION'}, *between,
            {'t': 'potion_used', 's': 2, 'id': 'SKILL_POTION'}]
    run, scheduler, submitted = run_for(rows)
    at(run, 0)
    with pytest.raises(ValueError, match='ambiguous explicit potion completion'):
        scheduler.submit_due(run)
    assert scheduler.explicit_completions == {} and submitted == []


@pytest.mark.parametrize('obligation', ['card_select', 'bundle_select', 'cause', 'cursor'])
def test_explicit_marker_before_native_drain_keeps_input_pending(obligation):
    rows = [{'t': 'potion_start', 's': 0, 'id': 'SKILL_POTION'},
            {'t': 'potion_used', 's': 1, 'id': 'SKILL_POTION'},
            {'t': 'generate', 's': 2}]
    run, scheduler, submitted = run_for(rows)
    at(run, 0)
    scheduler.submit_due(run)
    entry = submitted[0][1]
    run.state['decision'] = 'combat_play'
    evidence = run.state.setdefault('replay_evidence', {})
    if obligation in {'card_select', 'bundle_select'}:
        run.state['decision'] = obligation
    elif obligation == 'cause':
        evidence['pending_selection_cause'] = 'potion'
    else:
        evidence['generated_cards'] = ['native-pending']
    at(run, 1)
    run.potions.guard_source(run)
    scheduler.after_source(run)
    assert run.input_order.audit()[0]['source_consumed']
    assert not run.input_order.audit()[0]['effects_complete']
    assert run.potions.selection_parent == entry
    with pytest.raises(ValueError, match='unfinished source input'):
        run.input_order.require_idle()
    at(run, 2)
    run.state['decision'] = 'combat_play'
    evidence['pending_selection_cause'] = None
    run.generated_cursor = len(evidence.get('generated_cards', []))
    scheduler.after_source(run)
    run.input_order.require_idle()
    assert run.input_order.audit()[0]['finished_at'] == 2
    assert run.potions.selection_parent is None


@pytest.mark.parametrize('obligation', ['card_select', 'bundle_select', 'cause'])
def test_native_readiness_explicitly_owns_noncombat_selection(obligation):
    run, _, _ = run_for([{'t': 'potion_start', 's': 0, 'id': 'SKILL_POTION'}])
    del run.state['round']
    if obligation == 'cause':
        run.state['replay_evidence'] = {'pending_selection_cause': 'event'}
    else:
        run.state['decision'] = obligation
    assert native_effects_drained(run)
    assert not native_effects_drained(run, include_noncombat_selection=True)


@pytest.mark.parametrize('drained', [False, True])
def test_native_readiness_preserves_hp_proof_for_its_effect_owner(drained):
    run, _, _ = run_for([{'t': 'potion_start', 's': 0, 'id': 'SKILL_POTION'}])
    history = [{'before': 45, 'after': 51}]
    proof = dict(history=history, cursor=int(drained), callback=None,
                 player_ref='player', combat_ref='combat')
    run.passive_hp = PassiveHpLifecycle()
    run.passive_hp.pending = proof
    run.state['replay_evidence'] = dict(
        player_hp_history_version=1, player_hp_changes=history,
        energy_player_ref='player', creature_combat_ref='combat',
    )
    assert native_effects_drained(run) is drained
    assert native_effects_drained(run) is drained
    assert run.passive_hp.pending is proof
    if drained:
        run.passive_hp.require_idle(run)
        assert run.passive_hp.pending is None


def test_native_readiness_waits_for_active_effect_window():
    run, _, _ = run_for([{'t': 'potion_start', 's': 0, 'id': 'SKILL_POTION'}])
    run.effect_potion.pending = {'window': 'unconsumed'}
    assert not native_effects_drained(run)

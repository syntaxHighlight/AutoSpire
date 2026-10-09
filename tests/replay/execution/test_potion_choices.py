"""Potion ambiguity is limited to complete legal inputs with stable slot identity."""

from collections import Counter
from types import SimpleNamespace

import pytest

import autospire.replay.execution.potions as potion_execution
from autospire.replay.recovery.input_search import InputAmbiguity, SearchBudget, run_search


def run_for(operation='use_potion', *, kind='FIRE_POTION', target='enemy', legal_slots=(0, 1),
            source_slot=None):
    potions = [dict(ref=f'native-{slot}', index=slot, kind='POTION.' + kind) for slot in (1, 0)]
    legal = []
    for slot in legal_slots:
        tokens = [operation, f'native-{slot}']
        args = {'potion_index': slot}
        if target is not None:
            tokens.append(target)
            args['target_index'] = 0
        legal.append(dict(tokens=tokens, command=dict(cmd='action', action=operation, args=args)))
    row = dict(t='potion_start' if operation == 'use_potion' else 'potion_dropped',
               s=10, id=kind)
    if target is not None:
        row['target_cid'] = 7
    if source_slot is not None:
        row['potion_index'] = source_slot

    def check(ok, message):
        if not ok:
            raise ValueError(message)

    run = SimpleNamespace(
        e=row, logs=[{'t': 'effect', 's': i} for i in range(3)] + [row],
        index=3, seq=10, recorder_version=7, check=check, current_room=None,
        checks=Counter(), resources=SimpleNamespace(expected_potions=Counter({kind: 2})),
        em={7: 'enemy'}, state=dict(decision='combat_play', autospire=dict(
            schema='autospire-observation-v1', revision='r', cards=[], potions=potions,
            enemies=[dict(ref='enemy', index=0)], legal_actions=legal,
        )),
    )
    return run, potion_execution.PotionLifecycle()


def prepare(run, lifecycle, operation):
    return (lifecycle.prepare_explicit_input(run, 8) if operation == 'use_potion'
            else lifecycle.prepare_discard_input(run))


@pytest.mark.parametrize('operation', ['use_potion', 'discard_potion'])
def test_multiple_legal_slots_are_search_choices_with_physical_keys(monkeypatch, operation):
    run, lifecycle = run_for(operation, target=None)
    calls = []

    def choose(actual, action, candidates, *, key, message, **kwargs):
        calls.append((actual, action, [key(candidate) for candidate in candidates]))
        return max(candidates, key=key)

    monkeypatch.setattr(potion_execution, 'choose_input', choose)
    generator = prepare(run, lifecycle, operation)
    source, completion, command = next(generator)
    assert calls == [(run, operation, [1, 0])]
    assert command.prefix == (operation, 'native-1')
    assert (source, completion) == (3, 8 if operation == 'use_potion' else 3)
    with pytest.raises(StopIteration):
        next(generator)
    assert run.resources.expected_potions['FIRE_POTION'] == 1


@pytest.mark.parametrize('operation', ['use_potion', 'discard_potion'])
@pytest.mark.parametrize('constraint', ['legal', 'source'])
def test_one_legal_or_recorded_slot_needs_no_search(monkeypatch, operation, constraint):
    run, lifecycle = run_for(operation, target=None,
                             legal_slots=(1,) if constraint == 'legal' else (0, 1),
                             source_slot=1 if constraint == 'source' else None)
    monkeypatch.setattr(potion_execution, 'choose_input', lambda *a, **kw: pytest.fail('not ambiguous'))
    assert next(prepare(run, lifecycle, operation))[2].prefix == (operation, 'native-1')


@pytest.mark.parametrize('operation', ['use_potion', 'discard_potion'])
@pytest.mark.parametrize('slot', [True, '1', -1, 5])
def test_invalid_or_unavailable_recorded_slot_never_searches(monkeypatch, operation, slot):
    run, lifecycle = run_for(operation, target=None, source_slot=slot)
    monkeypatch.setattr(potion_execution, 'choose_input', lambda *a, **kw: pytest.fail('bad source'))
    with pytest.raises(ValueError, match='recorded potion slot|no legal matching potion'):
        next(prepare(run, lifecycle, operation))


def test_target_is_bound_before_full_legal_action_filter(monkeypatch):
    run, lifecycle = run_for(legal_slots=(1,))
    monkeypatch.setattr(potion_execution, 'choose_input', lambda *a, **kw: pytest.fail('one candidate'))
    assert next(prepare(run, lifecycle, 'use_potion'))[2].prefix == ('use_potion', 'native-1', 'enemy')
    del run.e['target_cid']
    with pytest.raises(ValueError, match='no legal matching potion'):
        next(prepare(run, lifecycle, 'use_potion'))


def test_equivalent_whitelisted_potions_preserve_stable_representative(monkeypatch):
    run, lifecycle = run_for(kind='DEXTERITY_POTION', target=None)
    monkeypatch.setattr(potion_execution, 'choose_input', lambda *a, **kw: pytest.fail('proven equivalent'))
    generator = prepare(run, lifecycle, 'use_potion')
    command = next(generator)[2]
    assert command.prefix == ('use_potion', 'native-0')
    assert command.options['action_origin'] == 'equivalent_potion_instance'
    with pytest.raises(StopIteration):
        next(generator)
    assert run.checks['equivalent_potion_use'] == 1


@pytest.mark.parametrize('operation', ['use_potion', 'discard_potion'])
def test_unproved_duplicate_potions_without_search_context_are_rejected(operation):
    run, lifecycle = run_for(operation, target=None)
    with pytest.raises(ValueError, match='ambiguous potion'):
        next(prepare(run, lifecycle, operation))


@pytest.mark.parametrize('operation', ['use_potion', 'discard_potion'])
def test_search_resolves_fresh_potion_instances_by_stable_slot(operation):
    executions = []

    def replay():
        run, lifecycle = run_for(operation, target=None)
        suffix = str(len(executions))
        for potion in run.state['autospire']['potions']:
            potion['ref'] += '-' + suffix
        for action in run.state['autospire']['legal_actions']:
            action['tokens'][1] += '-' + suffix
        executions.append(run)
        try:
            command = next(prepare(run, lifecycle, operation))[2]
        except InputAmbiguity as error:
            return {'success': False, 'input_ambiguity': error.as_dict()}, []
        return {'success': command.prefix[1] == 'native-1-' + suffix}, [command.prefix]

    result, actions = run_search(replay, SearchBudget(limit=2), 'test')
    assert result['success'] and result['input_search']['status'] == 'feasible'
    assert result['input_search']['solutions'] == 1
    assert actions == [(operation, 'native-1-1')]
    assert len(executions) == 2

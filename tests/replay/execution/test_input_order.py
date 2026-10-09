"""Source order, execution order and completed evidence are independent facts."""

from dataclasses import replace

import pytest

from autospire.replay.execution.input_order import InputOrder


def rows():
    return [
        {'t': 'potion_start', 's': 8, 'id': 'SKILL_POTION'},
        {'t': 'decision', 's': 9},
        {'t': 'pick', 's': 10, 'selector': 'human', 'cards': [{'c': 2}]},
        {'t': 'potion_used', 's': 11, 'id': 'SKILL_POTION'},
        {'t': 'play', 's': 12, 'c': 2},
        {'t': 'end_turn', 's': 13, 'side': 'player'},
    ]


def close(order, source, index):
    order.consume_source(source, at_index=index)
    order.finish_effects(source, at_index=index)


def test_potion_parent_completes_after_child_selection_without_reordering_source():
    raw = rows()
    original = [dict(row) for row in raw]
    order = InputOrder(raw)
    parent = order.prepare(0, completion_index=3)
    child = order.prepare(2, parent=parent)
    assert order.mark_submitted(parent, at_index=0) == 0
    assert order.mark_submitted(child, at_index=2) == 1
    order.consume_source(parent, at_index=3)
    with pytest.raises(ValueError, match='unfinished child'):
        order.finish_effects(parent, at_index=3)
    close(order, child, 2)
    order.finish_effects(parent, at_index=3)
    order.require_idle()
    assert raw == original
    assert [r['ordinal'] for r in order.audit()] == [0, 1]
    assert order.audit()[1]['parent'] == parent.key
    assert order.audit()[0]['submitted_at'] == 0
    assert order.audit()[0]['consumed_at'] == 3
    assert all(r['effects_complete'] for r in order.audit())
    assert order.lookup(0) == parent and order.pending() == ()


def test_derived_end_turn_inherits_play_submission_without_second_engine_input():
    order = InputOrder(rows())
    play = order.prepare(4, completion_index=5)
    end = order.prepare(5, parent=play)
    assert order.mark_submitted(play, at_index=4) == 0
    assert order.satisfy_from_parent(end, at_index=5) == 0
    assert order.pending('end_turn', source_only=True) == (end,)
    close(order, end, 5)
    close(order, play, 5)
    next_input = order.prepare(2, operation='mechanical_navigation',
                               submit_before_index=5, completion_index=5, mechanical=True)
    assert order.mark_submitted(next_input, at_index=5) == 1
    close(order, next_input, 5)
    order.require_idle()
    assert order.audit()[1]['derived'] is True
    assert order.audit()[2]['derived'] is False


def test_new_room_rejects_unfinished_input_before_any_new_submission():
    order = InputOrder([
        {'t': 'potion_start', 's': 8},
        {'t': 'room', 's': 9},
    ])
    source = order.prepare(0)
    order.mark_submitted(source, at_index=0)
    order.consume_source(source, at_index=0)
    with pytest.raises(ValueError, match='unfinished input crossed source scope'):
        order.guard_source(1)
    order.finish_effects(source, at_index=1, before_source=True)
    order.guard_source(1)


def test_delayed_skip_can_consume_source_before_its_actual_submission():
    order = InputOrder(rows())
    skip = order.prepare(1, operation='skip_reward', submit_before_index=3)
    order.consume_source(skip, at_index=1)
    assert order.pending() == (skip,) and order.pending(source_only=True) == ()
    with pytest.raises(ValueError, match='before submission'):
        order.finish_effects(skip, at_index=1)
    assert order.mark_submitted(skip, at_index=3) == 0
    order.finish_effects(skip, at_index=3)
    order.require_idle()


def test_same_row_can_own_multiple_native_stages_but_lookup_requires_operation():
    order = InputOrder(rows())
    take = order.prepare(2, operation='take_reward')
    choose = order.prepare(2, operation='select_card_reward', parent=take)
    assert order.mark_submitted(take, at_index=2) == 0
    assert order.mark_submitted(choose, at_index=2) == 1
    close(order, choose, 2)
    close(order, take, 2)
    with pytest.raises(ValueError, match='ambiguous'):
        order.lookup(2)
    assert order.lookup(2, 'take_reward') == take


def test_source_indices_distinguish_repeated_sequences_across_scope_boundaries():
    order = InputOrder([
        {'t': 'play', 's': 1}, {'t': 'resume', 's': 2}, {'t': 'play', 's': 1},
    ])
    first, second = order.prepare(0), order.prepare(2)
    assert first.key != second.key and first.source_sequence == second.source_sequence
    with pytest.raises(ValueError, match='crossed source scope'):
        order.prepare(0, completion_index=2)
    with pytest.raises(ValueError, match='crossed parent scope'):
        order.prepare(2, operation='selection', parent=first, scope=first.scope)


@pytest.mark.parametrize('fault', ['submit', 'consume', 'effects', 'late', 'wrong_marker',
                                  'no_source', 'no_submit', 'identity'])
def test_invalid_transitions_cannot_complete_an_input(fault):
    order = InputOrder(rows())
    source = order.prepare(0)
    if fault not in {'late', 'no_submit'}:
        order.mark_submitted(source, at_index=0)
    if fault in {'submit', 'consume', 'effects', 'identity'}:
        close(order, source, 0)
    with pytest.raises(ValueError):
        if fault == 'submit':
            order.mark_submitted(source, at_index=0)
        elif fault == 'consume':
            order.consume_source(source, at_index=0)
        elif fault == 'effects':
            order.finish_effects(source, at_index=0)
        elif fault == 'late':
            order.mark_submitted(source, at_index=1)
        elif fault == 'wrong_marker':
            order.consume_source(source, at_index=1)
        elif fault == 'no_source':
            order.finish_effects(source, at_index=0)
        elif fault == 'no_submit':
            order.consume_source(source, at_index=0)
            order.finish_effects(source, at_index=0)
        else:
            order.bind(replace(source, mechanical=True))


def test_parent_submission_and_effect_order_must_precede_children():
    order = InputOrder(rows())
    parent = order.prepare(0, completion_index=3)
    child = order.prepare(2, parent=parent)
    with pytest.raises(ValueError, match='active parent'):
        order.mark_submitted(child, at_index=2)
    with pytest.raises(ValueError, match='submitted parent'):
        order.satisfy_from_parent(child, at_index=2)
    order.mark_submitted(parent, at_index=0)
    order.mark_submitted(child, at_index=2)
    order.consume_source(child, at_index=2)
    order.finish_effects(child, at_index=3)
    order.consume_source(parent, at_index=3)
    with pytest.raises(ValueError, match='before input completion'):
        order.finish_effects(parent, at_index=2)
    order.finish_effects(parent, at_index=3)
    with pytest.raises(ValueError, match='already complete'):
        order.prepare(4, parent=parent)


def test_prepared_input_and_offers_cannot_silently_escape_idle_check():
    order = InputOrder(rows())
    source = order.prepare(0)
    assert order.bind(source) is source
    with pytest.raises(ValueError, match='unfinished'):
        order.require_idle()
    with pytest.raises(ValueError, match='not an input'):
        order.prepare(1)


def test_parent_completion_can_follow_child_source_attribution():
    order = InputOrder(rows())
    parent = order.prepare(3, operation='potion', submit_before_index=2)
    child = order.prepare(2, parent=parent)
    assert order.mark_submitted(parent, at_index=2) == 0
    assert order.mark_submitted(child, at_index=2) == 1
    close(order, child, 2)
    close(order, parent, 3)
    order.require_idle()
    assert [record['source_index'] for record in order.audit()] == [3, 2]


def test_source_snapshot_survives_external_row_or_nested_parameter_changes():
    raw = rows()
    order = InputOrder(raw)
    raw[0]['s'] = 99
    raw[0]['id'] = 'DIFFERENT_POTION'
    raw[2]['cards'][0]['c'] = 99
    assert order.prepare(0).source_sequence == 8
    assert order.lookup(0).parameters['id'] == 'SKILL_POTION'
    assert order.prepare(2).parameters['cards'][0]['c'] == 2


def draining_boundary():
    order = InputOrder([
        {'t': 'potion_used', 's': 1}, {'t': 'hit', 's': 2},
        {'t': 'room', 's': 3}, {'t': 'play', 's': 4},
    ])
    source = order.prepare(0, operation='potion')
    order.mark_submitted(source, at_index=0)
    order.consume_source(source, at_index=0)
    return order, source


def test_native_effects_may_drain_at_next_scope_boundary_before_its_first_input():
    order, source = draining_boundary()
    order.finish_effects(source, at_index=2, before_source=True)
    assert order.audit()[0]['finished_at'] == 2
    assert order.pending() == ()
    following = order.prepare(2, operation='map', mechanical=True)
    assert order.mark_submitted(following, at_index=2) == 1


@pytest.mark.parametrize('fault', ['implicit', 'late', 'new_submission', 'false_boundary'])
def test_scope_boundary_drain_does_not_allow_late_or_already_entered_scopes(fault):
    order, source = draining_boundary()
    at_index = 3 if fault == 'late' else 2
    if fault == 'new_submission':
        following = order.prepare(2, operation='map')
        with pytest.raises(ValueError, match='unfinished input crossed source scope'):
            order.mark_submitted(following, at_index=2)
        assert order.pending()[0] == source
        return
    elif fault == 'false_boundary':
        order = InputOrder([{'t': 'potion_used', 's': 1, 'floor': 1},
                            {'t': 'hit', 's': 2, 'floor': 2}])
        source = order.prepare(0, operation='potion')
        order.mark_submitted(source, at_index=0)
        order.consume_source(source, at_index=0)
        at_index = 1
    with pytest.raises(ValueError, match='crossed source scope'):
        order.finish_effects(source, at_index=at_index, before_source=fault != 'implicit')
    assert order.pending()[0] == source

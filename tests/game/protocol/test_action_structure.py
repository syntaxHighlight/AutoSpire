"""Shared action grammar at its public cursor and command boundary."""

import json

import pytest

from game.action_structure import ActionStructure, build_action_structure
from game.actions import ActionSpace
from game.observation import ProtocolError
from tests.game.protocol.test_actions import fixture


def test_ordinary_cursor_preserves_all_legal_prefixes_and_roundtrips() -> None:
    space = ActionSpace.from_response(fixture()['before'])
    structure = build_action_structure(space)
    for tokens, command in space.commands.items():
        cursor = structure.start()
        for j, token in enumerate(tokens):
            expected = tuple(sorted({path[j] for path in space.commands
                                     if path[:j] == tokens[:j] and len(path) > j}))
            assert structure.choices(cursor) == expected
            cursor = structure.advance(cursor, token)
        assert structure.choices(cursor) == ()
        assert structure.complete_command(cursor, revision=space.revision) == command
        path = structure.align_demonstration(tokens)
        assert path.tokens == tokens
    restored = ActionStructure.from_dict(json.loads(json.dumps(structure.to_dict())))
    assert restored.to_dict() == structure.to_dict()
    with pytest.raises(ProtocolError, match='another'):
        restored.choices(cursor)
    with pytest.raises(ProtocolError, match='stale'):
        structure.complete_command(cursor, revision='old')
    with pytest.raises(ProtocolError, match='illegal'):
        structure.advance(structure.start(), 'missing')


def test_forced_chain_owns_immutable_command_and_rejects_empty_or_ambiguous_spaces() -> None:
    command = {'cmd': 'action', 'action': 'end_turn', 'args': {}}
    space = ActionSpace('one', {('end_turn',): command})
    structure = build_action_structure(space)
    command['action'] = 'changed'
    forced, cursor = structure.advance_forced(structure.start())
    assert forced == ('end_turn',)
    assert structure.align_demonstration(forced).branching_positions == ()
    assert structure.complete_command(cursor, revision='one')['action'] == 'end_turn'
    with pytest.raises(ProtocolError, match='empty'):
        build_action_structure(ActionSpace('empty', {}))
    with pytest.raises(ProtocolError, match='ambiguous'):
        build_action_structure(ActionSpace('bad', {('end_turn',): {}, ('end_turn', 'x'): {}}))
    terminal = build_action_structure(ActionSpace('done', {}, terminal=True))
    assert terminal.choices(terminal.start()) == ()
    with pytest.raises(ProtocolError, match='terminal'):
        terminal.complete_command(terminal.start(), revision='done')


def test_compact_selection_preserves_order_cancel_constraints_and_large_candidates() -> None:
    from game.actions import CardSelection

    selection = CardSelection({'a': 2, 'b': 4, 'c': 8}, 2, 2, True)
    structure = build_action_structure(ActionSpace('select', {}, selection))
    start = structure.advance(structure.start(), 'select_cards')
    assert structure.choices(start) == ('a', 'b', 'c', 'finish')
    first = structure.advance(start, 'b')
    assert structure.choices(first) == ('a', 'c')
    with pytest.raises(ProtocolError, match='illegal'):
        structure.advance(first, 'finish')
    with pytest.raises(ProtocolError, match='illegal'):
        structure.advance(first, 'b')
    forced, done = structure.advance_forced(structure.advance(first, 'a'))
    assert forced == ('finish',)
    assert structure.complete_command(done, revision='select')['args'] == {'indices': '4,2'}
    canceled = structure.advance(start, 'finish')
    assert structure.complete_command(canceled, revision='select')['args'] == {'indices': ''}
    restored = ActionStructure.from_dict(json.loads(json.dumps(structure.to_dict())))
    for tokens in [('select_cards', 'b', 'a', 'finish'),
                   ('select_cards', 'a', 'b', 'finish')]:
        assert restored.align_demonstration(tokens).tokens == tokens
        assert restored.complete_command(restored.cursor(tokens), revision='select') == (
            structure.complete_command(structure.cursor(tokens), revision='select'))
    large = build_action_structure(ActionSpace('large', {}, CardSelection(
        {f'card-{i}': i for i in range(1000)}, 0, 500)))
    assert len(json.dumps(large.to_dict())) < 60000
    assert len(large.choices(large.advance(large.start(), 'select_cards'))) == 1001


def test_loaded_nodes_reject_corruption_and_selection_cursor_cannot_bypass_constraints() -> None:
    from dataclasses import replace

    from game.actions import CardSelection

    space = ActionSpace.from_response(fixture()['before'])
    structure = space.structure
    data = structure.to_dict()
    data['nodes'][0]['edges'][0][1] = 0
    with pytest.raises(ProtocolError, match='tree'):
        ActionStructure.from_dict(data)
    data = structure.to_dict()
    data['commands'][0]['command']['action'] = 'unknown'
    with pytest.raises(ProtocolError, match='native command'):
        ActionStructure.from_dict(data)
    with pytest.raises(ProtocolError, match='cursor'):
        structure.complete_command(replace(structure.start(), node=-1), revision=space.revision)
    selection = build_action_structure(ActionSpace('select', {}, CardSelection({'a': 0}, 1, 1)))
    for cursor in [replace(selection.start(), started=True, finished=True),
                   replace(selection.start(), selected=('a', 'a'), started=True, finished=True)]:
        with pytest.raises(ProtocolError, match='cursor'):
            selection.complete_command(cursor, revision='select')
    restored = ActionSpace.from_structure(ActionStructure.from_dict(structure.to_dict()))
    assert restored.structure.to_dict() == structure.to_dict()
    for tokens, command in space.commands.items():
        assert restored.command(tokens, revision=space.revision) == command


def test_duplicate_native_commands_do_not_create_ambiguous_roundtrips() -> None:
    command = {'cmd': 'action', 'action': 'play_card', 'args': {'card_index': 0}}
    with pytest.raises(ProtocolError, match='duplicate native command'):
        build_action_structure(ActionSpace('duplicate', {
            ('play_card', 'a'): command, ('play_card', 'b'): command}))
    space = ActionSpace('ordinary', {
        ('play_card', 'a'): command,
        ('play_card', 'b'): {'cmd': 'action', 'action': 'play_card', 'args': {'card_index': 1}},
    })
    data = space.structure.to_dict()
    data['commands'][1]['command'] = command
    with pytest.raises(ProtocolError, match='duplicate native command'):
        ActionStructure.from_dict(data)


@pytest.mark.parametrize(('action', 'reason', 'position'), [
    (('missing',), 'illegal', 0),
    (('play_card', 'missing'), 'illegal', 1),
    (('play_card',), 'incomplete', 1),
    ((), 'incomplete', 0),
])
def test_demonstration_alignment_reports_the_action_position(
    action: tuple[str, ...], reason: str, position: int,
) -> None:
    structure = build_action_structure(ActionSpace('demo', {('play_card', 'card-a'): {
        'cmd': 'action', 'action': 'play_card', 'args': {'card_index': 0}}}))
    with pytest.raises(ProtocolError, match=rf'{reason}.*action position {position}'):
        structure.align_demonstration(action)


def test_explicit_unordered_selection_uses_native_indices_and_survives_serialization() -> None:
    from game.selection_order import SELECTION_ORDER_SCHEMA

    raw = fixture()['before']
    raw['decision'] = 'card_select'
    raw['autospire']['legal_actions'] = []
    raw['autospire']['prompt'] = {
        'kind': 'card_select', 'min_select': 0, 'max_select': 2,
        'selection_order': 'unordered', 'selection_order_schema': SELECTION_ORDER_SCHEMA,
        'candidates': [{'ref': 'a', 'index': 10}, {'ref': 'z', 'index': 2}],
    }
    space = ActionSpace.from_response(raw)
    command = space.command(('select_cards', 'a', 'z', 'finish'), revision=space.revision)
    assert command['args'] == {'indices': '2,10'}
    assert space.tokens(command, revision=space.revision) == ('select_cards', 'z', 'a', 'finish')
    assert space.structure.selection_order == 'unordered'
    raw['autospire']['prompt']['candidates'].reverse()
    reordered = ActionSpace.from_response(raw)
    assert reordered.command(('select_cards', 'z', 'a', 'finish'), revision=space.revision) == command
    restored = ActionSpace.from_structure(ActionStructure.from_dict(space.structure.to_dict()))
    assert restored.selection is not None and restored.selection.selection_order == 'unordered'
    assert restored.command(('select_cards', 'z', 'a', 'finish'), revision=space.revision) == command


@pytest.mark.parametrize('order', ['ordered', 'unknown'])
def test_sequence_selection_preserves_demonstration_order_and_legacy_is_unknown(order: str) -> None:
    from game.selection_order import SELECTION_ORDER_SCHEMA

    raw = fixture()['before']
    raw['decision'] = 'card_select'
    raw['autospire']['legal_actions'] = []
    raw['autospire']['prompt'] = {
        'kind': 'card_select', 'min_select': 2, 'max_select': 2,
        'selection_order': order, 'selection_order_schema': SELECTION_ORDER_SCHEMA,
        'candidates': [{'ref': 'a', 'index': 10}, {'ref': 'z', 'index': 2}],
    }
    space = ActionSpace.from_response(raw)
    assert space.command(('select_cards', 'a', 'z', 'finish'), revision=space.revision)[
        'args'] == {'indices': '10,2'}
    legacy = space.structure.to_dict()
    legacy['schema'] = 'autospire-action-structure-v1'
    legacy['selection'].pop('selection_order')
    legacy['selection'].pop('selection_order_schema')
    assert ActionStructure.from_dict(legacy).selection_order == 'unknown'


@pytest.mark.parametrize('metadata', [
    {'selection_order_schema': None, 'selection_order': None},
    {'selection_order': 'unordered'},
    {'selection_order_schema': 'future', 'selection_order': 'unordered'},
    {'selection_order_schema': 'autospire-selection-order-v1', 'selection_order': 'guess'},
])
def test_selection_rejects_unversioned_or_invalid_semantics(metadata: dict[str, object]) -> None:
    from game.actions import CardSelection

    with pytest.raises(ProtocolError, match='selection order'):
        CardSelection.parse({'candidates': [], 'min_select': 0, 'max_select': 0, **metadata})

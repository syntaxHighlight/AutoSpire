"""Compare dispatched validation with the original complete oneOf validator."""

from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from replay import ir

_ACTIONS: list[tuple[str, dict[str, int | str]]] = [
    ('choose_option', {'option_index': 0}),
    ('select_map_node', {'col': 0, 'row': 0}),
    ('play_card', {'card_index': 0}),
    ('use_potion', {'potion_index': 0}),
    ('discard_potion', {'potion_index': 0}),
    ('buy_card', {'card_index': 0}),
    ('buy_relic', {'relic_index': 0}),
    ('buy_potion', {'potion_index': 0}),
    ('take_reward', {'reward_index': 0}),
    ('skip_reward', {'reward_index': 0}),
    ('select_card_reward', {'card_index': 0}),
    ('select_bundle', {'bundle_index': 0}),
    ('select_cards', {'indices': ''}),
    ('end_turn', {}), ('leave_room', {}), ('leave_rewards', {}), ('remove_card', {}),
]


def program(instructions: object) -> dict[str, Any]:
    return dict(format=ir.FORMAT, start=dict(
        cmd='start_run', character='Ironclad', seed='dispatch-test', ascension=0,
        first_act='UNDERDOCKS', unlock_profile='all', replay_checkpoints=True,
        replay_evidence=True, replay_reconstruction=True, replay_reward_checkpoints=False),
        instructions=instructions)


def outcome(candidate: dict[str, Any], *, reference: bool) -> str | None:
    try:
        if reference:
            # Keep the production format and logical-save checks on both sides;
            # replace only structural validation with its original implementation.
            with patch.object(ir, '_validate_structure', ir._VALIDATOR.validate, create=True):
                ir.validate_program(candidate)
        else:
            ir.validate_program(candidate)
    except ValueError as error:
        message = str(error)
        return 'schema' if message.startswith('IR structure invalid:') else message
    return None


def assert_equivalent(candidate: dict[str, Any], *, accepted: bool | None = None) -> None:
    original = deepcopy(candidate)
    expected = outcome(candidate, reference=True)
    assert outcome(candidate, reference=False) == expected
    if accepted is not None:
        assert (expected is None) == accepted
    assert candidate == original


def test_valid_instructions_do_not_visit_the_complete_oneof_validator() -> None:
    instructions = [dict(op='action', action=name, args=args) for name, args in _ACTIONS]
    instructions += [dict(op='capture', name='save', mode='room'), dict(op='restore', name='save')]
    with patch.object(ir, '_VALIDATOR') as original:
        original.validate.side_effect = AssertionError('complete oneOf traversal')
        ir.validate_program(program(instructions))


def test_original_oneof_branches_have_distinct_required_discriminators() -> None:
    keys: set[tuple[str, str | None]] = set()
    for branch in ir._INSTRUCTION_SCHEMA['oneOf']:
        assert branch['type'] == 'object'
        assert 'op' in branch['required']
        op = branch['properties']['op']['const']
        assert isinstance(op, str)
        action = None
        if op == 'action':
            assert 'action' in branch['required']
            action = branch['properties']['action']['const']
            assert isinstance(action, str)
        else:
            assert 'action' not in branch['properties']
        key = (op, action)
        assert key not in keys
        keys.add(key)
    assert keys == set(ir._BRANCH_VALIDATORS)


@pytest.mark.parametrize(('name', 'args'), _ACTIONS)
def test_all_action_branches_and_instruction_fields(name: str, args: dict[str, int | str]) -> None:
    instruction: dict[str, Any] = dict(op='action', action=name, args=args)
    assert_equivalent(program([instruction]), accepted=True)
    assert_equivalent(program([{**instruction, 'metadata': {'nested': [None, True, {}]}}]),
                      accepted=True)
    for field in ('op', 'action', 'args'):
        assert_equivalent(program([{k: v for k, v in instruction.items() if k != field}]),
                          accepted=False)
    invalid_fields: tuple[dict[str, object], ...] = (
        {'extra': 0}, {'metadata': None}, {'metadata': []},
        {'args': {**args, 'unknown': 0}}, {'args': []}, {'args': None})
    for changes in invalid_fields:
        assert_equivalent(program([{**instruction, **changes}]), accepted=False)
    for field in args:
        assert_equivalent(program([{**instruction, 'args': {k: v for k, v in args.items()
                                                           if k != field}}]), accepted=False)


@pytest.mark.parametrize(('name', 'args'), _ACTIONS)
@pytest.mark.parametrize('value', [None, True, False, -1, 0, 0.0, 1.5, 2**31 - 1, 2**31,
                                  '', '0', '0,2', '1\n', '-1', '١', [], {}])
def test_argument_boundaries_match_original_schema(
    name: str, args: dict[str, int | str], value: object,
) -> None:
    for field in args:
        assert_equivalent(program([dict(op='action', action=name, args={**args, field: value})]))
    for field in ('target_index',):
        assert_equivalent(program([dict(op='action', action=name, args={**args, field: value})]))


@pytest.mark.parametrize('instruction', [
    None, True, 1, [], '', {}, {'op': 'unknown'}, {'op': []}, {'op': {}}, {'op': True},
    {'op': 'action'}, {'op': 'action', 'action': 'unknown', 'args': {}},
    {'op': 'action', 'action': [], 'args': {}},
    {'op': 'action', 'action': {}, 'args': {}},
    {'op': 'action', 'action': None, 'args': {}},
    {'op': 'action', 'action': True, 'args': {}},
    {'op': 'capture', 'name': 'save', 'mode': 'unknown'},
    {'op': 'capture', 'name': 'save', 'mode': 'room', 'extra': 1},
    {'op': 'capture', 'name': 'save'}, {'op': 'capture', 'mode': 'room'},
    {'op': 'restore', 'name': 'save', 'extra': 1}, {'op': 'restore'},
])
def test_malformed_instruction_dispatch_is_rejected(instruction: object) -> None:
    assert_equivalent(program([instruction]), accepted=False)


@pytest.mark.parametrize('instructions', [None, {}, (), [], 'actions', 1, True])
def test_instruction_array_constraints(instructions: object) -> None:
    assert_equivalent(program(instructions), accepted=False)


def test_program_and_start_constraints() -> None:
    valid = program([dict(op='action', action='end_turn', args={})])
    for field in ('format', 'start', 'instructions'):
        assert_equivalent({k: v for k, v in valid.items() if k != field}, accepted=False)
    assert_equivalent({**valid, 'extra': 0}, accepted=False)
    assert_equivalent({**valid, 'metadata': {'anything': [1, None]}}, accepted=True)
    assert_equivalent({**valid, 'metadata': []}, accepted=False)
    for field in valid['start']:
        assert_equivalent({**valid, 'start': {k: v for k, v in valid['start'].items()
                                            if k != field}}, accepted=False)
    start_values: dict[str, list[object]] = {
        'ascension': [-1, 0, 0.0, True, 10, 11, '0'],
        'replay_checkpoints': [True, False, 1, None],
        'replay_evidence_profile': ['full', 'core_v1', 'unknown', None],
        'replay_locked_epochs': [[], ['COLORLESS5_EPOCH'], ['unknown'],
                                 ['RELIC1_EPOCH', 'RELIC1_EPOCH'], None],
        'extra': [True],
    }
    for field, values in start_values.items():
        for value in values:
            assert_equivalent({**valid, 'start': {**valid['start'], field: value}})


@pytest.mark.parametrize('mode', ['room', 'reward', 'event'])
def test_capture_modes_and_save_semantics(mode: str) -> None:
    capture = dict(op='capture', name='a', mode=mode)
    restore = dict(op='restore', name='a')
    assert_equivalent(program([capture, restore, restore]), accepted=True)
    assert_equivalent(program([capture, capture]), accepted=False)
    assert_equivalent(program([restore]), accepted=False)
    assert_equivalent(program([capture, dict(op='capture', name='b', mode=mode), restore,
                               dict(op='restore', name='b')]), accepted=False)
    assert_equivalent(program([capture, dict(op='capture', name='b', mode=mode), restore,
                               dict(op='capture', name='b', mode=mode)]), accepted=False)


def test_existing_nested_ir_fixture() -> None:
    import json

    candidate = json.loads((Path(__file__).parents[1] /
                            'fixtures/replay/ir-v5-nested.json').read_text())
    assert_equivalent(candidate, accepted=True)

"""Classify recorder rows and freeze source choices without native references."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

RecordRole = Literal['input', 'choice_result', 'offer', 'effect', 'control']
type InputKey = tuple[int, str]


@dataclass(frozen=True, slots=True)
class SourceRecord:
    role: RecordRole
    kind: str
    source_index: int
    source_sequence: int | None
    original_type: str


def classify_source(
    row: dict[str, Any], index: int, *, card_reward: bool = False,
    special_card_reward: bool = False,
) -> SourceRecord:
    """Classify source syntax; contextual reward flags require the caller's proof.

    An offer is never an input. A choice-bearing result can require execution,
    or merely confirm an input already submitted before its effects. Automatic
    plays and nonhuman picks only describe native effects.
    """
    if type(index) is not int or index < 0:
        raise ValueError('source input: invalid source position')
    t = row.get('t')
    if not isinstance(t, str) or not t:
        raise ValueError('source input: invalid record type')
    role: RecordRole = 'effect'
    kind = t
    if t == 'decision':
        role = 'offer'
    elif t == 'play':
        automatic = row.get('auto') or row.get('play_index', 0) > 0
        role, kind = ('effect', 'automatic_play') if automatic else ('input', 'manual_play')
    elif t == 'end_turn' and row.get('side') == 'player':
        role, kind = 'input', 'end_turn'
    elif t == 'pick' and row.get('selector') == 'human':
        role, kind = 'input', 'selection'
    elif t == 'potion_start':
        role, kind = 'input', 'potion'
    elif t == 'potion_used':
        kind = 'potion'
    elif t == 'potion_dropped':
        role, kind = 'choice_result', 'potion_discard'
    elif t in {'buy', 'rest'}:
        role = 'choice_result'
    elif t == 'outcome' and row.get('decision_type') == 'card_reward' and row.get('outcome') == 'skip':
        role, kind = 'choice_result', 'reward_skip'
    elif t == 'outcome' and row.get('outcome') == 'chosen':
        operation = {'event': 'event', 'map_node': 'map'}.get(row.get('decision_type'))
        if operation is not None:
            role, kind = 'choice_result', operation
    elif t == 'resolve' and row.get('reward_kind') in {
        'GoldReward', 'PotionReward', 'RelicReward', 'CardRemovalReward', 'SpecialCardReward',
    }:
        role, kind = 'choice_result', 'reward'
    elif t == 'acquire' and (row.get('source') == 'reward' or card_reward):
        role, kind = 'choice_result', 'card_reward'
    elif t == 'acquire' and special_card_reward:
        role, kind = 'choice_result', 'special_card'
    elif t in {
        'header', 'act', 'room', 'room_exit', 'combat_start', 'combat_end', 'resume',
        'replay_resume', 'replay_pause', 'gap', 'end', 'console',
    }:
        role = 'control'
    sequence = row.get('s')
    if sequence is not None and type(sequence) is not int:
        raise ValueError('source input: invalid source sequence')
    return SourceRecord(role, kind, index, sequence, t)


def source_parameters(parameters: dict[str, Any]) -> str:
    """Freeze source parameters; engine references and submitted tokens stay separate."""
    def check(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if not isinstance(key, str) or key in {'ref', 'tokens'} or key.endswith('_ref'):
                    raise ValueError('source input: native reference in source parameters')
                check(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                check(child)
    check(parameters)
    return json.dumps(parameters, sort_keys=True, separators=(',', ':'), allow_nan=False)


@dataclass(frozen=True, slots=True)
class SourceInput:
    """Immutable source attribution and planned execution bounds.

    mechanical inputs still execute in the engine. A derived record is satisfied
    separately by InputOrder.satisfy_from_parent, and does not execute again.
    """

    operation: str
    source_index: int
    source_sequence: int | None
    submit_before_index: int
    completion_index: int
    parent: InputKey | None = None
    mechanical: bool = False
    scope: tuple[Any, ...] = ()
    parameters_json: str = '{}'

    def __post_init__(self):
        if not isinstance(self.operation, str) or not self.operation:
            raise ValueError('source input: missing operation')
        if any(type(index) is not int or index < 0 for index in (
            self.source_index, self.submit_before_index, self.completion_index,
        )):
            raise ValueError('source input: invalid source position')
        if type(self.mechanical) is not bool:
            raise ValueError('source input: invalid mechanical flag')
        if self.source_sequence is not None and type(self.source_sequence) is not int:
            raise ValueError('source input: invalid source sequence')
        if not isinstance(self.scope, tuple):
            raise ValueError('source input: scope must be immutable')
        hash(self.scope)
        if self.parent is not None and (
            not isinstance(self.parent, tuple) or len(self.parent) != 2
            or type(self.parent[0]) is not int or self.parent[0] < 0
            or not isinstance(self.parent[1], str) or not self.parent[1]
        ):
            raise ValueError('source input: invalid parent identity')
        parameters = json.loads(self.parameters_json)
        if not isinstance(parameters, dict):
            raise ValueError('source input: parameters must be an object')
        object.__setattr__(self, 'parameters_json', source_parameters(parameters))

    @property
    def key(self) -> InputKey:
        return self.source_index, self.operation

    @property
    def parameters(self) -> dict[str, Any]:
        return json.loads(self.parameters_json)

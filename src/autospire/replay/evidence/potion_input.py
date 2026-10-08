"""Common evidence for an actual potion input, independent of potion effects.

Legacy source rows identify a kind, not an inventory instance. Resolve that
ambiguity before constructing the legal command; effect adapters only describe
which target and effect histories their source window can prove.
"""
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from autospire.game.actions import ActionSpace
from autospire.replay.evidence.potion_marker import _same_json


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class PotionInput:
    ref: str
    kind: str
    index: int
    target_type: str
    command: tuple[str, ...]
    revision: str


def resolve_potion_input(
    state: Mapping[str, Any], *, kind: str, expected_potions: Counter[str],
    label: str, target_ref: str | None = None, target_type: str | None = None,
) -> PotionInput:
    inventory = state['autospire']['potions']
    _require(Counter(p['kind'].split('.', 1)[1] for p in inventory) == expected_potions,
             label + ' inventory mismatch')
    instances = [p for p in inventory if p['kind'] == kind]
    _require(len(instances) == 1, 'ambiguous ' + label + ' instance')
    potion = instances[0]
    _require(isinstance(potion.get('ref'), str) and bool(potion['ref'])
             and type(potion.get('index')) is int and potion['index'] >= 0
             and sum(p['ref'] == potion['ref'] for p in inventory) == 1
             and sum(p['index'] == potion['index'] for p in inventory) == 1,
             label + ' inventory identity mismatch')
    _require(target_type is None or potion.get('target_type') == target_type,
             label + ' unsupported target')
    tokens: tuple[str, ...] = ('use_potion', potion['ref'])
    args = {'potion_index': potion['index']}
    if target_ref is not None:
        targets = [e for e in state['autospire']['enemies'] if e['ref'] == target_ref]
        _require(len(targets) == 1 and type(targets[0].get('index')) is int
                 and targets[0]['index'] >= 0
                 and sum(e['index'] == targets[0]['index']
                         for e in state['autospire']['enemies']) == 1,
                 label + ' target identity mismatch')
        tokens += (target_ref,)
        args['target_index'] = targets[0]['index']
    space = ActionSpace.from_response(dict(state))
    command = space.command(tokens, revision=space.revision)
    _require(command.get('args') == args, label + ' command mismatch')
    return PotionInput(potion['ref'], potion['kind'], potion['index'],
                       potion.get('target_type', ''), tokens, space.revision)


def validate_potion_removal(
    before: Mapping[str, Any], after: Mapping[str, Any], *,
    potion_ref: str, potion_kind: str, potion_index: int, label: str,
) -> None:
    inventory = before['autospire']['potions']
    instances = [p for p in inventory if p['ref'] == potion_ref]
    _require(len(instances) == 1 and instances[0]['kind'] == potion_kind
             and type(instances[0]['index']) is int and instances[0]['index'] == potion_index,
             label + ' lost its instance')
    remaining = [p for p in inventory if p['ref'] != potion_ref]
    _require(_same_json(after['autospire']['potions'],
                       [{**p, 'index': i} for i, p in enumerate(remaining)]),
             label + ' inventory removal mismatch')


def validate_potion_history_changes(
    before: Mapping[str, Any], after: Mapping[str, Any], *,
    allowed: set[str], label: str,
) -> None:
    """Effects may append allowed streams; all other evidence remains exact.

    Capability and epoch fields are deliberately checked with the unchanged
    histories, including adapters whose old engines lack a potion-use marker.
    Final resource equality cannot prove absence of a hidden native write.
    """
    old, new = before['replay_evidence'], after['replay_evidence']
    _require(_same_json({k: v for k, v in old.items() if k not in allowed},
                        {k: v for k, v in new.items() if k not in allowed}),
             label + ' changed unrelated native history')
    for key in allowed:
        if key not in old and key not in new:
            continue
        a, b = old.get(key), new.get(key)
        _require(isinstance(a, list) and isinstance(b, list)
                 and len(b) >= len(a) and _same_json(b[:len(a)], a),
                 label + ' native history prefix mismatch: ' + key)


def validate_potion_resources(
    before: Mapping[str, Any], after: Mapping[str, Any], *,
    public_fields: tuple[str, ...], canonical_fields: tuple[str, ...], label: str,
) -> None:
    """Check the resource domains an effect adapter declares unchanged.

    Inventory is checked by instance removal; adapter-specific effects are
    checked separately against their own native journals.
    """
    _require(_same_json(before.get('round'), after.get('round'))
             and _same_json(before.get('context'), after.get('context'))
             and _same_json({k: v for k, v in before['player'].items() if k != 'potions'},
                            {k: v for k, v in after['player'].items() if k != 'potions'})
             and all(_same_json(before.get(k), after.get(k)) for k in public_fields)
             and all(k in before['autospire'] and k in after['autospire']
                     and _same_json(before['autospire'][k], after['autospire'][k])
                     for k in canonical_fields),
             label + ' changed unrelated resources')

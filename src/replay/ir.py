"""Portable commands and load-time structural validation, without execution policy."""

from typing import Any, Literal, NotRequired, TypedDict

from jsonschema import Draft202012Validator, ValidationError  # type: ignore[import-untyped]

FORMAT = 'autospire-replay-ir-v5'


class Action(TypedDict):
    op: Literal['action']
    action: str
    args: dict[str, int | str]
    metadata: NotRequired[dict[str, Any]]


class Capture(TypedDict):
    op: Literal['capture']
    name: str
    mode: Literal['room', 'reward', 'event']
    metadata: NotRequired[dict[str, Any]]


class Restore(TypedDict):
    op: Literal['restore']
    name: str
    metadata: NotRequired[dict[str, Any]]


Instruction = Action | Capture | Restore


def _object(properties: dict[str, Any], *, metadata: bool = False) -> dict[str, Any]:
    result = dict(type='object', properties=properties, required=list(properties),
                  additionalProperties=False)
    if metadata:
        properties['metadata'] = {'type': 'object'}
    return result


_TEXT = {'type': 'string', 'minLength': 1}
_START = _object({
    'cmd': {'const': 'start_run'}, 'character': _TEXT, 'seed': _TEXT,
    'ascension': {'type': 'integer', 'minimum': 0, 'maximum': 10},
    'first_act': _TEXT, 'unlock_profile': {'const': 'all'},
    'replay_checkpoints': {'const': True}, 'replay_evidence': {'const': True},
    'replay_reconstruction': {'type': 'boolean'},
    'replay_reward_checkpoints': {'type': 'boolean'},
})
# Optional explicit construction input; old all-unlocked programs remain valid.
_START['properties']['replay_locked_epochs'] = {
    'type': 'array', 'uniqueItems': True, 'maxItems': 51,
    'items': {'type': 'string', 'pattern': r'^(?:(?:IRONCLAD[2-7]|(?:SILENT|REGENT|NECROBINDER|DEFECT)[1-7])|RELIC[1-5]|COLORLESS[1-5]|POTION[12]|EVENT[1-3]|DARV|OROBAS)_EPOCH$'},
}
_START["properties"]["replay_evidence_profile"] = {"enum": ["full", "core_v1"]}
_INDEX = {'type': 'integer', 'minimum': 0, 'maximum': 2**31 - 1}
_ARGS: dict[str, dict[str, Any]] = {
    'choose_option': {'option_index': _INDEX},
    'select_map_node': {'col': _INDEX, 'row': _INDEX},
    'play_card': {'card_index': _INDEX}, 'use_potion': {'potion_index': _INDEX},
    'discard_potion': {'potion_index': _INDEX},
    'buy_card': {'card_index': _INDEX}, 'buy_relic': {'relic_index': _INDEX},
    'buy_potion': {'potion_index': _INDEX}, 'take_reward': {'reward_index': _INDEX},
    'skip_reward': {'reward_index': _INDEX}, 'select_card_reward': {'card_index': _INDEX},
    'select_bundle': {'bundle_index': _INDEX},
    'select_cards': {'indices': {'type': 'string', 'pattern': r'^(?:[0-9]+(?:,[0-9]+)*)?$'}},
    'end_turn': {}, 'leave_room': {}, 'leave_rewards': {}, 'remove_card': {},
}
_ACTIONS = []
for _name, _args in _ARGS.items():
    _arguments = _object(dict(_args))
    if _name in {'play_card', 'use_potion'}:
        _arguments['properties']['target_index'] = _INDEX
    _ACTIONS.append(_object({'op': {'const': 'action'}, 'action': {'const': _name},
                             'args': _arguments}, metadata=True))

_SCHEMA = _object({
    'format': {'const': FORMAT}, 'start': _START,
    'instructions': {'type': 'array', 'minItems': 1, 'items': {'oneOf': [
        *_ACTIONS,
        _object({'op': {'const': 'capture'}, 'name': _TEXT,
                 'mode': {'enum': ['room', 'reward', 'event']}}, metadata=True),
        _object({'op': {'const': 'restore'}, 'name': _TEXT}, metadata=True),
    ]}},
}, metadata=True)
_VALIDATOR = Draft202012Validator(_SCHEMA)
# Every oneOf branch has a distinct (op, action) discriminator. Keep the
# original schemas/validator intact and cache validators for those exact branches.
_INSTRUCTION_SCHEMA = _SCHEMA['properties']['instructions']['items']
_INSTRUCTION_VALIDATOR = _VALIDATOR.evolve(schema=_INSTRUCTION_SCHEMA)
_BRANCH_VALIDATORS = {
    (branch['properties']['op']['const'],
     branch['properties'].get('action', {}).get('const')): _VALIDATOR.evolve(schema=branch)
    for branch in _INSTRUCTION_SCHEMA['oneOf']
}
_ENVELOPE_VALIDATOR = _VALIDATOR.evolve(schema={
    **_SCHEMA, 'properties': {
        **_SCHEMA['properties'], 'instructions': {
            **_SCHEMA['properties']['instructions'], 'items': {},
        },
    },
})


def _validate_structure(program: dict[str, Any]) -> None:
    _ENVELOPE_VALIDATOR.validate(program)
    for instruction in program['instructions']:
        validator = _INSTRUCTION_VALIDATOR
        if isinstance(instruction, dict):
            op = instruction.get('op')
            action = instruction.get('action') if op == 'action' else None
            if isinstance(op, str) and (action is None or isinstance(action, str)):
                validator = _BRANCH_VALIDATORS.get((op, action), validator)
        # Unknown/malformed discriminators still go through the original oneOf.
        validator.validate(instruction)


def validate_program(program: dict[str, Any]) -> None:
    if program.get('format') != FORMAT:
        raise ValueError('unsupported replay IR version; v5 required')
    try:
        _validate_structure(program)
    except ValidationError as exc:
        raise ValueError('IR structure invalid: ' + exc.message) from exc
    defined: set[str] = set()
    live: list[str] = []
    for instruction in program['instructions']:
        if instruction['op'] == 'capture':
            name = instruction['name']
            if name in defined:
                raise ValueError('duplicate logical save')
            defined.add(name)
            live.append(name)
        elif instruction['op'] == 'restore':
            name = instruction['name']
            if name not in live:
                raise ValueError('missing or abandoned logical save')
            live = live[:live.index(name) + 1]

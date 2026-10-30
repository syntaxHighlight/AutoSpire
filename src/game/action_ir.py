"""Public action arguments, independent of engine indices and model layouts."""

from dataclasses import dataclass

from game.wire import ProtocolError

ACTION_IR_SCHEMA = 'autospire-action-ir-v1'
REFERENCE_ROLES = {
    'play_card': 'source', 'use_potion': 'source', 'discard_potion': 'source',
    'choose_option': 'choice', 'buy_card': 'shop_entry', 'buy_relic': 'shop_entry',
    'buy_potion': 'shop_entry', 'remove_card': 'shop_entry', 'leave_room': 'choice',
    'take_reward': 'reward', 'skip_reward': 'reward', 'select_card_reward': 'reward_card',
    'select_reward_alternative': 'reward_alternative', 'select_bundle': 'bundle',
    'select_map_node': 'map_node',
}
CRYSTAL_TOOLS = ('small', 'big')


@dataclass(frozen=True)
class ActionParameter:
    role: str
    reference: str | None = None
    value: str | int | None = None

    def to_dict(self) -> dict[str, str | int]:
        if self.reference is not None:
            if self.value is not None:
                raise ProtocolError('action parameter cannot have both reference and value')
            return {'role': self.role, 'ref': self.reference}
        if self.value is None:
            raise ProtocolError('action parameter requires a reference or value')
        return {'role': self.role, 'value': self.value}

    @classmethod
    def from_dict(cls, data: object) -> 'ActionParameter':
        if not isinstance(data, dict) or not isinstance(data.get('role'), str):
            raise ProtocolError('invalid action parameter')
        role = data['role']
        if set(data) == {'role', 'ref'}:
            reference = data['ref']
            if role not in {*REFERENCE_ROLES.values(), 'target', 'selected'} or not isinstance(
                    reference, str) or not reference:
                raise ProtocolError('invalid action reference parameter')
            return cls(role, reference)
        if set(data) == {'role', 'value'}:
            value = data['value']
            if role == 'tool' and isinstance(value, str) and value in CRYSTAL_TOOLS:
                return cls(role, value=value)
            if role in {'x', 'y'} and type(value) is int and value >= 0:
                return cls(role, value=value)
        raise ProtocolError('invalid action value parameter')


def action_parameters(operation: str, references: tuple[str, ...]
                      ) -> tuple[ActionParameter, ...]:
    """Assign the engine's ordinary argument roles, without model-specific names."""
    if not references:
        return ()
    role = REFERENCE_ROLES.get(operation)
    if role is None or len(references) > (2 if operation in {'play_card', 'use_potion'} else 1):
        raise ProtocolError('invalid action parameter references')
    return (ActionParameter(role, references[0]), *(
        (ActionParameter('target', references[1]),) if len(references) == 2 else ()))


def validate_parameters(operation: str, references: tuple[str, ...],
                        parameters: tuple[ActionParameter, ...]) -> None:
    for parameter in parameters:
        ActionParameter.from_dict(parameter.to_dict())
    ordinary = action_parameters(operation, references)
    if parameters == ordinary:
        return
    if (operation != 'choose_option' or parameters[:len(ordinary)] != ordinary
            or tuple(item.role for item in parameters[len(ordinary):]) != ('tool', 'x', 'y')):
        raise ProtocolError('action parameter roles do not match the public action')


def crystal_coordinates(parameters: tuple[ActionParameter, ...]
                        ) -> tuple[int, int, int] | None:
    if len(parameters) != 4 or parameters[1].role != 'tool':
        return None
    tool, x, y = (item.value for item in parameters[1:])
    if not isinstance(tool, str) or type(x) is not int or type(y) is not int:
        raise ProtocolError('invalid Crystal action coordinates')
    return CRYSTAL_TOOLS.index(tool), x, y

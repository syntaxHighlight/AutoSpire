"""Public Crystal tool/coordinate semantics, independent of tensor backends."""

from dataclasses import dataclass

from game.action_ir import crystal_coordinates
from game.action_structure import ActionStructure
from game.observation import ProtocolError

COORDINATE_ROLES = ('tool', 'x', 'y')


@dataclass(frozen=True)
class CrystalActions:
    clicks: dict[str, tuple[int, int, int]]


def crystal_actions(structure: ActionStructure) -> CrystalActions | None:
    """Keep the exact legal tool/cell relation supplied by public action IR."""
    clicks = {tokens[1]: coordinates
              for (tokens, _), parameters in zip(structure.commands, structure.parameters, strict=True)
              if (coordinates := crystal_coordinates(parameters)) is not None}
    if not clicks:
        return None
    if len(set(clicks.values())) != len(clicks):
        raise ProtocolError('repeated Crystal tool coordinate')
    return CrystalActions(clicks)


def coordinate_token(role: str, value: int) -> str:
    return f'<flow:{role}:{value}>'


def coordinate_value(token: str, role: str) -> int | None:
    prefix = f'<flow:{role}:'
    return int(token[len(prefix):-1]) if token.startswith(prefix) and token.endswith('>') else None

"""Public Crystal tool/coordinate semantics, independent of tensor backends."""

from dataclasses import dataclass

import numpy as np

from encoding.arrays import ArrayDecimal, ArraySceneInput
from encoding.scene_input import SceneInput
from encoding.vocabulary import Vocabulary
from game.observation import ProtocolError

TOOLS = ('crystal_sphere_small', 'crystal_sphere_big')
CONTEXT = 'EVENT.CRYSTAL_SPHERE:minigame'
COORDINATE_ROLES = ('tool', 'x', 'y')


@dataclass(frozen=True)
class CrystalActions:
    clicks: dict[str, tuple[int, int, int]]
    width: int
    height: int


def crystal_actions(scene: SceneInput | ArraySceneInput, vocabulary: Vocabulary
                    ) -> CrystalActions | None:
    """Read exact normalized public coordinates; retain every board/tool entity.

    Cell fields and resources are encoded by the same local attachment encoder
    as ordinary subjects. This metadata only supplies structured action slots;
    it never exposes hidden cells or substitutes references for coordinates.
    """
    if scene.scene_type != 'event_choice':
        return None
    arrays = scene if isinstance(scene, ArraySceneInput) else ArraySceneInput.from_scene(scene, vocabulary)
    choices = arrays.groups.get('choice')
    if choices is None:
        return None
    decoders = {field: {index: value for value, index in vocabulary.category_indices[field].items()}
                for field in ('choice:kind', 'choice:context', 'attribute:kind')
                if field in vocabulary.category_indices}
    board: dict[int, int] = {}
    for location, categories in zip(np.asarray(choices.locations).tolist(),
                                     np.asarray(choices.categories).tolist(), strict=True):
        kind = decoders['choice:kind'][categories[0]]
        context = decoders['choice:context'][categories[2]]
        if kind in TOOLS and context == CONTEXT:
            board[location] = TOOLS.index(kind)
    if not board:
        return None
    attributes = arrays.groups.get('attribute')
    if attributes is None or not isinstance(attributes.numbers.get('amount'), ArrayDecimal):
        raise ProtocolError('Crystal board requires public coordinate attributes')
    amount = attributes.numbers['amount']
    assert isinstance(amount, ArrayDecimal)
    coefficients, signs = np.asarray(amount.coefficient), np.asarray(amount.sign)
    scales, statuses = np.asarray(amount.scale), np.asarray(amount.status)
    values: dict[int, tuple[str, int | None]] = {}
    for row, location in enumerate(np.asarray(attributes.locations).tolist()):
        name = decoders['attribute:kind'][int(np.asarray(attributes.categories)[row, 0])]
        value = None
        if int(statuses[row]) == 0:
            low, high = coefficients[row]
            coefficient = int(high) * 10**15 + int(low)
            divisor = 10**int(scales[row])
            if coefficient % divisor == 0:
                value = (coefficient // divisor) * (int(signs[row]) - 1)
        values[location] = name, value
    fields: dict[int, dict[str, int | None]] = {location: {} for location in board}
    attachment = vocabulary.relations.index('attribute_of')
    for source, relation, target in np.asarray(arrays.relations).tolist():
        if relation == attachment and target in fields:
            name, value = values[source]
            if name in fields[target]:
                raise ProtocolError('duplicate Crystal public cell attribute')
            fields[target][name] = value
    clicks = {}
    dimensions = set()
    for location, tool in board.items():
        attributes_by_name = fields[location]
        coordinates = [attributes_by_name.get(name) for name in ('grid_x', 'grid_y', 'grid_width', 'grid_height')]
        if any(value is None for value in coordinates):
            raise ProtocolError('Crystal coordinates must be known public integers')
        x, y, width, height = (int(value) for value in coordinates if value is not None)
        if not (0 <= x < width and 0 <= y < height):
            raise ProtocolError('Crystal coordinate outside the public board')
        dimensions.add((width, height))
        clicks[arrays.references[location]] = tool, x, y
    if len(dimensions) != 1 or len(set(clicks.values())) != len(clicks):
        raise ProtocolError('inconsistent Crystal board dimensions or repeated tool coordinate')
    width, height = next(iter(dimensions))
    return CrystalActions(clicks, width, height)


def coordinate_token(role: str, value: int) -> str:
    return f'<flow:{role}:{value}>'


def coordinate_value(token: str, role: str) -> int | None:
    prefix = f'<flow:{role}:'
    return int(token[len(prefix):-1]) if token.startswith(prefix) and token.endswith('>') else None

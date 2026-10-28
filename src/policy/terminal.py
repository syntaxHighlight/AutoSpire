"""Retained terminal evidence, independent of model or tensor runtime."""

from encoding.arrays import ArraySceneInput
from encoding.vocabulary import Vocabulary
from game.observation import Observation, ProtocolError


def terminal_result(observation: Observation | ArraySceneInput,
                    vocabulary: Vocabulary) -> float | None:
    """Read only retained terminal evidence, never infer from interruption."""
    if isinstance(observation, Observation):
        kinds = [entity.categories.get('kind') for entity in observation.entities
                 if entity.entity_type == 'terminal']
    else:
        group = observation.groups.get('terminal')
        if group is None or not len(group.locations):
            return None
        categories = vocabulary.categories.get('terminal:kind', ())
        kinds = [categories[int(row[0])] for row in group.categories]
    if not kinds:
        return None
    if len(kinds) != 1 or kinds[0] not in ('victory', 'defeat'):
        raise ProtocolError('invalid retained terminal evidence')
    return float(kinds[0] == 'victory')

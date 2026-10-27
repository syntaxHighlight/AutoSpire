"""Shared scalar remaining-return predictions at Scene and Action positions."""

from dataclasses import dataclass

from torch import Tensor, nn

from encoding.arrays import ArraySceneInput
from encoding.tensors import Vocabulary
from game.observation import Observation, ProtocolError
from policy.complete_action import SwiGLU


@dataclass(frozen=True)
class ValuePrediction:
    """One unconstrained remaining-return regression per valid history position.

    Its statistical target follows the training loss: half-MSE fits the
    conditional mean, while Huber fits a robust location of observed returns.
    """

    values: Tensor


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


class ValueHead(nn.Module):
    def __init__(self, dimension: int, input_dimension: int | None = None) -> None:
        super().__init__()
        input_dimension = dimension if input_dimension is None else input_dimension
        self.input = (nn.Identity() if input_dimension == dimension else
                      nn.Linear(input_dimension, dimension, bias=False))
        self.hidden = SwiGLU(dimension)
        self.output = nn.Linear(dimension, 1)

    def forward(self, hidden: Tensor) -> Tensor:
        result: Tensor = self.output(self.hidden(self.input(hidden)))
        return result.squeeze(-1)

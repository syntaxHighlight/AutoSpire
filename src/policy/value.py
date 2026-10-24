"""Shared outcome predictions and their four-output disagreement diagnostic."""

from dataclasses import dataclass

from torch import Tensor, nn

from encoding.arrays import ArraySceneInput
from encoding.tensors import Vocabulary
from game.observation import Observation, ProtocolError
from policy.complete_action import SwiGLU


@dataclass(frozen=True)
class ValuePrediction:
    """Four logits per valid history position, independent of result labels."""

    logits: Tensor

    @property
    def probabilities(self) -> Tensor:
        return self.logits.float().sigmoid()

    @property
    def mean(self) -> Tensor:
        return self.probabilities.mean(dim=-1)

    @property
    def variance(self) -> Tensor:
        # A disagreement signal, not a calibrated measure of data coverage.
        return self.probabilities.var(dim=-1, correction=0)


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
        self.output = nn.Linear(dimension, 4)

    def forward(self, hidden: Tensor) -> Tensor:
        result: Tensor = self.output(self.hidden(self.input(hidden)))
        return result

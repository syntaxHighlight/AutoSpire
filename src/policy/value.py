"""Pre-action scalar remaining returns and observed transition diagnostics."""

import math
from dataclasses import dataclass

from torch import Tensor, nn

from encoding.arrays import ArraySceneInput
from encoding.tensors import Vocabulary
from game.observation import Observation, ProtocolError
from policy.complete_action import SwiGLU


@dataclass(frozen=True)
class ValuePrediction:
    """One unconstrained remaining-return regression per nonterminal decision.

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


@dataclass(frozen=True)
class ValueTransition:
    """Align a decision's V with actual reward and the following decision's V."""

    value: Tensor
    reward: float | None
    next_value: Tensor | None
    terminated: bool
    truncated: bool

    def td_error(self, gamma: float = 1.0) -> Tensor | None:
        """Diagnostic only; unknown continuations never become terminal zeroes."""
        if not math.isfinite(gamma) or not 0 <= gamma <= 1:
            raise ValueError('discount must be finite and in [0, 1]')
        if self.reward is None or self.next_value is None:
            return None
        return self.reward + gamma * self.next_value - self.value

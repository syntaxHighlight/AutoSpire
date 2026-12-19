"""A single native boundary after the opening or a submitted policy action."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from .critic_inputs import CriticInputs
from .recipes import DecisionRecipes, RecipeError, RecipeVocabulary


@dataclass(frozen=True, slots=True)
class ProgressByAct:
    floors_by_act: tuple[int, ...] = (0, 0, 0)
    bosses_by_act: tuple[int, ...] = (0, 0, 0)


@dataclass(frozen=True, slots=True)
class ExecutionProgress:
    delta: ProgressByAct | None = None


@dataclass(frozen=True, slots=True)
class RecipeContinuity:
    from_revision: str
    to_revision: str
    pairs: Sequence[tuple[int, int]]
    removed_rows: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class RecipeWireSuccessor:
    vocabulary_id: str
    decision: DecisionRecipes = field(repr=False)
    continuity: RecipeContinuity | None
    execution_progress: ExecutionProgress | None
    outcome_source: str | None
    victory: bool | None
    native_forced_steps: int = 0
    native_battles: int = 0
    native_steps: int = 0
    critic_inputs: CriticInputs | None = field(default=None, repr=False)

    def bind(
        self, vocabulary: RecipeVocabulary, previous: DecisionRecipes | None = None, *, privileged: bool = False,
    ) -> DecisionRecipes:
        if self.vocabulary_id != vocabulary.message.vocabulary_id:
            raise RecipeError("Native decision belongs to a different vocabulary")
        if self.continuity is not None:
            if previous is None or self.continuity.from_revision != previous.revision:
                raise RecipeError("Native continuity belongs to a different predecessor")
            if self.continuity.to_revision != self.decision.revision:
                raise RecipeError("Native continuity belongs to a different successor")
        # Only a submitted action adds one non-forced step, even when
        # continuity evidence is unavailable or the opening is terminal.
        if self.native_steps != self.native_forced_steps + int(previous is not None):
            raise RecipeError("Native step counts disagree with the opening or action boundary")
        if (self.critic_inputs is not None) != (privileged and self.victory is None):
            raise RecipeError("Critic inputs presence disagrees with the requested substantive decision")
        if self.critic_inputs is not None and self.critic_inputs.revision != self.decision.revision:
            raise RecipeError("Critic inputs disagree with the bound decision revision")
        return self.decision

"""Recipe-only decision and execution receipts from the native channel."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from .critic_inputs import CriticInputs
from .recipes import DecisionRecipes, RecipeError, RecipeVocabulary
from .representation.recipe_steps import forced_recipe_action


class ReplyKind(StrEnum):
    DECISION = "decision"
    ADVANCE = "advance_result"
    ACTION_ADVANCE = "action_advance_result"


class AdvanceStop(StrEnum):
    PENDING = "pending"
    TERMINAL = "terminal"
    NO_PROGRESS = "no_progress"
    EMPTY = "empty"
    EXTERNAL = "external"
    BUDGET = "budget"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True, slots=True)
class RunStart:
    seed: str
    character: str
    ascension: int
    act_pool: str = ""
    rng_mode: str = ""
    rng_implementation: str = ""


@dataclass(frozen=True, slots=True)
class ProgressByAct:
    floors_by_act: tuple[int, ...] = (0, 0, 0)
    bosses_by_act: tuple[int, ...] = (0, 0, 0)


@dataclass(frozen=True, slots=True)
class ExecutionProgress:
    delta: ProgressByAct | None = None


@dataclass(frozen=True, slots=True)
class EngineFailure:
    type: str
    error_kind: str
    message: str


@dataclass(frozen=True, slots=True)
class RecipeContinuity:
    from_revision: str
    to_revision: str
    pairs: Sequence[tuple[int, int]]
    removed_rows: tuple[int, ...]

    def then(self, after: RecipeContinuity) -> RecipeContinuity:
        if self.to_revision != after.from_revision:
            raise RecipeError("Cannot compose recipe continuity across unrelated revisions")
        following = dict(after.pairs)
        removed = set(after.removed_rows)
        return RecipeContinuity(
            self.from_revision, after.to_revision,
            tuple((source, following[middle]) for source, middle in self.pairs if middle in following),
            self.removed_rows + tuple(source for source, middle in self.pairs if middle in removed),
        )


@dataclass(frozen=True, slots=True)
class RecipeWireSuccessor:
    _recipes: object | None = field(repr=False)
    revision: str
    completed: bool | None
    run_start: RunStart | None
    execution_progress: ExecutionProgress | None
    entity_continuity: RecipeContinuity | None
    outcome_source: str | None
    victory: bool | None
    collection_issues: tuple[str, ...]
    recovered_from: str | None
    _direct: tuple[str, DecisionRecipes, RecipeContinuity | None] | None = field(default=None, repr=False)

    native_forced_steps: int = 0
    native_battles: int = 0
    native_steps: int = 0

    def _bind(
        self, vocabulary: RecipeVocabulary, previous: DecisionRecipes | None,
    ) -> tuple[DecisionRecipes, RecipeContinuity | None]:
        if self._direct is None:
            raise RecipeError("Recipe successor lacks a native decision payload")
        identity, decision, continuity = self._direct
        if identity != vocabulary.message.vocabulary_id:
            raise RecipeError("Native decision belongs to a different vocabulary")
        if continuity is not None and previous is not None and continuity.from_revision != previous.revision:
            raise RecipeError("Native continuity belongs to a different predecessor")
        return decision, continuity


@dataclass(frozen=True, slots=True)
class RecipeWireReply:
    kind: ReplyKind
    successors: tuple[RecipeWireSuccessor, ...]
    start_revision: str | None
    stop: AdvanceStop | None
    failure: EngineFailure | None
    _critic_inputs: CriticInputs | None = field(default=None, repr=False)

    @property
    def response_type(self) -> str:
        return self.kind.value

    def _critic_successor(self) -> RecipeWireSuccessor | None:
        if (not self.successors or self.failure is not None
                or self.stop not in (None, AdvanceStop.EXTERNAL, AdvanceStop.EMPTY, AdvanceStop.PENDING)
                or any(step.recovered_from is not None or step.collection_issues for step in self.successors)):
            return None
        last = self.successors[-1]
        return last if last.victory is None else None

    def bind_critic_inputs(
        self, vocabulary: RecipeVocabulary, decision: DecisionRecipes, *, requested: bool, move_count: int,
    ) -> CriticInputs | None:
        del vocabulary, move_count
        message = self._critic_inputs
        if not requested and message is None:
            return None
        routes = decision.routes
        expected = (
            requested and self._critic_successor() is not None and routes is not None
            and bool(routes.actions) and forced_recipe_action(decision) is None
        )
        if (message is not None) != expected:
            raise RecipeError("Critic inputs presence disagrees with the requested substantive decision")
        if message is None:
            return None
        if decision.revision != message.revision:
            raise RecipeError("Critic inputs disagree with the bound decision revision")
        return message

    def bind(
        self, vocabulary: RecipeVocabulary, previous: DecisionRecipes | None = None,
    ) -> tuple[DecisionRecipes, ...]:
        return tuple(decision for decision, _ in self.bind_with_continuity(vocabulary, previous))

    def bind_with_continuity(
        self, vocabulary: RecipeVocabulary, previous: DecisionRecipes | None = None,
    ) -> tuple[tuple[DecisionRecipes, RecipeContinuity | None], ...]:
        if previous is not None:
            revision = previous.revision
            if self.kind == ReplyKind.ADVANCE and self.start_revision != revision:
                raise RecipeError("Recipe advance start revision disagrees with the current decision")
            if self.kind == ReplyKind.ACTION_ADVANCE and any(step.revision == revision for step in self.successors):
                raise RecipeError("Fused recipe reply revisits the current revision")
        if self.kind == ReplyKind.DECISION:
            successor, = self.successors
            return (successor._bind(vocabulary, previous),)
        bound: list[tuple[DecisionRecipes, RecipeContinuity | None]] = []
        for successor in self.successors:
            previous, continuity = successor._bind(vocabulary, previous)
            bound.append((previous, continuity))
        return tuple(bound)

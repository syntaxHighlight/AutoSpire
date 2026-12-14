"""Recipe-only decision and execution receipts from the native channel."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from . import public_decision_pb as wire
from .critic_inputs import CriticInputs
from .recipes import DecisionRecipes, RecipeError, RecipeVocabulary
from .representation.recipe_steps import forced_recipe_action

_Kind = wire.RecipeReply.Kind
_RESPONSE_TYPES = {
    _Kind.DECISION: "decision",
    _Kind.ADVANCE: "advance_result",
    _Kind.ACTION_ADVANCE: "action_advance_result",
}


class AdvanceStop(StrEnum):
    PENDING = "pending"
    TERMINAL = "terminal"
    NO_PROGRESS = "no_progress"
    EMPTY = "empty"
    EXTERNAL = "external"
    BUDGET = "budget"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True, slots=True)
class RecipeContinuity:
    from_revision: str
    to_revision: str
    pairs: tuple[tuple[int, int], ...]
    removed_rows: tuple[int, ...]

    @classmethod
    def _bind(
        cls, message: wire.RecipeContinuity, before: DecisionRecipes | None, after: DecisionRecipes,
    ) -> RecipeContinuity:
        if before is None or message.from_revision != before.revision:
            raise RecipeError("Recipe entity continuity disagrees with the current revision")
        old_count, new_count = before.entities.row_count, after.entities.row_count
        pairs: list[tuple[int, int]] = []
        sources: set[int] = set()
        targets: set[int] = set()
        for pair in message.pairs:
            source, target = pair.before, pair.after
            if (not pair.has_field("before") or not pair.has_field("after")
                    or not (0 <= source < old_count and 0 <= target < new_count)):
                raise RecipeError("Recipe entity continuity pair is outside the logical rows or lacks an endpoint")
            if source in sources or target in targets:
                raise RecipeError("Recipe entity continuity pairs must be one-to-one")
            pairs.append((source, target))
            sources.add(source)
            targets.add(target)
        removed = tuple(message.removed_rows)
        for source in removed:
            if not 0 <= source < old_count or source in sources:
                raise RecipeError("Recipe entity continuity removal is invalid or contradicts another claim")
            sources.add(source)
        return cls(before.revision, after.revision, tuple(pairs), removed)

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
    _recipes: wire.DecisionRecipes | None = field(repr=False)
    revision: str
    completed: bool | None
    run_start: wire.RunStart | None
    execution_progress: wire.ExecutionProgress | None
    entity_continuity: wire.RecipeContinuity | None
    outcome_source: str | None
    victory: bool | None
    collection_issues: tuple[str, ...]
    recovered_from: str | None
    # Set only when confirmation expands a submitted prefix into a different selection.
    selection_override: tuple[int, ...] | None = None
    _direct: tuple[str, DecisionRecipes, RecipeContinuity | None] | None = field(default=None, repr=False)

    # Complete forced actions and lower-level steps (including picks) are distinct.
    native_forced_steps: int = 0
    native_battles: int = 0
    native_steps: int = 0

    @classmethod
    def _read(cls, message: wire.RecipeSuccessor) -> RecipeWireSuccessor:
        recipes = message.recipes
        if recipes is None or not recipes.revision:
            raise RecipeError("Recipe successor lacks identified decision recipes")
        if recipes.entities is None or recipes.routes is None:
            raise RecipeError("Recipe successor lacks entity rows or action routes")
        completed = message.completed if message.has_field("completed") else None
        source = message.outcome_source if message.has_field("outcome_source") else None
        victory = message.victory if message.has_field("victory") else None
        recovered = message.recovered_from if message.has_field("recovered_from") else None
        issues = tuple(message.collection_issues)
        if recovered == "" or any(not issue for issue in issues):
            raise RecipeError("Recipe successor has invalid collection evidence")
        if ((source is None) != (victory is None)
                or victory is True and source != "run_ended_victory"
                or victory is False and source not in ("run_ended_defeat", "player_death_completed")):
            raise RecipeError("Invalid recipe terminal outcome")
        continuity = message.entity_continuity
        if continuity is not None and (
            not continuity.from_revision or continuity.from_revision == recipes.revision
            or continuity.to_revision != recipes.revision or completed is False or recovered is not None
        ):
            raise RecipeError("Recipe entity continuity does not bind a completed successor")
        progress = message.execution_progress
        if progress is not None and progress.change is None:
            raise RecipeError("Recipe execution progress has no change branch")
        return cls(recipes, recipes.revision, completed, message.run_start, progress, continuity, source, victory,
                   issues, recovered)

    def _bind(
        self, vocabulary: RecipeVocabulary, previous: DecisionRecipes | None,
    ) -> tuple[DecisionRecipes, RecipeContinuity | None]:
        if self._direct is not None:
            identity, decision, continuity = self._direct
            if identity != vocabulary.message.vocabulary_id:
                raise RecipeError("Native decision belongs to a different vocabulary")
            if continuity is not None and previous is not None and continuity.from_revision != previous.revision:
                raise RecipeError("Native continuity belongs to a different predecessor")
            return decision, continuity
        assert self._recipes is not None
        decision = DecisionRecipes.from_wire(
            self._recipes, revision=self.revision, table_size=vocabulary.table_size,
            previous=None if self.run_start is not None else previous,
        )
        continuity = self.entity_continuity
        return decision, RecipeContinuity._bind(continuity, previous, decision) if continuity is not None else None


def _validate_failure(failure: wire.EngineFailure) -> None:
    if failure.type != "error" or failure.error_kind not in ("fault", "unconfirmed") or not failure.message:
        raise RecipeError("Invalid recipe continuation failure")


def _read_stop(value: str | None) -> AdvanceStop:
    try:
        return AdvanceStop(value)
    except ValueError as error:
        raise RecipeError("Invalid recipe advance stop") from error


def _validate_forced(
    successors: tuple[RecipeWireSuccessor, ...], start_revision: str, stop: AdvanceStop,
) -> None:
    previous = start_revision
    seen = {start_revision}
    for ordinal, successor in enumerate(successors):
        if successor.revision in seen:
            raise RecipeError("Recipe advance repeats a revision")
        if successor.run_start is not None or successor.completed is None:
            raise RecipeError("Recipe automatic successor lacks an execution completion marker")
        final = ordinal == len(successors) - 1
        if not successor.completed and (not final or stop is not AdvanceStop.PENDING):
            raise RecipeError("Recipe advance continued past a pending operation")
        if successor.victory is not None and (not final or successor.completed and stop is not AdvanceStop.TERMINAL):
            raise RecipeError("Recipe advance continued past a terminal successor")
        if successor.entity_continuity is not None and successor.entity_continuity.from_revision != previous:
            raise RecipeError("Recipe entity continuity disagrees with the previous revision")
        seen.add(successor.revision)
        previous = successor.revision
    if not successors and stop in (AdvanceStop.INTERRUPTED, AdvanceStop.BUDGET, AdvanceStop.NO_PROGRESS):
        raise RecipeError("Recipe advance stop requires a confirmed prefix")
    if successors and stop is AdvanceStop.TERMINAL and successors[-1].victory is None:
        raise RecipeError("Recipe terminal stop lacks a terminal successor")


@dataclass(frozen=True, slots=True)
class RecipeWireReply:
    kind: wire.RecipeReply.Kind
    successors: tuple[RecipeWireSuccessor, ...]
    start_revision: str | None
    stop: AdvanceStop | None
    failure: wire.EngineFailure | None
    _critic_inputs: wire.CriticInputs | CriticInputs | None = field(default=None, repr=False)

    @classmethod
    def read(
        cls, message: wire.RecipeReply, *, critic_inputs: wire.CriticInputs | None = None,
    ) -> RecipeWireReply:
        reply = cls._read(message)
        if critic_inputs is None:
            return reply
        last = reply._critic_successor()
        if last is None or last.revision != critic_inputs.revision:
            raise RecipeError("Critic inputs do not bind the final decision revision")
        return cls(reply.kind, reply.successors, reply.start_revision, reply.stop, reply.failure, critic_inputs)

    @classmethod
    def _read(cls, message: wire.RecipeReply) -> RecipeWireReply:
        kind = message.kind
        start = message.start_revision if message.has_field("start_revision") else None
        stop_value = message.stop if message.has_field("stop") else None
        failure = message.failure
        size = len(message.successors)
        if kind == _Kind.DECISION:
            if size != 1 or start is not None or stop_value is not None or failure is not None:
                raise RecipeError("Invalid recipe decision reply")
            first = RecipeWireSuccessor._read(message.successors[0])
            if first.completed is not None:
                raise RecipeError("Direct recipe decision has an automatic completion marker")
            if first.run_start is not None and (
                first.execution_progress is not None or first.entity_continuity is not None or first.victory is not None
            ):
                raise RecipeError("Recipe opening carries action or terminal evidence")
            return cls(kind, (first,), None, None, None)

        if kind not in (_Kind.ADVANCE, _Kind.ACTION_ADVANCE):
            raise RecipeError("Unknown recipe reply kind")
        direct = int(kind == _Kind.ACTION_ADVANCE)
        if not direct <= size <= 32 + direct:
            raise RecipeError("Invalid recipe advance successor count")
        successors = tuple(RecipeWireSuccessor._read(value) for value in message.successors)
        if direct:
            first = successors[0]
            if first.completed is not None or first.run_start is not None or first.victory is not None:
                raise RecipeError("Invalid direct successor in a fused recipe reply")
            if start is None and stop_value is None:
                if size != 1 or failure is None:
                    raise RecipeError("Fused recipe reply lacks a continuation outcome")
                _validate_failure(failure)
                return cls(kind, successors, None, None, failure)
            if start != first.revision:
                raise RecipeError("Fused recipe start revision disagrees with its direct successor")
        if not start:
            raise RecipeError("Recipe advance lacks a start revision")
        stop = _read_stop(stop_value)
        if direct and size == 1 and stop is AdvanceStop.TERMINAL:
            raise RecipeError("Fused recipe terminal stop lacks a terminal successor")
        if (stop is AdvanceStop.INTERRUPTED) != (failure is not None):
            raise RecipeError("Recipe advance failure disagrees with its stop")
        if failure is not None:
            _validate_failure(failure)
        _validate_forced(successors[direct:], start, stop)
        return cls(kind, successors, start, stop, failure)

    @property
    def response_type(self) -> str:
        return _RESPONSE_TYPES[self.kind]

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
        message = self._critic_inputs
        if not requested and message is None:
            return None
        routes = decision.routes
        expected = (
            requested and self._critic_successor() is not None and routes is not None
            and (bool(routes.actions) or routes.choice is not None) and forced_recipe_action(decision) is None
        )
        if (message is not None) != expected:
            raise RecipeError("Critic inputs presence disagrees with the requested substantive decision")
        if message is None:
            return None
        if decision.revision != message.revision:
            raise RecipeError("Critic inputs disagree with the bound decision revision")
        if isinstance(message, CriticInputs):
            return message
        return CriticInputs._bind(message, decision, vocabulary, move_count)

    def bind(
        self, vocabulary: RecipeVocabulary, previous: DecisionRecipes | None = None,
    ) -> tuple[DecisionRecipes, ...]:
        return tuple(decision for decision, _ in self.bind_with_continuity(vocabulary, previous))

    def bind_with_continuity(
        self, vocabulary: RecipeVocabulary, previous: DecisionRecipes | None = None,
    ) -> tuple[tuple[DecisionRecipes, RecipeContinuity | None], ...]:
        if previous is not None:
            revision = previous.revision
            if self.kind == _Kind.ADVANCE and self.start_revision != revision:
                raise RecipeError("Recipe advance start revision disagrees with the current decision")
            if self.kind == _Kind.ACTION_ADVANCE and any(step.revision == revision for step in self.successors):
                raise RecipeError("Fused recipe reply revisits the current revision")
        if self.kind == _Kind.DECISION:
            successor, = self.successors
            return (successor._bind(vocabulary, previous),)
        bound: list[tuple[DecisionRecipes, RecipeContinuity | None]] = []
        for successor in self.successors:
            previous, continuity = successor._bind(vocabulary, previous)
            bound.append((previous, continuity))
        return tuple(bound)

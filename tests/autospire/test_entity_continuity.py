from struct import pack

import pytest

from autospire import public_decision_pb as wire
from autospire.recipe_wire import RecipeWireReply
from autospire.recipes import RecipeVocabulary
from autospire.rollouts.recipe_collection import _Ledger


def _successor(
    revision: str, indices: tuple[int, ...], commands: int, continuity: wire.RecipeContinuity | None = None,
    *, completed: bool | None = None,
) -> wire.RecipeSuccessor:
    rows = len(indices)
    return wire.RecipeSuccessor(
        recipes=wire.DecisionRecipes(
            revision=revision, vocabulary_id="catalog",
            entities=wire.RecipeRows(
                row_count=rows, offsets_u32=pack(f"<{rows + 1}I", *range(rows + 1)),
                indices_u32=pack(f"<{rows}I", *indices),
            ),
            routes=wire.RecipeRouteDomain(actions=[
                wire.RecipeActionRoute(operation="end_turn" if i == 0 else "leave", command_ordinal=i)
                for i in range(commands)
            ]),
        ),
        completed=completed,
        entity_continuity=continuity,
    )


@pytest.mark.parametrize("keep_proof", [True, False])
def test_settled_recipe_targets_follow_continuity_through_forced_steps(keep_proof: bool) -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="catalog"), 10)
    initial = _successor("before", (0, 1, 2, 3), 2)
    opening, = RecipeWireReply.read(wire.RecipeReply(successors=[initial])).bind(vocabulary)
    ledger = _Ledger(opening, archive=False)
    first = wire.RecipeContinuity(
        from_revision="before", to_revision="middle",
        pairs=[wire.EntityContinuation(before=0, after=1), wire.EntityContinuation(before=1, after=0)],
        removed_rows=[2],
    )
    second = wire.RecipeContinuity(
        from_revision="middle", to_revision="after",
        pairs=[wire.EntityContinuation(before=1, after=1)], removed_rows=[0],
    )
    reply = RecipeWireReply.read(wire.RecipeReply(
        kind=wire.RecipeReply.Kind.ACTION_ADVANCE, start_revision="middle", stop="external",
        successors=[_successor("middle", (4, 5), 1, first),
                    _successor("after", (6, 7, 3), 2, second if keep_proof else None, completed=True)],
    ))
    (middle, before), (after, continuation) = reply.bind_with_continuity(vocabulary, opening)
    ledger.commit(middle, reply.successors[0], before, (1, None, -0.3), 0, None)
    assert not ledger.steps
    ledger.commit(after, reply.successors[1], continuation, None, 1, 0)

    step, = ledger.steps
    assert step.decision is opening and step.after is after
    assert step.targets.after is after.entities
    if keep_proof:
        assert step.targets.before_rows == (0,)
        assert step.targets.target_rows == (1,)
        assert step.targets.removed_rows == (2, 1)
        part, = step.targets.sparse_after.parts
        assert part.indices.tolist() == [7]
    else:
        assert not step.targets.before_rows and not step.targets.target_rows and not step.targets.removed_rows

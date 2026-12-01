from struct import pack

import numpy as np
import pytest

from autospire import public_decision_pb as wire
from autospire.recipe_wire import RecipeContinuity, RecipeWireReply
from autospire.recipes import RecipeError, RecipeVocabulary

_Kind = wire.RecipeReply.Kind


def _successor(revision: str, *, completed: bool | None = None, rows: int = 1) -> wire.RecipeSuccessor:
    return wire.RecipeSuccessor(
        recipes=wire.DecisionRecipes(
            revision=revision, vocabulary_id="catalog",
            entities=wire.RecipeRows(row_count=rows, offsets_u32=pack(f"<{rows + 1}I", *range(rows + 1)),
                                     indices_u32=pack(f"<{rows}I", *([2] * rows))),
            routes=wire.RecipeRouteDomain(),
        ),
        completed=completed,
    )


def _failed() -> wire.EngineFailure:
    return wire.EngineFailure(type="error", error_kind="unconfirmed", message="Native replay stopped")


def _reuse(revision: str, previous: str, *, completed: bool | None = None) -> wire.RecipeSuccessor:
    successor = _successor(revision, completed=completed)
    recipes = successor.recipes
    assert recipes is not None
    recipes.entities = wire.RecipeRows(offsets_u32=pack("<I", 0))
    recipes.sections = [wire.RecipeSection(collection="cards", count=1)]
    recipes.base_revision = previous
    recipes.reused_rows = [wire.RecipeReuse(row_count=1)]
    return successor


def test_recipe_decision_borrows_rows_and_binds_the_installed_vocabulary() -> None:
    successor = _successor("opening")
    successor.run_start = wire.RunStart(
        seed="RECIPE-WIRE", character="CHARACTER.IRONCLAD", ascension=0,
        rng_mode="exact", rng_implementation="native_v1", act_pool="legacy_default",
    )
    message = wire.RecipeReply(successors=[successor])
    message = wire.RecipeReply.from_binary(message.to_binary())
    reply = RecipeWireReply.read(message)
    assert reply.kind == _Kind.DECISION and reply.response_type == "decision"
    assert reply.start_revision is None and reply.stop is None and reply.failure is None
    opening, = reply.successors
    assert opening.completed is None
    assert reply.diagnostic() == {
        "type": "decision", "revision": "opening",
        "run_start": {
            "seed": "RECIPE-WIRE", "character": "CHARACTER.IRONCLAD", "ascension": 0,
            "rng_mode": "exact", "rng_implementation": "native_v1", "act_pool": "legacy_default",
        },
    }
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="catalog"), 3)
    bound, = reply.bind(vocabulary)
    assert bound.revision == "opening" and bound.entities.indices.tolist() == [2]
    recipes = message.successors[0].recipes
    assert recipes is not None and recipes.entities is not None
    assert bound.entities.indices.base is recipes.entities.indices_u32
    with pytest.raises(RecipeError, match="outside the embedding table"):
        reply.bind(RecipeVocabulary(vocabulary.message, 2))
    with pytest.raises(RecipeError, match="vocabulary"):
        reply.bind(RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="another"), 3))


def test_recipe_fused_receipt_preserves_direct_prefix_and_interruption() -> None:
    first, forced = _successor("direct"), _successor("forced", completed=True)
    forced.entity_continuity = wire.RecipeContinuity(from_revision="direct", to_revision="forced")
    failure = _failed()
    reply = RecipeWireReply.read(wire.RecipeReply(
        kind=_Kind.ACTION_ADVANCE, successors=[first, forced], start_revision="direct", stop="interrupted", failure=failure,
    ))
    assert reply.response_type == "action_advance_result"
    assert reply.start_revision == "direct" and reply.stop == "interrupted" and reply.failure is failure
    assert [(step.revision, step.completed) for step in reply.successors] == [("direct", None), ("forced", True)]
    assert reply.successors[1].entity_continuity is forced.entity_continuity
    assert reply.diagnostic()["failure"] == {"type": "error", "error_kind": "unconfirmed", "message": "Native replay stopped"}

    immediate = RecipeWireReply.read(wire.RecipeReply(kind=_Kind.ACTION_ADVANCE, successors=[first], failure=failure))
    assert immediate.stop is None and immediate.start_revision is None
    assert immediate.failure is failure and immediate.successors[0].revision == "direct"


def test_recipe_advance_preserves_empty_pending_and_explicit_terminal_defeat() -> None:
    pending = RecipeWireReply.read(wire.RecipeReply(kind=_Kind.ADVANCE, start_revision="opening", stop="pending"))
    assert pending.response_type == "advance_result" and pending.successors == ()
    assert pending.diagnostic() == {"type": "advance_result", "start_revision": "opening", "stop": "pending", "successors": []}

    after = _successor("terminal", completed=True)
    after.victory, after.outcome_source = False, "player_death_completed"
    terminal = RecipeWireReply.read(wire.RecipeReply(
        kind=_Kind.ADVANCE, start_revision="opening", stop="terminal", successors=[after],
    ))
    assert terminal.successors[0].victory is False
    assert terminal.successors[0].outcome_source == "player_death_completed"
    assert terminal.successors[0].diagnostic()["victory"] is False


@pytest.mark.parametrize(("message", "error"), [
    (wire.RecipeReply.from_binary(b"\x08\x7f"), "Unknown recipe reply kind"),
    (wire.RecipeReply(), "decision reply"),
    (wire.RecipeReply(successors=[wire.RecipeSuccessor()]), "decision recipes"),
    (wire.RecipeReply(successors=[_successor("r", completed=False)]), "completion"),
    (wire.RecipeReply(successors=[_successor("r")], stop="terminal"), "decision reply"),
    (wire.RecipeReply(kind=_Kind.ADVANCE, start_revision="", stop="pending"), "start revision"),
    (wire.RecipeReply(kind=_Kind.ADVANCE, start_revision="r", stop="impossible"), "stop"),
    (wire.RecipeReply(kind=_Kind.ADVANCE, start_revision="r", stop="pending", failure=_failed()), "failure"),
    (wire.RecipeReply(kind=_Kind.ADVANCE, start_revision="r", stop="interrupted", failure=_failed()), "confirmed prefix"),
    (wire.RecipeReply(kind=_Kind.ADVANCE, start_revision="r", stop="pending", successors=[_successor("r1")]), "completion"),
    (wire.RecipeReply(kind=_Kind.ADVANCE, start_revision="r", stop="pending", successors=[_successor("r", completed=True)]),
     "revision"),
    (wire.RecipeReply(kind=_Kind.ADVANCE, start_revision="r", stop="pending",
                      successors=[_successor("r1", completed=False), _successor("r2", completed=True)]), "pending"),
    (wire.RecipeReply(kind=_Kind.ACTION_ADVANCE, start_revision="wrong", stop="pending", successors=[_successor("r")]),
     "start revision"),
    (wire.RecipeReply(kind=_Kind.ACTION_ADVANCE, start_revision="r", stop="terminal", successors=[_successor("r")]),
     "terminal successor"),
    (wire.RecipeReply(kind=_Kind.ACTION_ADVANCE, successors=[_successor("r")]), "continuation"),
])
def test_recipe_reply_rejects_disconnected_or_incomplete_envelopes(message: wire.RecipeReply, error: str) -> None:
    with pytest.raises(RecipeError, match=error):
        RecipeWireReply.read(message)


def test_recipe_reply_checks_continuity_revision_against_previous_step() -> None:
    after = _successor("after", completed=True)
    after.entity_continuity = wire.RecipeContinuity(from_revision="another-run", to_revision="after")
    with pytest.raises(RecipeError, match="continuity"):
        RecipeWireReply.read(wire.RecipeReply(kind=_Kind.ADVANCE, start_revision="before", stop="external", successors=[after]))


@pytest.mark.parametrize("kind", [_Kind.DECISION, _Kind.ACTION_ADVANCE])
def test_recipe_binding_checks_direct_continuity_against_current_revision(kind: wire.RecipeReply.Kind) -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="catalog"), 3)
    before, = RecipeWireReply.read(wire.RecipeReply(successors=[_successor("before")])).bind(vocabulary)

    after = _successor("after")
    continuity = wire.RecipeContinuity(from_revision="wrong-run", to_revision="after")
    after.entity_continuity = continuity
    message = wire.RecipeReply(kind=kind, successors=[after], failure=_failed() if kind == _Kind.ACTION_ADVANCE else None)
    with pytest.raises(RecipeError, match="continuity.*current revision"):
        RecipeWireReply.read(message).bind(vocabulary, before)

    continuity.from_revision = "before"
    bound, = RecipeWireReply.read(message).bind(vocabulary, before)
    assert bound.revision == "after"


@pytest.mark.parametrize(("direct", "forced"), [("before", None), ("after", "before")])
def test_recipe_binding_rejects_fused_revisit_of_current_revision(direct: str, forced: str | None) -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="catalog"), 3)
    before, = RecipeWireReply.read(wire.RecipeReply(successors=[_successor("before")])).bind(vocabulary)
    successors = [_successor(direct)]
    if forced is not None:
        successors.append(_successor(forced, completed=True))
    reply = RecipeWireReply.read(wire.RecipeReply(
        kind=_Kind.ACTION_ADVANCE, start_revision=direct, stop="pending", successors=successors,
    ))
    with pytest.raises(RecipeError, match="revisits the current revision"):
        reply.bind(vocabulary, before)


def test_recipe_binding_allows_rereading_the_current_revision() -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="catalog"), 3)
    current = RecipeWireReply.read(wire.RecipeReply(successors=[_successor("current")]))
    before, = current.bind(vocabulary)
    queried, = current.bind(vocabulary, before)
    assert queried.revision == before.revision


def test_recipe_binding_reuses_prior_state_through_fused_successors_and_resets_on_start() -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="catalog"), 3)
    opening, = RecipeWireReply.read(wire.RecipeReply(successors=[_successor("opening")])).bind(vocabulary)
    batch = RecipeWireReply.read(wire.RecipeReply(
        kind=_Kind.ACTION_ADVANCE, start_revision="direct", stop="external",
        successors=[_reuse("direct", "opening"), _reuse("forced", "direct", completed=True)],
    ))
    direct, forced = batch.bind(vocabulary, opening)
    assert (direct.revision, forced.revision) == ("direct", "forced")
    for decision in (direct, forced):
        leaf, = decision.entities.parts
        assert leaf.indices.tolist() == [2]
        assert np.shares_memory(leaf.indices, opening.entities.parts[0].indices)

    pending = RecipeWireReply.read(wire.RecipeReply(kind=_Kind.ADVANCE, start_revision="forced", stop="pending"))
    assert pending.bind(vocabulary, forced) == ()
    with pytest.raises(RecipeError, match="start revision"):
        pending.bind(vocabulary, opening)

    new_run = _reuse("warm-start", "forced")
    new_run.run_start = wire.RunStart(seed="NEW-RUN", character="CHARACTER.IRONCLAD", ascension=0)
    with pytest.raises(RecipeError, match="(?i)reuse"):
        RecipeWireReply.read(wire.RecipeReply(successors=[new_run])).bind(vocabulary, forced)


def test_recipe_continuity_uses_logical_rows_and_composes_only_proven_paths() -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="catalog"), 3)
    before, = RecipeWireReply.read(wire.RecipeReply(successors=[_successor("before", rows=4)])).bind(vocabulary)
    direct = _successor("direct", rows=1)
    assert direct.recipes is not None
    direct.recipes.sections = [wire.RecipeSection(collection="rows", count=4)]
    direct.recipes.base_revision = "before"
    direct.recipes.reused_rows = [wire.RecipeReuse(after_start=1, before_start=0, row_count=3)]
    direct.entity_continuity = wire.RecipeContinuity(
        from_revision="before", to_revision="direct",
        pairs=[wire.EntityContinuation(before=0, after=3), wire.EntityContinuation(before=2, after=2)],
        removed_rows=[1],
    )
    final = _successor("final", completed=True, rows=2)
    final.entity_continuity = wire.RecipeContinuity(
        from_revision="direct", to_revision="final",
        pairs=[wire.EntityContinuation(before=3, after=1), wire.EntityContinuation(before=0, after=0)],
        removed_rows=[2],
    )
    raw = wire.RecipeReply(kind=_Kind.ACTION_ADVANCE, start_revision="direct", stop="external", successors=[direct, final])
    reply = RecipeWireReply.read(wire.RecipeReply.from_binary(raw.to_binary()))
    (middle, first), (after, second) = reply.bind_with_continuity(vocabulary, before)
    assert middle.entities.row_count == 4 and after.entities.row_count == 2
    assert first is not None and second is not None
    assert first.then(second) == RecipeContinuity("before", "final", ((0, 1),), (1, 2))
    with pytest.raises(RecipeError, match="unrelated revisions"):
        second.then(first)


@pytest.mark.parametrize(("pairs", "removed", "error"), [
    ([wire.EntityContinuation(after=0)], [], "lacks an endpoint"),
    ([wire.EntityContinuation(before=2, after=0)], [], "outside the logical rows"),
    ([wire.EntityContinuation(before=0, after=2)], [], "outside the logical rows"),
    ([wire.EntityContinuation(before=0, after=1), wire.EntityContinuation(before=0, after=0)], [], "one-to-one"),
    ([wire.EntityContinuation(before=0, after=1), wire.EntityContinuation(before=1, after=1)], [], "one-to-one"),
    ([wire.EntityContinuation(before=0, after=1)], [0], "removal"),
    ([], [1, 1], "removal"),
    ([], [2], "removal"),
])
def test_recipe_binding_rejects_invalid_continuity_coordinates(
    pairs: list[wire.EntityContinuation], removed: list[int], error: str,
) -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="catalog"), 3)
    before, = RecipeWireReply.read(wire.RecipeReply(successors=[_successor("before", rows=2)])).bind(vocabulary)
    after = _successor("after", rows=2)
    after.entity_continuity = wire.RecipeContinuity(from_revision="before", to_revision="after", pairs=pairs,
                                                   removed_rows=removed)
    with pytest.raises(RecipeError, match=error):
        RecipeWireReply.read(wire.RecipeReply(successors=[after])).bind(vocabulary, before)


def test_recipe_wire_keeps_collection_and_recovery_evidence() -> None:
    after = _successor("after")
    after.collection_issues = ["example_native_issue"]
    after.recovered_from = "continue_run"
    reply = RecipeWireReply.read(wire.RecipeReply(successors=[after]))
    successor, = reply.successors
    assert successor.collection_issues == ("example_native_issue",)
    assert successor.recovered_from == "continue_run"
    assert reply.diagnostic() == {
        "type": "decision", "revision": "after", "recovered_from": "continue_run",
        "collection_issues": ["example_native_issue"],
    }
    after.entity_continuity = wire.RecipeContinuity(from_revision="before", to_revision="after")
    with pytest.raises(RecipeError, match="continuity"):
        RecipeWireReply.read(wire.RecipeReply(successors=[after]))

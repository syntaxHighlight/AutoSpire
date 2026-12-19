"""Settle sampled recipe actions in native execution order, including their forced suffix."""

import asyncio
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from struct import pack
from typing import cast

import pytest
from protobuf import Oneof

from autospire import public_decision_pb as wire
from autospire.critic_inputs import CriticInputs
from autospire.engine import RunTarget
from autospire.engine.rust_session import RustEngineSession, run_recipe_work
from autospire.engine.session import (
    EffectiveStart,
    EngineOptions,
    EnginePool,
    StartedRecipeRun,
)
from autospire.engine.training_vocabulary import FrozenVocabulary, InstalledVocabulary
from autospire.engine.transport import CommandTrace, EngineError, EngineReply
from autospire.json_types import json_object
from autospire.recipe_wire import RecipeWireReply
from autospire.recipes import DecisionRecipes, RecipeError, RecipeVocabulary
from autospire.representation.recipe_steps import RecipeStep
from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION
from autospire.rollouts import recipe_collection
from autospire.rollouts.qualification import GrpoGroupPlan, qualified_scores
from autospire.rollouts.recipe_collection import (
    CollectionError,
    PolicyResourceError,
    RecipeCollector,
    RecipeEpisode,
    RecipeSample,
    _Attempt,
    _Ledger,
    _play,
    _report,
    _uniform_recipe,
)
from autospire.rollouts.trajectory import (
    ArchiveOutcome,
    LiveArchiveError,
    NativeMilestones,
)
from autospire.training.critic_credit import CriticCreditStep


def _empty_catalog() -> InstalledVocabulary:
    stub = object.__new__(InstalledVocabulary)
    stub.plan = FrozenVocabulary("TEST-VOCAB", b"{}", 1, (), ())
    return stub


class _FakeSession:
    critic_move_count = 0

    def record_behavior(self, logp: float) -> None:
        pass

    async def send_recipe_action(self, revision: str, route: int) -> EngineReply:
        raise AssertionError("Unexpected native action")

    async def consume_recipe_action(self, revision, route, consume, *, executor):
        reply = await self.send_recipe_action(revision, route)
        return await run_recipe_work(executor, lambda: consume(reply))


def test_collect_recipes_reports_finished_attempts_across_lanes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = _empty_catalog()
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    finished: list[str] = []
    progress: list[tuple[int, str]] = []

    async def load_catalog(self: RecipeCollector) -> InstalledVocabulary:
        return catalog

    async def collect() -> None:
        release_slow_run = asyncio.Event()

        async def capture(self: RecipeCollector, *, seed: str, **kwargs: object) -> _Attempt:
            if seed == "SLOW":
                await asyncio.wait_for(release_slow_run.wait(), timeout=2)
            finished.append(seed)
            if seed == "FAILED":
                return _Attempt({"seed": seed, "failure": "failed"})
            outcome = ArchiveOutcome("defeat", "run_ended_defeat")
            return _Attempt({"seed": seed}, RecipeEpisode(seed, (), (), outcome, None, 0, "policy"))

        def on_run_finished(count: int) -> None:
            progress.append((count, finished[-1]))
            if count == 2:
                release_slow_run.set()

        monkeypatch.setattr(RecipeCollector, "load_catalog", load_catalog)
        monkeypatch.setattr(RecipeCollector, "_capture_recipe", capture)
        collector = RecipeCollector(EngineOptions(tmp_path), concurrency=2)
        result = await collector.collect_recipes(
            tmp_path / "evaluation", ["SLOW", "FAILED", "LAST", "FAST"], vocabulary=vocabulary,
            decision_budget=1, policy_id="policy", choose=_uniform_recipe, on_run_finished=on_run_finished,
        )
        assert progress == [(1, "FAILED"), (2, "FAST"), (3, "SLOW"), (4, "LAST")]
        assert tuple(run.run_id if run is not None else None for run in result.episodes) == ("SLOW", None, "LAST", "FAST")
        assert result.manifest["failed_episodes"] == 1

    asyncio.run(collect())


def test_collect_recipes_respects_rollout_concurrency_and_shared_credits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = _empty_catalog()
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)

    async def load_catalog(self: RecipeCollector) -> InstalledVocabulary:
        return catalog

    async def run() -> None:
        active = 0
        peak = 0

        async def capture(self: RecipeCollector, *, seed: str, **kwargs: object) -> _Attempt:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.01)
            finally:
                active -= 1
            outcome = ArchiveOutcome("defeat", "run_ended_defeat")
            return _Attempt({"seed": seed}, RecipeEpisode(seed, (), (), outcome, None, 0, "policy"))

        monkeypatch.setattr(RecipeCollector, "load_catalog", load_catalog)
        monkeypatch.setattr(RecipeCollector, "_capture_recipe", capture)
        collector = RecipeCollector(EngineOptions(tmp_path), concurrency=6)
        with pytest.raises(CollectionError):
            await collector.collect_recipes(
                tmp_path / "invalid", ["S1"], vocabulary=vocabulary, decision_budget=1,
                policy_id="policy", choose=_uniform_recipe, rollout_concurrency=0,
            )
        credits = asyncio.Semaphore(3)
        first, second = await asyncio.gather(
            collector.collect_recipes(
                tmp_path / "panel-a", ["A1", "A2", "A3", "A4"], vocabulary=vocabulary, decision_budget=1,
                policy_id="policy", choose=_uniform_recipe, rollout_concurrency=3, credits=credits,
            ),
            collector.collect_recipes(
                tmp_path / "panel-b", ["B1", "B2", "B3", "B4"], vocabulary=vocabulary, decision_budget=1,
                policy_id="policy", choose=_uniform_recipe, rollout_concurrency=3, credits=credits,
            ),
        )
        assert peak == 3
        lanes_a = first.manifest["lanes"]
        lanes_b = second.manifest["lanes"]
        assert isinstance(lanes_a, list) and len(lanes_a) == 3
        assert isinstance(lanes_b, list) and len(lanes_b) == 3
        assert tuple(ep.run_id for ep in first.episodes if ep is not None) == ("A1", "A2", "A3", "A4")
        assert tuple(ep.run_id for ep in second.episodes if ep is not None) == ("B1", "B2", "B3", "B4")

    asyncio.run(run())


def _frame(
    revision: str, *, commands: int, source: str | None = None,
    combat: bool = False, victory: bool = False,
) -> wire.RecipeSuccessor:
    proof = wire.RecipeContinuity(
        from_revision=source, to_revision=revision, pairs=[wire.EntityContinuation(before=0, after=0)],
    ) if source is not None else None
    return wire.RecipeSuccessor(
        recipes=wire.DecisionRecipes(
            revision=revision, vocabulary_id="VOCAB",
            entities=wire.RecipeRows(row_count=1, offsets_u32=pack("<II", 0, 1), indices_u32=pack("<I", 0)),
            sections=[wire.RecipeSection(collection="combat", count=1)] if combat else [],
            routes=wire.RecipeRouteDomain(actions=[
                wire.RecipeActionRoute(operation="choose_event_option", command_ordinal=i) for i in range(commands)
            ]),
        ),
        entity_continuity=proof,
        victory=victory if not commands else None,
        outcome_source=("run_ended_victory" if victory else "run_ended_defeat") if not commands else None,
    )


def _settled(
    vocabulary: RecipeVocabulary, frame: wire.RecipeSuccessor, previous: DecisionRecipes | None = None,
    *, forced: int = 0, battles: int = 0, critic: CriticInputs | None = None,
) -> RecipeWireReply:
    """Build a single native boundary with hand-authored evidence independent of the Rust adapter."""
    reply = RecipeWireReply.read(wire.RecipeReply(successors=[frame]))
    (decision, proof), = reply.bind_with_continuity(vocabulary, previous)
    successor = replace(
        reply.successors[0], _recipes=None, _direct=(vocabulary.message.vocabulary_id, decision, proof),
        entity_continuity=None, completed=True if previous is not None else None,
        execution_progress=frame.execution_progress or wire.ExecutionProgress(change=Oneof(field="zero", value=wire.EmptyFact())),
        native_steps=forced + int(previous is not None), native_forced_steps=forced, native_battles=battles,
    )
    return replace(reply, successors=(successor,), _critic_inputs=critic)


def _ledger(
    vocabulary: RecipeVocabulary, *, audit: bool = False, character: str | None = None, forced: int = 0,
) -> _Ledger:
    initial = _settled(vocabulary, _frame("r0", commands=2), forced=forced)
    opening, = initial.bind(vocabulary)
    return _Ledger(opening, native_opening=initial.successors[0], audit=audit, character=character)


@pytest.mark.parametrize("debug_validation", [False, True])
def test_uniform_diagnostic_runs_smoke_without_native_archive_or_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, debug_validation: bool,
) -> None:
    options = EngineOptions(tmp_path)

    async def load_catalog(collector: RecipeCollector) -> InstalledVocabulary:
        return _empty_catalog()

    class Session(_FakeSession):
        is_running = True
        is_primed = False
        can_reuse = True
        opening: DecisionRecipes
        vocabulary: RecipeVocabulary

        async def send_recipe_action(self, revision: str, route: int) -> EngineReply:
            assert revision == "r0" and route in (0, 1)
            response = _settled(self.vocabulary, _frame("r2", commands=0, source=revision), self.opening, forced=1)
            return EngineReply(response, b"", CommandTrace("action", 1, "decision", 20, 4, 1, 0, None))

    class Lease:
        def __init__(self) -> None:
            self.session = Session()

        async def start_recipe_run(
            self, seed: str, vocabulary: RecipeVocabulary, *, critic_inputs: bool,
            target: RunTarget | None = None,
        ) -> StartedRecipeRun:
            assert not critic_inputs and target is None
            opening = _frame("r0", commands=2)
            assert opening.recipes is not None
            opening.recipes.routes = wire.RecipeRouteDomain(actions=[
                wire.RecipeActionRoute(operation="select_one", operands=[
                    wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=0)),
                ]),
                wire.RecipeActionRoute(operation="finish_selection", command_ordinal=1),
            ])
            effective = EffectiveStart(seed, "CHARACTER.IRONCLAD", 0, options.act_pool, rng_mode=options.rng_mode,
                                       rng_implementation=NATIVE_RNG_IMPLEMENTATION)
            reply = _settled(vocabulary, opening)
            self.session.vocabulary = vocabulary
            self.session.opening, = reply.bind(vocabulary)
            return StartedRecipeRun(
                reply, b"",
                CommandTrace("start_run", 1, "decision", 15, 3, 1, 0, None), effective, False,
            )

        async def release(self, *, reuse: bool) -> None:
            pass

    async def acquire(_pool: EnginePool) -> Lease:
        return Lease()

    monkeypatch.setattr(RecipeCollector, "load_catalog", load_catalog)
    monkeypatch.setattr(EnginePool, "acquire", acquire)
    result = asyncio.run(recipe_collection.collect_recipe_diagnostic(
        options, output=tmp_path, seeds=("DIAGNOSTIC",), lanes=1, decision_budget=1, debug_validation=debug_validation,
    ))

    assert result["type"] == "recipe_collection_summary"
    assert result["failed_episodes"] == 0
    counts = dict(substantive=1, trusted_successors=2, native_steps=2, native_forced_steps=1)
    assert result["counts"] == counts
    assert result["verified_training_eligible_runs"] == result["verified_training_eligible_decisions"] == 1
    assert sorted(path.name for path in tmp_path.iterdir()) == ["summary.json"]
    assert json.loads((tmp_path / "summary.json").read_bytes()) == result
    rows = result["lanes"]
    assert isinstance(rows, list) and len(rows) == 1
    episodes = json_object(rows[0], "lane")["episodes"]
    assert isinstance(episodes, list) and len(episodes) == 1
    row = json_object(episodes[0], "episode")
    assert row["stop"] == "terminal" and row["failure"] is None
    assert row["counts"] == counts
    assert row["last_verified_native_step"] == {"revision": 2, "native_revision": "r2"}


@pytest.mark.parametrize("collect_critic_inputs", [False, True])
def test_recipe_ledger_keeps_one_step_for_a_confirmed_forced_chain(collect_critic_inputs: bool) -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    initial = _settled(vocabulary, _frame("r0", commands=2))
    opening, = initial.bind(vocabulary)
    ledger = _Ledger(opening, native_opening=initial.successors[0], audit=True, collect_critic_inputs=collect_critic_inputs)
    critic = CriticInputs("r0", None, None, None, None, None) if collect_critic_inputs else None
    ledger.current_critic_inputs = critic
    reply = _settled(vocabulary, _frame("r2", commands=2, source="r0"), opening, forced=1)
    (after, proof), = reply.bind_with_continuity(vocabulary, opening)
    receipt = replace(reply.successors[0], execution_progress=None)
    ledger.commit(after, receipt, proof, (1, -0.3), 1)
    assert ledger.count == 2 and ledger.outcome is None
    assert ledger.current.revision == "r2" and ledger.logps == [-0.3]
    step, = ledger.steps
    assert step.decision is opening and step.command_ordinal == 1
    assert step.targets.before_rows == (0,) and step.targets.target_rows == (0,)
    assert step.targets.after is ledger.current.entities
    assert ledger.evidence is not None and len(ledger.evidence) == 1
    assert ledger.critic_inputs == ([critic] if collect_critic_inputs else None)
    assert ledger.critic_credit is None and ledger.progress.total() is None
    with pytest.raises(RecipeError, match="unique direct successor"):
        ledger.commit(ledger.current, receipt, proof, (1, -0.3), 2)
    ledger.audit_behavior()
    ledger.evidence[0]["after"] = "foreign"
    with pytest.raises(RecipeError, match="settled history"):
        ledger.audit_behavior()


@pytest.mark.parametrize(("requested", "revision"), [(False, "r1"), (True, None), (True, "foreign")])
def test_bad_critic_binding_cannot_advance_a_confirmed_boundary(requested: bool, revision: str | None) -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    start = _settled(vocabulary, _frame("r0", commands=2))
    current, = start.bind(vocabulary)
    ledger = _Ledger(current, native_opening=start.successors[0], collect_critic_inputs=requested)
    critic = CriticInputs(revision, None, None, None, None, None) if revision else None
    reply = _settled(vocabulary, _frame("r1", commands=2, source="r0"), current, critic=critic)
    with pytest.raises(RecipeError, match="Critic inputs"):
        recipe_collection._settle_reply(reply, vocabulary, ledger, (0, -0.5), 1, 0, 2, None)
    assert ledger.current is current and not ledger.steps and ledger.count == 0


def test_unsettled_forced_boundary_is_never_offered_to_the_policy() -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    ledger = _ledger(vocabulary)
    reply = _settled(vocabulary, _frame("r1", commands=1, source="r0"), ledger.current)
    with pytest.raises(RecipeError, match="action domain"):
        recipe_collection._settle_reply(reply, vocabulary, ledger, (0, -0.5), 1, 0, 2, None)
    assert ledger.current.revision == "r0" and not ledger.steps and ledger.count == 0


@pytest.mark.parametrize("keep_proof", [True, False])
def test_settled_recipe_targets_follow_continuity_through_forced_steps(keep_proof: bool) -> None:
    def successor(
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
                    wire.RecipeActionRoute(operation="end_turn" if i == 0 else "leave_room", command_ordinal=i)
                    for i in range(commands)
                ]),
            ),
            completed=completed,
            entity_continuity=continuity,
        )

    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="catalog"), 10)
    initial = successor("before", (0, 1, 2, 3), 2)
    start = _settled(vocabulary, initial)
    opening, = start.bind(vocabulary)
    ledger = _Ledger(opening, native_opening=start.successors[0])
    # Independently compose the C# wire evidence for the two original commands.
    first = wire.RecipeContinuity(
        from_revision="before", to_revision="middle",
        pairs=[wire.EntityContinuation(before=0, after=1), wire.EntityContinuation(before=1, after=0)],
        removed_rows=[2],
    )
    second = wire.RecipeContinuity(
        from_revision="middle", to_revision="after",
        pairs=[wire.EntityContinuation(before=1, after=1)], removed_rows=[0],
    )
    oracle = RecipeWireReply.read(wire.RecipeReply(
        kind=wire.RecipeReply.Kind.ACTION_ADVANCE, start_revision="middle", stop="external",
        successors=[successor("middle", (4, 5), 1, first),
                    successor("after", (6, 7, 3), 2, second if keep_proof else None, completed=True)],
    ))
    (_, before), (_, continuation) = oracle.bind_with_continuity(vocabulary, opening)
    assert before is not None
    expected = before.then(continuation) if continuation is not None else None

    settled = wire.RecipeContinuity(
        from_revision="before", to_revision="after",
        pairs=[wire.EntityContinuation(before=0, after=1)], removed_rows=[2, 1],
    ) if keep_proof else None
    reply = _settled(vocabulary, successor("after", (6, 7, 3), 2, settled), opening, forced=1)
    (after, proof), = reply.bind_with_continuity(vocabulary, opening)
    assert proof == expected
    ledger.commit(after, reply.successors[0], proof, (1, -0.3), 1)

    step, = ledger.steps
    assert step.decision is opening and step.after is after
    assert step.targets.after is after.entities
    if keep_proof:
        assert step.targets.before_rows == (0,)
        assert step.targets.target_rows == (1,)
        assert step.targets.removed_rows == (2, 1)
        assert step.target_recipes is not None
        part, = step.target_recipes.parts
        assert part.indices.tolist() == [7]
    else:
        assert not step.targets.before_rows and not step.targets.target_rows and not step.targets.removed_rows


@pytest.mark.parametrize("victory", [False, True])
def test_critic_credit_uses_progress_before_each_sample_and_counts_forced_boundaries(victory: bool) -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)

    def delta(floors: list[int], bosses: list[int]) -> wire.ExecutionProgress:
        return wire.ExecutionProgress(change=Oneof(
            field="delta", value=wire.ProgressByAct(floors_by_act=floors, bosses_by_act=bosses),
        ))

    opening = _frame("r0", commands=2, combat=True)
    opening.execution_progress = delta([1, 0, 0], [0, 0, 0])
    start = _settled(vocabulary, opening, forced=1, battles=1)
    first, = start.bind(vocabulary)
    ledger = _Ledger(first, native_opening=start.successors[0], collect_critic_inputs=True)
    for i, (revision, commands, progress, forced, battles) in enumerate((
        ("r1", 2, wire.ExecutionProgress(change=Oneof(field="zero", value=wire.EmptyFact())), 0, 0),
        ("r3", 2, delta([0, 1, 0], [1, 0, 0]), 1, 1),
        ("r4", 0, delta([0, 0, 0], [0, 1, 0]), 0, 0),
    )):
        successor = _frame(revision, commands=commands, combat=bool(commands), victory=victory)
        successor.execution_progress = progress
        reply = _settled(vocabulary, successor, ledger.current, forced=forced, battles=battles)
        (after, proof), = reply.bind_with_continuity(vocabulary, ledger.current)
        ledger.commit(after, reply.successors[0], proof, (1, -0.3), i + 1)

    assert ledger.native_steps == 5 and ledger.native_forced_steps == 2
    assert ledger.progress.total() == NativeMilestones((1, 1, 0), (1, 1, 0))
    assert ledger.outcome is not None and ledger.outcome.victory_score == int(victory)
    assert [step.decision.revision for step in ledger.steps] == ["r0", "r1", "r3"]
    assert ledger.critic_credit == [
        CriticCreditStep(1 / 191, True, 1),
        CriticCreditStep(1 / 191, True, 1),
        CriticCreditStep(13 / 191, True, 2),
    ]


@pytest.mark.parametrize("starts_in_combat", [False, True])
def test_critic_credit_keeps_battle_ordinal_through_unsampled_fights(starts_in_combat: bool) -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    start = _settled(vocabulary, _frame("r0", commands=2, combat=starts_in_combat), battles=int(starts_in_combat))
    opening, = start.bind(vocabulary)
    ledger = _Ledger(opening, native_opening=start.successors[0], collect_critic_inputs=True)
    reply = _settled(vocabulary, _frame("r4", commands=2, combat=True), opening, forced=3, battles=2)
    (after, proof), = reply.bind_with_continuity(vocabulary, opening)
    ledger.commit(after, reply.successors[0], proof, (1, -0.3), 1)
    final = _settled(vocabulary, _frame("r5", commands=0), after)
    (terminal, proof), = final.bind_with_continuity(vocabulary, after)
    ledger.commit(terminal, final.successors[0], proof, (1, -0.3), 2)

    assert ledger.outcome == ArchiveOutcome("defeat", "run_ended_defeat")
    assert ledger.critic_credit == [
        CriticCreditStep(0.0, starts_in_combat, int(starts_in_combat)),
        CriticCreditStep(0.0, True, int(starts_in_combat) + 2),
    ]


@pytest.mark.parametrize("ordinal", [-1, 2, False])
def test_collector_rejects_an_action_outside_the_published_domain(ordinal: int) -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    ledger = _ledger(vocabulary, audit=True)
    decision = ledger.current
    session = cast(RustEngineSession, _FakeSession())

    async def choose(
        run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int,
        *, character: str | None = None,
    ) -> RecipeSample:
        return ordinal, -1.0

    result = asyncio.run(_play(session, ledger, vocabulary, "run", 1, choose, lambda _: 1))
    assert result == ("policy_failure", "Invalid recipe action ordinal")
    assert ledger.current is decision and not ledger.evidence


@pytest.mark.parametrize("probability", [float("nan"), float("inf"), 0.1])
def test_recipe_policy_must_report_a_valid_behavior_probability(probability: float) -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    ledger = _ledger(vocabulary, audit=True)
    decision = ledger.current

    async def choose(
        run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int,
        *, character: str | None = None,
    ) -> RecipeSample:
        return 0, probability

    session = cast(RustEngineSession, _FakeSession())
    stop = asyncio.run(_play(session, ledger, vocabulary, "run", 1, choose, lambda _: 1))
    assert stop == ("policy_failure", "Invalid behavior log probability")
    assert ledger.current is decision and not ledger.evidence


def test_recipe_collection_propagates_policy_resource_failure() -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    ledger = _ledger(vocabulary)
    decision = ledger.current

    async def choose(
        run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int,
        *, character: str | None = None,
    ) -> RecipeSample:
        raise PolicyResourceError("resource exhausted")

    session = cast(RustEngineSession, _FakeSession())
    with pytest.raises(PolicyResourceError, match="resource exhausted"):
        asyncio.run(_play(session, ledger, vocabulary, "run", 1, choose, lambda _: 1))
    assert ledger.current is decision


def test_recipe_qualification_retains_partial_scores_in_original_slot_order() -> None:
    start = EffectiveStart(
        "TEST", "CHARACTER.IRONCLAD", 0, "standard_unlocked",
        rng_mode=EXACT_RNG_MODE, rng_implementation=NATIVE_RNG_IMPLEMENTATION,
    )
    plan = GrpoGroupPlan.create(start, policy_id="frozen", group_size=3, policy_seed=17)
    outcome = ArchiveOutcome("defeat", "run_ended_defeat")
    progress = (NativeMilestones((2, 0, 0), (0, 0, 0)), None, NativeMilestones((1, 0, 0), (0, 0, 0)))
    attempts = [
        _Attempt({"stop": "terminal"}, RecipeEpisode(slot.run_id, (), (), outcome, value, 0, plan.policy_id))
        for slot, value in zip(plan.slots, progress, strict=True)
    ]
    reports = tuple(_report(plan, slot, attempt) for slot, attempt in zip(plan.slots, attempts, strict=True))
    assert qualified_scores(plan, reports) == (2 / 191, 1 / 191)
    assert reports[1].failure_code == "unknown_score" and reports[1].outcome == outcome
    unavailable = replace(reports[0], score=None, failure_code="unknown_score")
    assert qualified_scores(plan, (unavailable, *reports[1:])) is None
    with pytest.raises(LiveArchiveError, match="original GRPO slot in order"):
        qualified_scores(plan, reports[::-1])
    with pytest.raises(LiveArchiveError, match="original GRPO slot in order"):
        qualified_scores(plan, reports[:-1])


def test_native_forced_steps_do_not_spend_policy_budget_or_shift_rng() -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    ledger = _ledger(vocabulary, audit=True, forced=41)
    observed = []

    async def choose(run_id, decision, steps, seed, **kwargs):
        observed.append((decision.revision, len(steps), seed))
        return 0, -0.5

    class Session(_FakeSession):
        async def send_recipe_action(self, revision, route):
            assert route == 0
            end, commands, forced = {"r0": ("r35", 2, 34), "r35": ("r37", 0, 1)}[revision]
            body = _settled(vocabulary, _frame(end, commands=commands, source=revision), ledger.current, forced=forced)
            return EngineReply(body, b"", CommandTrace("action", len(observed), "decision", 0, 0, 0, 0, None))

    session = cast(RustEngineSession, Session())
    result = asyncio.run(_play(session, ledger, vocabulary, "run", 2, choose, lambda i: 100 + i))
    assert result == ("terminal", None)
    assert observed == [("r0", 0, 100), ("r35", 1, 101)]
    assert ledger.count == ledger.native_steps == 78 and ledger.native_forced_steps == 76
    assert ledger.substantive == len(ledger.steps) == 2
    assert [step.after.revision for step in ledger.steps if step.after] == ["r35", "r37"]
    ledger.audit_behavior()


@pytest.mark.parametrize("terminal", [False, True])
def test_collector_prepares_only_next_policy_root_on_settlement_worker(
    record_workers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal: bool,
) -> None:
    from threading import current_thread

    from autospire.config import ModelConfig
    from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy

    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    ledger = _ledger(vocabulary, character="CHARACTER.IRONCLAD")
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    prepare, precompile = model.prepare_decision, model.scene_encoder.precompile
    prepared, compiled = [], []

    def observe(decision, **kwargs):
        root = prepare(decision, **kwargs)
        prepared.append((root, current_thread()))
        return root

    def compile_edges(encoding):
        compiled.append(current_thread())
        precompile(encoding)

    class Session(_FakeSession):
        async def send_recipe_action(self, revision, route):
            index = int(revision[1:]) + 1
            commands = 0 if terminal and index == 2 else 2
            body = _settled(vocabulary, _frame(f"r{index}", commands=commands, source=revision), ledger.current)
            return EngineReply(body, b"", CommandTrace("action", index, "decision", 1, 0, 0, 0, None))

    monkeypatch.setattr(model, "prepare_decision", observe)
    monkeypatch.setattr(model.scene_encoder, "precompile", compile_edges)
    session = cast(RustEngineSession, Session())

    async def run():
        async with RecipeCollector(EngineOptions(tmp_path), 1) as collector, RecipeActor(
            model, width=1, wait_seconds=0, work_limit=32,
        ) as actor:
            prepare_jobs = record_workers(actor._prepare_executor)
            settlement_jobs = record_workers(collector._host_executor)
            result = await _play(
                session, ledger, vocabulary, "run", 2, actor, lambda i: i,
                host_executor=collector._host_executor,
            )

            assert prepared[0][1] in prepare_jobs
            assert prepared[1][1] in settlement_jobs
            return result

    assert asyncio.run(run()) == ("terminal" if terminal else "budget", None)
    (first, opening_worker), (second, successor_worker) = prepared
    assert compiled == [opening_worker, successor_worker]
    assert ledger.steps[0].prepared is first and ledger.steps[1].prepared is second
    assert second.scene is ledger.steps[0].after_scene and second.character == ledger.character


@pytest.mark.parametrize("ending", ["opening_timeout", "opening", "terminal", "budget", "interrupted", "mismatch"])
def test_native_settlement_publishes_only_confirmed_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str,
) -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    options = EngineOptions(tmp_path)
    decisions: list[DecisionRecipes] = []
    observed = []
    behavior = []

    def boundary(index: int) -> RecipeWireReply:
        terminal = ending == "opening" or index == 2 and ending in ("terminal", "mismatch")
        revision = f"r{index}"
        frame = _frame(revision, commands=0 if terminal else 2, combat=not terminal,
                       source=f"r{index - 1}" if index else None)
        frame.execution_progress = wire.ExecutionProgress(change=Oneof(
            field="delta", value=wire.ProgressByAct(
                floors_by_act=[2, 0, 0] if not index else [0, 1, 0],
                bosses_by_act=[1, 0, 0] if index == 1 else [0, 0, 0],
            ),
        ))
        critic = None if terminal else CriticInputs(revision, None, None, None, None, None)
        previous = decisions[-1] if decisions else None
        reply = _settled(
            vocabulary, frame, previous, forced=(71, 82, 2)[index], battles=(2, 3, 0)[index], critic=critic,
        )
        decision, = reply.bind(vocabulary, previous)
        decisions.append(decision)
        return reply

    class Trajectory:
        def logps(self, steps):
            assert len(steps) == len(behavior)
            return tuple(reversed(behavior)) if ending == "mismatch" else tuple(behavior)

    trajectory = Trajectory()

    class Session(_FakeSession):
        is_primed = can_reuse = True
        critic_move_vocabulary_id = "moves"
        critic_move_count = 1

        def begin_trajectory(self):
            assert len(decisions) == 1 and not behavior
            self.recording = True

        def record_behavior(self, logp):
            assert self.recording
            behavior.append(logp)

        def take_trajectory(self):
            assert self.recording
            assert ending in ("opening", "terminal", "mismatch")
            return trajectory

        async def send_recipe_action(self, revision, route):
            index = len(behavior)
            assert (revision, route) == (f"r{index-1}", 1)
            if ending == "interrupted" and index == 2:
                raise EngineError("unconfirmed forced step")
            return EngineReply(boundary(index), b"", CommandTrace("action", index, "decision", 1, 0, 0, 0, None))

    class Lease:
        session = Session()

        async def start_recipe_run(self, seed, vocabulary, **kwargs):
            if ending == "opening_timeout":
                raise EngineError("settlement timed out")
            effective = EffectiveStart(seed, "CHARACTER.IRONCLAD", 0, options.act_pool, rng_mode=options.rng_mode,
                                       rng_implementation=NATIVE_RNG_IMPLEMENTATION)
            return StartedRecipeRun(boundary(0), b"", CommandTrace("start_run", 0, "decision", 1, 0, 0, 0, None),
                                    effective, False)

        async def release(self, *, reuse):
            assert reuse == (ending not in ("opening_timeout", "interrupted", "mismatch"))

    async def acquire(_pool):
        return Lease()

    async def choose(run_id, decision, steps, seed, **kwargs):
        observed.append((decision.revision, len(steps), seed))
        return 1, -0.25 * len(observed)

    async def capture():
        async with RecipeCollector(options, 1, critic_inputs=True) as collector:
            return await collector._capture_recipe(
                vocabulary=vocabulary, seed="SETTLED", run_id="run", policy_id="test", choose=choose,
                finish=None, seed_for=lambda i: 50 + i, budget=2, plan=None, debug_validation=ending != "opening",
            )

    monkeypatch.setattr(EnginePool, "acquire", acquire)
    result = asyncio.run(capture())
    if ending == "opening_timeout":
        assert result.row["stop"] == "collection_failure" and result.run is None
        assert result.row["failure"] == "settlement timed out"
        assert not observed and not behavior and "counts" not in result.row
        return
    if ending == "mismatch":
        assert result.row["stop"] == "collection_failure" and result.run is None
        assert result.row["failure"] == "Native trajectory disagrees with sampled behavior"
        return
    assert result.row["stop"] == ("terminal" if ending == "opening" else ending)
    if ending == "opening":
        assert not observed and not behavior
        assert result.run is not None and not result.run.steps and not result.run.behavior_logps
        assert result.run.progress == NativeMilestones((2, 0, 0), (0, 0, 0))
        assert result.row["counts"] == dict(substantive=0, trusted_successors=71, native_steps=71, native_forced_steps=71)
        return

    assert observed == [("r0", 0, 50), ("r1", 1, 51)]
    assert behavior == [-0.25, -0.5]
    if ending == "interrupted":
        assert result.run is None and result.row["failure"] == "unconfirmed forced step"
        assert result.row["last_verified_native_step"] == {"revision": 154, "native_revision": "r1"}
        assert result.row["counts"] == dict(substantive=1, trusted_successors=154, native_steps=154, native_forced_steps=153)
        return
    assert result.row["counts"] == dict(substantive=2, trusted_successors=157, native_steps=157, native_forced_steps=155)
    if ending == "budget":
        assert result.run is None
        return
    run = result.run
    assert run is not None and run.native_trajectory is trajectory
    assert run.behavior_logps == (-0.25, -0.5)
    first, second = run.steps
    assert first.decision is decisions[0] and first.after is second.decision is decisions[1]
    assert second.after is decisions[2] and second.targets.target_rows == (0,)
    assert run.progress == NativeMilestones((2, 2, 0), (1, 0, 0))
    assert run.critic_credit == (CriticCreditStep(2 / 191, True, 2), CriticCreditStep(14 / 191, True, 5))
    assert run.critic_inputs is not None and [item.revision for item in run.critic_inputs if item] == ["r0", "r1"]


def test_native_settlement_drains_worker_before_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import Event, get_ident

    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    ledger = _ledger(vocabulary)
    body = _settled(vocabulary, _frame("r1", source="r0", commands=0), ledger.current)

    class Session(_FakeSession):
        async def send_recipe_action(self, revision, route):
            return EngineReply(body, b"", CommandTrace("action", 1, "decision", 0, 0, 0, 0, None))

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        owner = get_ident()
        started, release = asyncio.Event(), Event()
        settle = recipe_collection._settle_reply

        def paused(*args):
            assert get_ident() != owner
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            return settle(*args)

        monkeypatch.setattr(recipe_collection, "_settle_reply", paused)
        session = cast(RustEngineSession, Session())
        task = asyncio.create_task(_play(session, ledger, vocabulary, "test", 1, _uniform_recipe, lambda _: 0))
        try:
            await asyncio.wait_for(started.wait(), 2)
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done() and not ledger.steps
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ledger.current.revision == "r1" and len(ledger.steps) == 1

    asyncio.run(exercise())

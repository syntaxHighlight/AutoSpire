"""Settle sampled recipe actions in native execution order, including their forced suffix."""

import asyncio
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, Mock
from weakref import ref

import numpy as np
import pytest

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
from autospire.recipe_wire import (
    ExecutionProgress,
    ProgressByAct,
    RecipeContinuity,
    RecipeWireSuccessor,
)
from autospire.recipes import (
    DecisionRecipes,
    RecipeAction,
    RecipeError,
    RecipeOperand,
    RecipeRoutes,
    RecipeRows,
    RecipeVocabulary,
)
from autospire.representation.recipe_steps import RecipeStep
from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION
from autospire.rollouts import native_round, recipe_collection
from autospire.rollouts.qualification import GroupPlan, qualified_scores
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


def _empty_catalog(vocabulary_id: str = "TEST-VOCAB") -> InstalledVocabulary:
    stub = object.__new__(InstalledVocabulary)
    stub.plan = FrozenVocabulary(vocabulary_id, b"{}", 1, (), ())
    return stub


def _vocab(vocabulary_id: str = "VOCAB", table_size: int = 1) -> RecipeVocabulary:
    return RecipeVocabulary(_empty_catalog(vocabulary_id), table_size)


class _FakeSession:
    def record_behavior(self, logp: float) -> None:
        pass

    async def send_recipe_action(self, revision: str, route: int) -> EngineReply:
        raise AssertionError("Unexpected native action")

    async def consume_recipe_action(self, revision, route, consume, *, executor):
        reply = await self.send_recipe_action(revision, route)
        return await run_recipe_work(executor, lambda: consume(reply))


def test_collect_recipes_reports_finished_attempts_across_lanes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Trajectory:
        pass

    catalog = _empty_catalog()
    vocabulary = _vocab("VOCAB")
    finished: list[str] = []
    progress: list[tuple[int, str]] = []
    trajectories: list[ref[Trajectory]] = []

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
            trajectory = Trajectory()
            trajectories.append(ref(trajectory))
            return _Attempt({"seed": seed}, RecipeEpisode(
                seed, (), (), outcome, None, 0, "policy", native_trajectory=trajectory,
            ))

        def on_run_finished(count: int) -> None:
            assert all(owner() is None for owner in trajectories)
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
        assert tuple(run.run_id if run is not None else None for run in result.runs) == ("SLOW", None, "LAST", "FAST")
        assert result.manifest["failed_episodes"] == 1

    asyncio.run(collect())


def test_collect_recipes_respects_rollout_concurrency_and_shared_credits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = _empty_catalog()
    vocabulary = _vocab("VOCAB")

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
        assert tuple(ep.run_id for ep in first.runs if ep is not None) == ("A1", "A2", "A3", "A4")
        assert tuple(ep.run_id for ep in second.runs if ep is not None) == ("B1", "B2", "B3", "B4")

    asyncio.run(run())


def _frame(
    revision: str, *, commands: int, source: str | None = None,
    combat: bool = False, victory: bool = False,
    routes: RecipeRoutes | None = None,
    execution_progress: ExecutionProgress | None = None,
) -> RecipeWireSuccessor:
    proof = RecipeContinuity(
        from_revision=source, to_revision=revision, pairs=((0, 0),), removed_rows=(),
    ) if source is not None else None
    decision = DecisionRecipes(
        revision=revision,
        entities=RecipeRows(1, np.array([0, 1], dtype=np.uint32), np.array([0], dtype=np.uint32), None),
        sections=(("combat", 1),) if combat else (),
        relations=(),
        routes=routes if routes is not None else RecipeRoutes(tuple(
            RecipeAction("choose_event_option", i, ()) for i in range(commands)
        )),
    )
    return RecipeWireSuccessor(
        vocabulary_id="VOCAB", decision=decision, continuity=proof,
        execution_progress=execution_progress,
        outcome_source=("run_ended_victory" if victory else "run_ended_defeat") if not commands else None,
        victory=victory if not commands else None,
    )


def _settled(
    vocabulary: RecipeVocabulary, frame: RecipeWireSuccessor, previous: DecisionRecipes | None = None,
    *, forced: int = 0, battles: int = 0, critic: CriticInputs | None = None,
) -> RecipeWireSuccessor:
    """Build a single native boundary with hand-authored evidence independent of the Rust adapter."""
    return replace(
        frame, vocabulary_id=vocabulary.message.vocabulary_id, critic_inputs=critic,
        execution_progress=frame.execution_progress or ExecutionProgress(),
        native_steps=forced + int(previous is not None),
        native_forced_steps=forced,
        native_battles=battles,
    )


def _ledger(
    vocabulary: RecipeVocabulary, *, audit: bool = False, character: str | None = None, forced: int = 0,
) -> _Ledger:
    initial = _settled(vocabulary, _frame("r0", commands=2), forced=forced)
    return _Ledger(initial, vocabulary, audit=audit, character=character)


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
            return EngineReply(response, CommandTrace(1, 20, 4, None))

    class Lease:
        def __init__(self) -> None:
            self.session = Session()

        async def start_recipe_run(
            self, seed: str, vocabulary: RecipeVocabulary, *, critic_inputs: bool,
            target: RunTarget | None = None,
        ) -> StartedRecipeRun:
            assert not critic_inputs and target is None
            opening = _frame("r0", commands=2, routes=RecipeRoutes((
                RecipeAction("select_one", 0, (RecipeOperand("source", "row", 0),)),
                RecipeAction("finish_selection", 1, ()),
            )))
            effective = EffectiveStart(seed, "CHARACTER.IRONCLAD", 0, options.act_pool, rng_mode=options.rng_mode,
                                       rng_implementation=NATIVE_RNG_IMPLEMENTATION)
            reply = _settled(vocabulary, opening)
            self.session.vocabulary = vocabulary
            self.session.opening = reply.bind(vocabulary)
            return StartedRecipeRun(
                reply, CommandTrace(0, 15, 3, None), effective, False,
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
    timings = json_object(result["timings"], "diagnostic timings")
    assert timings["native_response_bytes"] == 35 and timings["native_round_trip_ms"] == 7
    assert set(timings) == {
        "native_response_bytes", "native_round_trip_ms", "policy_ms", "recipe_binding_and_settlement_ms",
    }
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
    vocabulary = _vocab("VOCAB")
    critic = CriticInputs("r0", None, None, None, None, None) if collect_critic_inputs else None
    initial = _settled(vocabulary, _frame("r0", commands=2), critic=critic)
    ledger = _Ledger(initial, vocabulary, audit=True, collect_critic_inputs=collect_critic_inputs)
    opening = ledger.current
    reply = _settled(
        vocabulary, _frame("r2", commands=2, source="r0"), opening, forced=1,
        critic=replace(critic, revision="r2") if critic is not None else None,
    )
    receipt = replace(reply, execution_progress=None)
    ledger.commit(receipt, (1, -0.3), 1)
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
        ledger.commit(receipt, (1, -0.3), 2)
    ledger.audit_behavior()
    ledger.evidence[0]["after"] = "foreign"
    with pytest.raises(RecipeError, match="settled history"):
        ledger.audit_behavior()


@pytest.mark.parametrize(("requested", "revision"), [(False, "r1"), (True, None), (True, "foreign")])
def test_bad_critic_binding_cannot_advance_a_confirmed_boundary(requested: bool, revision: str | None) -> None:
    vocabulary = _vocab("VOCAB")
    opening_critic = CriticInputs("r0", None, None, None, None, None) if requested else None
    start = _settled(vocabulary, _frame("r0", commands=2), critic=opening_critic)
    ledger = _Ledger(start, vocabulary, collect_critic_inputs=requested)
    current = ledger.current
    critic = CriticInputs(revision, None, None, None, None, None) if revision else None
    reply = _settled(vocabulary, _frame("r1", commands=2, source="r0"), current, critic=critic)
    with pytest.raises(RecipeError, match="Critic inputs"):
        recipe_collection._settle_reply(EngineReply(reply, CommandTrace(1, 20, 4, None)), ledger, (0, -0.5), 2, None)
    assert ledger.current is current and not ledger.steps and ledger.count == 0


def test_unsettled_forced_boundary_is_never_offered_to_the_policy() -> None:
    vocabulary = _vocab("VOCAB")
    ledger = _ledger(vocabulary)
    reply = _settled(vocabulary, _frame("r1", commands=1, source="r0"), ledger.current)
    with pytest.raises(RecipeError, match="action domain"):
        recipe_collection._settle_reply(EngineReply(reply, CommandTrace(1, 20, 4, None)), ledger, (0, -0.5), 2, None)
    assert ledger.current.revision == "r0" and not ledger.steps and ledger.count == 0


@pytest.mark.parametrize("invalid", ["vocabulary", "predecessor", "successor", "critic", "terminal_critic"])
def test_round_settlement_rejects_foreign_evidence_before_publication(invalid: str) -> None:
    vocabulary = _vocab()
    opening = _settled(
        vocabulary, _frame("r0", commands=2), critic=CriticInputs("r0", None, None, None, None, None),
    )
    lane = native_round._Lane(Mock(), Mock())
    lane.settle(Mock(failure=None, position=0, successor=Mock(return_value=opening)), vocabulary, True, False)
    lane.sample = (1, -0.3)
    boundary = _frame("r1", commands=0 if invalid == "terminal_critic" else 2)
    receipt = replace(
        boundary, native_steps=1,
        vocabulary_id="other" if invalid == "vocabulary" else vocabulary.message.vocabulary_id,
        continuity=RecipeContinuity(
            "other" if invalid == "predecessor" else "r0", "other" if invalid == "successor" else "r1", (), (),
        ),
        critic_inputs=CriticInputs("other" if invalid == "critic" else "r1", None, None, None, None, None),
    )
    with pytest.raises(RecipeError, match="Critic inputs" if "critic" in invalid else invalid):
        lane.settle(Mock(failure=None, position=1, successor=Mock(return_value=receipt)), vocabulary, True, False)
    assert lane.ledger is not None and lane.ledger.current is opening.decision
    assert not lane.ledger.steps and lane.ledger.outcome is None


def test_round_terminal_seals_the_submitted_action_and_predecessor_critic() -> None:
    vocabulary = _vocab()
    start = EffectiveStart(
        "TEST", "CHARACTER.IRONCLAD", 0, "standard_unlocked",
        rng_mode=EXACT_RNG_MODE, rng_implementation=NATIVE_RNG_IMPLEMENTATION,
    )
    plan = GroupPlan.create(start, policy_id="policy", group_size=2, policy_seed=0)
    lane = native_round._Lane(plan, plan.slots[0])
    critic = CriticInputs("r0", None, None, None, None, None)
    opening = _settled(vocabulary, _frame("r0", commands=2), critic=critic, forced=2)
    lane.settle(Mock(failure=None, position=0, successor=Mock(return_value=opening)), vocabulary, True, True)
    lane.sample = (1, -0.3)
    final = _settled(vocabulary, _frame("r4", commands=0, source="r0", victory=True), opening.decision, forced=1)
    terminal = Mock(failure=None, position=1, successor=Mock(return_value=final))
    terminal.trajectory.return_value.logps.return_value = (-0.3,)
    lane.settle(terminal, vocabulary, True, True)
    result = lane.finish(terminal)
    assert result.run is not None and result.run.outcome == ArchiveOutcome("victory", "run_ended_victory")
    assert result.run.critic_inputs == (critic,) and result.run.behavior_logps == (-0.3,)
    assert result.row["counts"] == dict(substantive=1, trusted_successors=4, native_steps=4, native_forced_steps=3)


@pytest.mark.parametrize("keep_proof", [True, False])
def test_settled_recipe_targets_follow_continuity_through_forced_steps(keep_proof: bool) -> None:
    def successor(
        revision: str, indices: tuple[int, ...], commands: int, continuity: RecipeContinuity | None = None,
    ) -> RecipeWireSuccessor:
        rows = len(indices)
        decision = DecisionRecipes(
            revision=revision,
            entities=RecipeRows(
                rows, np.arange(rows + 1, dtype=np.uint32), np.array(indices, dtype=np.uint32), None,
            ),
            sections=(),
            relations=(),
            routes=RecipeRoutes(tuple(
                RecipeAction("end_turn" if i == 0 else "leave_room", i, ()) for i in range(commands)
            )),
        )
        return RecipeWireSuccessor(
            "catalog", decision, continuity, execution_progress=None, outcome_source=None, victory=None,
        )

    vocabulary = _vocab("catalog", 10)
    initial = successor("before", (0, 1, 2, 3), 2)
    start = _settled(vocabulary, initial)
    ledger = _Ledger(start, vocabulary)
    opening = ledger.current
    # Independently compose the per-command evidence from the C# reference.
    first = RecipeContinuity("before", "middle", ((0, 1), (1, 0)), (2,))
    second = RecipeContinuity("middle", "after", ((1, 1),), (0,)) if keep_proof else None
    expected = None
    if second is not None:
        assert first.to_revision == second.from_revision
        following = dict(second.pairs)
        expected = RecipeContinuity(
            first.from_revision, second.to_revision,
            tuple((i, following[j]) for i, j in first.pairs if j in following),
            first.removed_rows + tuple(i for i, j in first.pairs if j in second.removed_rows),
        )

    settled = RecipeContinuity("before", "after", ((0, 1),), (2, 1)) if keep_proof else None
    reply = _settled(vocabulary, successor("after", (6, 7, 3), 2, settled), opening, forced=1)
    ledger.commit(reply, (1, -0.3), 1)
    after = ledger.current
    step, = ledger.steps
    assert step.decision is opening and step.after is after
    assert step.targets.after is after.entities
    if expected is not None:
        assert (opening.revision, after.revision) == (expected.from_revision, expected.to_revision)
        assert tuple(zip(step.targets.before_rows, step.targets.target_rows, strict=True)) == expected.pairs
        assert step.targets.removed_rows == expected.removed_rows == (2, 1)
        assert step.target_recipes is not None
        part, = step.target_recipes.parts
        assert part.indices.tolist() == [7]
    else:
        assert not step.targets.before_rows and not step.targets.target_rows and not step.targets.removed_rows


@pytest.mark.parametrize("victory", [False, True])
def test_critic_credit_uses_progress_before_each_sample_and_counts_forced_boundaries(victory: bool) -> None:
    vocabulary = _vocab("VOCAB")

    def delta(floors: tuple[int, ...], bosses: tuple[int, ...]) -> ExecutionProgress:
        return ExecutionProgress(delta=ProgressByAct(floors_by_act=floors, bosses_by_act=bosses))

    opening = _frame("r0", commands=2, combat=True, execution_progress=delta((1, 0, 0), (0, 0, 0)))
    start = _settled(vocabulary, opening, forced=1, battles=1, critic=CriticInputs("r0", None, None, None, None, None))
    ledger = _Ledger(start, vocabulary, collect_critic_inputs=True)
    for i, (revision, commands, progress, forced, battles) in enumerate((
        ("r1", 2, ExecutionProgress(), 0, 0),
        ("r3", 2, delta((0, 1, 0), (1, 0, 0)), 1, 1),
        ("r4", 0, delta((0, 0, 0), (0, 1, 0)), 0, 0),
    )):
        successor = _frame(revision, commands=commands, combat=bool(commands), victory=victory,
                           execution_progress=progress)
        critic = CriticInputs(revision, None, None, None, None, None) if commands else None
        reply = _settled(vocabulary, successor, ledger.current, forced=forced, battles=battles, critic=critic)
        ledger.commit(reply, (1, -0.3), i + 1)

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
    vocabulary = _vocab("VOCAB")
    start = _settled(
        vocabulary, _frame("r0", commands=2, combat=starts_in_combat), battles=int(starts_in_combat),
        critic=CriticInputs("r0", None, None, None, None, None),
    )
    ledger = _Ledger(start, vocabulary, collect_critic_inputs=True)
    reply = _settled(
        vocabulary, _frame("r4", commands=2, combat=True), ledger.current, forced=3, battles=2,
        critic=CriticInputs("r4", None, None, None, None, None),
    )
    ledger.commit(reply, (1, -0.3), 1)
    final = _settled(vocabulary, _frame("r5", commands=0), ledger.current)
    ledger.commit(final, (1, -0.3), 2)

    assert ledger.outcome == ArchiveOutcome("defeat", "run_ended_defeat")
    assert ledger.critic_credit == [
        CriticCreditStep(0.0, starts_in_combat, int(starts_in_combat)),
        CriticCreditStep(0.0, True, int(starts_in_combat) + 2),
    ]


@pytest.mark.parametrize("ordinal", [-1, 2, False])
def test_collector_rejects_an_action_outside_the_published_domain(ordinal: int) -> None:
    vocabulary = _vocab("VOCAB")
    ledger = _ledger(vocabulary, audit=True)
    decision = ledger.current
    session = cast(RustEngineSession, _FakeSession())

    async def choose(
        run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int,
        *, character: str | None = None,
    ) -> RecipeSample:
        return ordinal, -1.0

    result = asyncio.run(_play(session, ledger, "run", 1, choose, lambda _: 1))
    assert result == ("policy_failure", "Invalid recipe action ordinal")
    assert ledger.current is decision and not ledger.evidence


@pytest.mark.parametrize("probability", [float("nan"), float("inf"), 0.1])
def test_recipe_policy_must_report_a_valid_behavior_probability(probability: float) -> None:
    vocabulary = _vocab("VOCAB")
    ledger = _ledger(vocabulary, audit=True)
    decision = ledger.current

    async def choose(
        run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int,
        *, character: str | None = None,
    ) -> RecipeSample:
        return 0, probability

    session = cast(RustEngineSession, _FakeSession())
    stop = asyncio.run(_play(session, ledger, "run", 1, choose, lambda _: 1))
    assert stop == ("policy_failure", "Invalid behavior log probability")
    assert ledger.current is decision and not ledger.evidence


def test_recipe_collection_propagates_policy_resource_failure() -> None:
    vocabulary = _vocab("VOCAB")
    ledger = _ledger(vocabulary)
    decision = ledger.current

    async def choose(
        run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int,
        *, character: str | None = None,
    ) -> RecipeSample:
        raise PolicyResourceError("resource exhausted")

    session = cast(RustEngineSession, _FakeSession())
    with pytest.raises(PolicyResourceError, match="resource exhausted"):
        asyncio.run(_play(session, ledger, "run", 1, choose, lambda _: 1))
    assert ledger.current is decision


def test_recipe_qualification_retains_partial_scores_in_original_slot_order() -> None:
    start = EffectiveStart(
        "TEST", "CHARACTER.IRONCLAD", 0, "standard_unlocked",
        rng_mode=EXACT_RNG_MODE, rng_implementation=NATIVE_RNG_IMPLEMENTATION,
    )
    plan = GroupPlan.create(start, policy_id="frozen", group_size=3, policy_seed=17)
    outcome = ArchiveOutcome("defeat", "run_ended_defeat")
    progress = (NativeMilestones((2, 0, 0), (0, 0, 0)), None, NativeMilestones((1, 0, 0), (0, 0, 0)))
    attempts = [
        _Attempt({"stop": "terminal"}, RecipeEpisode(slot.run_id, (), (), outcome, value, 0, plan.policy_id))
        for slot, value in zip(plan.slots, progress, strict=True)
    ]
    reports = tuple(_report(slot, attempt) for slot, attempt in zip(plan.slots, attempts, strict=True))
    assert qualified_scores(plan, reports) == (2 / 191, 1 / 191)
    assert reports[1].failure_code == "unknown_score" and reports[1].outcome == outcome
    unavailable = replace(reports[0], score=None, failure_code="unknown_score")
    assert qualified_scores(plan, (unavailable, *reports[1:])) is None
    with pytest.raises(LiveArchiveError, match="original group slot in order"):
        qualified_scores(plan, reports[::-1])
    with pytest.raises(LiveArchiveError, match="original group slot in order"):
        qualified_scores(plan, reports[:-1])


def test_round_aggregates_native_results_in_plan_order_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vocabulary = _vocab()
    plans = [
        GroupPlan.create(
            EffectiveStart(seed, "CHARACTER.IRONCLAD", 0, "standard_unlocked",
                           rng_mode=EXACT_RNG_MODE, rng_implementation=NATIVE_RNG_IMPLEMENTATION),
            policy_id="policy", group_size=3, policy_seed=42,
        )
        for seed in ("FIRST", "SECOND")
    ]
    outputs = [(tmp_path / plan.start.seed, plan) for plan in plans]
    results = {}
    for plan in reversed(plans):
        for slot in reversed(plan.slots):
            failed = plan is plans[1] and slot.group_slot > 0
            row = {"run_id": slot.run_id, "stop": "budget" if failed else "terminal"}
            run = None if failed else RecipeEpisode(
                slot.run_id, (), (), ArchiveOutcome("defeat", "run_ended_defeat"),
                NativeMilestones((slot.group_slot, 0, 0), (0, 0, 0)), 0, plan.policy_id,
            )
            results[slot.run_id] = _Attempt(row, run), "budget" if failed else None
    capture = AsyncMock(return_value=(results, {"jobs": 12}))
    monkeypatch.setattr(native_round, "capture", capture)
    monkeypatch.setattr(RecipeCollector, "load_catalog", AsyncMock(return_value=vocabulary.message))
    monkeypatch.setattr(RecipeCollector, "_capture_recipe", AsyncMock(side_effect=AssertionError("single-run retry")))

    async def collect() -> None:
        async with RecipeCollector(EngineOptions(tmp_path), concurrency=3) as collector:
            with pytest.raises(CollectionError, match="different vocabulary"):
                await collector.collect_recipe_round(
                    outputs, vocabulary=_vocab("foreign"), decision_budget=1, policy_id="policy", actor=Mock(),
                )
            collection = await collector.collect_recipe_round(
                outputs, vocabulary=vocabulary, decision_budget=1, policy_id="policy", actor=Mock(),
            )
        capture.assert_awaited_once()
        assert capture.await_args.args[0] == plans and capture.await_args.kwargs["capacity"] == 3
        assert collection.native_stats == {"jobs": 12}
        first, second = collection.groups
        assert first.scores == (0.0, 1 / 191, 2 / 191) and second.scores is None
        for (output, plan), group in zip(outputs, collection.groups, strict=True):
            summary = json.loads((output / "summary.json").read_bytes())
            assert summary == group.manifest
            assert "wall_ms" not in summary and "batching" not in summary
            assert [lane["run_id"] for lane in summary["lanes"]] == [slot.run_id for slot in plan.slots]
            assert [row["run_id"] for row in summary["group"]["slots"]] == [slot.run_id for slot in plan.slots]
            assert summary["group"]["retry_reasons"] == ({} if group is first else {"budget": 2})
            assert summary["group"]["failures"] == ({} if group is first else {"collection_failure": 2})

    asyncio.run(collect())


def test_native_forced_steps_do_not_spend_policy_budget_or_shift_rng() -> None:
    vocabulary = _vocab("VOCAB")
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
            return EngineReply(body, CommandTrace(len(observed), 0, 0, None))

    session = cast(RustEngineSession, Session())
    result = asyncio.run(_play(session, ledger, "run", 2, choose, lambda i: 100 + i))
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

    vocabulary = _vocab("VOCAB")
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
            return EngineReply(body, CommandTrace(index, 1, 0, None))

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
                session, ledger, "run", 2, actor, lambda i: i,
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
    vocabulary = _vocab("VOCAB")
    options = EngineOptions(tmp_path)
    decisions: list[DecisionRecipes] = []
    observed = []
    behavior = []

    def boundary(index: int) -> RecipeWireSuccessor:
        terminal = ending == "opening" or index == 2 and ending in ("terminal", "mismatch")
        revision = f"r{index}"
        frame = _frame(
            revision, commands=0 if terminal else 2, combat=not terminal,
            source=f"r{index - 1}" if index else None,
            execution_progress=ExecutionProgress(delta=ProgressByAct(
                floors_by_act=(2, 0, 0) if not index else (0, 1, 0),
                bosses_by_act=(1, 0, 0) if index == 1 else (0, 0, 0),
            )),
        )
        critic = None if terminal else CriticInputs(revision, None, None, None, None, None)
        previous = decisions[-1] if decisions else None
        reply = _settled(
            vocabulary, frame, previous, forced=(71, 82, 2)[index], battles=(2, 3, 0)[index], critic=critic,
        )
        decision = reply.bind(vocabulary, previous, privileged=True)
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
            return EngineReply(boundary(index), CommandTrace(index, 1, 0, None))

    class Lease:
        session = Session()

        async def start_recipe_run(self, seed, vocabulary, **kwargs):
            if ending == "opening_timeout":
                raise EngineError("settlement timed out")
            effective = EffectiveStart(seed, "CHARACTER.IRONCLAD", 0, options.act_pool, rng_mode=options.rng_mode,
                                       rng_implementation=NATIVE_RNG_IMPLEMENTATION)
            return StartedRecipeRun(boundary(0), CommandTrace(0, 1, 0, None),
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
                finish=None, seed_for=lambda i: 50 + i, budget=2, debug_validation=ending != "opening",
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

    vocabulary = _vocab("VOCAB")
    ledger = _ledger(vocabulary)
    body = _settled(vocabulary, _frame("r1", source="r0", commands=0), ledger.current)

    class Session(_FakeSession):
        async def send_recipe_action(self, revision, route):
            return EngineReply(body, CommandTrace(1, 0, 0, None))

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
        task = asyncio.create_task(_play(session, ledger, "test", 1, _uniform_recipe, lambda _: 0))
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

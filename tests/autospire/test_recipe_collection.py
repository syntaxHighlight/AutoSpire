"""Settle sampled recipe actions in native execution order, including their forced suffix."""

import asyncio
import json
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from struct import pack

import pytest
from protobuf import Oneof

from autospire import public_decision_pb as wire
from autospire.critic_inputs import CriticInputs
from autospire.engine import GAME_BUILD, RunTarget
from autospire.engine.catalog import DefinitionCatalog
from autospire.engine.session import (
    EffectiveStart,
    EngineOptions,
    EnginePool,
    EngineSession,
    RecipeChoicePrefix,
    StartedRecipeRun,
)
from autospire.engine.transport import CommandTrace, EngineReply
from autospire.json_types import json_object
from autospire.recipe_wire import RecipeWireReply
from autospire.recipes import DecisionRecipes, RecipeError, RecipeVocabulary
from autospire.representation.recipe_steps import RecipeStep
from autospire.representation.vocabulary import EntityVocabulary
from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION
from autospire.rollouts import recipe_collection
from autospire.rollouts.qualification import GrpoGroupPlan, qualified_scores
from autospire.rollouts.recipe_collection import (
    CollectionError,
    PolicyResourceError,
    RecipeCollector,
    RecipeEpisode,
    RecipePrefixPublisher,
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


def test_collect_recipes_reports_finished_attempts_across_lanes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = DefinitionCatalog({}, {})
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    finished: list[str] = []
    progress: list[tuple[int, str]] = []

    async def load_catalog(self: RecipeCollector) -> DefinitionCatalog:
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
        collector = RecipeCollector(EngineOptions(tmp_path, tmp_path / "dotnet"), concurrency=2)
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
    catalog = DefinitionCatalog({}, {})
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)

    async def load_catalog(self: RecipeCollector) -> DefinitionCatalog:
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
        collector = RecipeCollector(EngineOptions(tmp_path, tmp_path / "dotnet"), concurrency=6)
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
    revision: str, *, commands: int, source: str | None = None, completed: bool | None = None,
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
                wire.RecipeActionRoute(operation="choose", command_ordinal=i) for i in range(commands)
            ]),
        ),
        completed=completed, entity_continuity=proof,
        victory=victory if not commands else None,
        outcome_source=("run_ended_victory" if victory else "run_ended_defeat") if not commands else None,
    )


@pytest.mark.parametrize("debug_validation", [False, True])
def test_uniform_diagnostic_runs_smoke_without_native_archive_or_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, debug_validation: bool,
) -> None:
    options = EngineOptions(tmp_path, tmp_path / "dotnet")

    async def load_catalog(collector: RecipeCollector) -> DefinitionCatalog:
        return DefinitionCatalog({}, {})

    class Session:
        is_running = True
        is_primed = False
        can_reuse = True
        critic_move_count = 0

        async def publish_recipe_prefix(
            self, decision: DecisionRecipes, route: int, picks: tuple[int, ...], target: int | None,
        ) -> tuple[RecipeChoicePrefix, CommandTrace]:
            assert (decision.revision, route, picks, target) == ("r0", 0, (), None)
            return RecipeChoicePrefix((), (0, "submit")), CommandTrace("prefix", 2, "choice", 10, 2, 1, 0, None)

        async def send_recipe_action(
            self, revision: str, route: int, picks: tuple[int, ...] | None, *, max_steps: int | None,
        ) -> EngineReply:
            assert (revision, route, picks, max_steps) == ("r0", 0, (), 1)
            successors = [_frame("r1", commands=1, source="r0"), _frame("r2", commands=0, source="r1", completed=True)]
            response = RecipeWireReply.read(wire.RecipeReply(
                kind=wire.RecipeReply.Kind.ACTION_ADVANCE, start_revision="r1", stop="terminal",
                successors=successors,
            ))
            return EngineReply(response, b"", CommandTrace("action", 3, "action_advance_result", 20, 4, 1, 0, None))

    class Lease:
        warm_start_failure = None

        def __init__(self) -> None:
            self.session = Session()

        async def start_recipe_run(
            self, seed: str, vocabulary: RecipeVocabulary, *, critic_inputs: bool,
            target: RunTarget | None = None,
        ) -> StartedRecipeRun:
            assert not critic_inputs and target is None
            opening = _frame("r0", commands=1)
            assert opening.recipes is not None
            opening.recipes.routes = wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(maximum=1, rows=[0]))
            effective = EffectiveStart(seed, "CHARACTER.IRONCLAD", 0, options.act_pool, rng_mode=options.rng_mode,
                                       rng_implementation=NATIVE_RNG_IMPLEMENTATION)
            return StartedRecipeRun(
                RecipeWireReply.read(wire.RecipeReply(successors=[opening])), b"",
                CommandTrace("start_run", 1, "decision", 15, 3, 1, 0, None), effective, False,
            )

        async def release(self, *, reuse: bool) -> None:
            pass

    async def acquire(_pool: EnginePool) -> Lease:
        return Lease()

    monkeypatch.setattr(RecipeCollector, "load_catalog", load_catalog)
    monkeypatch.setattr(EnginePool, "acquire", acquire)
    result = asyncio.run(recipe_collection.collect_recipe_diagnostic(
        options, output=tmp_path, seeds=("DIAGNOSTIC",), lanes=1, decision_budget=2, debug_validation=debug_validation,
    ))

    assert result["type"] == "recipe_collection_summary"
    assert result["failed_episodes"] == 0
    assert result["counts"] == {"substantive": 1, "trusted_successors": 2}
    assert result["verified_training_eligible_runs"] == result["verified_training_eligible_decisions"] == 1
    assert sorted(path.name for path in tmp_path.iterdir()) == ["summary.json"]
    assert json.loads((tmp_path / "summary.json").read_bytes()) == result
    rows = result["lanes"]
    assert isinstance(rows, list) and len(rows) == 1
    episodes = json_object(rows[0], "lane")["episodes"]
    assert isinstance(episodes, list) and len(episodes) == 1
    row = json_object(episodes[0], "episode")
    assert row["stop"] == "terminal" and row["failure"] is None
    assert row["counts"] == {"substantive": 1, "trusted_successors": 2}
    assert row["last_verified_native_step"] == {"revision": 2, "native_revision": "r2"}


@pytest.mark.parametrize("collect_critic_inputs", [False, True])
def test_recipe_ledger_composes_forced_continuity_and_keeps_confirmed_prefix(collect_critic_inputs: bool) -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    opening, = RecipeWireReply.read(wire.RecipeReply(successors=[_frame("r0", commands=2)])).bind(vocabulary)
    ledger = _Ledger(opening, audit=True, collect_critic_inputs=collect_critic_inputs)
    critic = CriticInputs("r0", None, None, None, None, None) if collect_critic_inputs else None
    ledger.current_critic_inputs = critic
    fused = RecipeWireReply.read(wire.RecipeReply(
        kind=wire.RecipeReply.Kind.ACTION_ADVANCE, start_revision="r1", stop="interrupted",
        successors=[_frame("r1", commands=1, source="r0"), _frame("r2", commands=2, source="r1", completed=True)],
        failure=wire.EngineFailure(type="error", error_kind="unconfirmed", message="stopped after publication"),
    ))
    for i, ((after, proof), receipt) in enumerate(zip(
        fused.bind_with_continuity(vocabulary, opening), fused.successors, strict=True,
    )):
        ledger.commit(after, receipt, proof, (1, None, -0.3) if i == 0 else None, 5, None if i == 0 else i - 1)
        ledger.current_critic_inputs = None
    assert ledger.count == 2 and ledger.outcome is None
    assert ledger.current.revision == "r2" and ledger.logps == [-0.3]
    step, = ledger.steps
    assert step.decision is opening and step.command_ordinal == 1
    assert step.targets.before_rows == (0,) and step.targets.target_rows == (0,)
    assert step.targets.after is ledger.current.entities
    assert ledger.evidence is not None and len(ledger.evidence) == 2
    assert ledger.critic_inputs == ([critic] if collect_critic_inputs else None)
    assert ledger.critic_credit is None  # This interrupted receipt's progress is unknown.
    with pytest.raises(RecipeError, match="unique direct successor"):
        ledger.commit(ledger.current, fused.successors[-1], None, None, 5, 1)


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
                    wire.RecipeActionRoute(operation="end_turn" if i == 0 else "leave", command_ordinal=i)
                    for i in range(commands)
                ]),
            ),
            completed=completed,
            entity_continuity=continuity,
        )

    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="catalog"), 10)
    initial = successor("before", (0, 1, 2, 3), 2)
    opening, = RecipeWireReply.read(wire.RecipeReply(successors=[initial])).bind(vocabulary)
    ledger = _Ledger(opening)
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
        successors=[successor("middle", (4, 5), 1, first),
                    successor("after", (6, 7, 3), 2, second if keep_proof else None, completed=True)],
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
        assert step.target_recipes is not None
        part, = step.target_recipes.parts
        assert part.indices.tolist() == [7]
    else:
        assert not step.targets.before_rows and not step.targets.target_rows and not step.targets.removed_rows


@pytest.mark.parametrize("victory", [False, True])
def test_critic_credit_uses_progress_before_each_sample_and_counts_forced_boundaries(victory: bool) -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    first, = RecipeWireReply.read(wire.RecipeReply(successors=[_frame("start", commands=1)])).bind(vocabulary)
    ledger = _Ledger(first, collect_critic_inputs=True)

    def delta(floors: list[int], bosses: list[int]) -> wire.ExecutionProgress:
        return wire.ExecutionProgress(change=Oneof(
            field="delta", value=wire.ProgressByAct(floors_by_act=floors, bosses_by_act=bosses),
        ))

    zero = wire.ExecutionProgress(change=Oneof(field="zero", value=wire.EmptyFact()))
    floor1 = delta([1, 0, 0], [0, 0, 0])
    boss1 = delta([0, 0, 0], [1, 0, 0])
    floor2 = delta([0, 1, 0], [0, 0, 0])
    boss2 = delta([0, 0, 0], [0, 1, 0])
    for i, (commands, combat, progress) in enumerate((
        (2, True, floor1), (2, True, zero), (1, False, boss1), (2, True, floor2), (0, False, boss2),
    )):
        successor = _frame(f"r{i}", commands=commands, combat=combat, victory=victory)
        successor.execution_progress = progress
        reply = RecipeWireReply.read(wire.RecipeReply(successors=[successor]))
        (after, proof), = reply.bind_with_continuity(vocabulary, ledger.current)
        sample = (1, None, -0.3) if ledger.forced is None else None
        ledger.commit(after, reply.successors[0], proof, sample, i, None)

    assert [step.decision.revision for step in ledger.steps] == ["r0", "r1", "r3"]
    assert ledger.critic_credit == [
        CriticCreditStep(1 / 191, True, 1),
        CriticCreditStep(1 / 191, True, 1),
        CriticCreditStep(13 / 191, True, 2),
    ]


@pytest.mark.parametrize("starts_in_combat", [False, True])
def test_critic_credit_keeps_battle_ordinal_through_unsampled_fights(starts_in_combat: bool) -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    opening, = RecipeWireReply.read(wire.RecipeReply(
        successors=[_frame("r0", commands=2, combat=starts_in_combat)],
    )).bind(vocabulary)
    ledger = _Ledger(opening, collect_critic_inputs=True)
    successors = [
        _frame("r1", commands=1, combat=True),
        _frame("r2", commands=1, completed=True),
        _frame("r3", commands=1, combat=True, completed=True),
        _frame("r4", commands=0, completed=True),
    ]
    for successor in successors:
        successor.execution_progress = wire.ExecutionProgress(change=Oneof(field="zero", value=wire.EmptyFact()))
    reply = RecipeWireReply.read(wire.RecipeReply(
        kind=wire.RecipeReply.Kind.ACTION_ADVANCE, start_revision="r1", stop="terminal", successors=successors,
    ))
    for i, ((after, proof), receipt) in enumerate(zip(
        reply.bind_with_continuity(vocabulary, opening), reply.successors, strict=True,
    )):
        ledger.commit(after, receipt, proof, (1, None, -0.3) if i == 0 else None, 5, None if i == 0 else i - 1)

    assert ledger.outcome == ArchiveOutcome("defeat", "run_ended_defeat")
    assert ledger.critic_credit == [
        CriticCreditStep(0.0, starts_in_combat, int(starts_in_combat)),
    ]


def test_collector_rejects_a_domain_from_another_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _frame("pick", commands=1)
    assert frame.recipes is not None
    frame.recipes.routes = wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        minimum=0, maximum=2, rows=[0, 1], ordered=True,
    ))
    frame.recipes.entities = wire.RecipeRows(row_count=2, offsets_u32=pack("<III", 0, 1, 2),
                                             indices_u32=pack("<II", 0, 0))
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    decision, = RecipeWireReply.read(wire.RecipeReply(successors=[frame])).bind(vocabulary)
    ledger = _Ledger(decision)
    session = object.__new__(EngineSession)

    async def publish(*_args: object) -> tuple[RecipeChoicePrefix, None]:
        return RecipeChoicePrefix((), ("submit", 0, 1)), None

    async def choose(
        _run: str, _decision: DecisionRecipes, _steps: Sequence[RecipeStep], _seed: int,
        publish_prefix: RecipePrefixPublisher, *, character: str | None = None,
    ) -> RecipeSample:
        await publish_prefix(0, (), None)
        await publish_prefix(0, (), None)
        return 0, (0,), -1.0

    monkeypatch.setattr(EngineSession, "publish_recipe_prefix", publish)
    monkeypatch.setattr(_Ledger, "trace", lambda *_: None)
    result = asyncio.run(_play(session, ledger, vocabulary, "run", 1, choose, lambda _: 1))
    assert result == ("policy_failure", "Policy selection disagrees with the published choice path")
    assert ledger.current is decision


@pytest.mark.parametrize("probability", [float("nan"), float("inf"), 0.1])
def test_recipe_policy_must_report_a_valid_behavior_probability(probability: float) -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    decision, = RecipeWireReply.read(wire.RecipeReply(successors=[_frame("current", commands=2)])).bind(vocabulary)
    ledger = _Ledger(decision, audit=True)

    async def choose(
        _run: str, _decision: DecisionRecipes, _steps: Sequence[RecipeStep], _seed: int,
        _publish: RecipePrefixPublisher, *, character: str | None = None,
    ) -> RecipeSample:
        return 0, None, probability

    session = object.__new__(EngineSession)
    stop = asyncio.run(_play(session, ledger, vocabulary, "run", 1, choose, lambda _: 1))
    assert stop == ("policy_failure", "Invalid behavior log probability")
    assert ledger.current is decision and not ledger.evidence


def test_recipe_collection_propagates_policy_resource_failure() -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    decision, = RecipeWireReply.read(wire.RecipeReply(successors=[_frame("current", commands=2)])).bind(vocabulary)
    ledger = _Ledger(decision)

    async def choose(
        _run: str, _decision: DecisionRecipes, _steps: Sequence[RecipeStep], _seed: int,
        _publish: RecipePrefixPublisher, *, character: str | None = None,
    ) -> RecipeSample:
        raise PolicyResourceError("resource exhausted")

    session = object.__new__(EngineSession)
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


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_native_recipe_episode_collects_critic_inputs_and_credit(tmp_path: Path) -> None:
    async def choose(
        run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int,
        publish_prefix: RecipePrefixPublisher, *, character: str | None = None,
    ) -> RecipeSample:
        assert decision.routes is not None
        for route in decision.routes.actions:
            if route.operation == "end_turn":
                return route.command_ordinal, None, 0.0
        return await _uniform_recipe(run_id, decision, steps, seed, publish_prefix, character=character)

    async def run() -> None:
        options = EngineOptions(Path("vendor/sts2-cli"))
        async with RecipeCollector(options, 1, critic_inputs=True) as collector:
            catalog = await collector.load_catalog()
            vocabulary = RecipeVocabulary.from_entities(EntityVocabulary.from_catalog(catalog.record, GAME_BUILD),
                                                         catalog.canonical_card_parameters)
            move_vocabulary = await collector.bind_critic_vocabulary(vocabulary)
            result = await collector.collect_recipes(
                tmp_path, ("RECIPE-COLLECT",), vocabulary=vocabulary, choose=choose, policy_id="end-turn-test",
                decision_budget=128,
            )
        episode, = result.episodes
        assert episode is not None, result.manifest
        assert episode.outcome.result == "defeat" and episode.steps
        assert isinstance(episode.critic_move_vocabulary_id, str) and episode.critic_move_vocabulary_id
        assert episode.critic_move_count > 0
        assert move_vocabulary == (episode.critic_move_vocabulary_id, episode.critic_move_count)
        assert episode.critic_inputs is not None
        assert [inputs.revision for inputs in episode.critic_inputs if inputs is not None] == [
            step.decision.revision for step in episode.steps
        ]
        assert any(inputs is not None and inputs.draw_order is not None for inputs in episode.critic_inputs)
        assert episode.critic_credit is not None
        score = episode.score()
        assert score is not None
        assert any(credit.in_combat and credit.battle for credit in episode.critic_credit)
        assert all(0 <= credit.score_before <= score for credit in episode.critic_credit)
        assert [credit.in_combat for credit in episode.critic_credit] == [
            ("combat", 1) in step.decision.sections for step in episode.steps
        ]

    asyncio.run(run())


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_native_recipe_round_retries_same_frozen_slot_after_policy_failure(tmp_path: Path) -> None:
    async def run() -> None:
        options = EngineOptions(Path("vendor/sts2-cli"))
        async with RecipeCollector(options, 1) as collector:
            catalog = await collector.load_catalog()
            vocabulary = RecipeVocabulary.from_entities(EntityVocabulary.from_catalog(catalog.record, GAME_BUILD),
                                                         catalog.canonical_card_parameters)
            plan = await collector.prepare_grpo("RECIPE-ROUND", 2, policy_id="test-round")
            seen: dict[str, int] = {}
            finished: list[str] = []

            async def sample(
                run_id: str, current: DecisionRecipes, history: Sequence[RecipeStep], seed: int,
                publish_prefix: RecipePrefixPublisher, *, character: str | None = None,
            ) -> RecipeSample:
                if not history:
                    original = seen.setdefault(run_id, seed)
                    assert original == seed
                    if run_id == plan.slots[0].run_id and run_id not in finished:
                        raise ValueError("one request-only test failure")
                assert current.routes is not None
                for route in current.routes.actions:
                    if route.operation == "end_turn":
                        return route.command_ordinal, None, 0.0
                return await _uniform_recipe(run_id, current, history, seed, publish_prefix, character=character)

            wrong_mode = replace(plan, start=replace(plan.start, rng_mode="distribution_equivalent"))
            with pytest.raises(CollectionError, match="frozen plan"):
                await collector.collect_recipe_round(
                    ((tmp_path, wrong_mode),), vocabulary=vocabulary, decision_budget=128, policy_id=plan.policy_id,
                    choose=sample, finish=finished.append,
                )
            assert not seen and not finished and not any(tmp_path.iterdir())

            result, = await collector.collect_recipe_round(
                ((tmp_path, plan),), vocabulary=vocabulary, decision_budget=128, policy_id=plan.policy_id,
                choose=sample, finish=finished.append,
            )
        assert result.scores is not None and len(result.scores) == 2, result.manifest
        assert [report.slot for report in result.reports] == list(plan.slots)
        assert [episode.run_id for episode in result.episodes if episode] == [slot.run_id for slot in plan.slots]
        assert finished == [plan.slots[0].run_id, plan.slots[0].run_id, plan.slots[1].run_id]
        assert json_object(result.manifest["grpo"], "group")["retried_slots"] == 1
        reused = result.manifest["reused_starts"]
        assert isinstance(reused, int) and reused >= 1
        assert sorted(path.name for path in tmp_path.iterdir()) == ["summary.json"]

    asyncio.run(run())


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_native_collector_switches_openings_and_replays_the_frozen_group_target(tmp_path: Path) -> None:
    async def choose(
        run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int,
        publish_prefix: RecipePrefixPublisher, *, character: str | None = None,
    ) -> RecipeSample:
        assert decision.routes is not None
        for route in decision.routes.actions:
            if route.operation == "end_turn":
                return route.command_ordinal, None, 0.0
        return await _uniform_recipe(run_id, decision, steps, seed, publish_prefix, character=character)

    async def run() -> None:
        options = EngineOptions(Path("vendor/sts2-cli"))
        async with RecipeCollector(options, 1) as collector:
            catalog = await collector.load_catalog()
            vocabulary = RecipeVocabulary.from_entities(EntityVocabulary.from_catalog(catalog.record, GAME_BUILD),
                                                         catalog.canonical_card_parameters)
            seed = "RECIPE-MIXED-TARGET"
            policy_id = "mixed-target"
            plan = await collector.prepare_grpo(seed, 2, policy_id=policy_id, target=RunTarget("CHARACTER.SILENT", 3))
            assert (plan.start.character, plan.start.ascension) == ("CHARACTER.SILENT", 3)
            capture = await collector.collect_recipes(
                tmp_path / "capture", [seed], vocabulary=vocabulary, choose=choose, policy_id=policy_id,
                decision_budget=128, target=RunTarget("CHARACTER.DEFECT", 7),
            )
            lanes = capture.manifest["lanes"]
            assert isinstance(lanes, list)
            episodes = json_object(lanes[0], "lane")["episodes"]
            assert isinstance(episodes, list)
            row = json_object(episodes[0], "episode")
            assert (row["character"], row["ascension"]) == ("CHARACTER.DEFECT", 7)
            group, = await collector.collect_recipe_round(
                [(tmp_path / "group", plan)], vocabulary=vocabulary, choose=choose, policy_id=policy_id,
                decision_budget=128,
            )
            assert group.scores is not None, group.manifest
            rows = group.manifest["lanes"]
            assert isinstance(rows, list) and len(rows) == 2
            for item in rows:
                slot_row = json_object(item, "slot")
                assert slot_row["character"] == plan.start.character and slot_row["reuse_started"] is True
                assert slot_row["stop"] == "terminal", slot_row

    asyncio.run(run())

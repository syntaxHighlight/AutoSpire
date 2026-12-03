"""Settle sampled recipe actions in native execution order, including their forced suffix."""

import asyncio
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from struct import pack

import pytest
from protobuf import Oneof

from autospire import public_decision_pb as wire
from autospire.critic_inputs import CriticInputs
from autospire.engine.session import EngineOptions, EngineSession, RecipeChoicePrefix
from autospire.engine.transport import EngineReply
from autospire.identity import canonical_json, digest_bytes, is_content_id
from autospire.json_types import JSONObject, json_object, load_json
from autospire.mlx_model.inputs import EntityVocabulary
from autospire.mlx_model.recipe_steps import RecipeStep
from autospire.publication import NativeMilestones
from autospire.recipe_wire import RecipeWireReply
from autospire.recipes import DecisionRecipes, RecipeError, RecipeVocabulary
from autospire.rollouts.native_archive import (
    NativeArchiveAction,
    NativePublicArchiveError,
)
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
from autospire.rollouts.recipe_replay import (
    load_recipe_archive_vocabulary,
    load_recipe_episode,
)
from autospire.rollouts.trajectory import (
    ArchiveOutcome,
    ArchiveScoreTarget,
    LiveArchiveError,
    LiveArchiveIdentity,
)
from autospire.training.critic_credit import CriticCreditStep


def _frame(revision: str, *, commands: int, source: str | None = None, completed: bool | None = None) -> wire.RecipeSuccessor:
    proof = wire.RecipeContinuity(
        from_revision=source, to_revision=revision, pairs=[wire.EntityContinuation(before=0, after=0)],
    ) if source is not None else None
    return wire.RecipeSuccessor(
        recipes=wire.DecisionRecipes(
            revision=revision, vocabulary_id="VOCAB",
            entities=wire.RecipeRows(row_count=1, offsets_u32=pack("<II", 0, 1), indices_u32=pack("<I", 0)),
            routes=wire.RecipeRouteDomain(actions=[
                wire.RecipeActionRoute(operation="choose", command_ordinal=i) for i in range(commands)
            ]),
        ),
        completed=completed, entity_continuity=proof,
        victory=False if not commands else None, outcome_source="run_ended_defeat" if not commands else None,
    )


@pytest.mark.parametrize("collect_critic_inputs", [False, True])
def test_recipe_ledger_composes_forced_continuity_and_keeps_confirmed_prefix(collect_critic_inputs: bool) -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    opening, = RecipeWireReply.read(wire.RecipeReply(successors=[_frame("r0", commands=2)])).bind(vocabulary)
    ledger = _Ledger(opening, archive=True, collect_critic_inputs=collect_critic_inputs)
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


def test_critic_credit_uses_progress_before_each_sample_and_counts_forced_boundaries() -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    first, = RecipeWireReply.read(wire.RecipeReply(successors=[_frame("start", commands=1)])).bind(vocabulary)
    ledger = _Ledger(first, archive=False, collect_critic_inputs=True)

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
        successor = _frame(f"r{i}", commands=commands)
        assert successor.recipes is not None
        if combat:
            successor.recipes.sections = [wire.RecipeSection(collection="combat", count=1)]
        successor.execution_progress = progress
        reply = RecipeWireReply.read(wire.RecipeReply(successors=[successor]))
        (after, proof), = reply.bind_with_continuity(vocabulary, ledger.current)
        sample = (1, None, -0.3) if ledger.forced is None else None
        ledger.commit(after, reply.successors[0], proof, sample, i, None)

    assert [step.decision.revision for step in ledger.steps] == ["r0", "r1", "r3"]
    assert ledger.critic_credit == [
        CriticCreditStep(1 / 191, True, 1), CriticCreditStep(1 / 191, True, 1), CriticCreditStep(13 / 191, True, 2),
    ]


def test_cold_receipt_checks_selected_ordinals_on_same_legal_choice_route() -> None:
    from autospire.rollouts.recipe_replay import _accepted

    frame = _frame("pick", commands=1)
    assert frame.recipes is not None
    frame.recipes.entities = wire.RecipeRows(row_count=2, offsets_u32=pack("<III", 0, 1, 2),
                                             indices_u32=pack("<II", 0, 0))
    frame.recipes.routes = wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        minimum=1, maximum=1, rows=[0, 1], cancelable=True,
    ))
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    choice, = RecipeWireReply.read(wire.RecipeReply(successors=[frame])).bind(vocabulary)
    accepted = NativeArchiveAction("pick", 0, (0,))
    assert _accepted(choice, {
        "route": 0, "selection": [0], "behavior_logp": -1.1,
        "choice_domains": [["cancel", 0, 1], ["submit"]],
    }, accepted) == (0, (0,), (((), ("cancel", 0, 1), 0), ((0,), ("submit",), "submit")))
    with pytest.raises(NativePublicArchiveError, match="action accepted by the native engine"):
        _accepted(choice, {"route": 0, "selection": [1]}, accepted)
    with pytest.raises(NativePublicArchiveError, match="action accepted by the native engine"):
        _accepted(choice, {"route": 0, "selection": None}, accepted)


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
    ledger = _Ledger(decision, archive=False)
    session = object.__new__(EngineSession)

    async def publish(*_args: object) -> tuple[RecipeChoicePrefix, None]:
        return RecipeChoicePrefix((), ("submit", 0, 1)), None

    async def choose(
        _run: str, _decision: DecisionRecipes, _steps: Sequence[RecipeStep], _seed: int, publish_prefix: RecipePrefixPublisher,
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
    ledger = _Ledger(decision, archive=True)

    async def choose(
        _run: str, _decision: DecisionRecipes, _steps: Sequence[RecipeStep], _seed: int, _publish: RecipePrefixPublisher,
    ) -> RecipeSample:
        return 0, None, probability

    session = object.__new__(EngineSession)
    stop = asyncio.run(_play(session, ledger, vocabulary, "run", 1, choose, lambda _: 1))
    assert stop == ("policy_failure", "Invalid behavior log probability")
    assert ledger.current is decision and not ledger.evidence


def test_recipe_collection_propagates_policy_resource_failure() -> None:
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    decision, = RecipeWireReply.read(wire.RecipeReply(successors=[_frame("current", commands=2)])).bind(vocabulary)
    ledger = _Ledger(decision, archive=False)

    async def choose(
        _run: str, _decision: DecisionRecipes, _steps: Sequence[RecipeStep], _seed: int, _publish: RecipePrefixPublisher,
    ) -> RecipeSample:
        raise PolicyResourceError("resource exhausted")

    session = object.__new__(EngineSession)
    with pytest.raises(PolicyResourceError, match="resource exhausted"):
        asyncio.run(_play(session, ledger, vocabulary, "run", 1, choose, lambda _: 1))
    assert ledger.current is decision


def test_recipe_qualification_retains_partial_scores_in_original_slot_order() -> None:
    start = LiveArchiveIdentity(
        "planned-start", "a" * 64, "b" * 64, "TEST", "Ironclad", 0,
        "legacy_default", "en", {"source": "isolated_default"}, policy_id="frozen",
    )
    plan = GrpoGroupPlan.create(start, "c" * 64, group_size=3, policy_seed=17)
    outcome = ArchiveOutcome("defeat", "run_ended_defeat")
    progress = (NativeMilestones((2, 0, 0), (0, 0, 0)), None, NativeMilestones((1, 0, 0), (0, 0, 0)))
    attempts = [
        _Attempt({"stop": "terminal"}, RecipeEpisode(slot.run_id, (), (), outcome, value, 0, plan.policy_id, plan.catalog_id))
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

    binary = replace(plan, score_target=ArchiveScoreTarget.VICTORY_BINARY)
    with pytest.raises(LiveArchiveError, match="original GRPO slot in order"):
        qualified_scores(binary, reports)
    binary_reports = tuple(_report(binary, slot, attempt) for slot, attempt in zip(binary.slots, attempts, strict=True))
    assert qualified_scores(binary, binary_reports) == (0.0, 0.0, 0.0)


def test_recipe_replay_authenticates_the_summary_before_reading_vocabulary(tmp_path: Path) -> None:
    payload = canonical_json({"type": "recipe_collection_summary"})
    (tmp_path / "summary.json").write_bytes(payload + b"\n")
    with pytest.raises(NativePublicArchiveError, match="digest mismatch for summary.json"):
        load_recipe_archive_vocabulary(tmp_path, digest_bytes(payload))


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_native_recipe_episode_and_cold_read_share_action_history_and_qualification(tmp_path: Path) -> None:
    async def choose(
        run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int,
        publish_prefix: RecipePrefixPublisher,
    ) -> RecipeSample:
        assert decision.routes is not None
        for route in decision.routes.actions:
            if route.operation == "end_turn":
                return route.command_ordinal, None, 0.0
        return await _uniform_recipe(run_id, decision, steps, seed, publish_prefix)

    async def run() -> None:
        options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
        async with RecipeCollector(options, 1, critic_inputs=True) as collector:
            catalog = await collector.load_catalog()
            vocabulary = RecipeVocabulary.from_entities(EntityVocabulary.from_catalog(catalog.record, catalog.id),
                                                         catalog.canonical_card_parameters)
            move_vocabulary = await collector.bind_critic_vocabulary(vocabulary)
            result = await collector.collect_recipes(
                tmp_path, ("RECIPE-COLLECT",), vocabulary=vocabulary, choose=choose, policy_id="end-turn-test",
                decision_budget=128, native_archive=True,
            )
        episode, = result.episodes
        assert episode is not None, result.manifest
        assert episode.outcome.result == "defeat" and episode.steps
        assert is_content_id(episode.critic_move_vocabulary_id)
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
        digest = digest_bytes((tmp_path / "summary.json").read_bytes())
        vocab = load_recipe_archive_vocabulary(tmp_path, digest)
        assert vocab.message.vocabulary_id == vocabulary.message.vocabulary_id
        restored = load_recipe_episode(tmp_path, digest, episode.run_id, vocab)
        assert restored.critic_inputs is None
        assert restored.critic_move_vocabulary_id is None
        assert restored.critic_move_count == 0
        assert restored.critic_credit is None
        assert restored.policy_id == "end-turn-test" and restored.outcome == episode.outcome
        assert restored.score() == episode.score() and restored.behavior_logps == episode.behavior_logps
        assert [(s.decision.revision, s.command_ordinal, s.selection, s.targets.before_rows) for s in restored.steps] == [
            (s.decision.revision, s.command_ordinal, s.selection, s.targets.before_rows) for s in episode.steps
        ]
        evidence, = tmp_path.glob("*.actions.json")
        behavior = json_object(load_json(evidence.read_bytes()), "evidence")
        assert behavior["run_id"] == episode.run_id
        with evidence.open("ab") as stream:
            stream.write(b" ")
        with pytest.raises(NativePublicArchiveError, match="digest mismatch"):
            load_recipe_episode(tmp_path, digest, episode.run_id, vocab)

        # Simulate a producer recording a different legal action and authenticating that sidecar.
        # Only the independently sealed native packet still binds the actual submission.
        source, alternate = next(
            (step.decision, route) for step in episode.steps if step.decision.routes is not None
            for route in step.decision.routes.actions if route.command_ordinal != step.command_ordinal and route.choice is None
        )
        actions = behavior["actions"]
        assert isinstance(actions, list)
        action = next(row for row in actions if isinstance(row, dict) and row["before"] == source.revision)
        manifest_file = tmp_path / "summary.json"
        manifest = json_object(load_json(manifest_file.read_bytes()), "manifest")
        lanes = manifest["lanes"]
        assert isinstance(lanes, list)
        rows = json_object(lanes[0], "lane")["episodes"]
        assert isinstance(rows, list)
        binding = json_object(json_object(rows[0], "episode")["native_archive"], "native binding")
        mutations: tuple[tuple[JSONObject, JSONObject, str], ...] = (
            (action, {"route": alternate.command_ordinal, "selection": None}, "action accepted by the native engine"),
            (action, {"after": "different-revision"}, "confirmed execution boundary"),
            (action, {"behavior_logp": None}, "Invalid archived behavior probability"),
            (behavior, {"run_id": "different-run"}, "archive identity"),
        )
        for target, changes, error in mutations:
            original = {key: target[key] for key in changes}
            target.update(changes)
            rewritten = canonical_json(behavior) + b"\n"
            evidence.write_bytes(rewritten)
            binding["actions_sha256"] = digest_bytes(rewritten)
            payload = canonical_json(manifest) + b"\n"
            manifest_file.write_bytes(payload)
            with pytest.raises(NativePublicArchiveError, match=error):
                load_recipe_episode(tmp_path, digest_bytes(payload), episode.run_id, vocab)
            target.update(original)

    asyncio.run(run())


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_invalid_opening_critic_inputs_preserve_public_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def invalid_inputs(*args: object, **kwargs: object) -> None:
        raise RecipeError("invalid opening critic inputs")

    async def choose(*args: object) -> RecipeSample:
        pytest.fail("policy received an unqualified decision")

    async def run() -> None:
        options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
        monkeypatch.setattr(RecipeWireReply, "bind_critic_inputs", invalid_inputs)
        async with RecipeCollector(options, 1, critic_inputs=True) as collector:
            catalog = await collector.load_catalog()
            vocabulary = RecipeVocabulary.from_entities(EntityVocabulary.from_catalog(catalog.record, catalog.id),
                                                         catalog.canonical_card_parameters)
            result = await collector.collect_recipes(
                tmp_path, ("RECIPE-CRITIC-OPENING",), vocabulary=vocabulary, choose=choose, policy_id="test",
                decision_budget=1, native_archive=True,
            )
        assert result.episodes == (None,)
        lanes = result.manifest["lanes"]
        assert isinstance(lanes, list)
        episodes = json_object(lanes[0], "lane")["episodes"]
        assert isinstance(episodes, list)
        row = json_object(episodes[0], "episode")
        assert row["stop"] == "interrupted" and row["failure"] == "invalid opening critic inputs"
        binding = json_object(row["native_archive"], "prefix")
        assert binding["frame_count"] == 1
        evidence, = tmp_path.glob("*.actions.json")
        assert json_object(load_json(evidence.read_bytes()), "evidence")["actions"] == []

    asyncio.run(run())


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_native_recipe_round_retries_same_frozen_slot_after_policy_failure(tmp_path: Path) -> None:
    async def run() -> None:
        options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
        async with RecipeCollector(options, 1) as collector:
            catalog = await collector.load_catalog()
            vocabulary = RecipeVocabulary.from_entities(EntityVocabulary.from_catalog(catalog.record, catalog.id),
                                                         catalog.canonical_card_parameters)
            plan = await collector.prepare_grpo("RECIPE-ROUND", 2, policy_id="test-round")
            seen: dict[str, int] = {}
            finished: list[str] = []

            async def sample(
                run_id: str, current: DecisionRecipes, history: Sequence[RecipeStep], seed: int,
                publish_prefix: RecipePrefixPublisher,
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
                return await _uniform_recipe(run_id, current, history, seed, publish_prefix)

            wrong_mode = replace(plan, start=replace(plan.start, rng_mode="distribution_equivalent"))
            assert wrong_mode.plan_id != plan.plan_id
            with pytest.raises(CollectionError, match="frozen plan identities"):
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
        assert sorted(path.name for path in tmp_path.iterdir()) == ["grpo-plan.json", "summary.json"]

    asyncio.run(run())


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_native_recipe_budget_prefix_and_distinct_concurrent_seeds(tmp_path: Path) -> None:
    from autospire.rollouts.recipe_replay import load_recipe_prefix

    async def run() -> None:
        options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
        seeds = ("RECIPE-PREFIX-A", "RECIPE-PREFIX-B")
        async with RecipeCollector(options, 2) as collector:
            catalog = await collector.load_catalog()
            vocabulary = RecipeVocabulary.from_entities(EntityVocabulary.from_catalog(catalog.record, catalog.id),
                                                         catalog.canonical_card_parameters)
            result = await collector.collect_recipes(
                tmp_path, seeds, vocabulary=vocabulary, choose=_uniform_recipe, policy_id="budget-test",
                decision_budget=1, native_archive=True, debug_validation=True,
            )
        assert result.episodes == (None, None)
        assert result.manifest["failed_episodes"] == 0
        digest = digest_bytes((tmp_path / "summary.json").read_bytes())
        lanes = result.manifest["lanes"]
        assert isinstance(lanes, list) and len(lanes) == 2
        for lane, seed in zip(lanes, seeds, strict=True):
            episodes = json_object(lane, "lane")["episodes"]
            assert isinstance(episodes, list) and len(episodes) == 1
            row = json_object(episodes[0], "episode")
            assert row["seed"] == seed and row["stop"] == "budget"
            assert isinstance(row["run_id"], str)
            prefix = load_recipe_prefix(tmp_path, digest, row["run_id"], vocabulary)
            assert prefix.stop == "budget" and prefix.trusted_successors == 1 and prefix.outcome is None
            with pytest.raises(NativePublicArchiveError, match="verified terminal"):
                prefix.episode()

    asyncio.run(run())


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_native_recipe_archive_recovers_only_acknowledged_packets_after_ipc_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.rollouts.recipe_replay import load_recipe_prefix

    async def run() -> None:
        options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
        interrupted_at = ""
        send_action = EngineSession.send_recipe_action

        async def interrupt_action(
            session: EngineSession, revision: str, route: int, selection: Sequence[int] | None = None,
            *, max_steps: int | None = None,
        ) -> EngineReply:
            if revision == interrupted_at:
                await session.retire()
                path, = tmp_path.glob("*.public.pb")
                # A crashed writer can leave an unacknowledged partial suffix.
                with path.open("ab") as stream:
                    stream.write(b"\x80")
            return await send_action(session, revision, route, selection, max_steps=max_steps)

        monkeypatch.setattr(EngineSession, "send_recipe_action", interrupt_action)
        async with RecipeCollector(options, 1) as collector:
            catalog = await collector.load_catalog()
            vocabulary = RecipeVocabulary.from_entities(EntityVocabulary.from_catalog(catalog.record, catalog.id),
                                                         catalog.canonical_card_parameters)

            async def choose_until_interrupted(
                run_id: str, decision: DecisionRecipes, history: Sequence[RecipeStep], seed: int,
                publish_prefix: RecipePrefixPublisher,
            ) -> RecipeSample:
                nonlocal interrupted_at
                if history:
                    assert decision.routes is not None
                    route = next((route for route in decision.routes.actions if route.choice is None), None)
                    assert route is not None, "the IPC fault requires a direct action without a choice prefix"
                    interrupted_at = decision.revision
                    return route.command_ordinal, None, 0.0
                return await _uniform_recipe(run_id, decision, history, seed, publish_prefix)

            result = await collector.collect_recipes(
                tmp_path, ("RECIPE-IPC-LOSS",), vocabulary=vocabulary, choose=choose_until_interrupted,
                policy_id="loss-test",
                decision_budget=32, native_archive=True,
            )
        assert result.episodes == (None,) and interrupted_at
        lanes = result.manifest["lanes"]
        assert isinstance(lanes, list)
        episodes = json_object(lanes[0], "lane")["episodes"]
        assert isinstance(episodes, list)
        row = json_object(episodes[0], "episode")
        assert row["stop"] == "interrupted" and row["native_archive_recovery"]
        binding = json_object(row["native_archive"], "prefix")
        path, = tmp_path.glob("*.public.pb")
        assert binding["byte_count"] == path.stat().st_size - 1
        digest = digest_bytes((tmp_path / "summary.json").read_bytes())
        assert isinstance(row["run_id"], str)
        prefix = load_recipe_prefix(tmp_path, digest, row["run_id"], vocabulary)
        assert prefix.trusted_successors > 0 and prefix.current.revision == interrupted_at and prefix.steps
        assert prefix.stop == "interrupted" and prefix.outcome is None
        with pytest.raises(NativePublicArchiveError, match="verified terminal"):
            prefix.episode()

    asyncio.run(run())

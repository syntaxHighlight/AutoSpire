"""Exercise model preparation and recipe round ownership without native games."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from math import inf
from pathlib import Path
from struct import pack
from threading import Event, get_ident

import mlx.core as mx
import pytest

from autospire import public_decision_pb as wire
from autospire.config import CriticConfig, ModelConfig, read_config, real
from autospire.critic_inputs import CriticInputs
from autospire.engine.catalog import DefinitionCatalog
from autospire.engine.session import RecipeChoicePrefix
from autospire.json_types import JSONObject, JSONValue, json_object
from autospire.mlx_model.history import CausalCache
from autospire.mlx_model.layers import compiled_activations
from autospire.mlx_model.recipe_batching import RecipeTrainingMemory
from autospire.mlx_model.recipe_policy import (
    RecipePolicy,
    RecipePolicyDecision,
    RecipePrefixRequest,
)
from autospire.mlx_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.mlx_model.recipe_steps import (
    RecipeChoiceToken,
    RecipeStep,
    RecipeTargets,
    bind_choice_prefixes,
)
from autospire.publication import NativeMilestones
from autospire.recipes import DecisionRecipes, RecipeVocabulary
from autospire.rollouts.qualification import (
    GrpoGroupPlan,
    GrpoSlot,
    GrpoSlotReport,
    qualified_scores,
)
from autospire.rollouts.recipe_collection import (
    RecipeChooser,
    RecipeCollector,
    RecipeEpisode,
    RecipeGroupResult,
    _Attempt,
)
from autospire.rollouts.trajectory import (
    ArchiveOutcome,
    ArchiveScoreTarget,
    LiveArchiveIdentity,
)
from autospire.training.checkpoint import CheckpointError, load_checkpoint
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.rloo import (
    RLOOBehaviorAuditError,
    RLOOOptions,
    Rollout,
    TrainingLossRequest,
    train_rloo,
)


def _decision(vocabulary_id: str, table_size: int, revision: str, index: int) -> DecisionRecipes:
    frame = wire.DecisionRecipes(
        revision=revision, vocabulary_id=vocabulary_id,
        entities=wire.RecipeRows(row_count=1, offsets_u32=pack("<II", 0, 1), indices_u32=pack("<I", index)),
        routes=wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="end_turn", command_ordinal=0),
            wire.RecipeActionRoute(operation="leave", command_ordinal=1),
        ]),
    )
    return DecisionRecipes.from_wire(frame, revision=revision, vocabulary_id=vocabulary_id, table_size=table_size)


async def _unexpected_prefix(route: int, picks: tuple[int, ...], target: int | None) -> RecipeChoicePrefix:
    raise AssertionError(f"Finite fixture requested prefix {route}, {picks}, {target}")


@pytest.mark.metal
def test_recipe_actor_keeps_history_owned_by_the_run_through_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | A"))
    mx.eval(model.parameters())
    opening, middle, current = (_decision("test", 8, f"r{i}", i) for i in range(3))
    first = RecipeStep(opening, 0, None, RecipeTargets((0,), middle.entities, (0,)))
    second = RecipeStep(middle, 1, None, RecipeTargets((0,), current.entities, (0,)))

    async def exercise() -> None:
        entered = asyncio.Event()
        release = Event()
        loop = asyncio.get_running_loop()
        observed: list[tuple[CausalCache | None, tuple[RecipeStep, ...], CausalCache | None]] = []
        advance = model.advance_histories

        def observe(
            histories: Sequence[CausalCache | None], steps: Sequence[Sequence[RecipeStep]],
        ) -> list[CausalCache | None]:
            prior, = histories
            suffix, = steps
            if suffix == (second,) and not release.is_set():
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5), "cancelled request did not release the device thread"
            result = advance(histories, steps)
            after, = result
            observed.append((prior, tuple(suffix), after))
            return result

        monkeypatch.setattr(model, "advance_histories", observe)
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=32) as actor:
            choice = await actor("first", middle, (first,), 1, _unexpected_prefix)
            assert choice[3].decision is middle
            interrupted = asyncio.create_task(actor("first", current, (first, second), 2, _unexpected_prefix))
            try:
                await asyncio.wait_for(entered.wait(), 5)
                interrupted.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await interrupted
                independent = asyncio.create_task(actor("second", opening, (), 3, _unexpected_prefix))
            finally:
                release.set()
            assert (await independent)[3].decision is opening
            await actor("first", current, (first, second), 2, _unexpected_prefix)
            actor.finish("first")
            await actor("first", current, (first, second), 2, _unexpected_prefix)

        initial, cancelled, independent_call, retried, restarted = observed
        assert initial[:2] == (None, (first,))
        first_cache = initial[2]
        assert first_cache is not None
        assert cancelled[0] is retried[0] is first_cache
        assert cancelled[1] == retried[1] == (second,)
        assert independent_call == (None, (), None)
        assert restarted[:2] == (None, (first, second))

    asyncio.run(exercise())


@pytest.mark.metal
def test_recipe_actor_batches_choice_lanes_while_native_publication_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | A"))
    mx.eval(model.parameters())
    initial = _decision("test", 8, "start", 0)
    frame = wire.DecisionRecipes(
        vocabulary_id="test",
        entities=wire.RecipeRows(
            row_count=2, offsets_u32=pack("<III", 0, 1, 2), indices_u32=pack("<II", 1, 2),
        ),
        routes=wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(rows=[0, 1], minimum=2, maximum=2, ordered=True)),
    )
    selections = []
    for revision in ("first", "second"):
        frame.revision = revision
        selections.append(DecisionRecipes.from_wire(frame, revision=revision, vocabulary_id="test", table_size=8))
    settled = RecipeStep(initial, 0, None, RecipeTargets((0,), selections[0].entities, (0,)))
    scored: list[tuple[RecipePrefixRequest, ...]] = []
    sample_prefixes = model.sample_prefixes

    def observe(requests: Sequence[RecipePrefixRequest]) -> tuple[tuple[RecipeChoiceToken, mx.array], ...]:
        scored.append(tuple(requests))
        return sample_prefixes(requests)

    monkeypatch.setattr(model, "sample_prefixes", observe)

    async def exercise() -> None:
        waiting = asyncio.Event()
        publish = asyncio.Event()
        observed: dict[str, list[tuple[tuple[int, ...], int | None]]] = {decision.revision: [] for decision in selections}

        async def run_choice(decision: DecisionRecipes, actor: RecipeActor, seed: int) -> tuple[int, ...]:
            published: list[RecipeChoicePrefix] = []

            async def publish_prefix(route: int, picks: tuple[int, ...], target: int | None) -> RecipeChoicePrefix:
                assert route == 0
                observed[decision.revision].append((picks, target))
                legal: tuple[RecipeChoiceToken, ...]
                if target is None:
                    if all(observed.values()):
                        waiting.set()
                    await publish.wait()
                    legal = (1,) if decision.revision == "first" else (0, 1)
                else:
                    picks = (*picks, target)
                    legal = (1 - picks[0],) if len(picks) == 1 else ("submit",)
                prefix = RecipeChoicePrefix(picks, legal)
                published.append(prefix)
                return prefix

            ordinal, picks, behavior, prepared = await actor(decision.revision, decision, (settled,), seed, publish_prefix)
            assert ordinal == 0 and picks in ((0, 1), (1, 0)) and prepared.decision is decision
            if decision.revision == "first":
                assert picks == (1, 0) and behavior == 0
            position, cache = actor._histories[decision.revision]
            assert position == 1 and cache is not None and cache.count == 1
            prefixes = bind_choice_prefixes(picks, [view.legal for view in published])
            expected = await actor.run(lambda: model.action_logp(
                model(decision, cache), ordinal, picks, choice_prefixes=prefixes,
            ).item())
            assert behavior == pytest.approx(expected, abs=1e-6)
            assert observed[decision.revision] == [((), None), ((), picks[0]), (picks[:1], picks[1])]
            return picks

        async with RecipeActor(model, width=2, wait_seconds=0.02, work_limit=32) as actor, asyncio.TaskGroup() as tasks:
            for seed, decision in enumerate(selections, start=1):
                tasks.create_task(run_choice(decision, actor, seed))
            try:
                await asyncio.wait_for(waiting.wait(), 5)
                independent = await asyncio.wait_for(actor("finite", initial, (), 0, _unexpected_prefix), 5)
                assert independent[3].decision is initial
            finally:
                publish.set()

    asyncio.run(exercise())
    assert any(len(batch) == 2 for batch in scored)
    for decision in selections:
        requests = [request for batch in scored for request in batch if request[0].prepared.decision is decision]
        assert [len(picks) for _, _, picks, _, _ in requests] == [0, 1, 2]
        assert all(request[0] is requests[0][0] for request in requests)
        assert requests[0][3] == ((1,) if decision.revision == "first" else (0, 1))


@pytest.mark.metal
@pytest.mark.parametrize(
    "scenario", [
        "qualified", "auxiliary", "cancelled", "audit", "audit-nonfinite", "ineligible", "critic", "scheduled",
        "pipelined", "pipelined-cancelled", "collection-interrupted",
    ],
)
def test_online_recipe_round_commits_only_after_collection_and_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str,
) -> None:
    from autospire.rollouts import recipe_collection
    from autospire.training import online
    from autospire.training.online import train_online

    fields = read_config(Path(__file__).with_name("fixtures") / "rloo.json")
    fields.update({
        "rounds": 1, "groupsPerRound": 2, "groupSize": 2, "rolloutConcurrency": 1,
        "differenceWeight": 0 if scenario == "ineligible" else 0.5,
        "evaluation": {"everyRounds": 1, "seeds": ["EVAL01", "EVAL02"]} if scenario == "qualified" else None,
        "mlxCacheLimitMiB": None,
    })
    scheduled = scenario == "scheduled"
    pipelined = scenario in {"pipelined", "pipelined-cancelled"}
    interrupted = scenario == "collection-interrupted"
    cancelled = scenario in {"cancelled", "pipelined-cancelled"} or interrupted
    if scheduled:
        fields.update(rounds=2, differenceWeight=0, learningRateSchedule="linear", warmupUpdates=2, decayUpdates=3)
        monkeypatch.setattr(online, "_CHECKPOINT_INTERVAL_SECONDS", 0)
    if pipelined:
        fields.update(rounds=3, differenceWeight=0, maxPolicyLag=1)
    if interrupted:
        fields.update(rounds=3, differenceWeight=0)
    model_path = tmp_path / "model.json"
    training_path = tmp_path / "training.json"
    critic = CriticConfig(layers=0, readout_hidden_width=24) if scenario == "critic" else None
    model_config = ModelConfig(
        16, 2, 2, 1, "A | A", feed_forward_width=40 if critic else None, critic=critic,
    )
    model_path.write_text(json.dumps(model_config.to_json()))
    training_path.write_text(json.dumps(fields))
    catalog_id = "a" * 64
    profile: JSONObject = {"source": "isolated_default"}
    catalog = DefinitionCatalog(
        catalog_id, {"definitions": [], "accepted_tag_vocabulary": []},
        {},
    )
    outcome = ArchiveOutcome("defeat", "run_ended_defeat")
    experiment = tmp_path / "experiment"
    checkpoints = experiment / "checkpoints"
    events: list[JSONValue] = []
    qualified_ids: list[str] = []
    audit_enabled = scenario in {"audit", "audit-nonfinite"}
    qualified = scenario in {"qualified", "critic", "scheduled"} or pipelined or interrupted
    initial_weights: mx.array | None = None
    critic_move_id = "f" * 64
    prefetched = Event()
    prefetch_drained = False
    operation_task: asyncio.Task[object] | None = None
    learner_owners: set[tuple[int, int, int, int]] = set()
    actor_owners: set[tuple[int, int, int, int]] = set()

    if pipelined:
        training_memory = RecipePolicy.training_memory
        sample_roots_arrays = RecipePolicy.sample_roots_arrays

        def observe_training(model: RecipePolicy, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory:
            learner_owners.add((id(model), get_ident(), id(compiled_activations.silu), id(compiled_activations.log_softmax)))
            assert prefetched.wait(5), "lookahead did not start while the learner was training"
            return training_memory(model, active_bytes, gradient_bytes)

        def observe_sampling(
            model: RecipePolicy, decisions: Sequence[RecipePolicyDecision], keys: Sequence[mx.array],
        ) -> tuple[mx.array, mx.array]:
            actor_owners.add((id(model), get_ident(), id(compiled_activations.silu), id(compiled_activations.log_softmax)))
            return sample_roots_arrays(model, decisions, keys)

        monkeypatch.setattr(RecipePolicy, "training_memory", observe_training)
        monkeypatch.setattr(RecipePolicy, "sample_roots_arrays", observe_sampling)

    class FrozenCollector(RecipeCollector):
        async def load_catalog(self) -> DefinitionCatalog:
            return catalog

        async def bind_critic_vocabulary(self, vocabulary: RecipeVocabulary) -> tuple[str, int]:
            assert self._collect_critic_inputs
            return critic_move_id, 2

        async def _capture_recipe(
            self, *, seed: str, run_id: str, policy_id: str, **kwargs: object,
        ) -> _Attempt:
            assert scenario == "qualified"
            if seed == "EVAL01":
                return _Attempt({"seed": seed, "failure": "failed"})
            episode = RecipeEpisode(run_id, (), (), outcome, NativeMilestones((1, 0, 0), (0, 0, 0)), 0,
                                    policy_id, catalog_id)
            return _Attempt({"seed": seed}, episode)

        async def prepare_grpo(
            self, seed: str, group_size: int, *, policy_id: str, policy_seed: int = 0,
            score_target: ArchiveScoreTarget = ArchiveScoreTarget.REMAINING_PROGRESS,
        ) -> GrpoGroupPlan:
            start = LiveArchiveIdentity(
                seed, "b" * 64, "c" * 64,
                seed, "Ironclad", 0, "standard_unlocked", "en", profile, policy_id=policy_id,
            )
            slots = tuple(GrpoSlot(i, f"{seed}-slot-{i}", policy_seed + i) for i in range(group_size))
            return GrpoGroupPlan(start, catalog_id, slots, score_target)

        async def collect_recipe_round(
            self, outputs_and_plans: Sequence[tuple[Path, GrpoGroupPlan]], *, vocabulary: RecipeVocabulary,
            decision_budget: int, policy_id: str, choose: RecipeChooser, finish: Callable[[str], None] | None = None,
            rollout_concurrency: int | None = None, debug_validation: bool = False,
            on_group_ready: Callable[[GrpoGroupPlan, RecipeGroupResult], Awaitable[None]] | None = None,
            on_producer_count: Callable[[int], None] | None = None,
            on_slot_finished: Callable[[int], None] | None = None,
        ) -> tuple[RecipeGroupResult, ...]:
            nonlocal initial_weights, prefetch_drained
            assert finish is not None and on_producer_count is not None and rollout_concurrency is not None
            assert debug_validation == audit_enabled
            assert self._collect_critic_inputs == (critic is not None)
            results = []
            completed = 0
            on_producer_count(rollout_concurrency)
            for index, (_, plan) in enumerate(outputs_and_plans):
                assert plan.policy_id == policy_id and decision_budget >= 1
                round_index = int(plan.start.seed.split("-")[2])
                assert not (checkpoints / f"round-{round_index}").exists()
                if critic is not None and index == 0:
                    initial_weights = load_checkpoint(checkpoints, 0).weights["critic.readout.weight"]
                if scheduled and round_index == 2:
                    assert [path.name for path in checkpoints.iterdir()] == ["round-1"]
                if interrupted and round_index == 2:
                    assert [path.name for path in checkpoints.iterdir()] == ["round-0"]
                    assert operation_task is not None
                    operation_task.cancel()
                    await asyncio.sleep(0)
                if pipelined and round_index == 2:
                    prefetched.set()
                    if cancelled:
                        assert operation_task is not None
                        operation_task.cancel()
                        try:
                            await asyncio.Future[None]()
                        finally:
                            prefetch_drained = True
                if index == 1 and scenario == "cancelled":
                    raise asyncio.CancelledError
                has_scores = index == 1 and (qualified or audit_enabled)
                episodes, reports = [], []
                for slot in plan.slots:
                    before = _decision(vocabulary.message.vocabulary_id, vocabulary.table_size, "before", 0)
                    after = _decision(vocabulary.message.vocabulary_id, vocabulary.table_size, "after", 1)
                    sample = await choose(slot.run_id, before, (), slot.seed(0), _unexpected_prefix)
                    assert len(sample) == 4
                    ordinal, selection, logp, prepared = sample
                    finish(slot.run_id)
                    step = RecipeStep(before, ordinal, selection, RecipeTargets((0,), after.entities, (0,)), prepared)
                    progress_rank = 1 if (scheduled or pipelined) and round_index == 1 else slot.group_slot + 1
                    progress = NativeMilestones((progress_rank, 0, 0), (0, 0, 0)) if has_scores else None
                    if has_scores:
                        qualified_ids.append(slot.run_id)
                        if scenario == "audit" and slot.group_slot == 0:
                            logp -= 1
                    episode = RecipeEpisode(
                        slot.run_id, (step,), (logp,), outcome, progress, 0, policy_id, catalog_id,
                        critic_inputs=(CriticInputs(before.revision, None, None, None, None, None),) if critic else None,
                        critic_move_vocabulary_id=critic_move_id if critic else None,
                        critic_move_count=2 if critic else 0,
                        critic_credit=(CriticCreditStep(0.0, True, 1, battle_survived=False),) if critic else None,
                    )
                    episodes.append(episode)
                    reports.append(GrpoSlotReport(
                        plan.plan_id, slot, "terminal", 1, 1, outcome, episode.score(plan.score_target),
                        None if has_scores else "unknown_score",
                    ))
                    completed += 1
                    assert on_slot_finished is not None
                    on_slot_finished(completed)
                group = RecipeGroupResult({}, tuple(reports), tuple(episodes), qualified_scores(plan, reports))
                if on_group_ready is not None:
                    await on_group_ready(plan, group)
                results.append(group)
            return tuple(results)

    monkeypatch.setattr(recipe_collection, "RecipeCollector", FrozenCollector)
    if scenario == "audit-nonfinite":
        training_losses = RecipePolicy.training_batch_losses

        def nonfinite_score(
            model: RecipePolicy, requests: Sequence[TrainingLossRequest[RecipeStep]], *,
            readout_rows: Sequence[mx.array] | None = None,
            pcgrad_cap: float | None = None,
            pcgrad_stats: mx.array | None = None,
        ) -> list[tuple[list[mx.array | None], list[mx.array | None]]]:
            return [
                ([mx.array(-inf, dtype=mx.float32) if score is not None else None for score in policy], difference)
                for policy, difference in training_losses(
                    model, requests, readout_rows=readout_rows, pcgrad_cap=pcgrad_cap, pcgrad_stats=pcgrad_stats,
                )
            ]

        monkeypatch.setattr(RecipePolicy, "training_batch_losses", nonfinite_score)

    async def operation() -> None:
        nonlocal operation_task
        operation_task = asyncio.current_task()
        await train_online(model_path, training_path, experiment, emit=events.append, debug_validation=audit_enabled)

    if cancelled:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(operation())
    elif audit_enabled:
        with pytest.raises(RLOOBehaviorAuditError) as caught:
            asyncio.run(operation())
        audit, = experiment.glob("rollouts/attempt-*/behavior-audit.json")
        report = read_config(audit)
        assert report["run_id"] == qualified_ids[0]
        assert report["settled_step"] == report["choice_index"] == 0
        if scenario == "audit-nonfinite":
            assert caught.value.error == inf
            assert report["absolute_logp_error"] is None
        else:
            assert report["absolute_logp_error"] == pytest.approx(1)
    elif scenario == "ineligible":
        with pytest.raises(ValueError, match="No eligible RLOO group or usable successor targets"):
            asyncio.run(operation())
    else:
        asyncio.run(operation())

    if scheduled:
        fields["rounds"] = 3
        training_path.write_text(json.dumps(fields))
        asyncio.run(train_online(model_path, training_path, experiment, emit=events.append))

    committed = qualified or scenario == "auxiliary"
    published = [event for event in events if isinstance(event, dict) and event["type"] == "rloo_round_committed"]
    journal = [json.loads(line) for line in (experiment / "events.jsonl").read_text().splitlines()]
    assert journal == [event for event in events if isinstance(event, dict)
                       and event["type"] not in ("rloo_rollout_progress", "rloo_evaluation_progress")]
    assert all(event["timestamp"].endswith("+00:00") for event in journal)
    if cancelled:
        assert [event["type"] for event in journal].count("rloo_stopping") == 1
    started = [event for event in journal if event["type"] == "rloo_started"]
    assert started and all(event["model_configuration"] == model_config.to_json() for event in started)
    initial_policy_id = started[0]["policy_id"]
    saves = [(event["round"], event["reason"]) for event in journal if event["type"] == "rloo_checkpoint_saved"]
    expected_round = published[-1]["round"] if published else 0
    assert sorted(item.name for item in checkpoints.iterdir()) == [f"round-{expected_round}"]
    if scenario == "qualified":
        progress = [event for event in events if isinstance(event, dict) and event["type"] == "rloo_evaluation_progress"]
        assert progress == [
            {"type": "rloo_evaluation_progress", "round": 1, "completed_runs": count, "attempts": 2}
            for count in (1, 2)
        ]
        result, = (event for event in journal if event["type"] == "rloo_evaluation")
        assert result["verified_terminal_runs"] == 1
    if cancelled and (pipelined or interrupted):
        assert prefetch_drained == pipelined
        assert [event["round"] for event in published] == [1]
        assert published[0]["checkpoint"] is None
        assert saves == [(0, "initial"), (1, "interrupt")]
        saved = load_checkpoint(checkpoints, 1)
        assert saved.metadata.online_policy_id == published[0]["policy_id"]
        assert saved.metadata.optimizer_updates == saved.optimizer_state["step"].item() == int(interrupted)
        assert [read_config(path)["round"] for path in sorted(experiment.glob("rollouts/attempt-*/attempt.json"))] == [1, 2]
        return
    if pipelined:
        (actor_model, actor_thread, actor_silu, actor_log_softmax), = actor_owners
        (learner_model, learner_thread, learner_silu, learner_log_softmax), = learner_owners
        assert actor_model != learner_model and actor_thread != learner_thread
        assert actor_silu != learner_silu
        assert actor_log_softmax != learner_log_softmax
        assert [event["round"] for event in published] == [1, 2, 3]
        assert [event["optimizer_updates"] for event in published] == [0, 1, 2]
        assert [event["behavior_optimizer_updates"] for event in published] == [0, 0, 0]
        assert [event["policy_lag"] for event in published] == [0, 0, 1]
        assert [event["behavior_policy_id"] for event in published] == [initial_policy_id] * 3
        assert [event["checkpoint"] for event in published] == [None, None, str(checkpoints / "round-3")]
        assert saves == [(0, "initial"), (3, "final")]
        assert load_checkpoint(checkpoints, 3).metadata.optimizer_updates == 2
        assert real(published[1], "capture_update_overlap_seconds") > 0
        assert [(event["type"], event["round"]) for event in journal if event["type"] in {
            "rloo_round_started", "rloo_round_committed",
        }] == [("rloo_round_started", 1), ("rloo_round_started", 2), ("rloo_round_committed", 1),
               ("rloo_round_started", 3), ("rloo_round_committed", 2), ("rloo_round_committed", 3)]
        return
    if scheduled:
        assert [event["round"] for event in published] == [1, 2, 3]
        summaries = [json_object(event["summary"], "RLOO round summary") for event in published]
        assert saves == [(0, "initial"), (1, "periodic"), (2, "final"), (3, "final")]
        assert started[1]["policy_id"] == published[1]["policy_id"]
        assert published[0]["policy_id"] == initial_policy_id
        assert published[0]["optimizer_updates"] == 0
        assert summaries[0]["did_update"] is False and "learning_rate" not in summaries[0]
        resumed = load_checkpoint(checkpoints, 3)
        rate = real(fields, "learningRate")
        assert resumed.optimizer_state["step"].item() == 2
        assert resumed.metadata.optimizer_updates == 2
        assert resumed.optimizer_state["learning_rate"].item() == pytest.approx(rate)
        assert [summary["learning_rate"] for summary in summaries[1:]] == pytest.approx([rate / 2, rate])
        assert resumed.metadata.optimizer_configuration["learningRateSchedule"] == "linear"
        assert resumed.metadata.optimizer_configuration["warmupUpdates"] == 2
        assert resumed.metadata.optimizer_configuration["decayUpdates"] == 3
        with pytest.raises(CheckpointError, match="optimizer configuration disagrees"):
            load_checkpoint(checkpoints, 3, optimizer_configuration={
                **resumed.metadata.optimizer_configuration, "warmupUpdates": 3,
            })
        return
    assert len(published) == int(committed)
    assert (checkpoints / "round-1").is_dir() == committed
    if committed:
        updated = load_checkpoint(checkpoints, 1)
        assert updated.metadata.online_policy_id == published[0]["policy_id"] != initial_policy_id
        assert saves == [(0, "initial"), (1, "final")]
        assert updated.optimizer_state["step"].item() == 1
        report, = experiment.glob("rollouts/attempt-*/metrics.json")
        report_fields = read_config(report)
        metrics = report_fields["metrics"]
        assert isinstance(metrics, list) and len(metrics) == 1
        row = json_object(metrics[0], "RLOO update")
        assert row["didUpdate"] is True
        assert row["policyObjectiveDecisionCount"] == (2 if qualified else 0)
        assert row["differenceDecisionCount"] == 4
        assert row["differenceOnlyDecisionCount"] == (2 if qualified else 4)
        summary = json_object(published[0]["summary"], "RLOO round summary")
        assert summary["planned_runs"] == 4
        assert summary["valid_runs"] == (2 if qualified else 0)
        assert summary["nonzero_advantage_fraction"] == (1.0 if qualified else None)
        if critic is not None:
            assert report_fields["sceneCompile"] == report_fields["sceneCompileAfterCapture"]
            assert updated.metadata.model_configuration == model_config.to_json()
            assert updated.metadata.vocabulary["criticMoveVocabularyID"] == critic_move_id
            assert updated.metadata.vocabulary["criticMoveCount"] == 2
            assert updated.weights["critic.enemy_move.weight"].shape == (2, model_config.width)
            assert initial_weights is not None
            assert not mx.array_equal(initial_weights, updated.weights["critic.readout.weight"]).item()
            assert updated.weights["scene.blocks.0.feed_forward_out.weight"].shape == (16, 40)
            assert summary["critic_decisions"] == 2
            value_loss = summary["critic_value_loss"]
            assert isinstance(value_loss, float) and value_loss > 0
            assert summary["critic_combat_value_loss"] == value_loss
            assert isinstance(summary["critic_combat_survival_loss"], float)
            assert summary["critic_combat_decisions"] == 2
            assert summary["critic_between_combat_value_loss"] is None
            assert summary["critic_between_combat_decisions"] == 0

            resume_events: list[JSONValue] = []
            asyncio.run(train_online(model_path, training_path, experiment, emit=resume_events.append))
            resumed, = resume_events
            assert isinstance(resumed, dict)
            assert resumed["completed_rounds"] == 1
            assert resumed["critic_move_vocabulary_id"] == critic_move_id
            assert resumed["critic_value_weight"] == 0.5
            critic_move_id = "0" * 64
            with pytest.raises(ValueError, match="bound recipe or critic vocabulary"):
                asyncio.run(train_online(model_path, training_path, experiment, emit=resume_events.append))
    else:
        assert saves == [(0, "initial")]
        assert load_checkpoint(checkpoints, 0).optimizer_state["step"].item() == 0
        assert not list(experiment.glob("rollouts/attempt-*/metrics.json"))


@pytest.mark.metal
def test_normal_recipe_update_skips_debug_audit_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    from mlx.optimizers import Adam

    from autospire.training import rloo

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("normal training called a diagnostic probe")

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | A"))
    optimizer = Adam(0.001)
    before = _decision("test", 8, "before", 0)
    after = _decision("test", 8, "after", 1)
    prepared = model.prepare_decision(before)
    targets = RecipeTargets((0,), after.entities, (0,))
    first = RecipeStep(before, 0, None, targets, prepared)
    second = RecipeStep(before, 1, None, targets, prepared)
    groups = ((Rollout((first,), 1, (-2.0,)), Rollout((second,), 0, (-2.0,))),)
    monkeypatch.setattr(rloo, "_batch_context", unexpected)
    monkeypatch.setattr(rloo, "_valid_logs", unexpected)
    budget_bytes = mx.get_active_memory() + (128 << 20)
    metrics = train_rloo(model, optimizer, groups, options=RLOOOptions(), training_memory_budget_bytes=budget_bytes)
    assert metrics.did_update and optimizer.step.item() == 1
    assert metrics.policy_objective_decision_count == metrics.difference_decision_count == 2
    assert metrics.max_behavior_log_probability_error is None

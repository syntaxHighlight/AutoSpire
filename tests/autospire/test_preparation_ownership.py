"""Exercise model preparation and recipe round ownership without native games."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from math import inf
from pathlib import Path
from struct import pack
from threading import Event

import mlx.core as mx
import pytest

from autospire import public_decision_pb as wire
from autospire.actions import ActionRoot, ActionSpace, CompleteAction
from autospire.catalog import DefinitionCatalog, RuntimeIdentity
from autospire.checkpoint import load_checkpoint
from autospire.config import ModelConfig, read_config
from autospire.rloo import (
    RLOOBehaviorAuditError,
    RLOOOptions,
    Rollout,
    train_rloo,
)
from autospire.json_types import JSONObject, JSONValue, json_object
from autospire.mlx_model.history import CausalCache
from autospire.mlx_model.inputs import EntityVocabulary, SceneRecords, known
from autospire.mlx_model.policy import ScenePolicy
from autospire.mlx_model.recipe_policy import RecipePolicy, RecipePolicyDecision
from autospire.mlx_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.mlx_model.recipe_steps import RecipeSelection, RecipeStep, RecipeTargets
from autospire.mlx_model.transitions import PolicyTrainingStep
from autospire.publication import NativeMilestones
from autospire.qualification import (
    GrpoGroupPlan,
    GrpoSlot,
    GrpoSlotReport,
    qualified_scores,
)
from autospire.recipe_collection import (
    RecipeChooser,
    RecipeCollector,
    RecipeEpisode,
    RecipeGroupResult,
)
from autospire.recipes import DecisionRecipes, RecipeVocabulary
from autospire.trajectory import ArchiveOutcome, ArchiveScoreTarget, LiveArchiveIdentity


def _steps() -> tuple[PolicyTrainingStep, ...]:
    before = SceneRecords.from_observation({
        "player": {"hp": known(30), "combat": {"state": "not_applicable"}},
        "scene": {"type": "map", "battle": {"state": "not_applicable"}},
    })
    after = SceneRecords.from_observation({
        "player": {"hp": known(29), "combat": {"state": "not_applicable"}},
        "scene": {"type": "map", "battle": {"state": "not_applicable"}},
    })
    action = CompleteAction("leave", scope="room")
    space = ActionSpace((ActionRoot(action=action), ActionRoot(action=CompleteAction("end_turn"))))
    return (PolicyTrainingStep.from_transition(before, after, space, action),)


def _model() -> ScenePolicy:
    return ScenePolicy(EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "a" * 64),
                       ModelConfig(16, 2, 2, 1, 1, 1, history_architecture="gru"))


def test_prepared_columns_can_serve_reference_and_auxiliary_subsets() -> None:
    with mx.stream(mx.cpu):
        model = _model()
    model.host.reset_training_cache(1 << 20)
    accepted, auxiliary = _steps(), _steps()
    full = model.host.step(accepted[0])
    reference = model.host.step(accepted[0], include_difference=False)
    assert reference.action is not None and full.action is not None
    assert reference.action.root_tokens is full.action.root_tokens and reference.difference is None
    model.host.step(auxiliary[0])
    assert model.host.step(accepted[0]).difference is full.difference
    aux = model.host.step(auxiliary[0], include_policy=False)
    assert aux.action is aux.route is None and aux.difference is not None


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


@pytest.mark.metal
def test_recipe_actor_keeps_history_owned_by_the_run_through_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, 1, 1, history_architecture="gru"))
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
            choice = await actor("first", middle, (first,), 1)
            assert choice[3].decision is middle
            interrupted = asyncio.create_task(actor("first", current, (first, second), 2))
            try:
                await asyncio.wait_for(entered.wait(), 5)
                interrupted.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await interrupted
                independent = asyncio.create_task(actor("second", opening, (), 3))
            finally:
                release.set()
            assert (await independent)[3].decision is opening
            await actor("first", current, (first, second), 2)
            actor.finish("first")
            await actor("first", current, (first, second), 2)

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
@pytest.mark.parametrize("scenario", ["qualified", "auxiliary", "cancelled", "audit", "audit-nonfinite", "ineligible"])
def test_online_recipe_round_commits_only_after_collection_and_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str,
) -> None:
    from autospire import recipe_collection
    from autospire.training import train_online

    root = Path(__file__).resolve().parents[2]
    fields = read_config(root / "configs/training/rloo.json")
    fields.update({
        "rounds": 1, "groupsPerRound": 2, "groupSize": 2, "rolloutConcurrency": 1,
        "differenceWeight": 0 if scenario == "ineligible" else 0.5,
        "evaluation": None, "mlxCacheLimitMiB": None,
    })
    model_path = tmp_path / "model.json"
    training_path = tmp_path / "training.json"
    model_path.write_text(json.dumps(ModelConfig(16, 2, 2, 1, 1, 1, history_architecture="gru").to_json()))
    training_path.write_text(json.dumps(fields))
    catalog_id = "a" * 64
    profile: JSONObject = {"source": "isolated_default"}
    catalog = DefinitionCatalog(
        catalog_id, {"definitions": [], "accepted_tag_vocabulary": []},
        RuntimeIdentity("b" * 64, "c" * 64, profile, {}), {}, "d" * 64, "e" * 64,
    )
    outcome = ArchiveOutcome("defeat", "run_ended_defeat")
    experiment = tmp_path / "experiment"
    checkpoints = experiment / "checkpoints"
    events: list[JSONValue] = []
    qualified_ids: list[str] = []
    audit_enabled = scenario in {"audit", "audit-nonfinite"}

    class FrozenCollector(RecipeCollector):
        async def load_catalog(self) -> DefinitionCatalog:
            return catalog

        async def prepare_grpo(
            self, seed: str, group_size: int, *, policy_id: str, policy_seed: int = 0,
            score_target: ArchiveScoreTarget = ArchiveScoreTarget.REMAINING_PROGRESS,
        ) -> GrpoGroupPlan:
            start = LiveArchiveIdentity(
                seed, catalog.runtime_identity.engine_sha256, catalog.runtime_identity.game_sha256,
                seed, "Ironclad", 0, "legacy_default", "en", profile, policy_id=policy_id,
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
            assert finish is not None and on_producer_count is not None and rollout_concurrency is not None
            assert debug_validation == audit_enabled
            results = []
            completed = 0
            on_producer_count(rollout_concurrency)
            for index, (_, plan) in enumerate(outputs_and_plans):
                assert plan.policy_id == policy_id and decision_budget >= 1
                assert not (checkpoints / "round-1").exists()
                if index == 1 and scenario == "cancelled":
                    raise asyncio.CancelledError
                has_scores = index == 1 and (scenario == "qualified" or audit_enabled)
                episodes, reports = [], []
                for slot in plan.slots:
                    before = _decision(vocabulary.message.vocabulary_id, vocabulary.table_size, "before", 0)
                    after = _decision(vocabulary.message.vocabulary_id, vocabulary.table_size, "after", 1)
                    sample = await choose(slot.run_id, before, (), slot.seed(0))
                    assert len(sample) == 4
                    ordinal, selection, logp, prepared = sample
                    finish(slot.run_id)
                    step = RecipeStep(before, ordinal, selection, RecipeTargets((0,), after.entities, (0,)), prepared)
                    progress = NativeMilestones((slot.group_slot + 1, 0, 0), (0, 0, 0)) if has_scores else None
                    if has_scores:
                        qualified_ids.append(slot.run_id)
                        if scenario == "audit" and slot.group_slot == 0:
                            logp -= 1
                    episode = RecipeEpisode(slot.run_id, (step,), (logp,), outcome, progress, 0, policy_id, catalog_id)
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
        def nonfinite_score(
            _model: RecipePolicy, _state: RecipePolicyDecision, _ordinal: int, _selection: RecipeSelection = None,
        ) -> mx.array:
            return mx.array(-inf, dtype=mx.float32)

        monkeypatch.setattr(RecipePolicy, "action_logp", nonfinite_score)

    operation = train_online(model_path, training_path, experiment, emit=events.append, debug_validation=audit_enabled)
    if scenario == "cancelled":
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(operation)
    elif audit_enabled:
        with pytest.raises(RLOOBehaviorAuditError) as caught:
            asyncio.run(operation)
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
            asyncio.run(operation)
    else:
        asyncio.run(operation)

    committed = scenario in {"qualified", "auxiliary"}
    published = [event for event in events if isinstance(event, dict) and event["type"] == "rloo_round_committed"]
    journal = [json.loads(line) for line in (experiment / "events.jsonl").read_text().splitlines()]
    assert journal == [event for event in events if isinstance(event, dict) and event["type"] != "rloo_rollout_progress"]
    assert all(event["timestamp"].endswith("+00:00") for event in journal)
    initial = load_checkpoint(checkpoints, 0)
    assert initial.optimizer_state["step"].item() == 0
    assert len(published) == int(committed)
    assert (checkpoints / "round-1").is_dir() == committed
    if committed:
        updated = load_checkpoint(checkpoints, 1)
        assert updated.metadata.policy_id != initial.metadata.policy_id
        assert updated.optimizer_state["step"].item() == 1
        report, = experiment.glob("rollouts/attempt-*/metrics.json")
        metrics = read_config(report)["metrics"]
        assert isinstance(metrics, list) and len(metrics) == 1
        row = json_object(metrics[0], "RLOO update")
        assert row["didUpdate"] is True
        assert row["policyObjectiveDecisionCount"] == (2 if scenario == "qualified" else 0)
        assert row["differenceDecisionCount"] == 4
        assert row["differenceOnlyDecisionCount"] == (2 if scenario == "qualified" else 4)
        summary = published[0]["summary"]
        assert summary["planned_runs"] == 4
        assert summary["valid_runs"] == (2 if scenario == "qualified" else 0)
        assert summary["nonzero_advantage_fraction"] == (1.0 if scenario == "qualified" else None)
    else:
        assert not list(experiment.glob("rollouts/attempt-*/metrics.json"))


@pytest.mark.metal
def test_normal_recipe_update_skips_debug_audit_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    from mlx.optimizers import Adam

    from autospire import rloo

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("normal training called a diagnostic probe")

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, 1, 1, history_architecture="gru"))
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

"""Shared stubs, fixture configs, and assertion helpers for online training tests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from autospire.config import CriticConfig, ModelConfig, read_config
from autospire.engine import EffectiveStart, RunTarget
from autospire.engine.training_vocabulary import FrozenVocabulary, InstalledVocabulary
from autospire.json_types import JSONObject, JSONValue, json_object
from autospire.recipes import DecisionRecipes, RecipeAction, RecipeVocabulary
from autospire.representation.critic_inputs import CriticInputs
from autospire.rollouts import recipe_collection
from autospire.rollouts.qualification import GroupPlan, SlotReport, qualified_scores
from autospire.rollouts.recipe_collection import (
    EvaluationRun,
    RecipeCollector,
    RecipeEpisode,
    RecipeEvaluation,
    RecipeGroupResult,
    RecipeRoundResult,
    _Attempt,
)
from autospire.rollouts.trajectory import ArchiveOutcome, NativeMilestones, native_score
from autospire.torch_model.recipe_runtime import RecipeActor
from autospire.training.critic_credit import CriticCreditStep
from tests.autospire._builders import make_model_config


def _empty_catalog() -> InstalledVocabulary:
    stub = object.__new__(InstalledVocabulary)
    stub.plan = FrozenVocabulary("TEST-VOCAB", b"{}", 8, (), ())
    return stub


_FIXTURE_RLOO = Path(__file__).with_name("fixtures") / "rloo.json"
_EMPTY_CATALOG = _empty_catalog()
_DEFEAT = ArchiveOutcome("defeat", "run_ended_defeat")
_VICTORY = ArchiveOutcome("victory", "native")


def _decision(
    vocabulary_id: str, table_size: int, revision: str, index: int,
) -> DecisionRecipes:
    from tests.autospire.conftest import native_decision

    del vocabulary_id, table_size
    return native_decision(
        revision,
        [[index]],
        sections=(("hand", 1),),
        actions=(
            RecipeAction("end_turn", 0, ()),
            RecipeAction("leave_room", 1, ()),
        ),
    )


def _base_fields(**overrides: JSONValue) -> JSONObject:
    fields = read_config(_FIXTURE_RLOO)
    fields.update({
        "rounds": 1, "groupsPerRound": 2, "groupSize": 2, "rolloutConcurrency": 1,
        "evaluation": None,
        **overrides,
    })
    return fields


def _default_model_config(*, schedule: str = "A") -> ModelConfig:
    from kernels.torch_device import default_device

    precision = "bfloat16" if default_device().type == "cuda" else "float32"
    return make_model_config(
        width=16,
        heads=2,
        scene_schedule=schedule,
        precision=precision,
        critic=CriticConfig(layers=1),
    )


def _write_configs(
    tmp_path: Path, fields: JSONObject, model_config: ModelConfig | None = None,
) -> tuple[Path, Path, ModelConfig]:
    config = _default_model_config() if model_config is None else model_config
    model_path = tmp_path / "model.json"
    training_path = tmp_path / "training.json"
    model_path.write_text(json.dumps(config.to_json()))
    training_path.write_text(json.dumps(fields))
    return model_path, training_path, config


def _assert_local_checkpoint(directory: Path, current: int) -> None:
    assert sorted(path.name for path in directory.iterdir()) == ["model.json", f"round-{current}", "training.json"]
    assert (directory / f"round-{current}" / "checkpoint.json").is_file()


def _assert_journal_matches(experiment: Path, events: Sequence[JSONValue]) -> list[JSONObject]:
    journal = [json_object(json.loads(line), "journal event")
               for line in (experiment / "events.jsonl").read_text().splitlines()]
    assert journal == [
        event for event in events if isinstance(event, dict)
        and event["type"] not in ("rloo_rollout_progress", "rloo_evaluation_progress")
    ]
    assert all(isinstance(event["timestamp"], str) and event["timestamp"].endswith("+00:00") for event in journal)
    return journal


def _events_of_type(events: Sequence[JSONValue], event_type: str) -> list[JSONObject]:
    return [event for event in events if isinstance(event, dict) and event.get("type") == event_type]


async def _sample_actor_one(actor: RecipeActor, decision: DecisionRecipes, seed: int) -> tuple[int, float, object]:
    import torch

    from autospire.torch_model.sampling_policy import draw_key

    def _run() -> tuple[int, float, object]:
        prepared = actor.model.prepare_decision(decision)
        with torch.inference_mode():
            decisions = actor.model.decisions((prepared,))
            ordinals, logps = actor.model.sample_roots_arrays(decisions, [draw_key(seed)], greedy=actor.greedy)
        return int(ordinals[0].item()), float(logps[0].item()), prepared

    return await actor.run(_run)


def _install_stub_collector(
    monkeypatch: pytest.MonkeyPatch,
    *,
    checkpoints: Path,
    critic_move_id: Callable[[], str] = lambda: "f" * 64,
    expected_debug_validation: bool = False,
    qualified_groups: Collection[int] = frozenset({1}),
    no_update_rounds: Collection[int] = frozenset(),
    before_group: Callable[[int, int, GroupPlan], Awaitable[None]] | None = None,
    logp_bias: Callable[[int, int, int], float] | None = None,
    frozen_value: Callable[[int], float] = lambda _: 0.25,
    alternate_wins: bool = False,
    eval_attempt: Callable[[str, str, str, RunTarget | None], Awaitable[_Attempt]] | None = None,
    qualified_ids: list[str] | None = None,
) -> AsyncMock:
    acquire = AsyncMock()

    class StubCollector(RecipeCollector):
        async def load_catalog(self) -> InstalledVocabulary:
            return _EMPTY_CATALOG

        async def bind_critic_vocabulary(self, vocabulary: RecipeVocabulary) -> tuple[str, int]:
            assert self._collect_critic_inputs
            return critic_move_id(), 2

        async def collect_recipes(
            self, panels, seeds, *, vocabulary, policy_id, on_run_finished, on_panel_finished, **kwargs,
        ) -> None:
            assert eval_attempt is not None
            assert kwargs["debug_validation"] == expected_debug_validation
            for panel, (output, target) in enumerate(panels):
                output.mkdir(parents=True, exist_ok=True)
                rows = []
                runs = []
                for index, seed in enumerate(seeds, 1):
                    attempt = await eval_attempt(seed, f"eval-{index}", policy_id, target)
                    rows.append(attempt.row)
                    run = attempt.run
                    runs.append(EvaluationRun(run.run_id, run.outcome, run.progress, run.ascension) if run else None)
                    on_run_finished(panel, index)
                manifest = recipe_collection._manifest(rows, 0.0, policy_id, vocabulary)
                manifest.update(seeds=list(seeds), lanes=[{"lane": 1, "episodes": rows}])
                recipe_collection.write_json(output / "summary.json", manifest)
                on_panel_finished(panel, RecipeEvaluation(manifest, tuple(runs)))

        async def collect_recipe_round(
            self, output: Path, plans: Sequence[GroupPlan], *, vocabulary: RecipeVocabulary,
            decision_budget: int, policy_id: str, actor: RecipeActor,
            rollout_concurrency: int | None = None, debug_validation: bool = False,
            on_slot_finished: Callable[[int], None] | None = None,
            write_summary: Callable[[Path, JSONObject], None] = recipe_collection.write_json,
            opening_priority: object = None,
        ) -> RecipeRoundResult:
            assert rollout_concurrency is not None
            assert debug_validation == expected_debug_validation
            assert self._collect_critic_inputs
            results: list[RecipeGroupResult] = []
            completed = 0
            evidence: list[JSONValue] = [None] * len(plans)
            for index, plan in enumerate(plans):
                assert plan.policy_id == policy_id and decision_budget >= 1
                round_index = int(plan.start.seed.split("-")[2])
                assert not (checkpoints / f"round-{round_index}").exists()
                if before_group is not None:
                    try:
                        await before_group(round_index, index, plan)
                    except asyncio.CancelledError:
                        write_summary(output / "groups.json", {"groups": evidence})
                        raise
                has_scores = index in qualified_groups
                no_update = round_index in no_update_rounds
                episodes: list[RecipeEpisode] = []
                reports: list[SlotReport] = []
                for slot in plan.slots:
                    from tests.autospire.conftest import native_step

                    before = _decision(vocabulary.message.vocabulary_id, vocabulary.table_size, "before", 0)
                    after = _decision(
                        vocabulary.message.vocabulary_id, vocabulary.table_size, "after", 1,
                    )
                    ordinal, logp, prepared = await _sample_actor_one(actor, before, slot.seed(0))
                    step = native_step(before, after, ordinal, prepared=prepared)  # type: ignore[arg-type]
                    step = replace(step, visible_key=completed)
                    progress_rank = 1 if no_update else slot.group_slot + 1
                    progress = NativeMilestones((progress_rank, 0, 0), (0, 0, 0)) if has_scores else None
                    if has_scores:
                        if qualified_ids is not None:
                            qualified_ids.append(slot.run_id)
                        if logp_bias is not None:
                            logp += logp_bias(round_index, index, slot.group_slot)
                    outcome = _VICTORY if alternate_wins and slot.group_slot % 2 else _DEFEAT
                    episode = RecipeEpisode(
                        slot.run_id, () if no_update else (step,), () if no_update else (logp,),
                        outcome, progress, plan.start.ascension, policy_id,
                        critic_inputs=() if no_update else (CriticInputs(before.revision, None, None, None, None, None),),
                        critic_credit=() if no_update else (CriticCreditStep(True, 1),),
                    )
                    episodes.append(episode)
                    reports.append(SlotReport(
                        slot, "terminal", 1, 1, outcome, native_score(outcome),
                        None if has_scores else "unknown_score",
                    ))
                    completed += 1
                    assert on_slot_finished is not None
                    on_slot_finished(completed)
                evidence[index] = {"seed": plan.start.seed}
                group = RecipeGroupResult({}, tuple(reports), tuple(episodes), qualified_scores(plan, reports))
                results.append(group)
            write_summary(output / "groups.json", {"groups": evidence})
            # The synthetic collector does not drive a native Actor batch. Supply a
            # probability so the tests can detect any Learner-side revaluation.
            value = frozen_value(round_index)
            predictions = {i: 1 - value if alternate_wins and i % 2 else value for i in range(completed)}
            monkeypatch.setattr(actor, "flush_critic_values", lambda: predictions)
            return RecipeRoundResult(tuple(results), {"jobs": completed})

    monkeypatch.setattr(recipe_collection, "RecipeCollector", StubCollector)
    return acquire


def _collection(
    seed: str, character: str, ascension: int,
    runs: list[tuple[str, NativeMilestones | None, str | None]],
) -> tuple[GroupPlan, RecipeGroupResult]:
    start = EffectiveStart(seed, character, ascension)
    plan = GroupPlan.create(start, policy_id="policy", group_size=len(runs), policy_seed=0)
    episodes: list[RecipeEpisode] = []
    reports: list[SlotReport] = []
    for slot, (result, progress, failure_code) in zip(plan.slots, runs, strict=True):
        outcome = ArchiveOutcome(result, "native")
        episode = RecipeEpisode(slot.run_id, (), (), outcome, progress, ascension, plan.policy_id)
        episodes.append(episode)
        reports.append(SlotReport(
            slot, "terminal", 1, 1, outcome, native_score(outcome), failure_code,
        ))
    return plan, RecipeGroupResult({}, tuple(reports), tuple(episodes), qualified_scores(plan, reports))

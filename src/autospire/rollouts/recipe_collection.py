"""Collect numeric policy trajectories directly from the native rollout engine."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self
from uuid import uuid4

from autospire.config import ForkingConfig
from autospire.engine import (
    EngineOptions,
    RunTarget,
    critic_move_vocabulary,
    load_catalog,
    probe_start,
)
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject, JSONValue, write_json
from autospire.recipes import RecipeVocabulary
from autospire.rollouts import native_round
from autospire.rollouts.forking import ExAnteForkController
from autospire.rollouts.native_steps import (
    EvaluationRun,
    RecipeEpisode,
    _Attempt,
    materialize_completed_slot,
)
from autospire.rollouts.qualification import (
    GroupPlan,
    GroupSlot,
    SinglePlan,
    SlotReport,
    online_policy_seed,
    qualified_scores,
)
from autospire.rollouts.trajectory import (
    native_score,
)

if TYPE_CHECKING:
    from autospire.torch_model.recipe_runtime import RecipeActor

__all__ = [
    "CollectionError",
    "EvaluationRun",
    "RecipeCollector",
    "RecipeEpisode",
    "RecipeEvaluation",
    "RecipeGroupResult",
    "RecipeRoundResult",
    "SinglePlan",
    "collect_recipe_diagnostic",
    "materialize_completed_slot",
    "recipe_vocabulary",
]


@dataclass(frozen=True, slots=True)
class RecipeGroupResult:
    manifest: JSONObject
    reports: tuple[SlotReport, ...]
    episodes: tuple[RecipeEpisode | None, ...]
    scores: tuple[float, ...] | None
    fork_episodes: tuple[RecipeEpisode, ...] = ()


@dataclass(frozen=True, slots=True)
class RecipeRoundResult:
    groups: tuple[RecipeGroupResult, ...]
    native_stats: JSONObject
    fork_stats: JSONObject | None = None


@dataclass(frozen=True, slots=True)
class RecipeEvaluation:
    manifest: JSONObject
    runs: tuple[EvaluationRun | None, ...]


class CollectionError(ValueError):
    """Collection inputs or native boundaries cannot satisfy the rollout contract."""


def _identifier() -> str:
    return str(uuid4()).upper()


def _milliseconds(since: float) -> float:
    return (perf_counter() - since) * 1000


def _collection_output(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise CollectionError(f"collection output must be empty: {output}")


def recipe_vocabulary(catalog: InstalledVocabulary) -> RecipeVocabulary:
    return RecipeVocabulary(catalog, catalog.plan.table_size)


class RecipeCollector:
    """Own the shared definition catalog and run native rollout rounds."""

    def __init__(
        self,
        options: EngineOptions,
        concurrency: int,
        *,
        critic_inputs: bool = False,
        host_executor: ThreadPoolExecutor | None = None,
        vocab_overrides: dict[str, Any] | None = None,
    ) -> None:
        if type(concurrency) is not int or concurrency <= 0:
            raise ValueError("collector concurrency must be a positive integer")
        self.options = options
        self.concurrency = concurrency
        self._catalog: InstalledVocabulary | None = None
        self._catalog_lock = asyncio.Lock()
        self._collect_critic_inputs = critic_inputs
        self._vocab_overrides = vocab_overrides
        self._critic_move_vocabulary: tuple[str, int] | None = None
        if host_executor is not None:
            self._host_executor = host_executor
            self._owns_host_executor = False
        else:
            self._host_executor = ThreadPoolExecutor(
                max_workers=host_workers().host, thread_name_prefix="autospire-host",
            )
            self._owns_host_executor = True

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        if self._owns_host_executor:
            self._host_executor.shutdown()

    async def load_catalog(self) -> InstalledVocabulary:
        async with self._catalog_lock:
            if self._catalog is not None:
                return self._catalog
            catalog = await asyncio.to_thread(
                load_catalog, self.options.fork, self.options.repository, overrides=self._vocab_overrides,
            )
            self._catalog = catalog
            return catalog

    async def prepare_round(
        self, openings: Sequence[tuple[str, RunTarget | None]], group_size: int, *, policy_id: str, policy_seed: int = 0,
    ) -> list[GroupPlan]:
        """Freeze every group in input order without launching a simulator pool."""
        if not openings:
            raise CollectionError("A round requires at least one opening")
        if type(group_size) is not int or group_size < 2:
            raise CollectionError("A fixed group requires at least two original slots")
        await self.load_catalog()
        return [
            GroupPlan.create(
                probe_start(self.options, seed, target=target),
                policy_id=policy_id, group_size=group_size, policy_seed=policy_seed,
            )
            for seed, target in openings
        ]

    async def bind_critic_vocabulary(self, vocabulary: RecipeVocabulary) -> tuple[str, int]:
        """Identify the native critic moves deterministically before training."""
        binding = critic_move_vocabulary(vocabulary)
        if self._critic_move_vocabulary is None:
            self._critic_move_vocabulary = binding
        elif self._critic_move_vocabulary != binding:
            raise CollectionError("Worker critic move vocabulary differs from the collection vocabulary")
        return binding

    async def collect_recipes(
        self, panels: Sequence[tuple[Path, RunTarget | None]], seeds: Sequence[str], *,
        vocabulary: RecipeVocabulary, decision_budget: int, policy_id: str, choose: RecipeActor,
        policy_seed: int = 0, debug_validation: bool = False, rollout_concurrency: int | None = None,
        on_run_finished: Callable[[int, int], None] | None = None,
        on_panel_finished: Callable[[int, RecipeEvaluation], None] | None = None,
    ) -> None:
        """Share one native pool across panels. Publish each panel as soon as its last slot settles."""
        if (not panels or not seeds or any(not seed.strip() for seed in seeds)
                or type(decision_budget) is not int or decision_budget <= 0
                or not policy_id.strip() or type(policy_seed) is not int or not 0 <= policy_seed < 2**64
                or rollout_concurrency is not None and (type(rollout_concurrency) is not int or rollout_concurrency <= 0)):
            raise CollectionError("Recipe collection needs panels, seeds, a policy identity, a UInt64 stream and a positive budget")
        await self.load_catalog()
        for output, _ in panels:
            _collection_output(output)
        started = perf_counter()
        capacity = min(len(panels) * len(seeds), rollout_concurrency or self.concurrency, self.concurrency)
        plans: list[SinglePlan] = []
        positions: dict[str, tuple[int, int]] = {}
        # Queue by character panel so receipts flush early and MoE batches stay coherent,
        # while keeping per-panel action RNG identical to independent runs and partial resumes.
        streams = [online_policy_seed(policy_seed, 1, index, seed, 0) for index, seed in enumerate(seeds)]
        for panel, (_, target) in enumerate(panels):
            for index, (seed, stream) in enumerate(zip(seeds, streams, strict=True)):
                slot = GroupSlot(0, _identifier(), stream)
                positions[slot.run_id] = panel, index
                plans.append(SinglePlan(probe_start(self.options, seed, target=target), policy_id, (slot,)))

        settled: list[dict[int, _Attempt]] = [{} for _ in panels]

        def record(attempt: _Attempt) -> None:
            run_id = attempt.row["run_id"]
            assert isinstance(run_id, str)
            panel, index = positions.pop(run_id)
            attempts = settled[panel]
            attempts[index] = attempt
            if on_run_finished is not None:
                on_run_finished(panel, len(attempts))
            if len(attempts) != len(seeds):
                return
            rows: list[JSONObject] = []
            runs: list[EvaluationRun | None] = []
            for i in range(len(seeds)):
                completed = attempts[i]
                completed.row.update(lane=1, episode=i + 1)
                rows.append(completed.row)
                runs.append(completed.summary)
            manifest = _manifest(rows, started, policy_id, vocabulary)
            manifest["seeds"] = list(seeds)
            manifest["lanes"] = [{"lane": 1, "episodes": list(rows)}]
            write_json(panels[panel][0] / "summary.json", manifest)
            if on_panel_finished is not None:
                on_panel_finished(panel, RecipeEvaluation(manifest, tuple(runs)))

        await native_round.capture(
            plans, vocabulary, choose, capacity=capacity, timeout=self.options.timeout, budget=decision_budget,
            privileged=False, audit=debug_validation, executor=self._host_executor, on_finished=None,
            retries=0, summary_only=True, on_attempt=record,
        )
        if positions:
            raise CollectionError("Native evaluation did not return the planned runs")

    async def collect_recipe_round(
        self, output: Path, plans: Sequence[GroupPlan], *, vocabulary: RecipeVocabulary,
        decision_budget: int, policy_id: str, actor: RecipeActor,
        rollout_concurrency: int | None = None, debug_validation: bool = False,
        on_slot_finished: Callable[[int], None] | None = None,
        write_summary: Callable[[Path, JSONObject], None] = write_json,
        opening_priority: Mapping[tuple[str, int], float] | None = None,
        forking: ForkingConfig | None = None,
        training_seed: int = 0,
        round_index: int | None = None,
        win_rate_lookup: Callable[[str, int], tuple[float, int] | None] | None = None,
    ) -> RecipeRoundResult:
        if (not plans or type(decision_budget) is not int or decision_budget <= 0
                or rollout_concurrency is not None and (type(rollout_concurrency) is not int or rollout_concurrency <= 0)):
            raise CollectionError("Recipe round needs frozen plans and a positive collection budget")
        catalog = await self.load_catalog()
        if vocabulary.message.vocabulary_id != catalog.vocabulary_id or vocabulary.table_size != catalog.plan.table_size:
            raise CollectionError("Recipe round belongs to a different vocabulary")
        slots = [slot for plan in plans for slot in plan.slots]
        run_ids = {slot.run_id for slot in slots}
        if len(run_ids) != len(slots):
            raise CollectionError("Recipe round requires distinct original run identities")
        if any(plan.policy_id != policy_id for plan in plans):
            raise CollectionError("Recipe round does not match the frozen plan")
        output.mkdir(parents=True, exist_ok=True)
        evidence = output / "groups.json"
        if evidence.exists():
            raise CollectionError(f"Training evidence already exists: {evidence}")

        if self._collect_critic_inputs:
            await self.bind_critic_vocabulary(vocabulary)
        # Longest-Job-First launch order reduces end-of-round tail drain without altering seeds or group order.
        launch_plans = (
            sorted(
                plans,
                key=lambda plan: -opening_priority.get((plan.start.character, plan.start.ascension), 0.0),
            )
            if opening_priority
            else plans
        )
        fork_controller: ExAnteForkController | None = None
        if forking is not None and forking.enabled:
            candidate = ExAnteForkController(
                forking,
                plans,
                training_seed=training_seed,
                round_index=round_index,
                win_rate_lookup=win_rate_lookup,
            )
            if candidate.eligible_count > 0:
                fork_controller = candidate
        # The collector owns this mapping so cancellation can publish already settled groups.
        settled: dict[str, tuple[_Attempt, str | None]] = {}
        try:
            results, stats = await native_round.capture(
                launch_plans, vocabulary, actor, capacity=min(rollout_concurrency or self.concurrency, self.concurrency, len(slots)),
                timeout=self.options.timeout, budget=decision_budget, privileged=self._collect_critic_inputs, audit=debug_validation,
                executor=self._host_executor, on_finished=on_slot_finished, completed=settled,
                fork_controller=fork_controller,
            )
            if not run_ids.issubset(results.keys()):
                raise CollectionError("Native capture did not return the planned runs")
            extra_keys = results.keys() - run_ids
            if extra_keys and (
                fork_controller is None
                or any(fork_controller.parent_for_child(k) is None for k in extra_keys)
            ):
                raise CollectionError("Native capture returned unexpected non-fork run identities")
        except BaseException:
            if settled:
                partial: list[JSONValue] = [
                    _group_result(plan, settled, vocabulary).manifest
                    if all(slot.run_id in settled for slot in plan.slots) else None
                    for plan in plans
                ]
                if any(item is not None for item in partial):
                    with suppress(Exception):
                        write_summary(evidence, {"groups": partial})
            raise
        forks_by_parent: dict[str, list[RecipeEpisode]] = {}
        fork_stats: JSONObject | None = None
        if fork_controller is not None:
            completed_forks = 0
            failed_forks = 0
            failure_reasons: Counter[str] = Counter()
            returned_fork_keys = results.keys() - run_ids
            for key in returned_fork_keys:
                attempt, _ = results[key]
                ep = attempt.run
                stop = str(attempt.row.get("stop") or "unknown")
                failure = attempt.row.get("failure")
                if (
                    ep is not None
                    and stop == "terminal"
                    and failure is None
                    and native_score(ep.outcome) is not None
                    and ep.fork is not None
                ):
                    completed_forks += 1
                    forks_by_parent.setdefault(ep.fork.parent_run_id, []).append(ep)
                else:
                    failed_forks += 1
                    reason = str(failure) if failure is not None else stop
                    failure_reasons[reason] += 1
            triggered = fork_controller.forked_count
            missing = max(0, triggered - len(returned_fork_keys))
            if missing:
                failed_forks += missing
                failure_reasons["missing"] += missing
            fork_stats = {
                "eligible_groups": fork_controller.eligible_count,
                "triggered_forks": triggered,
                "completed_forks": completed_forks,
                "failed_forks": failed_forks,
                "failure_reasons": dict(failure_reasons),
            }
        groups = tuple(
            _group_result(plan, results, vocabulary, forks_by_parent.get(plan.slots[0].run_id, ()))
            for plan in plans
        )
        write_summary(evidence, {"groups": [group.manifest for group in groups]})
        return RecipeRoundResult(groups, stats, fork_stats)


def _group_result(
    plan: GroupPlan,
    results: dict[str, tuple[_Attempt, str | None]],
    vocabulary: RecipeVocabulary,
    fork_episodes: Sequence[RecipeEpisode] = (),
) -> RecipeGroupResult:
    attempts, retry_counts = [], Counter[str]()
    for slot in plan.slots:
        attempt, reason = results[slot.run_id]
        attempts.append(attempt)
        if reason is not None:
            retry_counts[reason] += 1
    reports = tuple(_report(slot, attempt) for slot, attempt in zip(plan.slots, attempts, strict=True))
    scores = qualified_scores(plan, reports)
    valid = sum(report.qualified for report in reports)
    manifest: JSONObject = {
        "type": "recipe_group_summary", "model": {"policy_id": plan.policy_id},
        "vocabulary_id": vocabulary.message.vocabulary_id,
        "lanes": [attempt.row for attempt in attempts],
        "group": {
            "planned_slots": len(reports), "valid_slots": valid, "missing_slots": len(reports) - valid,
            "group_complete": valid == len(reports), "eligible": scores is not None,
            "retried_slots": retry_counts.total(), "retry_reasons": dict(retry_counts),
            "failures": dict(Counter(report.failure_code for report in reports if report.failure_code is not None)),
            "victories": sum(report.qualified and report.score == 1.0 for report in reports),
            "defeats": sum(report.qualified and report.score == 0.0 for report in reports),
            "fork_count": len(fork_episodes),
            "slots": [report.to_json() for report in reports],
        },
    }
    return RecipeGroupResult(manifest, reports, tuple(item.run for item in attempts), scores, tuple(fork_episodes))


def _report(slot: GroupSlot, result: _Attempt) -> SlotReport:
    row = result.row
    stop = str(row["stop"])
    score = None
    detail = None
    failure_code = None
    run = result.run
    if run is None or stop != "terminal" or row.get("failure") is not None:
        failure_code = "collection_failure"
        detail = str(row.get("failure") or stop)
    else:
        score = native_score(run.outcome)
        if score is None:
            failure_code = "unknown_score"
    counts = row.get("counts")
    steps = counts["trusted_successors"] if isinstance(counts, dict) else None
    decisions = counts["substantive"] if isinstance(counts, dict) else None
    return SlotReport(
        slot, stop, steps if isinstance(steps, int) else None, decisions if isinstance(decisions, int) else None,
        run.outcome if run is not None else None, score, failure_code, detail,
    )


def _manifest(
    rows: Iterable[JSONObject], began: float, policy_id: str, vocabulary: RecipeVocabulary,
) -> JSONObject:
    counts: Counter[str] = Counter()
    eligible_runs = eligible_decisions = 0
    failed = 0
    for row in rows:
        failed += row.get("failure") is not None
        raw_counts = row.get("counts")
        if isinstance(raw_counts, dict):
            run_counts = {k: v for k, v in raw_counts.items() if type(v) is int}
            counts.update(run_counts)
            if row.get("stop") == "terminal" and row.get("failure") is None:
                # A verified terminal settles every substantive action in the confirmed prefix.
                eligible_runs += 1
                eligible_decisions += run_counts["substantive"]
    return {
        "type": "recipe_collection_summary", "model": {"policy_id": policy_id},
        "vocabulary_id": vocabulary.message.vocabulary_id, "wall_ms": _milliseconds(began),
        "verified_training_eligible_runs": eligible_runs, "verified_training_eligible_decisions": eligible_decisions,
        "failed_episodes": failed, "counts": dict(counts),
    }


async def collect_recipe_diagnostic(
    options: EngineOptions, *, output: Path, seeds: Sequence[str], lanes: int, decision_budget: int,
    debug_validation: bool = False,
) -> JSONObject:
    if not seeds or any(not seed.strip() for seed in seeds) or decision_budget <= 0:
        raise CollectionError("Recipe collection needs seeds and a positive decision budget")
    _collection_output(output)
    started = perf_counter()
    policy_id = "recipe-diagnostic-uniform-v2"
    async with RecipeCollector(options, lanes) as collector:
        catalog = await collector.load_catalog()
        vocabulary = recipe_vocabulary(catalog)
        plans: list[SinglePlan] = []
        plan_meta: list[tuple[int, int]] = []
        for lane_idx in range(lanes):
            for number, seed in enumerate(seeds):
                plans.append(SinglePlan(
                    probe_start(options, seed),
                    policy_id,
                    (GroupSlot(0, _identifier(), online_policy_seed(0, lane_idx + 1, number, seed, 0)),),
                ))
                plan_meta.append((lane_idx + 1, number + 1))
        actor = native_round._UniformActor(batch_width=lanes)
        results, _ = await native_round.capture(
            plans, vocabulary, actor, capacity=lanes, timeout=options.timeout,
            budget=decision_budget, privileged=False, audit=debug_validation,
            executor=collector._host_executor, on_finished=None, retries=0, diagnostic=True,
        )
    by_lane: list[list[JSONObject]] = [[] for _ in range(lanes)]
    all_rows: list[JSONObject] = []
    for plan, (lane_num, episode_num) in zip(plans, plan_meta, strict=True):
        attempt, _ = results[plan.slots[0].run_id]
        attempt.row.update(lane=lane_num, episode=episode_num)
        by_lane[lane_num - 1].append(attempt.row)
        all_rows.append(attempt.row)
    manifest = _manifest(all_rows, started, policy_id, vocabulary)
    manifest["seeds"] = list(seeds)
    manifest["lanes"] = [{"lane": number + 1, "episodes": list(rows)} for number, rows in enumerate(by_lane)]
    write_json(output / "summary.json", manifest)
    return manifest

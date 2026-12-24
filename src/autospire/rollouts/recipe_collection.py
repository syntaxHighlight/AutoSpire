"""Collect numeric policy trajectories directly from the native rollout engine."""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from time import perf_counter
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self, overload
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from autospire.critic_inputs import CriticInputs
from autospire.engine import (
    EffectiveStart,
    EngineOptions,
    RunTarget,
    critic_move_vocabulary,
    load_catalog,
    probe_start,
)
from autospire.engine.rollout import BorrowedFrame, BorrowedTrajectory, NativePairs, NativeRollout, decode_settled
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject, write_json
from autospire.recipes import DecisionRecipes, RecipeError, RecipeVocabulary
from autospire.representation.recipe_steps import (
    PreparedRecipeDecision,
    RecipeStep,
    RecipeTargets,
)
from autospire.rollouts.qualification import (
    GroupPlan,
    GroupSlot,
    SlotReport,
    online_policy_seed,
    qualified_scores,
)
from autospire.rollouts.trajectory import (
    ArchiveOutcome,
    LiveArchiveError,
    NativeMilestones,
    act_floor_fractions,
    native_progress_score,
    native_score,
)
from autospire.training.critic_credit import CriticCreditStep

if TYPE_CHECKING:
    from autospire.torch_model.recipe_runtime import RecipeActor

type RecipeSample = tuple[int, float] | tuple[int, float, PreparedRecipeDecision]
type PreparedRoot = tuple[PreparedRecipeDecision, float]


@dataclass(frozen=True, slots=True)
class SinglePlan:
    """Single-slot rollout plan for evaluation, diagnostics, and benchmarks."""

    start: EffectiveStart
    policy_id: str
    slots: tuple[GroupSlot, ...]


@dataclass(frozen=True, slots=True)
class RecipeEpisode:
    run_id: str
    steps: Sequence[RecipeStep]
    behavior_logps: tuple[float, ...]
    outcome: ArchiveOutcome
    progress: NativeMilestones | None
    ascension: int
    policy_id: str
    critic_inputs: tuple[CriticInputs | None, ...] | None = None
    critic_credit: tuple[CriticCreditStep, ...] | None = None
    native_trajectory: object | None = field(default=None, repr=False, compare=False)
    terminal_hp_fraction: float | None = None

    @property
    def victory(self) -> bool:
        return self.outcome.result == "victory"

    @property
    def boss_cleared(self) -> tuple[bool, bool, bool]:
        if self.progress is None:
            return (False, False, self.victory)
        b = self.progress.bosses_by_act
        return (b[0] > 0, b[1] > 0, self.victory)


class NativeEpisodeSteps(Sequence[RecipeStep]):
    """Lazy Sequence[RecipeStep] backed by a native PyCompletedSlot."""

    __slots__ = (
        "_audit",
        "_cache",
        "_character",
        "_completed",
        "_count",
        "_engine",
        "_key_prefix",
        "_lock",
        "_scene_depth",
        "has_choice_array",
        "has_visible_targets_array",
        "planning_counts",
    )

    def __init__(
        self,
        completed: Any,
        *,
        engine: NativeRollout,
        key_prefix: str,
        character: str,
        scene_depth: int,
        audit: bool = False,
        counts: NDArray[np.int32] | None = None,
        has_choice: NDArray[np.bool_] | None = None,
        has_visible_targets: NDArray[np.bool_] | None = None,
    ) -> None:
        if counts is None or has_choice is None or has_visible_targets is None:
            counts, has_choice, has_visible_targets, _, _ = completed.planning_summary()
        self._completed: Any | None = completed
        self._engine: NativeRollout | None = engine
        self._key_prefix = key_prefix
        self._character = character
        self._scene_depth = scene_depth
        self._audit = audit
        self._count = int(completed.step_count)
        self.planning_counts: NDArray[np.int32] = counts
        self.has_choice_array: NDArray[np.bool_] = has_choice
        self.has_visible_targets_array: NDArray[np.bool_] = has_visible_targets
        self._cache: dict[int, RecipeStep] = {}
        self._lock = Lock()

    @property
    def character(self) -> str:
        return self._character

    @property
    def has_choice_tuple(self) -> tuple[bool, ...]:
        return tuple(self.has_choice_array.tolist())

    @property
    def has_visible_targets_tuple(self) -> tuple[bool, ...]:
        return tuple(self.has_visible_targets_array.tolist())

    @property
    def has_any_visible_targets(self) -> bool:
        return bool(self.has_visible_targets_array.any())

    def __len__(self) -> int:
        return self._count

    @overload
    def __getitem__(self, index: int) -> RecipeStep: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[RecipeStep, ...]: ...
    def __getitem__(self, index: int | slice) -> RecipeStep | tuple[RecipeStep, ...]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(self._count)))
        if index < 0:
            index += self._count
        if not 0 <= index < self._count:
            raise IndexError(index)
        cached = self._cache.get(index)
        if cached is not None:
            return cached
        with self._lock:
            cached = self._cache.get(index)
            if cached is not None:
                return cached
            completed = self._completed
            engine = self._engine
            if completed is None or engine is None:
                raise RuntimeError("NativeEpisodeSteps has been released")
            from autospire.engine.rollout import scene_layout_from_native

            (
                py_before, py_after, py_before_layout, _py_after_layout,
                py_settled, action_ordinal, _logp, visible_key, _credit_meta,
            ) = completed.materialize_step(index)
            before_rev = f"{self._key_prefix}{index}"
            after_rev = f"{self._key_prefix}{index + 1}"
            before_frame = BorrowedFrame(py_before, engine, ext=engine._ext)
            before_dec = before_frame.decision(before_rev, None)
            after_frame = BorrowedFrame(py_after, engine, ext=engine._ext)
            after_dec = after_frame.decision(after_rev, before_rev)
            fused = (
                decode_settled(py_settled, before_frame, after_frame, after_dec.entities, self._scene_depth)
                if py_settled is not None
                else None
            )
            proof = after_frame.continuity(before_rev, after_rev)
            pairs = proof.pairs
            removed = proof.removed_rows
            if not self._audit and isinstance(pairs, NativePairs):
                targets = RecipeTargets(
                    pairs.first, after_dec.entities, pairs.second, removed, _from_native=True,
                )
            else:
                targets = RecipeTargets(
                    tuple(i for i, _ in pairs),
                    after_dec.entities,
                    tuple(j for _, j in pairs),
                    removed,
                    _from_native=True,
                )
            before_scene = (
                scene_layout_from_native(before_frame, py_before_layout, self._scene_depth)
                if py_before_layout is not None
                else None
            )
            step = RecipeStep(
                before_dec,
                int(action_ordinal),
                targets,
                None,
                after=after_dec,
                character=self._character,
                visible_key=int(visible_key),
                _fused=fused,
                _before_scene=before_scene,
            )
            self._cache[index] = step
            return step

    def release(self) -> None:
        with self._lock:
            self._cache.clear()
            self._completed = None
            self._engine = None


@dataclass(frozen=True, slots=True)
class RecipeGroupResult:
    manifest: JSONObject
    reports: tuple[SlotReport, ...]
    episodes: tuple[RecipeEpisode | None, ...]
    scores: tuple[float, ...] | None


@dataclass(frozen=True, slots=True)
class RecipeRoundResult:
    groups: tuple[RecipeGroupResult, ...]
    native_stats: JSONObject


@dataclass(frozen=True, slots=True)
class EvaluationRun:
    run_id: str
    outcome: ArchiveOutcome
    progress: NativeMilestones | None
    ascension: int


@dataclass(frozen=True, slots=True)
class RecipeEvaluation:
    manifest: JSONObject
    runs: tuple[EvaluationRun | None, ...]


@dataclass(slots=True)
class _Attempt:
    row: JSONObject
    run: RecipeEpisode | None = None


def materialize_completed_slot(
    completed: Any,
    *,
    engine: NativeRollout,
    policy_id: str,
    privileged: bool,
    audit: bool,
    diagnostic: bool,
    scene_depth: int,
) -> _Attempt:
    """Construct _Attempt / RecipeEpisode ONCE when a native batched episode completes."""
    run_id: str = completed.run_id
    seed: str = completed.seed
    character: str = completed.character
    ascension = int(completed.ascension)
    failure: str | None = completed.failure
    wall_ms = float(completed.wall_ms)
    row: JSONObject = {
        "run_id": run_id,
        "seed": seed,
        "character": character,
        "ascension": ascension,
        "wall_ms": wall_ms if wall_ms > 0.0 else None,
        "failure": failure,
        "stop": "terminal" if failure is None else "interrupted",
    }
    if failure is not None:
        if failure == "budget":
            row["stop"] = "budget"
        return _Attempt(row)

    substantive = int(completed.substantive)
    native_steps = int(completed.native_steps)
    native_forced_steps = int(completed.native_forced_steps)
    count = substantive + native_forced_steps
    slot = int(completed.slot)
    attempt = int(completed.attempt)
    key_prefix = f"rollout:{engine.number}:{slot}:{attempt}:"
    row["counts"] = {
        "substantive": substantive,
        "trusted_successors": count,
        "native_steps": native_steps,
        "native_forced_steps": native_forced_steps,
    }
    row["last_verified_native_step"] = {
        "revision": count,
        "native_revision": f"{key_prefix}{substantive}",
    }
    if diagnostic and not audit:
        return _Attempt(row)

    raw_steps = completed.materialize_steps()
    if not raw_steps:
        row["failure"] = "empty_trajectory"
        row["stop"] = "interrupted"
        return _Attempt(row)
    steps: list[RecipeStep] = []
    boundaries: list[DecisionRecipes] = []
    recorded_logps: list[float] = []
    critic_inputs_list: list[CriticInputs | None] | None = [] if privileged else None
    critic_credit_list: list[CriticCreditStep] | None = [] if privileged else None

    from autospire.engine.rollout import scene_layout_from_native

    prev_after_frame: BorrowedFrame | None = None
    prev_after_dec: DecisionRecipes | None = None
    prev_after_scene: Any = None
    for idx, (
        py_before, py_after, py_before_layout, _py_after_layout,
        py_settled, action_ordinal, logp, visible_key, credit_meta,
    ) in enumerate(raw_steps):
        before_rev = f"{key_prefix}{idx}"
        after_rev = f"{key_prefix}{idx + 1}"
        if idx == 0 or prev_after_frame is None or prev_after_dec is None:
            before_frame = BorrowedFrame(py_before, engine, ext=engine._ext)
            before_dec = before_frame.decision(before_rev, None)
            boundaries.append(before_dec)
        else:
            before_frame = prev_after_frame
            before_dec = prev_after_dec
        after_frame = BorrowedFrame(py_after, engine, ext=engine._ext)
        after_dec = after_frame.decision(after_rev, before_rev)
        boundaries.append(after_dec)
        prev_after_frame, prev_after_dec = after_frame, after_dec

        fused = (
            decode_settled(py_settled, before_frame, after_frame, after_dec.entities, scene_depth)
            if py_settled is not None
            else None
        )
        proof = after_frame.continuity(before_rev, after_rev)
        pairs = proof.pairs
        removed = proof.removed_rows
        if not audit and isinstance(pairs, NativePairs):
            targets = RecipeTargets(
                pairs.first, after_dec.entities, pairs.second, removed, _from_native=True,
            )
        else:
            targets = RecipeTargets(
                tuple(i for i, _ in pairs),
                after_dec.entities,
                tuple(j for _, j in pairs),
                removed,
                _from_native=True,
            )
        before_scene = (
            prev_after_scene
            if idx > 0 and prev_after_scene is not None
            else (
                scene_layout_from_native(before_frame, py_before_layout, scene_depth)
                if py_before_layout is not None
                else None
            )
        )
        prev_after_scene = fused[0] if fused is not None else None
        steps.append(RecipeStep(
            before_dec,
            int(action_ordinal),
            targets,
            None,
            after=after_dec,
            character=character,
            visible_key=int(visible_key),
            _fused=fused,
            _before_scene=before_scene,
        ))
        recorded_logps.append(float(logp))
        if critic_inputs_list is not None:
            critic_inputs_list.append(before_frame.critic(before_rev))
        if critic_credit_list is not None:
            in_combat, battle_before, act_before, floors_before, bosses_before, _hp_fraction_before = credit_meta
            prog_before = NativeMilestones(
                (int(floors_before[0]), int(floors_before[1]), int(floors_before[2])),
                (int(bosses_before[0]), int(bosses_before[1]), int(bosses_before[2])),
            )
            score_before = native_progress_score(prog_before, ascension)
            floor_fracs = act_floor_fractions(prog_before)
            act_idx = min(max(int(act_before), 0), 2)
            critic_credit_list.append(CriticCreditStep(
                score_before,
                bool(in_combat),
                int(battle_before),
                act=act_idx,
                act_floor_fraction=floor_fracs[act_idx],
                decisions_so_far=len(critic_credit_list),
            ))

    if diagnostic:
        return _Attempt(row)

    py_traj = completed.trajectory
    trajectory = BorrowedTrajectory(py_traj, engine, boundaries)
    logps = trajectory.logps(steps)
    if audit and logps != tuple(recorded_logps):
        raise RecipeError("Native trajectory disagrees with sampled behavior")

    victory = completed.victory
    outcome_source = completed.outcome_source
    assert victory is not None and outcome_source is not None
    outcome = ArchiveOutcome("victory" if victory else "defeat", outcome_source)
    floors = completed.floors
    bosses = completed.bosses
    progress = NativeMilestones(
        (int(floors[0]), int(floors[1]), int(floors[2])),
        (int(bosses[0]), int(bosses[1]), int(bosses[2])),
    )
    terminal_hp = completed.terminal_hp_fraction
    episode = RecipeEpisode(
        run_id,
        tuple(steps),
        logps,
        outcome,
        progress,
        ascension,
        policy_id,
        None if critic_inputs_list is None else tuple(critic_inputs_list),
        None if critic_credit_list is None else tuple(critic_credit_list),
        trajectory,
        terminal_hp_fraction=None if terminal_hp is None else float(terminal_hp),
    )
    return _Attempt(row, episode)


class CollectionError(ValueError):
    """Collection inputs or native boundaries cannot satisfy the rollout contract."""


class PolicyResourceError(RuntimeError):
    """The policy cannot continue collection within its resource budget."""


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
        self, output: Path, seeds: Sequence[str], *, vocabulary: RecipeVocabulary, decision_budget: int,
        policy_id: str, choose: RecipeActor,
        policy_seed: int = 0, debug_validation: bool = False,
        on_run_finished: Callable[[int], None] | None = None, target: RunTarget | None = None,
        rollout_concurrency: int | None = None, manage_producers: bool = True,
        critic_inputs: bool | None = None,
    ) -> RecipeEvaluation:
        """Collect in seed order via NativeRollout with retries=0."""
        from .native_round import capture

        if (not seeds or any(not seed.strip() for seed in seeds) or type(decision_budget) is not int or decision_budget <= 0
                or not policy_id.strip() or type(policy_seed) is not int or not 0 <= policy_seed < 2**64
                or rollout_concurrency is not None and (type(rollout_concurrency) is not int or rollout_concurrency <= 0)):
            raise CollectionError("Recipe collection needs seeds, a policy identity, a UInt64 stream and a positive budget")
        await self.load_catalog()
        _collection_output(output)
        started = perf_counter()
        capacity = min(len(seeds), rollout_concurrency or self.concurrency, self.concurrency)
        plans = [
            SinglePlan(
                probe_start(self.options, seed, target=target),
                policy_id,
                (GroupSlot(0, _identifier(), online_policy_seed(policy_seed, 1, index, seed, 0)),),
            )
            for index, seed in enumerate(seeds)
        ]
        collect_critic = self._collect_critic_inputs if critic_inputs is None else critic_inputs
        results, _ = await capture(
            plans, vocabulary, choose, capacity=capacity, timeout=self.options.timeout,
            budget=decision_budget, privileged=collect_critic, audit=debug_validation,
            executor=self._host_executor, on_finished=on_run_finished, retries=0,
            manage_producers=manage_producers,
        )
        rows: list[JSONObject] = []
        ordered: list[EvaluationRun | None] = []
        for index, plan in enumerate(plans):
            slot = plan.slots[0]
            attempt, _ = results[slot.run_id]
            attempt.row.update(lane=(index % capacity) + 1, episode=(index // capacity) + 1)
            rows.append(attempt.row)
            if attempt.run is not None:
                ordered.append(EvaluationRun(
                    attempt.run.run_id, attempt.run.outcome, attempt.run.progress, attempt.run.ascension,
                ))
            else:
                ordered.append(None)
        manifest = _manifest(rows, started, policy_id, vocabulary)
        manifest["seeds"] = list(seeds)
        manifest["lanes"] = [{"lane": 1, "episodes": list(rows)}]
        write_json(output / "summary.json", manifest)
        return RecipeEvaluation(manifest, tuple(ordered))

    async def collect_recipe_round(
        self, outputs_and_plans: Sequence[tuple[Path, GroupPlan]], *, vocabulary: RecipeVocabulary,
        decision_budget: int, policy_id: str, actor: RecipeActor,
        rollout_concurrency: int | None = None, debug_validation: bool = False,
        on_slot_finished: Callable[[int], None] | None = None,
        write_summary: Callable[[Path, JSONObject], None] = write_json,
        opening_priority: Mapping[tuple[str, int], float] | None = None,
    ) -> RecipeRoundResult:
        from .native_round import capture

        if (not outputs_and_plans or type(decision_budget) is not int or decision_budget <= 0
                or rollout_concurrency is not None and (type(rollout_concurrency) is not int or rollout_concurrency <= 0)):
            raise CollectionError("Recipe round needs frozen plans and a positive collection budget")
        catalog = await self.load_catalog()
        if vocabulary.message.vocabulary_id != catalog.vocabulary_id or vocabulary.table_size != catalog.plan.table_size:
            raise CollectionError("Recipe round belongs to a different vocabulary")
        plans = [plan for _, plan in outputs_and_plans]
        slots = [slot for plan in plans for slot in plan.slots]
        run_ids = {slot.run_id for slot in slots}
        if len(run_ids) != len(slots):
            raise CollectionError("Recipe round requires distinct original run identities")
        for output, plan in outputs_and_plans:
            if plan.policy_id != policy_id:
                raise CollectionError("Recipe round does not match the frozen plan")
            _collection_output(output)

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
        results, stats = await capture(
            launch_plans, vocabulary, actor, capacity=min(rollout_concurrency or self.concurrency, self.concurrency, len(slots)),
            timeout=self.options.timeout, budget=decision_budget, privileged=self._collect_critic_inputs, audit=debug_validation,
            executor=self._host_executor, on_finished=on_slot_finished,
        )
        if results.keys() != run_ids:
            raise CollectionError("Native capture did not return the planned runs")
        groups = []
        for output, plan in outputs_and_plans:
            group = _group_result(plan, results, vocabulary)
            write_summary(output / "summary.json", group.manifest)
            groups.append(group)
        return RecipeRoundResult(tuple(groups), stats)


def _group_result(
    plan: GroupPlan, results: dict[str, tuple[_Attempt, str | None]], vocabulary: RecipeVocabulary,
) -> RecipeGroupResult:
    attempts, retry_counts = [], Counter[str]()
    for slot in plan.slots:
        attempt, reason = results[slot.run_id]
        attempts.append(attempt)
        if reason is not None:
            retry_counts[reason] += 1
    reports = tuple(_report(slot, attempt) for slot, attempt in zip(plan.slots, attempts, strict=True))
    scores = qualified_scores(plan, reports)
    valid = sum(report.score is not None for report in reports)
    manifest: JSONObject = {
        "type": "recipe_group_summary", "model": {"policy_id": plan.policy_id},
        "vocabulary_id": vocabulary.message.vocabulary_id,
        "lanes": [attempt.row for attempt in attempts],
        "group": {
            "planned_slots": len(reports), "valid_slots": valid, "missing_slots": len(reports) - valid,
            "group_complete": valid == len(reports), "eligible": scores is not None,
            "retried_slots": retry_counts.total(), "retry_reasons": dict(retry_counts),
            "failures": dict(Counter(report.failure_code for report in reports if report.failure_code is not None)),
            "victories": sum(report.outcome is not None and report.outcome.result == "victory" for report in reports),
            "defeats": sum(report.outcome is not None and report.outcome.result == "defeat" for report in reports),
            "slots": [report.to_json() for report in reports],
        },
    }
    return RecipeGroupResult(manifest, reports, tuple(item.run for item in attempts), scores)


def _report(slot: GroupSlot, result: _Attempt) -> SlotReport:
    row = result.row
    stop = str(row["stop"])
    score = None
    detail = None
    failure_code = None
    run = result.run
    if run is None:
        failure_code = "collection_failure"
        detail = str(row.get("failure") or stop)
    else:
        try:
            score = native_score(run.progress, run.ascension)
            if score is None:
                failure_code = "unknown_score"
        except LiveArchiveError as error:
            failure_code, detail = "invalid_score", str(error)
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
    timings: defaultdict[str, float] = defaultdict(float)
    eligible_runs = eligible_decisions = 0
    cold = failed = reused = 0
    for row in rows:
        cold += row.get("cold_process_ready") is True
        failed += row.get("failure") is not None
        reused += row.get("reuse_started") is True
        raw_counts = row.get("counts")
        if isinstance(raw_counts, dict):
            run_counts = {k: v for k, v in raw_counts.items() if type(v) is int}
            counts.update(run_counts)
            if row.get("stop") == "terminal":
                # A verified terminal settles every substantive action in the confirmed prefix.
                eligible_runs += 1
                eligible_decisions += run_counts["substantive"]
        raw_timings = row.get("timings")
        if isinstance(raw_timings, dict):
            for key, value in raw_timings.items():
                if isinstance(value, (int, float)):
                    timings[key] += value
    return {
        "type": "recipe_collection_summary", "model": {"policy_id": policy_id},
        "vocabulary_id": vocabulary.message.vocabulary_id, "wall_ms": _milliseconds(began),
        "verified_training_eligible_runs": eligible_runs, "verified_training_eligible_decisions": eligible_decisions,
        "cold_processes_ready": cold, "failed_episodes": failed, "reused_starts": reused,
        "counts": dict(counts), "timings": dict(timings),
    }


async def collect_recipe_diagnostic(
    options: EngineOptions, *, output: Path, seeds: Sequence[str], lanes: int, decision_budget: int,
    debug_validation: bool = False,
) -> JSONObject:
    from .native_round import _UniformActor, capture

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
        actor = _UniformActor(batch_width=lanes)
        results, _ = await capture(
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

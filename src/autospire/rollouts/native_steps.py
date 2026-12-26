"""Lazy step adapters and terminal step materialization for completed native rollout slots."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, overload

import numpy as np
from numpy.typing import NDArray

from autospire.critic_inputs import CriticInputs
from autospire.engine.rollout import (
    BorrowedFrame,
    BorrowedTrajectory,
    NativePairs,
    NativeRollout,
    decode_settled,
    scene_layout_from_native,
)
from autospire.json_types import JSONObject
from autospire.recipes import DecisionRecipes, RecipeError
from autospire.representation.recipe_steps import RecipeStep, RecipeTargets
from autospire.representation.scene_layout import SceneLayout
from autospire.rollouts.trajectory import (
    ArchiveOutcome,
    NativeMilestones,
    act_floor_fractions,
    native_progress_score,
)
from autospire.training.critic_credit import CriticCreditStep


@dataclass(frozen=True, slots=True)
class EvaluationRun:
    run_id: str
    outcome: ArchiveOutcome
    progress: NativeMilestones | None
    ascension: int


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


@dataclass(slots=True)
class _Attempt:
    row: JSONObject
    run: RecipeEpisode | None = None
    summary: EvaluationRun | None = None


@dataclass(slots=True)
class _MaterializedSteps:
    steps: list[RecipeStep]
    boundaries: list[DecisionRecipes]
    recorded_logps: list[float]
    critic_inputs: list[CriticInputs | None] | None
    critic_credit: list[CriticCreditStep] | None


def _build_recipe_targets(
    after_frame: BorrowedFrame,
    after_dec: DecisionRecipes,
    before_rev: str,
    after_rev: str,
    *,
    audit: bool,
) -> RecipeTargets:
    proof = after_frame.continuity(before_rev, after_rev)
    pairs = proof.pairs
    removed = proof.removed_rows
    if not audit and isinstance(pairs, NativePairs):
        return RecipeTargets(
            pairs.first, after_dec.entities, pairs.second, removed, _from_native=True,
        )
    return RecipeTargets(
        tuple(i for i, _ in pairs),
        after_dec.entities,
        tuple(j for _, j in pairs),
        removed,
        _from_native=True,
    )


def _decode_recipe_step(
    *,
    before_frame: BorrowedFrame,
    before_dec: DecisionRecipes,
    after_frame: BorrowedFrame,
    after_dec: DecisionRecipes,
    before_rev: str,
    after_rev: str,
    py_before_layout: Any,
    py_settled: Any,
    action_ordinal: int,
    visible_key: int,
    character: str,
    scene_depth: int,
    audit: bool,
    prev_after_scene: SceneLayout | None = None,
) -> tuple[RecipeStep, SceneLayout | None]:
    fused = (
        decode_settled(py_settled, before_frame, after_frame, after_dec.entities, scene_depth)
        if py_settled is not None
        else None
    )
    targets = _build_recipe_targets(after_frame, after_dec, before_rev, after_rev, audit=audit)
    before_scene = (
        prev_after_scene
        if prev_after_scene is not None
        else (
            scene_layout_from_native(before_frame, py_before_layout, scene_depth)
            if py_before_layout is not None
            else None
        )
    )
    next_after_scene = fused[0] if fused is not None else None
    step = RecipeStep(
        before_dec,
        int(action_ordinal),
        targets,
        None,
        after=after_dec,
        character=character,
        visible_key=int(visible_key),
        _fused=fused,
        _before_scene=before_scene,
    )
    return step, next_after_scene


def _build_native_milestones(floors: Sequence[Any], bosses: Sequence[Any]) -> NativeMilestones:
    return NativeMilestones(
        (int(floors[0]), int(floors[1]), int(floors[2])),
        (int(bosses[0]), int(bosses[1]), int(bosses[2])),
    )


def _decode_critic_credit_step(
    credit_meta: Any,
    *,
    ascension: int,
    decisions_so_far: int,
) -> CriticCreditStep:
    in_combat, battle_before, act_before, floors_before, bosses_before, _hp_fraction_before = credit_meta
    prog_before = _build_native_milestones(floors_before, bosses_before)
    score_before = native_progress_score(prog_before, ascension)
    floor_fracs = act_floor_fractions(prog_before)
    act_idx = min(max(int(act_before), 0), 2)
    return CriticCreditStep(
        score_before,
        bool(in_combat),
        int(battle_before),
        act=act_idx,
        act_floor_fraction=floor_fracs[act_idx],
        decisions_so_far=decisions_so_far,
    )


def _materialize_raw_steps(
    raw_steps: Sequence[Any],
    *,
    engine: NativeRollout,
    key_prefix: str,
    character: str,
    ascension: int,
    privileged: bool,
    audit: bool,
    scene_depth: int,
) -> _MaterializedSteps:
    steps: list[RecipeStep] = []
    boundaries: list[DecisionRecipes] = []
    recorded_logps: list[float] = []
    critic_inputs_list: list[CriticInputs | None] | None = [] if privileged else None
    critic_credit_list: list[CriticCreditStep] | None = [] if privileged else None

    prev_after_frame: BorrowedFrame | None = None
    prev_after_dec: DecisionRecipes | None = None
    prev_after_scene: SceneLayout | None = None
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

        step, prev_after_scene = _decode_recipe_step(
            before_frame=before_frame,
            before_dec=before_dec,
            after_frame=after_frame,
            after_dec=after_dec,
            before_rev=before_rev,
            after_rev=after_rev,
            py_before_layout=py_before_layout,
            py_settled=py_settled,
            action_ordinal=action_ordinal,
            visible_key=visible_key,
            character=character,
            scene_depth=scene_depth,
            audit=audit,
            prev_after_scene=prev_after_scene if idx > 0 else None,
        )
        steps.append(step)
        recorded_logps.append(float(logp))
        if critic_inputs_list is not None:
            critic_inputs_list.append(before_frame.critic(before_rev))
        if critic_credit_list is not None:
            critic_credit_list.append(
                _decode_critic_credit_step(
                    credit_meta,
                    ascension=ascension,
                    decisions_so_far=len(critic_credit_list),
                ),
            )
    return _MaterializedSteps(
        steps=steps,
        boundaries=boundaries,
        recorded_logps=recorded_logps,
        critic_inputs=critic_inputs_list,
        critic_credit=critic_credit_list,
    )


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
            step, _ = _decode_recipe_step(
                before_frame=before_frame,
                before_dec=before_dec,
                after_frame=after_frame,
                after_dec=after_dec,
                before_rev=before_rev,
                after_rev=after_rev,
                py_before_layout=py_before_layout,
                py_settled=py_settled,
                action_ordinal=action_ordinal,
                visible_key=visible_key,
                character=self._character,
                scene_depth=self._scene_depth,
                audit=self._audit,
            )
            self._cache[index] = step
            return step

    def release(self) -> None:
        with self._lock:
            self._cache.clear()
            self._completed = None
            self._engine = None


def _evaluation_run(completed: Any, run_id: str, ascension: int) -> EvaluationRun:
    victory = completed.victory
    outcome_source = completed.outcome_source
    assert victory is not None and outcome_source is not None
    return EvaluationRun(
        run_id, ArchiveOutcome("victory" if victory else "defeat", outcome_source),
        _build_native_milestones(completed.floors, completed.bosses), ascension,
    )


def materialize_completed_slot(
    completed: Any,
    *,
    engine: NativeRollout,
    policy_id: str,
    privileged: bool,
    audit: bool,
    diagnostic: bool,
    scene_depth: int,
    summary_only: bool = False,
) -> _Attempt:
    """Read terminal evidence once, decoding a trajectory only for training or audit."""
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

    raw_steps = None if summary_only and not audit else completed.materialize_steps()
    if not substantive or (raw_steps is not None and not raw_steps):
        row["failure"] = "empty_trajectory"
        row["stop"] = "interrupted"
        return _Attempt(row)
    if raw_steps is None:
        return _Attempt(row, summary=_evaluation_run(completed, run_id, ascension))
    if audit and len(raw_steps) != substantive:
        raise RecipeError("Native trajectory disagrees with the number of substantive decisions")

    materialized = _materialize_raw_steps(
        raw_steps,
        engine=engine,
        key_prefix=key_prefix,
        character=character,
        ascension=ascension,
        privileged=privileged,
        audit=audit,
        scene_depth=scene_depth,
    )
    if diagnostic:
        return _Attempt(row)

    py_traj = completed.trajectory
    trajectory = BorrowedTrajectory(py_traj, engine, materialized.boundaries)
    logps = trajectory.logps(materialized.steps)
    if audit and logps != tuple(materialized.recorded_logps):
        raise RecipeError("Native trajectory disagrees with sampled behavior")

    summary = _evaluation_run(completed, run_id, ascension)
    if summary_only:
        return _Attempt(row, summary=summary)
    terminal_hp = completed.terminal_hp_fraction
    episode = RecipeEpisode(
        run_id,
        tuple(materialized.steps),
        logps,
        summary.outcome,
        summary.progress,
        ascension,
        policy_id,
        None if materialized.critic_inputs is None else tuple(materialized.critic_inputs),
        None if materialized.critic_credit is None else tuple(materialized.critic_credit),
        trajectory,
        terminal_hp_fraction=None if terminal_hp is None else float(terminal_hp),
    )
    return _Attempt(row, episode)

"""Terminal step materialization for completed native rollout slots."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from autospire.engine.native_frame import BorrowedFrame, BorrowedTrajectory
from autospire.engine.rollout import NativeRollout
from autospire.json_types import JSONObject
from autospire.recipes import DecisionRecipes, RecipeError
from autospire.representation.critic_inputs import CriticInputs
from autospire.representation.recipe_steps import RecipeStep, decode_settled
from autospire.representation.scene_layout import SceneLayout, scene_layout_from_native
from autospire.rollouts.trajectory import (
    ArchiveOutcome,
    NativeMilestones,
)
from autospire.training.critic_credit import CreditStepArrays, CreditStepInput
from autospire.training.ytree_rloo import ForkStepSpec

type EpisodeKind = Literal["root", "restart", "fork_child"]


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
    critic_credit: CreditStepInput | None = None
    native_trajectory: object | None = field(default=None, repr=False, compare=False)
    terminal_hp_fraction: float | None = None
    fork_steps: tuple[ForkStepSpec, ...] = ()
    episode_kind: EpisodeKind = "root"

    @property
    def victory(self) -> bool:
        return self.outcome.result == "victory"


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
    critic_credit: CreditStepArrays | None


def _decode_recipe_step(
    *,
    before_frame: BorrowedFrame,
    before_dec: DecisionRecipes,
    after_frame: BorrowedFrame,
    after_dec: DecisionRecipes,
    py_before_layout: Any,
    py_settled: Any,
    action_ordinal: int,
    visible_key: int,
    character: str,
    scene_depth: int,
    prev_after_scene: SceneLayout | None = None,
) -> tuple[RecipeStep, SceneLayout | None]:
    fused = (
        decode_settled(py_settled, after_frame, scene_depth)
        if py_settled is not None
        else None
    )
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


def _materialize_raw_steps(
    raw_steps: Sequence[Any],
    *,
    engine: NativeRollout,
    key_prefix: str,
    character: str,
    privileged: bool,
    scene_depth: int,
) -> _MaterializedSteps:
    n = len(raw_steps)
    steps: list[RecipeStep] = []
    boundaries: list[DecisionRecipes] = []
    recorded_logps: list[float] = []
    critic_inputs_list: list[CriticInputs | None] | None = [] if privileged else None
    critic_credit_arrays: CreditStepArrays | None = None
    if privileged:
        in_combat_arr = np.empty(n, dtype=np.bool_)
        battle_arr = np.empty(n, dtype=np.int32)
        floor_delta_arr = np.empty(n, dtype=np.int32)
        act1_boss_delta_arr = np.empty(n, dtype=np.int32)
        act2_boss_delta_arr = np.empty(n, dtype=np.int32)
        act3_first_boss_delta_arr = np.empty(n, dtype=np.int32)
        floors_so_far_arr = np.empty(n, dtype=np.int32)
        hp_fraction_arr = np.empty(n, dtype=np.float32)
        critic_credit_arrays = CreditStepArrays(
            in_combat=in_combat_arr,
            battle=battle_arr,
            floor_delta=floor_delta_arr,
            act1_boss_delta=act1_boss_delta_arr,
            act2_boss_delta=act2_boss_delta_arr,
            act3_first_boss_delta=act3_first_boss_delta_arr,
            floors_so_far=floors_so_far_arr,
            hp_fraction=hp_fraction_arr,
        )

    prev_after_frame: BorrowedFrame | None = None
    prev_after_dec: DecisionRecipes | None = None
    prev_after_scene: SceneLayout | None = None
    cum_floors = 0
    for idx, (
        py_before, py_after, py_before_layout,
        py_settled, action_ordinal, logp, visible_key, credit_meta,
    ) in enumerate(raw_steps):
        before_rev = f"{key_prefix}{idx}"
        after_rev = f"{key_prefix}{idx + 1}"
        if idx == 0 or prev_after_frame is None or prev_after_dec is None:
            before_frame = BorrowedFrame(py_before, engine, ext=engine._ext)
            before_dec = before_frame.decision(before_rev)
            boundaries.append(before_dec)
        else:
            before_frame = prev_after_frame
            before_dec = prev_after_dec
        after_frame = BorrowedFrame(py_after, engine, ext=engine._ext)
        after_dec = after_frame.decision(after_rev)
        boundaries.append(after_dec)
        prev_after_frame, prev_after_dec = after_frame, after_dec

        step, prev_after_scene = _decode_recipe_step(
            before_frame=before_frame,
            before_dec=before_dec,
            after_frame=after_frame,
            after_dec=after_dec,
            py_before_layout=py_before_layout,
            py_settled=py_settled,
            action_ordinal=action_ordinal,
            visible_key=visible_key,
            character=character,
            scene_depth=scene_depth,
            prev_after_scene=prev_after_scene if idx > 0 else None,
        )
        steps.append(step)
        recorded_logps.append(float(logp))
        if critic_inputs_list is not None:
            critic_inputs_list.append(before_frame.critic(before_rev))
        if critic_credit_arrays is not None:
            in_combat, battle = credit_meta
            b_raw, a_raw = before_frame._raw, after_frame._raw
            # Rust Settlement clears Progress each step, so PyFrame.floors/bosses are per-step deltas.
            floor_delta = max(0, sum(int(x) for x in a_raw.floors))
            act1_boss_delta = max(0, int(a_raw.bosses[0]))
            act2_boss_delta = max(0, int(a_raw.bosses[1]))
            # Terminal victory frames short-circuit with sentinel -1.0; fall back to before-step HP.
            raw_hp = float(a_raw.player_hp_fraction)
            if raw_hp < 0.0:
                raw_hp = float(b_raw.player_hp_fraction)
            hp_frac = max(0.0, min(1.0, raw_hp)) if raw_hp >= 0.0 else 0.0
            in_combat_arr[idx] = bool(in_combat)
            battle_arr[idx] = int(battle)
            floor_delta_arr[idx] = floor_delta
            act1_boss_delta_arr[idx] = act1_boss_delta
            act2_boss_delta_arr[idx] = act2_boss_delta
            act3_first_boss_delta_arr[idx] = int(
                bool(a_raw.cleared_act3_first_boss) and not bool(b_raw.cleared_act3_first_boss),
            )
            floors_so_far_arr[idx] = cum_floors
            hp_fraction_arr[idx] = hp_frac
            cum_floors += floor_delta
    return _MaterializedSteps(
        steps=steps,
        boundaries=boundaries,
        recorded_logps=recorded_logps,
        critic_inputs=critic_inputs_list,
        critic_credit=critic_credit_arrays,
    )


def _evaluation_run(completed: Any, run_id: str, ascension: int) -> EvaluationRun:
    victory = completed.victory
    outcome_source = completed.outcome_source
    assert victory is not None and outcome_source is not None
    cleared_act3_first_boss = bool(completed.cleared_act3_first_boss)
    return EvaluationRun(
        run_id,
        ArchiveOutcome(
            "victory" if victory else "defeat",
            outcome_source,
            cleared_act3_first_boss=cleared_act3_first_boss,
        ),
        _build_native_milestones(completed.floors, completed.bosses),
        ascension,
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
        privileged=privileged,
        scene_depth=scene_depth,
    )
    py_traj = completed.trajectory
    trajectory = BorrowedTrajectory(py_traj, engine, materialized.boundaries)
    recorded_logps = tuple(materialized.recorded_logps)
    if audit:
        logps = trajectory.logps(materialized.steps)
        if logps != recorded_logps:
            raise RecipeError("Native trajectory disagrees with sampled behavior")
    else:
        logps = recorded_logps
    if diagnostic:
        return _Attempt(row)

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
        materialized.critic_credit,
        trajectory,
        terminal_hp_fraction=None if terminal_hp is None else float(terminal_hp),
    )
    return _Attempt(row, episode)

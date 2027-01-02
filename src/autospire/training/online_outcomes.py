"""Aggregate verified terminal outcomes and track committed policy versions."""

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import pstdev
from typing import TYPE_CHECKING

from autospire.config import RewardConfig, TrainingConfig, normalize_character_name
from autospire.engine import EffectiveStart, RunTarget
from autospire.json_types import JSONObject
from autospire.representation.recipe_steps import RecipeStep
from autospire.rollouts.qualification import GroupPlan
from autospire.rollouts.recipe_collection import RecipeGroupResult
from autospire.rollouts.trajectory import native_progress_score
from autospire.training._support import Emit, FloorStats, PolicyVersion
from autospire.training.critic_credit import ensure_credit_step_arrays, step_milestone_rewards_numpy
from autospire.training.publication import TrainingState
from autospire.training.rloo import RLOOMetrics, RLOOOptions, Rollout

if TYPE_CHECKING:
    import torch

_DEFAULT_REWARDS = RewardConfig()


def _update_opening_length_ema(
    opening_length_ema: dict[tuple[str, int], float],
    groups: Sequence[RecipeGroupResult],
    round_plans: Sequence[GroupPlan],
    decision_budget: int,
) -> None:
    by_opening: dict[tuple[str, int], list[int]] = {}
    for group, plan in zip(groups, round_plans, strict=True):
        if plan.is_restart:
            continue
        key = (plan.start.character, plan.start.ascension)
        for report in group.reports:
            if report.stop == "budget":
                by_opening.setdefault(key, []).append(decision_budget)
            elif report.policy_decisions is not None:
                by_opening.setdefault(key, []).append(report.policy_decisions)
    for key, counts in by_opening.items():
        mean_dec = sum(counts) / len(counts)
        prev = opening_length_ema.get(key)
        opening_length_ema[key] = mean_dec if prev is None else 0.8 * prev + 0.2 * mean_dec


@dataclass(slots=True)
class _OpeningOutcomes:
    planned_runs: int = 0
    valid_runs: int = 0
    wins: int = 0
    act1_boss_wins: int = 0
    act2_boss_wins: int = 0
    floors: FloorStats = field(default_factory=FloorStats)


@dataclass(slots=True)
class _GroupOutcome:
    """Per-group results for reporting."""

    start: EffectiveStart
    planned_runs: int
    eligible: bool
    scores: list[float]
    native_progress: list[float]
    wins: int
    act1_boss_wins: int
    floors: FloorStats
    act2_boss_wins: int = 0
    is_restart: bool = False


def _round_options(round_index: int, options: RLOOOptions) -> RLOOOptions:
    if round_index <= options.critic_warmup_rounds:
        return replace(options, policy_update_enabled=False)
    return options


def _round_objectives(
    collections: Sequence[RecipeGroupResult], plans: Sequence[GroupPlan], *, evidence: Path,
    round_index: int, emit: Emit,
    rewards: RewardConfig = _DEFAULT_REWARDS,
    gamma: float = 1.0,
    emit_groups: bool = False,
) -> tuple[list[list[Rollout[RecipeStep]]], list[str], JSONObject]:
    groups: list[list[Rollout[RecipeStep]]] = []
    sources: list[str] = []
    outcomes: list[_GroupOutcome] = []
    for plan, collection in zip(plans, collections, strict=True):
        group = _group_objectives(
            plan, collection, outcomes, sources,
            rewards=rewards, gamma=gamma, round_index=round_index,
        )
        if collection.scores is not None:
            groups.append(group)
    summary = _round_summary(
        outcomes, evidence=evidence, round_index=round_index, emit=emit,
        emit_groups=emit_groups,
    )
    summary.update({
        "progress_scale": rewards.progress_scale,
        "macro_progress_scale": rewards.effective_macro_progress_scale,
        "terminal_runs": sum(
            report.stop == "terminal"
            for plan, group in zip(plans, collections, strict=True)
            if not plan.is_restart
            for report in group.reports
        ),
        "budget_exhausted": sum(
            report.stop == "budget"
            for plan, group in zip(plans, collections, strict=True)
            if not plan.is_restart
            for report in group.reports
        ),
        "restart_terminal_runs": sum(
            report.stop == "terminal"
            for plan, group in zip(plans, collections, strict=True)
            if plan.is_restart
            for report in group.reports
        ),
    })
    return groups, sources, summary


def _group_objectives(
    plan: GroupPlan, collection: RecipeGroupResult, outcomes: list[_GroupOutcome],
    sources: list[str], *, rewards: RewardConfig = _DEFAULT_REWARDS, gamma: float = 1.0,
    round_index: int | None = None,
) -> list[Rollout[RecipeStep]]:
    scores: list[float] = []
    native_progress_scores: list[float] = []
    group_floors = FloorStats()
    group_wins = group_act1_boss_wins = group_act2_boss_wins = 0
    group: list[Rollout[RecipeStep]] = []
    eligible = collection.scores is not None
    ascension = plan.start.ascension
    for report, episode in zip(collection.reports, collection.episodes, strict=True):
        if not report.qualified:
            continue
        assert episode is not None
        if getattr(episode, "episode_kind", "root") == "fork_child":
            raise ValueError(
                f"fork_child episode {episode.run_id!r} must never enter training objectives or win-rate stats",
            )
        victory = episode.outcome.victory_score
        step_rewards = None
        macro_step_rewards = None
        credit_arrays = None
        if episode.critic_credit is not None:
            credit_arrays = ensure_credit_step_arrays(episode.critic_credit)
            step_rewards = step_milestone_rewards_numpy(
                credit_arrays, victory=bool(victory), ascension=ascension,
                config=rewards, gamma=gamma,
            )
            if rewards.macro_progress_scale is not None and rewards.macro_progress_scale != rewards.progress_scale:
                macro_step_rewards = step_milestone_rewards_numpy(
                    credit_arrays, victory=bool(victory), ascension=ascension,
                    config=rewards, gamma=gamma,
                    progress_scale_override=rewards.macro_progress_scale,
                )
            total_return = float(step_rewards.sum())
        else:
            total_return = float(victory) * rewards.victory_reward
        scores.append(total_return)
        group_wins += victory
        final_floors = sum(episode.progress.floors_by_act) if episode.progress is not None else None
        if episode.progress is not None:
            native_progress_scores.append(native_progress_score(episode.progress, ascension))
            group_act1_boss_wins += int(episode.progress.bosses_by_act[0] > 0)
            group_act2_boss_wins += int(episode.progress.bosses_by_act[1] > 0)
            group_floors.add(sum(episode.progress.floors_by_act))
        if eligible:
            group.append(Rollout(
                episode.steps, float(victory), episode.behavior_logps,
                critic_inputs=episode.critic_inputs, critic_credit=credit_arrays,
                step_rewards=step_rewards,
                macro_step_rewards=macro_step_rewards,
                final_floors=final_floors,
                character=plan.start.character,
                ascension=ascension,
                run_id=episode.run_id,
                is_restart=plan.is_restart,
                fork_steps=getattr(episode, "fork_steps", ()),
            ))
            sources.append(episode.run_id)
    outcomes.append(_GroupOutcome(
        plan.start, len(collection.reports), eligible, scores, native_progress_scores,
        group_wins, group_act1_boss_wins, group_floors,
        act2_boss_wins=group_act2_boss_wins, is_restart=plan.is_restart,
    ))
    return group


def _round_summary(
    outcomes: Sequence[_GroupOutcome], *, evidence: Path, round_index: int, emit: Emit,
    emit_groups: bool = False,
) -> JSONObject:
    eligible_sizes: list[int] = []
    all_scores: list[float] = []
    all_native_progress: list[float] = []
    eligible_sds: list[float] = []
    floors = FloorStats()
    by_opening: defaultdict[tuple[str, int], _OpeningOutcomes] = defaultdict(_OpeningOutcomes)
    planned_runs = wins = act1_boss_wins = act2_boss_wins = 0
    restart_runs = restart_wins = 0
    for index, result in enumerate(outcomes, 1):
        start, eligible = result.start, result.eligible
        scores, native_scores, group_floors = result.scores, result.native_progress, result.floors
        group_wins, group_act1_boss_wins, group_act2_boss_wins = (
            result.wins, result.act1_boss_wins, result.act2_boss_wins,
        )
        group_sd = pstdev(scores) if len(scores) > 1 else None
        if result.is_restart:
            restart_runs += len(scores)
            restart_wins += group_wins
        else:
            opening = by_opening[start.character, start.ascension]
            planned_runs += result.planned_runs
            wins += group_wins
            act1_boss_wins += group_act1_boss_wins
            act2_boss_wins += group_act2_boss_wins
            opening.planned_runs += result.planned_runs
            opening.valid_runs += len(scores)
            opening.wins += group_wins
            opening.act1_boss_wins += group_act1_boss_wins
            opening.act2_boss_wins += group_act2_boss_wins
            floors.merge(group_floors)
            opening.floors.merge(group_floors)
            all_scores.extend(scores)
            all_native_progress.extend(native_scores)
        if emit_groups:
            group_mean_return = sum(scores) / len(scores) if scores else None
            group_mean_native_progress = sum(native_scores) / len(native_scores) if native_scores else None
            emit({
                "type": "rloo_group", "round": round_index, "group": index, "eligible": eligible,
                "is_restart": result.is_restart,
                "path": str(evidence), "game_seed": start.seed,
                "character": start.character, "ascension": start.ascension,
                "planned_runs": result.planned_runs, "valid_runs": len(scores), "wins": group_wins,
                "act1_boss_wins": group_act1_boss_wins, "act2_boss_wins": group_act2_boss_wins,
                "mean_native_progress": group_mean_native_progress,
                "mean_return": group_mean_return,
                "score_sd": group_sd, **group_floors.to_json(),
            })
        if eligible:
            eligible_sizes.append(len(scores))
            if group_sd is not None:
                eligible_sds.append(group_sd)
    round_mean_return = sum(all_scores) / len(all_scores) if all_scores else None
    round_mean_native_progress = (
        sum(all_native_progress) / len(all_native_progress) if all_native_progress else None
    )
    summary: JSONObject = {
        "planned_runs": planned_runs, "valid_runs": len(all_scores), "wins": wins,
        "act1_boss_wins": act1_boss_wins, "act2_boss_wins": act2_boss_wins,
        "restart_runs": restart_runs,
        "restart_wins": restart_wins,
        "restart_win_rate": (restart_wins / restart_runs) if restart_runs > 0 else None,
        **floors.to_json(),
        "by_opening": [
            {"character": character, "ascension": ascension, "planned_runs": opening.planned_runs,
             "valid_runs": opening.valid_runs, "wins": opening.wins, "act1_boss_wins": opening.act1_boss_wins,
             "act2_boss_wins": opening.act2_boss_wins,
             **opening.floors.to_json()}
            for (character, ascension), opening in by_opening.items()
        ],
        "mean_native_progress": round_mean_native_progress,
        "mean_return": round_mean_return,
        "eligible_groups": len(eligible_sizes), "min_valid_group_size": min(eligible_sizes, default=None),
        "mean_within_group_score_sd": sum(eligible_sds) / len(eligible_sds) if eligible_sds else None,
    }
    return summary


def _evaluation_due(configuration: TrainingConfig, completed_rounds: int) -> bool:
    settings = configuration.evaluation
    if settings is None:
        return False
    if completed_rounds == 0:
        return configuration.curriculum is not None
    return completed_rounds % settings.every_rounds == 0


def _canonical_openings(targets: Sequence[RunTarget]) -> tuple[tuple[str, int], ...]:
    return tuple((target.character, 0 if target.ascension is None else target.ascension) for target in targets)


def _normalized_openings(openings: Sequence[tuple[str, int]]) -> tuple[tuple[str, int], ...]:
    return tuple((normalize_character_name(character), ascension) for character, ascension in openings)


def _evaluation_already_completed(state: TrainingState, targets: Sequence[RunTarget]) -> bool:
    return (
        state.version.completed_rounds == state.evaluated_round
        and state.evaluated_openings is not None
        # Promotion changes the next targets. Its completed panel belongs to the previous levels.
        and (state.curriculum is not None or (
            _normalized_openings(state.evaluated_openings) == _normalized_openings(_canonical_openings(targets))
        ))
    )


def _evaluated_state(state: TrainingState, targets: Sequence[RunTarget]) -> TrainingState:
    return replace(
        state,
        evaluated_round=state.version.completed_rounds,
        evaluation_receipts=None,
        evaluated_openings=_canonical_openings(targets),
    )


def _committed_state(
    state: TrainingState,
    *,
    round_index: int,
    metrics: RLOOMetrics,
    policy_id: Callable[[int], str],
    ready: torch.cuda.Event | None,
) -> TrainingState:
    current = state.version
    updates = current.optimizer_updates + metrics.optimizer_steps_performed
    return replace(
        state,
        version=PolicyVersion(round_index, updates, policy_id(updates) if metrics.did_update else current.policy_id),
        curriculum=(
            state.curriculum.observe(metrics.curriculum_observations)
            if state.curriculum is not None else None
        ),
        ready=ready,
        evaluation_receipts=None,
    )

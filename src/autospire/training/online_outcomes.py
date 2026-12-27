"""Round outcome aggregation, curriculum updates, and adaptive objective schedules."""

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import pstdev
from typing import TYPE_CHECKING

from autospire.config import ModelConfig, TrainingConfig, normalize_character_name
from autospire.engine import EffectiveStart, RunTarget
from autospire.json_types import JSONObject
from autospire.representation.recipe_steps import RecipeStep
from autospire.rollouts.qualification import GroupPlan
from autospire.rollouts.recipe_collection import RecipeGroupResult
from autospire.rollouts.trajectory import act_floor_fractions, native_progress_score
from autospire.training._support import Emit, FloorStats, PolicyVersion
from autospire.training.adaptive_entropy import AdaptiveEntropyState
from autospire.training.adaptive_schedules import (
    AdaptiveScheduleState,
    EpisodeStepScaleObservation,
    observe_episode_step_scales,
)
from autospire.training.checkpoint import CheckpointMetadata, validate_evaluation_counts
from autospire.training.critic_credit import (
    PROGRESS_BUCKET_LABELS,
    ActClearRates,
    milestone_value_weights,
    terminal_return,
)
from autospire.training.curriculum import CurriculumObservation, CurriculumState
from autospire.training.publication import TrainingState
from autospire.training.rloo import RLOOMetrics, RLOOOptions, Rollout

if TYPE_CHECKING:
    import torch


def validate_character_experts(model_config: ModelConfig, characters: Sequence[str]) -> None:
    if model_config.character_experts is None:
        return
    expert_characters = {normalize_character_name(name) for name in model_config.character_experts.characters}
    missing_characters = [
        name for name in characters
        if normalize_character_name(name) not in expert_characters
    ]
    if missing_characters:
        raise ValueError(
            f"model.characterExperts.characters is missing rollout characters: {', '.join(missing_characters)}"
        )


def _validate_character_experts(model_config: ModelConfig, configuration: TrainingConfig) -> None:
    validate_character_experts(model_config, configuration.rollout_characters)


def _update_opening_length_ema(
    opening_length_ema: dict[tuple[str, int], float],
    groups: Sequence[RecipeGroupResult],
    round_plans: Sequence[GroupPlan],
    decision_budget: int,
) -> None:
    by_opening: dict[tuple[str, int], list[int]] = {}
    for group, plan in zip(groups, round_plans, strict=True):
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
    """Per-group results for reporting and curriculum updates."""

    start: EffectiveStart
    planned_runs: int
    eligible: bool
    scores: list[float]
    native_progress: list[float]
    wins: int
    act1_boss_wins: int
    floors: FloorStats
    mean_decisions: float | None = None
    act2_boss_wins: int = 0


def _extract_progress_betas(
    credit_diagnostics: JSONObject,
) -> tuple[float | None, float | None, float | None, float | None] | None:
    by_progress = credit_diagnostics.get("by_progress")
    if not isinstance(by_progress, dict):
        return None
    vals: list[float | None] = []
    for label in PROGRESS_BUCKET_LABELS:
        bucket = by_progress.get(label)
        beta = bucket.get("optimal_beta") if isinstance(bucket, dict) else None
        vals.append(float(beta) if isinstance(beta, (int, float)) and not isinstance(beta, bool) else None)
    return (vals[0], vals[1], vals[2], vals[3])


def _round_options(
    round_index: int,
    options: RLOOOptions,
    adaptive_entropy: AdaptiveEntropyState | None,
    adaptive_schedules: AdaptiveScheduleState | None = None,
) -> RLOOOptions:
    schedules = adaptive_schedules if adaptive_schedules is not None else AdaptiveScheduleState.initial()
    eff_diff_cap = schedules.effective_difference_grad_cap(
        round_index,
        base_cap=options.difference_grad_cap,
        min_cold_start_rounds=options.difference_min_cold_start_rounds,
        anneal_rounds=options.difference_anneal_rounds,
    )
    eff_critic_lambda = (
        schedules.effective_critic_lambda(options.critic_lambda)
        if options.critic_lambda is not None
        else None
    )
    progress_betas = schedules.progress_betas()
    combat_ent = adaptive_entropy.combat_alpha if adaptive_entropy is not None else options.combat_entropy_weight
    between_ent = (
        adaptive_entropy.between_combat_alpha
        if adaptive_entropy is not None
        else options.between_combat_entropy_weight
    )
    if (
        eff_diff_cap == options.difference_grad_cap
        and eff_critic_lambda == options.critic_lambda
        and progress_betas == options.progress_betas
        and combat_ent == options.combat_entropy_weight
        and between_ent == options.between_combat_entropy_weight
    ):
        return options
    return replace(
        options,
        difference_grad_cap=eff_diff_cap,
        critic_lambda=eff_critic_lambda,
        progress_betas=progress_betas,
        combat_entropy_weight=combat_ent,
        between_combat_entropy_weight=between_ent,
    )


def _round_objectives(
    collections: Sequence[RecipeGroupResult], plans: Sequence[GroupPlan], *, evidence: Path,
    round_index: int, emit: Emit, track_curriculum: bool,
    decision_budget: int = 1500,
    act_clear_rates: ActClearRates | None = None,
    floor_anneal_threshold: float = 0.45,
    efficiency_penalty: float = 0.0,
    pure_victory: bool = False,
    adaptive_schedules: AdaptiveScheduleState | None = None,
    explicit_critic_lambda: float | None = None,
    explicit_combat_lambda: float | None = None,
) -> tuple[
    list[list[Rollout[RecipeStep]]],
    list[Sequence[RecipeStep]],
    list[str],
    JSONObject,
    list[CurriculumObservation],
    list[tuple[str, int, bool, bool, bool]],
]:
    groups: list[list[Rollout[RecipeStep]]] = []
    auxiliary: list[Sequence[RecipeStep]] = []
    sources: list[str] = []
    outcomes: list[_GroupOutcome] = []
    act_clear_obs: list[tuple[str, int, bool, bool, bool]] = []
    for plan, collection in zip(plans, collections, strict=True):
        group = _group_objectives(
            plan, collection, outcomes, auxiliary, sources,
            act_clear_obs=act_clear_obs,
            decision_budget=decision_budget,
            act_clear_rates=act_clear_rates,
            floor_anneal_threshold=floor_anneal_threshold,
            efficiency_penalty=efficiency_penalty,
            pure_victory=pure_victory,
            adaptive_schedules=adaptive_schedules,
            explicit_critic_lambda=explicit_critic_lambda,
            explicit_combat_lambda=explicit_combat_lambda,
        )
        if collection.scores is not None:
            groups.append(group)
    summary, observations = _round_summary(
        outcomes, evidence=evidence, round_index=round_index, emit=emit, track_curriculum=track_curriculum,
    )
    summary.update({
        "terminal_runs": sum(report.stop == "terminal" for group in collections for report in group.reports),
        "budget_exhausted": sum(report.stop == "budget" for group in collections for report in group.reports),
    })
    return groups, auxiliary, sources, summary, observations, act_clear_obs


def _group_objectives(
    plan: GroupPlan, collection: RecipeGroupResult, outcomes: list[_GroupOutcome],
    auxiliary: list[Sequence[RecipeStep]], sources: list[str] | None = None,
    *,
    act_clear_obs: list[tuple[str, int, bool, bool, bool]] | None = None,
    decision_budget: int = 1500,
    act_clear_rates: ActClearRates | None = None,
    floor_anneal_threshold: float = 0.45,
    efficiency_penalty: float = 0.0,
    pure_victory: bool = False,
    adaptive_schedules: AdaptiveScheduleState | None = None,
    explicit_critic_lambda: float | None = None,
    explicit_combat_lambda: float | None = None,
) -> list[Rollout[RecipeStep]]:
    del act_clear_rates, floor_anneal_threshold
    scores: list[float] = []
    native_progress_scores: list[float] = []
    group_floors = FloorStats()
    group_wins = group_act1_boss_wins = group_act2_boss_wins = group_decisions = 0
    group: list[Rollout[RecipeStep]] = []
    eligible = collection.scores is not None
    ascension = plan.start.ascension
    dual_boss = ascension >= 10
    value_weights = milestone_value_weights(pure_victory=pure_victory, dual_boss=dual_boss)
    if adaptive_schedules is not None:
        ep_critic_lambda: float | None = adaptive_schedules.effective_critic_lambda_for(
            plan.start.character, ascension, explicit=explicit_critic_lambda,
        )
        ep_combat_lambda: float | None = adaptive_schedules.effective_combat_lambda_for(
            plan.start.character, ascension, explicit=explicit_combat_lambda,
        )
    else:
        ep_critic_lambda = explicit_critic_lambda
        ep_combat_lambda = explicit_combat_lambda
    for report, episode in zip(collection.reports, collection.episodes, strict=True):
        if report.failure_code is not None or report.score is None:
            if episode is not None:
                auxiliary.append(episode.steps)
            continue
        assert episode is not None and episode.progress is not None
        victory = bool(episode.outcome.victory_score)
        raw_act3_first = getattr(episode.outcome, "cleared_act3_first_boss", None)
        if raw_act3_first is None:
            cleared_act3_first_boss = (
                bool(episode.progress.bosses_by_act[2] >= 1 or victory)
                if dual_boss
                else victory
            )
        else:
            cleared_act3_first_boss = bool(raw_act3_first)
        boss_cleared = (
            episode.progress.bosses_by_act[0] > 0,
            episode.progress.bosses_by_act[1] > 0,
            cleared_act3_first_boss,
            victory,
        )
        final_floors = act_floor_fractions(episode.progress, victory=victory)
        reward = terminal_return(
            boss_cleared, final_floors, len(episode.steps), decision_budget, value_weights,
            efficiency_penalty=efficiency_penalty,
        )
        native_progress = native_progress_score(episode.progress, ascension)
        if act_clear_obs is not None:
            act_clear_obs.append((
                plan.start.character, ascension, boss_cleared[0], boss_cleared[1], victory,
            ))
        scores.append(reward)
        native_progress_scores.append(native_progress)
        group_wins += int(victory)
        group_act1_boss_wins += int(boss_cleared[0])
        group_act2_boss_wins += int(boss_cleared[1])
        group_floors.add(sum(episode.progress.floors_by_act))
        group_decisions += len(episode.steps)
        if eligible:
            group.append(Rollout(
                episode.steps, reward, episode.behavior_logps,
                critic_inputs=episode.critic_inputs, critic_credit=episode.critic_credit,
                boss_cleared=boss_cleared,
                value_weights=value_weights,
                character=plan.start.character,
                ascension=ascension,
                critic_lambda=ep_critic_lambda,
                combat_lambda=ep_combat_lambda,
            ))
            if sources is not None:
                sources.append(episode.run_id)
        else:
            auxiliary.append(episode.steps)
    mean_dec = group_decisions / len(scores) if scores else None
    outcomes.append(_GroupOutcome(
        plan.start, len(collection.reports), eligible, scores, native_progress_scores,
        group_wins, group_act1_boss_wins, group_floors, mean_dec, act2_boss_wins=group_act2_boss_wins,
    ))
    return group


def extract_round_step_scales(
    groups: Sequence[Sequence[Rollout[RecipeStep]]],
) -> list[EpisodeStepScaleObservation]:
    """Extract causal per-episode macro and battle step scales from committed rollouts."""
    observations: list[EpisodeStepScaleObservation] = []
    for group in groups:
        for run in group:
            if run.character is None or run.ascension is None or not run.critic_credit:
                continue
            observations.append(
                observe_episode_step_scales(
                    run.character,
                    run.ascension,
                    run.critic_credit,
                    boss_cleared=run.boss_cleared,
                )
            )
    return observations


def _round_summary(
    outcomes: Sequence[_GroupOutcome], *, evidence: Path, round_index: int, emit: Emit, track_curriculum: bool,
) -> tuple[JSONObject, list[CurriculumObservation]]:
    eligible_sizes: list[int] = []
    all_scores: list[float] = []
    all_native_progress: list[float] = []
    eligible_sds: list[float] = []
    observations: list[CurriculumObservation] = []
    floors = FloorStats()
    by_opening: defaultdict[tuple[str, int], _OpeningOutcomes] = defaultdict(_OpeningOutcomes)
    planned_runs = wins = act1_boss_wins = act2_boss_wins = 0
    for index, result in enumerate(outcomes, 1):
        start, eligible = result.start, result.eligible
        scores, native_scores, group_floors = result.scores, result.native_progress, result.floors
        group_wins, group_act1_boss_wins, group_act2_boss_wins = (
            result.wins, result.act1_boss_wins, result.act2_boss_wins,
        )
        opening = by_opening[start.character, start.ascension]
        group_sd = pstdev(scores) if len(scores) > 1 else None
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
        group_mean_return = sum(scores) / len(scores) if scores else None
        group_mean_native_progress = sum(native_scores) / len(native_scores) if native_scores else None
        emit({
            "type": "rloo_group", "round": round_index, "group": index, "eligible": eligible,
            "path": str(evidence), "game_seed": start.seed,
            "character": start.character, "ascension": start.ascension,
            "planned_runs": result.planned_runs, "valid_runs": len(scores), "wins": group_wins,
            "act1_boss_wins": group_act1_boss_wins, "act2_boss_wins": group_act2_boss_wins,
            "mean_native_progress": group_mean_native_progress,
            "mean_return": group_mean_return,
            "mean_progress": group_mean_return,
            "score_sd": group_sd, **group_floors.to_json(),
        })
        if eligible:
            assert group_sd is not None
            eligible_sizes.append(len(scores))
            eligible_sds.append(group_sd)
        if track_curriculum:
            observations.append(CurriculumObservation(
                RunTarget(start.character, start.ascension), group_wins, len(scores), result.mean_decisions,
            ))
    round_mean_return = sum(all_scores) / len(all_scores) if all_scores else None
    round_mean_native_progress = (
        sum(all_native_progress) / len(all_native_progress) if all_native_progress else None
    )
    summary: JSONObject = {
        "planned_runs": planned_runs, "valid_runs": len(all_scores), "wins": wins,
        "act1_boss_wins": act1_boss_wins, "act2_boss_wins": act2_boss_wins,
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
        "mean_progress": round_mean_return,
        "eligible_groups": len(eligible_sizes), "min_valid_group_size": min(eligible_sizes, default=None),
        "mean_within_group_score_sd": sum(eligible_sds) / len(eligible_sds) if eligible_sds else None,
    }
    return summary, observations


def _resume_curriculum(metadata: CheckpointMetadata, configuration: TrainingConfig) -> CurriculumState:
    state = metadata.curriculum_state
    if configuration.curriculum is None and state is None:
        return CurriculumState.initial(configuration)
    if state is None:
        raise ValueError(f"Checkpoint is missing curriculum sampling state: {metadata.directory}")
    return CurriculumState.from_json(configuration, state)


def _evaluation_due(configuration: TrainingConfig, completed_rounds: int) -> bool:
    settings = configuration.evaluation
    return settings is not None and completed_rounds > 0 and completed_rounds % settings.every_rounds == 0


def _evaluated_state(
    state: TrainingState, reports: Sequence[JSONObject], emit: Emit, curriculum_enabled: bool,
) -> tuple[TrainingState, bool]:
    completed = state.version.completed_rounds
    if not curriculum_enabled:
        for report in reports:
            validate_evaluation_counts(report)
        return replace(state, evaluated_round=completed, evaluation_receipts=None), False

    targets = state.curriculum.evaluation_targets()
    results = {
        target.character: validate_evaluation_counts(
            report, expected_attempts=state.curriculum._evaluation_size,
        )
        for target, report in zip(targets, reports, strict=True)
    }
    curriculum, blocked = state.curriculum.advance_with_report(results)
    for item in blocked:
        emit({
            "type": "rloo_curriculum_promotion_blocked",
            "round": completed,
            "character": item.character,
            "policy_id": state.version.policy_id,
            "ascension": item.ascension,
            "wins": item.wins,
            "verified": item.verified,
            "attempts": item.attempts,
        })
    promoted = False
    for before, after in zip(targets, curriculum.evaluation_targets(), strict=True):
        if before.ascension != after.ascension:
            promoted = True
            wins, _, attempts = results[before.character]
            emit({
                "type": "rloo_curriculum_promoted", "round": completed, "character": before.character,
                "policy_id": state.version.policy_id,
                "previous_ascension": before.ascension, "ascension": after.ascension,
                "wins": wins, "attempts": attempts,
            })
    return replace(
        state, curriculum=curriculum, evaluated_round=completed, evaluation_receipts=None,
    ), promoted


def _committed_state(
    state: TrainingState,
    *,
    round_index: int,
    metrics: RLOOMetrics,
    options: RLOOOptions,
    curriculum_observations: Sequence[CurriculumObservation],
    act_clear_observations: Sequence[tuple[str, int, bool, bool, bool]],
    policy_id: Callable[[int], str],
    ready: torch.cuda.Event | None,
    step_scale_observations: Sequence[EpisodeStepScaleObservation] | None = None,
) -> TrainingState:
    current = state.version
    step_delta = metrics.optimizer_steps_performed if metrics.optimizer_steps_performed else int(metrics.did_update)
    updates = current.optimizer_updates + step_delta
    next_clear_rates = state.act_clear_rates or ActClearRates.initial()
    for char, asc, a1, a2, vic in act_clear_observations:
        next_clear_rates = next_clear_rates.observe(char, asc, cleared_act1=a1, cleared_act2=a2, victory=vic)
    next_adaptive_entropy = (
        state.adaptive_entropy.update(
            combat_normalized_entropy=metrics.combat_normalized_entropy,
            between_combat_normalized_entropy=metrics.between_combat_normalized_entropy,
        )
        if state.adaptive_entropy is not None
        else None
    )
    next_adaptive_schedules = state.adaptive_schedules.update(
        round_index,
        diff_grad_cos=metrics.difference_grad_cos,
        diff_grad_conflict=metrics.difference_grad_conflict_fraction,
        critic_ev=metrics.critic_explained_variance,
        progress_betas=_extract_progress_betas(metrics.credit_diagnostics),
        step_scale_observations=step_scale_observations,
        min_cold_start_rounds=options.difference_min_cold_start_rounds,
        conflict_threshold=options.difference_conflict_threshold,
    )
    return replace(
        state,
        version=PolicyVersion(round_index, updates, policy_id(updates) if metrics.did_update else current.policy_id),
        curriculum=state.curriculum.observe(curriculum_observations),
        ready=ready,
        evaluation_receipts=None,
        act_clear_rates=next_clear_rates,
        adaptive_entropy=next_adaptive_entropy,
        adaptive_schedules=next_adaptive_schedules,
    )

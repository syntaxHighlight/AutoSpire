"""Whole-run Route B credit and joint policy, successor and Critic updates."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import chain, repeat
from math import fsum, isfinite, sqrt
from operator import attrgetter
from typing import Protocol, cast, runtime_checkable

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer

from autospire.config import normalize_character_name
from autospire.critic_inputs import CriticInputs
from autospire.json_types import JSONObject
from autospire.representation.planning import WORK_COLUMN, Column, RecipeDecisionWork, add_critic_columns, work_columns
from autospire.torch_model.critic import hl_gauss_cross_entropy, hl_gauss_expected_value
from autospire.torch_model.visible_round import VisibleRound
from autospire.training._support import (
    SceneEncoderEMA,
    memory_active,
    memory_alloc_retries,
    memory_device_total,
    sample_memory_peak,
)
from autospire.training.batch_planning import BatchCandidate, plan_batches
from autospire.training.batching import MemoryCalibrator, RecipeTrainingMemory, critic_feature_columns, joint_feature_columns
from autospire.training.credit_diagnostics import CreditDiagnostics
from autospire.training.critic_credit import policy_advantages
from autospire.training.optimizing import MoonlightOptimizer
from autospire.training.rloo_math import (
    PolicyScales as _PolicyScales,
)
from autospire.training.rloo_math import (
    PreparedEpisode as _Episode,
)
from autospire.training.rloo_math import (
    RLOOBehaviorAuditError,
    RLOOError,
    RLOOMetrics,
    RLOOOptions,
    RLOOStep,
    Rollout,
    TrainingBatchLosses,
    TrainingLossRequest,
    build_policy_advantages,
    checked_objective,
    compute_policy_scales,
    critic_explained_variance,
    group_advantages,
)
from autospire.training.rloo_math import (
    prepare_episodes as _prepare,
)
from kernels.torch_device import pack_indices_to_device, to_device

__all__ = [
    "RLOOBehaviorAuditError", "RLOOError", "RLOOMetrics", "RLOOModel", "RLOOOptions",
    "RLOOStep", "Rollout", "TrainingLossRequest",
    "group_advantages", "train_rloo",
]

_HISTORY_DISPATCH_COST = 4096
# Co-pack short visible-scene trajectories into ~400-600 decision cohorts (peak GPU throughput sweet spot).
_SHORT_SCENE_HISTORY_DISPATCH_PREMIUM = 1024
_SHORT_ACTOR_SCENE_ROWS = 64

type _ModelLosses = TrainingBatchLosses[torch.Tensor]
type AnyOptimizer = MoonlightOptimizer | Optimizer


class RLOOModel[Step: RLOOStep](Protocol):
    def parameters(self) -> Iterator[nn.Parameter]: ...

    def training_history_readouts(self, episodes: Sequence[tuple[Sequence[Step], int]]) -> list[torch.Tensor]: ...

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[torch.Tensor],
        critic_inputs: Sequence[CriticInputs] | None = None, critic_trunk_grad_scale: float = 0.5,
        critic_stats_sink: list[torch.Tensor] | None = None, pcgrad_cap: float | None = None,
        pcgrad_stats_sink: list[torch.Tensor] | None = None,
    ) -> _ModelLosses: ...

    def training_memory_work(
        self, steps: Sequence[Step], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
    ) -> tuple[RecipeDecisionWork, ...]: ...

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory: ...


@runtime_checkable
class _CriticRLOOModel[Step: RLOOStep](RLOOModel[Step], Protocol):
    @property
    def hl_gauss_sigma_ratio(self) -> float: ...

    def training_critic_values(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[torch.Tensor],
        critic_inputs: Sequence[CriticInputs], visible_round: VisibleRound | None = None,
        compare_visible: bool = False, prepared: object | None = None,
    ) -> torch.Tensor: ...


@runtime_checkable
class _FrozenWeightsModel(Protocol):
    def frozen_weights(self, *, history_only: bool = False, critic_only: bool = False) -> AbstractContextManager[None]: ...


def _frozen_forward(
    model: object, *, history_only: bool = False, critic_only: bool = False,
) -> AbstractContextManager[None]:
    if not isinstance(model, _FrozenWeightsModel):
        return torch.no_grad()
    if critic_only:
        return model.frozen_weights(history_only=history_only, critic_only=True)
    return model.frozen_weights(history_only=history_only)


@runtime_checkable
class _PreparedHistoryModel[Step: RLOOStep](Protocol):
    def prepare_history_batch(self, episodes: Sequence[tuple[Sequence[Step], int]]) -> object: ...

    def encode_prepared_history(self, prepared: object) -> list[torch.Tensor]: ...


@runtime_checkable
class _PrefetchCriticModel[Step: RLOOStep](_CriticRLOOModel[Step], Protocol):
    def _pack_visible_critic(
        self, steps: Sequence[Step], inputs: Sequence[CriticInputs], visible: VisibleRound,
    ) -> object | None: ...


@runtime_checkable
class _CharacterExpertModel(Protocol):
    @property
    def has_character_experts(self) -> bool: ...


@runtime_checkable
class _HistoryGradModel(Protocol):
    def history_requires_grad(self) -> bool: ...


@runtime_checkable
class _PrefetchTrainingModel[Step: RLOOStep](Protocol):
    def prepare_training_batch(
        self, requests: Sequence[TrainingLossRequest[Step]], *, critic_inputs: Sequence[CriticInputs] | None = None,
    ) -> object: ...


@dataclass(frozen=True, slots=True)
class _Block[Step: RLOOStep]:
    episode: _Episode[Step]
    positions: tuple[int, ...]

    @property
    def history_length(self) -> int:
        return self.positions[-1]

    @property
    def history_query(self) -> tuple[Sequence[Step], int]:
        return self.episode.steps, self.history_length

    @property
    def has_actor_signal(self) -> bool:
        return any(
            self.episode.covered[position] or (self.episode.policy_signal and self.episode.choices[position])
            for position in self.positions
        )

    @property
    def has_signal(self) -> bool:
        return self.episode.critic is not None or self.has_actor_signal

    @property
    def request(self) -> TrainingLossRequest[Step]:
        return (
            self.episode.steps,
            self.positions,
            tuple(self.episode.choices[position] for position in self.positions),
            any(self.episode.covered[position] for position in self.positions),
        )


@dataclass(frozen=True, slots=True)
class _RecipeEpisodeWork[Step: RLOOStep]:
    block: _Block[Step]
    start: int
    stop: int
    history_rows: int
    history_pool_rows: int
    history_pool_length: int
    largest_scene: int
    mostly_short_actor_scenes: bool
    has_signal: bool


@dataclass(frozen=True, slots=True)
class _ActorBatch[Step: RLOOStep]:
    blocks: tuple[_Block[Step], ...]
    peak_bytes: int
    features: tuple[float, ...]
    private: tuple[CriticInputs, ...] | None

    @property
    def requests(self) -> tuple[TrainingLossRequest[Step], ...]:
        return tuple(block.request for block in self.blocks)


@dataclass(frozen=True, slots=True)
class _RecipeCohort[Step: RLOOStep]:
    episodes: tuple[_Block[Step], ...]
    critic_batches: tuple[tuple[_Block[Step], ...], ...]
    critic_features: tuple[tuple[float, float, float], ...]
    history_features: tuple[float, float, float]
    retain_history: bool = False


@dataclass(frozen=True, slots=True)
class _RecipeMemoryPlan[Step: RLOOStep]:
    cohorts: tuple[_RecipeCohort[Step], ...]
    peak_bytes: int
    shared_batches: tuple[_ActorBatch[Step], ...]


@runtime_checkable
class _ColumnModel(Protocol):
    def training_memory_columns(
        self, records: bytes, policy: np.ndarray, difference: np.ndarray,
    ) -> Column: ...


@dataclass(slots=True)
class _RoundWork[Step: RLOOStep]:
    episodes: list[_RecipeEpisodeWork[Step]]
    shapes: Column

    def pack(self, indices: Column, plan: Sequence[BatchCandidate]) -> tuple[tuple[_Block[Step], ...], ...]:
        """Map sorted round offsets to episode-local positions, splitting only at batch or episode boundaries."""
        if not plan:
            return ()
        stops = [item.stop for item in self.episodes]
        episode_ends = indices.searchsorted(stops)
        batches = []
        first = start = 0
        for batch in plan:
            blocks = []
            while start < batch.stop:
                while episode_ends[first] <= start:
                    first += 1
                item = self.episodes[first]
                end = min(batch.stop, int(episode_ends[first]))
                positions = tuple((indices[start:end] - item.start).tolist())
                blocks.append(_Block(item.block.episode, positions))
                start = end
            batches.append(tuple(blocks))
        return tuple(batches)


def _model_device(module: nn.Module) -> torch.device:
    first = next(module.parameters(), None)
    return torch.device("cpu") if first is None else first.device


def _step_character_key(step: object) -> str | None:
    value = getattr(step, "character", None)
    return normalize_character_name(value) if isinstance(value, str) and value else None


def _round_work[Step: RLOOStep](
    model: RLOOModel[Step], episodes: Sequence[_Episode[Step]], memory: RecipeTrainingMemory,
) -> _RoundWork[Step]:
    blocks = []
    for episode in episodes:
        if episode.critic is not None:
            positions = tuple(range(len(episode.steps)))
        else:
            positions = tuple(
                i for i, (choice, covered) in enumerate(zip(episode.choices, episode.covered, strict=True))
                if choice or covered
            )
        if positions:
            blocks.append(_Block(episode, positions))
    blocks.sort(key=lambda block: (block.history_length, block.episode.index))
    if not blocks:
        return _RoundWork([], work_columns(()))

    runs = [block.episode for block in blocks]
    count = sum(len(e.steps) for e in runs)
    choices = np.fromiter(chain.from_iterable(e.choices for e in runs), dtype=np.bool_, count=count)
    covered = np.fromiter(chain.from_iterable(e.covered for e in runs), dtype=np.bool_, count=count)
    if isinstance(model, _ColumnModel):
        records = b"".join(map(attrgetter("planning"), chain.from_iterable(e.steps for e in runs)))
        shapes = model.training_memory_columns(records, choices, covered)
    else:
        shapes = work_columns([
            shape for e in runs
            for shape in model.training_memory_work(e.steps, include_policy=e.choices, include_difference=e.covered)
        ])
    inputs = chain.from_iterable(e.critic.inputs for e in runs if e.critic is not None)
    private = b"".join(map(attrgetter("planning"), inputs))
    if private:
        targets = np.repeat([e.critic is not None for e in runs], [len(e.steps) for e in runs])
        forced = targets & ~(choices | covered)
        add_critic_columns(shapes, private, targets, forced, slots=memory.history_slots)

    peaks = memory.singleton_peaks(shapes)
    rows = shapes[WORK_COLUMN.history_rows]
    pool = shapes[WORK_COLUMN.history_pool_rows]
    scenes = shapes[WORK_COLUMN.scene_rows]
    successors = shapes[WORK_COLUMN.successor_rows]
    short = (scenes > 0) & (scenes <= _SHORT_ACTOR_SCENE_ROWS) & (successors <= _SHORT_ACTOR_SCENE_ROWS)
    work = []
    start = 0
    for block in blocks:
        stop = start + len(block.episode.steps)
        history = slice(start, start + block.positions[-1])
        selected = slice(start, stop)
        mostly_short = bool(4 * np.count_nonzero(short[selected]) > 3 * np.count_nonzero(scenes[selected]))
        work.append(_RecipeEpisodeWork(
            block, start, stop, int(rows[history].sum()), int(pool[history].sum()), int(pool[history].max(initial=0)),
            int(peaks[selected].max()), mostly_short, block.has_signal,
        ))
        start = stop
    return _RoundWork(work, shapes)


def _actor_groups[Step: RLOOStep](work: Sequence[_RecipeEpisodeWork[Step]], experts: bool) -> list[Column]:
    # Auxiliary trajectories have no private input. They use the same planner
    # and successor head, but cannot contribute invented value targets.
    groups: dict[tuple[str | None, bool], list[Column]] = {}
    for item in work:
        episode = item.block.episode
        steps = episode.steps
        chosen = np.asarray(item.block.positions, dtype=np.int64)
        private = episode.critic is not None
        if experts:
            character = getattr(steps[0], "character", None)
            characters = list(map(getattr, steps, repeat("character"), repeat(None)))
            if characters.count(character) != len(steps):
                for pos in chosen.tolist():
                    groups.setdefault((_step_character_key(steps[pos]), private), []).append(np.array([item.start + pos]))
                continue
        key = _step_character_key(steps[0]) if experts else None
        groups.setdefault((key, private), []).append(chosen + item.start)
    return [np.concatenate(parts) for parts in groups.values()]


def _plan_history(
    work: Sequence[_RecipeEpisodeWork], memory: RecipeTrainingMemory, budget: int,
    *, shared_history: bool = False,
) -> tuple[BatchCandidate, ...]:
    """Price contiguous cohorts in strips. The DP consumes one start at a time in reverse order."""
    count = len(work)
    if not count:
        return ()
    lengths, rows, pools, longest_pool, scenes, short = np.asarray([
        (w.block.history_length, w.history_rows, w.history_pool_rows, w.history_pool_length,
         w.largest_scene, w.mostly_short_actor_scenes) for w in work
    ], dtype=np.int64).T
    # Charge a premium once per contiguous run of short episodes, including
    # the first episode of a candidate that starts in the middle of a run.
    runs = short * (1 - np.r_[0, short[:-1]])
    strip = 64

    @lru_cache(maxsize=1)
    def prices(first: int) -> tuple[Column, Column]:
        widths = np.arange(1, count - first + 1) - np.arange(min(strip, count - first))[:, None]
        active = widths > 0

        def total(column: Column) -> Column:
            return np.cumsum(column[first:] * active, axis=1)

        def largest(column: Column) -> Column:
            return np.maximum.accumulate(column[first:] * active, axis=1)

        longest = largest(lengths)
        resident = memory.history_resident_bytes(widths, longest)
        peak, cost = memory.history_peak(
            widths, longest, total(rows), total(lengths), largest(longest_pool), pool_rows=total(pools),
        )
        if shared_history:
            # The whole round's compact readouts and cotangents have been
            # reserved. Only the extra padding is local to this scan.
            compact = memory.history_resident_bytes(np.ones_like(lengths), lengths)
            resident = resident - total(compact)
            peak -= total(compact)
        premium = total(runs) + (short - runs)[first:first + strip, None]
        return np.maximum(peak, largest(scenes) + resident), (
            cost + _HISTORY_DISPATCH_COST + premium * _SHORT_SCENE_HISTORY_DISPATCH_PREMIUM
        )

    def candidates(start: int) -> Iterator[BatchCandidate]:
        row = start % strip
        peak, cost = prices(start - row)
        # Cohort peak never decreases as another episode is admitted.
        size = int(peak[row, row:].searchsorted(budget, side="right"))
        if not size:
            raise RLOOError(
                f"Training memory budget {budget} bytes cannot fit episode "
                f"{work[start].block.episode.index} with its causal history and smallest scene batches "
                f"(estimated {peak[row, row]} bytes)"
            )
        selected = slice(row, row + size)
        yield from map(BatchCandidate, range(start + 1, start + 1 + size),
                       peak[row, selected].tolist(), cost[row, selected].tolist(), strict=True)

    result = plan_batches(tuple(candidates(i) for i in range(count)), budget)
    assert result is not None
    return result


def _private_inputs[Step: RLOOStep](blocks: Sequence[_Block[Step]]) -> tuple[CriticInputs, ...]:
    return tuple(
        data.inputs[pos] for block in blocks if (data := block.episode.critic) is not None
        for pos in block.positions
    )


def _plan_actor_batches[Step: RLOOStep](
    work: _RoundWork[Step], experts: bool, memory: RecipeTrainingMemory, budget: int, resident: int,
) -> tuple[_ActorBatch[Step], ...]:
    planned = []
    for group in _actor_groups(work.episodes, experts):
        shapes = work.shapes.take(group, axis=1)
        cuts = memory.plan_scenes(shapes, resident_bytes=resident, budget_bytes=budget)
        if cuts is None:
            raise RLOOError("Training memory budget cannot fit a joint training batch")
        offset = 0
        for blocks, cut in zip(work.pack(group, cuts), cuts, strict=True):
            chunk = shapes[:, offset:cut.stop]
            features = tuple(float(column.sum()) for column in joint_feature_columns(chunk))
            planned.append(_ActorBatch(blocks, cut.peak_bytes, features, _private_inputs(blocks) or None))
            offset = cut.stop
    return tuple(planned)


def _critic_features(shapes: Column) -> tuple[float, float, float]:
    tokens, records, pairs = critic_feature_columns(shapes)
    return float(tokens.sum()), float(records.sum()), float(pairs.sum())


def _plan_recipe_update[Step: RLOOStep](
    model: RLOOModel[Step], episodes: Sequence[_Episode[Step]], *, memory: RecipeTrainingMemory,
    budget_bytes: int, optimizer_peak_bytes: int, visible_bytes: int = 0,
) -> _RecipeMemoryPlan[Step]:
    """Sort histories once. Pack frozen values in order and joint batches across cohorts by expert."""
    experts = isinstance(model, _CharacterExpertModel) and model.has_character_experts
    work = _round_work(model, episodes, memory)
    rows = work.episodes
    peak = optimizer_peak_bytes if any(row.has_signal for row in rows) else memory.active_bytes
    if peak > budget_bytes:
        raise RLOOError(f"Training memory budget {budget_bytes} bytes cannot fit the estimated optimizer peak of {peak} bytes")

    resident = sum(memory.history_resident_bytes(1, item.block.history_length) for item in rows)
    if isinstance(model, _PreparedHistoryModel):
        resident += sum(
            memory.history_layout_bytes(item.history_rows, item.block.history_length, item.history_pool_rows)
            for item in rows
        )
    # The readout scan runs both before and after releasing the Actor rows.
    # Only the second scan and the joint batches need gradient storage.
    frozen = replace(memory, active_bytes=memory.active_bytes + visible_bytes, gradient_bytes=0)
    history_memory = frozen if frozen.step_base > memory.step_base else memory
    history = _plan_history(rows, history_memory, budget_bytes - resident, shared_history=True)
    cohorts = []
    start = 0
    for batch in history:
        items = rows[start:batch.stop]
        start = batch.stop
        first, last = items[0].start, items[-1].stop
        indices = np.flatnonzero(work.shapes[WORK_COLUMN.critic_tokens, first:last]) + first
        shapes = work.shapes.take(indices, axis=1)
        cuts = frozen.plan_critic(shapes, resident_bytes=resident, budget_bytes=budget_bytes) if indices.size else ()
        if cuts is None:
            raise RLOOError("Training memory budget cannot fit frozen Critic batch")
        features = []
        offset = 0
        for cut in cuts:
            features.append(_critic_features(shapes[:, offset:cut.stop]))
            peak = max(peak, cut.peak_bytes)
            offset = cut.stop
        peak = max(peak, batch.peak_bytes + resident)
        cohorts.append(_RecipeCohort(
            tuple(item.block for item in items), work.pack(indices, cuts), tuple(features),
            memory.history_features(
                len(items), items[-1].block.history_length, sum(item.history_rows for item in items),
                sum(item.block.history_length for item in items), max(item.history_pool_length for item in items),
                pool_rows=sum(item.history_pool_rows for item in items),
            ),
        ))
    # Charge retained graphs to both passes. Use the calibrated full history
    # workspace as an upper estimate, including the scan's temporary buffers.
    retained = 0
    if memory.calibrator is not None and isinstance(model, _PreparedHistoryModel) and rows:
        required = max(peak, resident + max(item.largest_scene for item in rows))
        headroom = memory.calibrator.history_headroom(budget_bytes, required)
        for i, cohort in enumerate(cohorts):
            cost = memory.calibrator.history.predict_bytes(cohort.history_features)
            if cost and retained + cost <= headroom:
                cohorts[i] = replace(cohort, retain_history=True)
                retained += cost
    batches = _plan_actor_batches(work, experts, memory, budget_bytes, resident + retained)
    return _RecipeMemoryPlan(tuple(cohorts), max((peak + retained, *(batch.peak_bytes for batch in batches))), batches)


def _critic_value_report[Step: RLOOStep](
    blocks: Sequence[_Block[Step]], logits: torch.Tensor, weight: float, scales: tuple[float, float], sigma_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    targets = [
        (data.mc_targets[pos], float(data.credit[pos].in_combat))
        for block in blocks if (data := block.episode.critic) is not None for pos in block.positions
    ]
    target_mc, combat = to_device(np.asarray(targets, dtype=np.float32), logits.device).unbind(1)
    ce = hl_gauss_cross_entropy(logits, target_mc, sigma_ratio=sigma_ratio)
    prediction = hl_gauss_expected_value(logits.detach())
    residual = prediction - target_mc
    squared = residual.square()
    between = 1.0 - combat
    combat_ce = (combat * ce).sum()
    between_ce = (between * ce).sum()
    loss = weight * (scales[0] * combat_ce + scales[1] * between_ce)
    stats = torch.stack((
        combat_ce.detach(), (combat * squared).sum(), (combat * residual).sum(),
        between_ce.detach(), (between * squared).sum(), (between * residual).sum(),
    ))
    return loss, stats[None, :]


def _batch_report[Step: RLOOStep](
    blocks: tuple[_Block[Step], ...], losses: _ModelLosses, difference_scale: float, options: RLOOOptions,
    *, reports: _Reports, debug_validation: bool, audit_behavior: bool,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    # Only the audit needs original block boundaries. The optimizer and metrics
    # consume sums, with episode and phase normalizations applied per choice.
    columns: list[tuple[float, ...]] = []
    choice_coverage: list[bool] = []
    for block in blocks:
        episode = block.episode
        credit = episode.critic.credit if episode.critic is not None else None
        adv = advantages_by_episode.get(episode.index)
        for pos in block.positions:
            if not episode.choices[pos]:
                continue
            combat = credit is None or credit[pos].in_combat
            scale = policy_scales.combat_policy if combat else policy_scales.between_policy
            if options.policy_reduction == "episodeSum":
                scale = episode.policy_scale
            entropy_scale = policy_scales.combat_entropy if combat else policy_scales.between_entropy
            advantage = episode.advantage if adv is None else adv[pos]
            if not episode.policy_signal:
                scale = entropy_scale = 0.0
            choice_coverage.append(episode.covered[pos])
            columns.append((
                float(combat), advantage, scale, entropy_scale,
                *((episode.behavior_logs[pos],) if audit_behavior else ()),
            ))

    current, differences, ent = losses.log_probs.float(), losses.differences.float(), losses.entropies.float()
    if debug_validation:
        covered = sum(block.episode.covered[pos] for block in blocks for pos in block.positions)
        if current.shape != (len(columns),) or ent.shape != current.shape or differences.shape != (covered,):
            raise RLOOError("RLOO model results must correspond to requested choices and covered decisions")

    zero = torch.zeros((), dtype=torch.float32, device=device)
    policy_loss = zero
    combat_ent_sum = between_ent_sum = combat_prob_sum = between_prob_sum = zero
    combat_choice_count = between_choice_count = zero
    errors = None
    difference_loss = differences.sum() * difference_scale if differences.numel() else zero
    if columns:
        host = np.asarray(columns, dtype=np.float32).T
        # Long lambda traces can underflow after normalization. Count actual FP32
        # coefficients before transfer, including choices with only an entropy term.
        with np.errstate(under="ignore"):
            active = (host[1] * host[2] != 0) | (host[3] != 0)
        reports.policy_objective_decisions += int(np.count_nonzero(active))
        reports.policy_and_difference += int(np.count_nonzero(active & choice_coverage))
        metadata = to_device(host, device)
        combat_mask, adv, p_scale, ent_scale = metadata[:4].unbind(0)
        between_mask = 1.0 - combat_mask
        probs = current.detach().clamp_max(0.0).exp()
        combat_choice_count = combat_mask.sum()
        between_choice_count = between_mask.sum()
        combat_ent_sum = (ent.detach() * combat_mask).sum()
        between_ent_sum = (ent.detach() * between_mask).sum()
        combat_prob_sum = (probs * combat_mask).sum()
        between_prob_sum = (probs * between_mask).sum()

        if any(block.episode.policy_signal for block in blocks):
            policy_loss = -(current * adv * p_scale).sum()
            if options.entropy_enabled:
                policy_loss = policy_loss - (ent * ent_scale).sum()

        if audit_behavior:
            errors = (current.detach() - metadata[4]).abs()
            errors = torch.where(torch.isfinite(errors), errors, float("inf"))

    total = policy_loss + options.difference_weight * difference_loss
    return total, torch.stack((
        total.detach(), policy_loss.detach(), difference_loss.detach(),
        combat_ent_sum, between_ent_sum, combat_prob_sum, between_prob_sum,
        combat_choice_count, between_choice_count,
    )).unsqueeze(0), errors


@dataclass(slots=True)
class _CohortAdjoint[Step: RLOOStep]:
    model: RLOOModel[Step]
    queries: tuple[tuple[Sequence[Step], int], ...]
    episode_indices: dict[int, int]
    readouts: list[torch.Tensor]
    cotangents: list[torch.Tensor | None]
    prepared_history: object | None = None
    prepare_delta: int = 0
    prepare_peak: int = 0
    prepare_retries: int = 0
    history_range: slice = field(default_factory=lambda: slice(None))
    history_graph: list[torch.Tensor] | None = None

    @classmethod
    def prepare(
        cls, model: RLOOModel[Step], cohort: _RecipeCohort[Step], *, debug_validation: bool, prepared_history: object | None,
        track_memory: bool = False, shared: _CohortAdjoint[Step] | None = None,
    ) -> _CohortAdjoint[Step]:
        episodes = cohort.episodes
        queries = tuple(block.history_query for block in episodes)
        base_bytes = retries_start = prepare_peak = prepare_delta = prepare_retries = 0
        if track_memory:
            base_bytes = memory_active()
            retries_start = memory_alloc_retries()
            sample_memory_peak()
        if isinstance(model, _PreparedHistoryModel):
            if prepared_history is None:
                prepared_history = model.prepare_history_batch(queries)
            with torch.set_grad_enabled(cohort.retain_history):
                raw_readouts = model.encode_prepared_history(prepared_history)
        else:
            raw_readouts = model.training_history_readouts(queries)
        readouts = [readout.detach().float() for readout in raw_readouts]
        if track_memory:
            prepare_peak = sample_memory_peak()
            prepare_retries = memory_alloc_retries() - retries_start
            resident_bytes = sum(r.numel() * r.element_size() for r in readouts)
            prepare_delta = max(0, prepare_peak - base_bytes - resident_bytes)
        if debug_validation and (len(readouts) != len(queries) or any(
            readout.ndim != 3 or readout.shape[0] != position + 1
            for readout, (_, position) in zip(readouts, queries, strict=True)
        )):
            raise RLOOError("RLOO history readouts must cover every position in its requested causal prefix")
        # The Actor can now group a character's decisions across cohorts.
        # History VJPs still consume just their own contiguous range.
        indices = {} if shared is None else shared.episode_indices
        start = len(indices)
        indices.update((block.episode.index, index) for index, block in enumerate(episodes, start))
        cotangents: list[torch.Tensor | None] = [] if shared is None else shared.cotangents
        cotangents.extend([None] * len(episodes))
        if shared is not None:
            shared.readouts.extend(readouts)
            readouts = shared.readouts
        return cls(
            model, queries, indices, readouts, cotangents,
            prepared_history,
            prepare_delta, prepare_peak, prepare_retries, slice(start, len(indices)),
            raw_readouts if cohort.retain_history else None,
        )

    def select(
        self, blocks: Sequence[_Block[Step]], positions: Sequence[torch.Tensor | None], *, requires_grad: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        selected: list[torch.Tensor] = []
        for block, rows in zip(blocks, positions, strict=True):
            readout = self.readouts[self.episode_indices[block.episode.index]]
            part = (readout if rows is None else readout[rows]).detach()
            if requires_grad and block.has_signal:
                part.requires_grad_(True)
            selected.append(part)
        return tuple(selected)

    def accumulate(
        self, blocks: Sequence[_Block[Step]], positions: Sequence[torch.Tensor | None], leaves: Sequence[torch.Tensor],
    ) -> list[torch.Tensor]:
        updated: list[torch.Tensor] = []
        for block, rows, leaf in zip(blocks, positions, leaves, strict=True):
            if not block.has_signal or leaf.grad is None:
                continue
            index = self.episode_indices[block.episode.index]
            total = self.cotangents[index]
            grad = leaf.grad.detach().float()
            if rows is None:
                # Complete episodes occur in exactly one joint batch.
                total = grad.contiguous()
                self.cotangents[index] = total
            else:
                if total is None:
                    total = torch.zeros_like(self.readouts[index])
                    self.cotangents[index] = total
                total.index_add_(0, rows, grad)
            updated.append(total)
        return updated

    def backward_history(self) -> torch.Tensor | None:
        graph, self.history_graph = self.history_graph, None
        cotangents = self.cotangents[self.history_range]
        if not any(value is not None for value in cotangents):
            return None
        if graph is not None:
            readouts = graph
        elif self.prepared_history is not None and isinstance(self.model, _PreparedHistoryModel):
            readouts = self.model.encode_prepared_history(self.prepared_history)
        else:
            readouts = self.model.training_history_readouts(self.queries)
        active_readouts: list[torch.Tensor] = []
        active_cotangents: list[torch.Tensor] = []
        for readout, cotangent in zip(readouts, cotangents, strict=True):
            if cotangent is not None:
                active_readouts.append(readout)
                active_cotangents.append(cotangent)
        if len(active_readouts) == 1:
            packed_readouts = active_readouts[0]
            packed_cotangents = active_cotangents[0]
        else:
            packed_readouts = torch.cat(active_readouts, dim=0)
            packed_cotangents = torch.cat(active_cotangents, dim=0)
        contraction = torch.sum(packed_readouts.float() * packed_cotangents)
        if not contraction.requires_grad:
            return None
        contraction.backward()
        return contraction.detach()


@dataclass(slots=True)
class _RoundCredit[Step: RLOOStep]:
    advantages: dict[int, tuple[float, ...]] = field(default_factory=dict)
    diagnostics: CreditDiagnostics = field(default_factory=CreditDiagnostics)
    adjoints: list[_CohortAdjoint[Step]] = field(default_factory=list)

    def add(
        self, blocks: Sequence[_Block[Step]], prediction: torch.Tensor, options: RLOOOptions,
    ) -> None:
        ordered = cast(list[float], prediction.cpu().tolist())
        if not all(map(isfinite, ordered)):
            raise RLOOError("Invalid frozen critic predictions")
        offset = 0
        for block in blocks:
            episode = block.episode
            if (data := episode.critic) is None:
                continue
            values = ordered[offset:offset + len(episode.steps)]
            offset += len(episode.steps)
            advantages = policy_advantages(
                data.credit, values, score=data.score, combat_lambda=options.combat_lambda,
                rloo_advantage=episode.advantage,
            )
            self.diagnostics.add(episode, values, advantages)
            self.advantages[episode.index] = advantages


def _prefetch_critic[Step: RLOOStep](
    model: _PrefetchCriticModel[Step], visible: VisibleRound, blocks: Sequence[_Block[Step]],
) -> tuple[tuple[TrainingLossRequest[Step], ...], tuple[CriticInputs, ...], object | None]:
    """Pack each planned batch once, independent of history cohort boundaries."""
    steps = tuple(block.episode.steps[i] for block in blocks for i in block.positions)
    private = _private_inputs(blocks)
    return tuple(block.request for block in blocks), private, model._pack_visible_critic(steps, private, visible)


def _positions[Step: RLOOStep](
    blocks: Sequence[_Block[Step]], device: torch.device,
) -> Sequence[torch.Tensor | None]:
    if all(len(block.positions) == len(block.episode.steps) for block in blocks):
        return (None,) * len(blocks)
    return pack_indices_to_device([block.positions for block in blocks], device)


@torch.no_grad()
def _frozen_credit[Step: RLOOStep](
    model: RLOOModel[Step], plan: _RecipeMemoryPlan[Step], options: RLOOOptions,
    *, debug_validation: bool, device: torch.device, visible_round: VisibleRound | None,
    calibrator: MemoryCalibrator | None, executor: ThreadPoolExecutor | None,
) -> _RoundCredit[Step]:
    """Phase A. Gather compact predictions in history order before any backward."""
    credit = _RoundCredit[Step]()
    predictions: list[torch.Tensor] = []
    track_mem = calibrator is not None and device.type == "cuda"
    total_vram = memory_device_total() if track_mem else 0
    # Queue the first history and Critic layouts before refreshing the frozen
    # weights. Each ordered iterator keeps just one subsequent host batch ready.
    histories = prepared_batches = None
    if executor is not None and isinstance(model, _PreparedHistoryModel):
        queries = (tuple(block.history_query for block in cohort.episodes) for cohort in plan.cohorts)
        histories = executor.map(model.prepare_history_batch, queries, buffersize=1)
    if executor is not None and visible_round is not None and isinstance(model, _PrefetchCriticModel):
        batches = chain.from_iterable(cohort.critic_batches for cohort in plan.cohorts)
        prepared_batches = executor.map(_prefetch_critic, repeat(model), repeat(visible_round), batches, buffersize=1)
    with _frozen_forward(model, critic_only=visible_round is not None and not debug_validation):
        for cohort in plan.cohorts:
            history = None if histories is None else next(histories)
            adjoint = _CohortAdjoint.prepare(
                model, cohort, debug_validation=debug_validation, prepared_history=history,
                track_memory=track_mem, shared=credit.adjoints[0] if credit.adjoints else None,
            )
            credit.adjoints.append(adjoint)
            for blocks, features in zip(cohort.critic_batches, cohort.critic_features, strict=True):
                assert isinstance(model, _CriticRLOOModel)
                base = retries = 0
                if track_mem:
                    base = memory_active()
                    retries = memory_alloc_retries()
                    sample_memory_peak()
                if prepared_batches is None:
                    requests, private, prepared = tuple(block.request for block in blocks), _private_inputs(blocks), None
                else:
                    requests, private, prepared = next(prepared_batches)
                logits = model.training_critic_values(
                    requests, readout_rows=adjoint.select(blocks, _positions(blocks, device)),
                    critic_inputs=private, visible_round=visible_round, compare_visible=debug_validation, prepared=prepared,
                )
                if logits.ndim != 2 or logits.shape[0] != len(private) or logits.shape[1] < 2:
                    raise RLOOError("Invalid frozen critic predictions")
                predictions.append(hl_gauss_expected_value(logits))
                if track_mem and calibrator is not None:
                    calibrator.observe(
                        "critic", features, base_bytes=base, peak_bytes=sample_memory_peak(),
                        retries_delta=memory_alloc_retries() - retries, total_vram_bytes=total_vram,
                    )
    if predictions:
        blocks = tuple(block for cohort in plan.cohorts for block in cohort.episodes)
        credit.add(blocks, torch.cat(predictions), options)
    return credit


@dataclass(slots=True)
class _Reports:
    policy: list[torch.Tensor] = field(default_factory=list)
    critic: list[torch.Tensor] = field(default_factory=list)
    pcgrad: list[torch.Tensor] = field(default_factory=list)
    critic_trunk: list[torch.Tensor] = field(default_factory=list)
    policy_objective_decisions: int = 0
    policy_and_difference: int = 0


def _differentiate_device_batch[Step: RLOOStep](
    batch: _ActorBatch[Step], difference_scale: float, options: RLOOOptions, adjoint: _CohortAdjoint[Step],
    *, critic_scales: tuple[float, float], reports: _Reports, debug_validation: bool, audit_behavior: bool, train_history: bool,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales, device: torch.device,
    prepared_batch: object | None = None,
) -> tuple[bool, float | None]:
    """Phase B. All heads consume the same scene graph and contribute to one backward."""
    blocks = batch.blocks
    positions = _positions(blocks, device)
    model = adjoint.model
    leaves = adjoint.select(blocks, positions, requires_grad=train_history)
    extra = {"prepared": prepared_batch} if prepared_batch is not None else {}
    with torch.set_grad_enabled(any(block.has_signal for block in blocks)):
        losses = model.training_batch_losses(
            batch.requests, readout_rows=leaves, critic_inputs=batch.private,
            critic_trunk_grad_scale=options.critic_trunk_grad_scale, critic_stats_sink=reports.critic_trunk,
            pcgrad_cap=options.difference_grad_cap, pcgrad_stats_sink=reports.pcgrad, **extra,
        )
        total, values, audit_errors = _batch_report(
            blocks, losses, difference_scale, options,
            reports=reports, debug_validation=debug_validation, audit_behavior=audit_behavior,
            advantages_by_episode=advantages_by_episode, policy_scales=policy_scales, device=device,
        )
        reports.policy.append(values)
        if batch.private is not None:
            assert isinstance(model, _CriticRLOOModel)
            logits = losses.critic_logits
            if logits is None or logits.ndim != 2 or logits.shape[0] != len(batch.private) or logits.shape[1] < 2:
                raise RLOOError("Invalid joint Critic logits shape")
            value_loss, stats = _critic_value_report(
                blocks, logits, options.critic_value_weight, critic_scales, model.hl_gauss_sigma_ratio,
            )
            reports.critic.append(stats)
            total = total + value_loss
            if debug_validation and not bool(torch.isfinite(stats).all().item()):
                raise RLOOError("Nonfinite RLOO objective or metrics")
    max_error: float | None = None
    if audit_errors is not None:
        remaining = iter(cast(list[float], audit_errors.cpu().tolist()))
        for block in blocks:
            episode = block.episode
            worst, position = max(
                ((next(remaining), pos) for pos in block.positions if episode.choices[pos]),
                key=lambda pair: pair[0], default=(0.0, -1),
            )
            if position < 0:
                continue
            max_error = worst if max_error is None else max(max_error, worst)
            if worst > options.behavior_log_probability_tolerance:
                raise RLOOBehaviorAuditError(
                    episode.index, position, sum(episode.choices[:position]),
                    worst, options.behavior_log_probability_tolerance, batch_context=_batch_context(blocks),
                )
    if debug_validation and not bool(torch.isfinite(total).item()):
        raise RLOOError("Nonfinite RLOO objective or metrics")
    did_backward = total.requires_grad
    if did_backward:
        total.backward()
        cotangents = adjoint.accumulate(blocks, positions, leaves)
        if debug_validation and not all(bool(torch.isfinite(c).all().item()) for c in cotangents):
            raise RLOOError("Nonfinite RLOO history cotangent")

    if debug_validation and not bool(torch.isfinite(values).all().item()):
        raise RLOOError("Nonfinite RLOO objective or metrics")
    return did_backward, max_error


def _batch_context[Step: RLOOStep](blocks: tuple[_Block[Step], ...]) -> JSONObject:
    return {
        "members": [
            {"episode": block.episode.index, "positions": list(block.positions),
             "first": block.positions[0], "last": block.positions[-1]}
            for block in blocks
        ],
    }


def _peak(tensors: list[torch.Tensor]) -> float:
    return float(torch.stack(torch._foreach_norm(tensors, float("inf"))).amax().item())


def _all_finite(tensors: Sequence[torch.Tensor]) -> bool:
    batches: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for t in tensors:
        if t.numel() and (t.is_floating_point() or t.is_complex()):
            batches.setdefault((t.device, t.dtype), []).append(t)
    return all(isfinite(_peak(batch)) for batch in batches.values())


def _gradient_norm(grads: Sequence[torch.Tensor]) -> float:
    nonempty = [g.float() for g in grads if g.numel()]
    if not nonempty:
        return 0.0
    peak = _peak(nonempty)
    if not isfinite(peak):
        raise RLOOError("Nonfinite RLOO gradient")
    if peak == 0.0:
        return 0.0
    if 1e-18 <= peak <= 1e18:
        norms = torch.stack(torch._foreach_norm(nonempty))
        return sqrt(sum(n * n for n in cast(list[float], norms.cpu().tolist())))
    normalizer = max(peak, 2**-126)
    inv_root = normalizer**-0.5
    # Preserve host double precision for the final sum and subnormal clipping.
    scaled = torch._foreach_mul(nonempty, inv_root)
    torch._foreach_mul_(scaled, inv_root)
    norms = torch.stack(torch._foreach_norm(scaled))
    squared = sum(n * n for n in cast(list[float], norms.cpu().tolist()))
    return normalizer * sqrt(squared)


def _snapshot(tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """One allocation per device and dtype, including the CPU step counters."""
    batches: dict[tuple[torch.device, torch.dtype], list[str]] = {}
    for name, value in tensors.items():
        batches.setdefault((value.device, value.dtype), []).append(name)
    saved: dict[str, torch.Tensor] = {}
    for names in batches.values():
        flat = torch.cat([tensors[name].detach().reshape(-1) for name in names])
        chunks = flat.split([tensors[name].numel() for name in names])
        for name, chunk in zip(names, chunks, strict=True):
            saved[name] = chunk.view_as(tensors[name])
    return saved


def _optimizer_state_tensors(optimizer: AnyOptimizer) -> list[torch.Tensor]:
    if isinstance(optimizer, MoonlightOptimizer):
        return optimizer.all_state_tensors()
    tensors: list[torch.Tensor] = []
    for state in optimizer.state.values():
        if isinstance(state, dict):
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    tensors.append(value)
    return tensors


def _refresh_training_weights(model: nn.Module) -> None:
    refresh = getattr(model, "refresh_training_weights", None)
    if callable(refresh):
        refresh()


def _step_and_validate(model: nn.Module, optimizer: AnyOptimizer) -> None:
    optimizer.step()
    clear_cache = getattr(model, "_clear_frozen_cache", None)
    if callable(clear_cache):
        clear_cache()
    with torch.no_grad():
        if not _all_finite([*model.parameters(), *_optimizer_state_tensors(optimizer)]):
            raise RLOOError("Nonfinite RLOO optimizer update")
    _refresh_training_weights(model)


def _publish_update(model: nn.Module, optimizer: AnyOptimizer, *, debug_validation: bool) -> None:
    """A failed production update is fatal. Only debug runs retain a rollback snapshot."""
    if not debug_validation:
        _step_and_validate(model, optimizer)
        return

    saved_params = _snapshot(dict(model.named_parameters()))
    if isinstance(optimizer, MoonlightOptimizer):
        saved_lr = optimizer.learning_rate
        saved_opt = _snapshot(optimizer.state_views())
    else:
        saved_lr = None
        saved_opt = deepcopy(optimizer.state_dict())
    try:
        _step_and_validate(model, optimizer)
    except BaseException:
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.copy_(saved_params[name])
        if isinstance(optimizer, MoonlightOptimizer):
            optimizer.load_state_tensors(saved_opt, rollback_lr=saved_lr)
        else:
            optimizer.load_state_dict(saved_opt)
        raise


def _zero_all_grads(model: nn.Module, optimizer: AnyOptimizer) -> None:
    optimizer.zero_grad(set_to_none=True)
    for param in model.parameters():
        param.grad = None


def _read_metrics(batches: list[torch.Tensor], *, reduce: bool = False) -> list[list[float]]:
    """Materialize statistics after all device batches have contributed."""
    if not batches:
        return []
    rows = torch.stack(batches).sum(dim=0, keepdim=True) if reduce else torch.cat(batches, dim=0)
    return cast(list[list[float]], rows.cpu().tolist())


def _compute_update[Step: RLOOStep](
    model: RLOOModel[Step], episodes: Sequence[_Episode[Step]], *, groups: Sequence[Sequence[Rollout[Step]]], tied_groups: int,
    policy_decisions: int, options: RLOOOptions, debug_validation: bool,
    memory_plan: _RecipeMemoryPlan[Step], critic_model: _CriticRLOOModel[Step] | None,
    device: torch.device, visible_round: VisibleRound | None = None,
    calibrator: MemoryCalibrator | None = None,
) -> tuple[RLOOMetrics, bool]:
    """Accumulate gradients over all device batches at the frozen learner weights."""
    audit_behavior = debug_validation and policy_decisions > 0
    difference_decisions = sum(sum(episode.covered) for episode in episodes)
    difference_scale = 1 / difference_decisions if difference_decisions else 0.0
    combat_mc_targets: list[float] = []
    between_mc_targets: list[float] = []
    if critic_model is not None:
        for episode in episodes:
            if (data := episode.critic) is not None:
                for target, step in zip(data.mc_targets, data.credit, strict=True):
                    (combat_mc_targets if step.in_combat else between_mc_targets).append(target)
    combat_count, between_count = len(combat_mc_targets), len(between_mc_targets)
    critic_decisions = combat_count + between_count
    critic_scale = 1 / critic_decisions if critic_decisions else 0.0
    critic_scales = (critic_scale, critic_scale)
    if options.critic_value_reduction == "balancedByPhase" and combat_count and between_count:
        critic_scales = (0.5 / combat_count, 0.5 / between_count)

    prefetch_model = model if isinstance(model, _PrefetchTrainingModel) else None
    batches = memory_plan.shared_batches
    # The first joint batch can pack concurrently with both frozen input streams.
    workers = 3 if visible_round is not None else 1
    executor = (ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rloo-prefetch")
                if prefetch_model is not None and batches else None)
    pending_future: Future[object] | None = None
    track_mem = calibrator is not None and device.type == "cuda"
    total_vram = memory_device_total() if track_mem else 0
    reports = _Reports()
    train_history = not isinstance(model, _HistoryGradModel) or model.history_requires_grad()
    has_signal_grad = False
    max_error: float | None = None
    multi_episode_batches = max_width = adjoint_cohorts = 0
    try:
        if visible_round is not None:
            visible_round.wait()
        if device.type == "cuda" and visible_round is not None and executor is not None and prefetch_model is not None:
            from autospire.engine.native_ext import load_native_extension

            load_native_extension()
            first = batches[0]
            pending_future = executor.submit(prefetch_model.prepare_training_batch, first.requests, critic_inputs=first.private)
        credit = _frozen_credit(
            model, memory_plan, options, debug_validation=debug_validation, device=device,
            visible_round=visible_round, calibrator=calibrator, executor=executor,
        )
        advantages_by_episode = build_policy_advantages(episodes, credit.advantages, options)
        policy_scales = compute_policy_scales(episodes, options)
        if visible_round is not None:
            visible_round.release()

        # All cohorts share the same compact readout and adjoint tables.
        for index, batch in enumerate(batches):
            prepared_batch = None
            if executor is not None and prefetch_model is not None:
                if pending_future is None:
                    pending_future = executor.submit(
                        prefetch_model.prepare_training_batch, batch.requests, critic_inputs=batch.private,
                    )
                prepared_batch = pending_future.result()
                pending_future = None
                if index + 1 < len(batches):
                    following = batches[index + 1]
                    pending_future = executor.submit(
                        prefetch_model.prepare_training_batch, following.requests, critic_inputs=following.private,
                    )
            width = len(batch.blocks)
            multi_episode_batches += width > 1
            max_width = max(max_width, width)
            base = retries = 0
            if track_mem:
                base = memory_active()
                retries = memory_alloc_retries()
                sample_memory_peak()
            did_bwd, batch_error = _differentiate_device_batch(
                batch, difference_scale, options, credit.adjoints[0], critic_scales=critic_scales,
                reports=reports, debug_validation=debug_validation, train_history=train_history,
                audit_behavior=audit_behavior, advantages_by_episode=advantages_by_episode,
                policy_scales=policy_scales, device=device, prepared_batch=prepared_batch,
            )
            if track_mem and calibrator is not None:
                calibrator.observe(
                    "actor", batch.features, base_bytes=base, peak_bytes=sample_memory_peak(),
                    retries_delta=memory_alloc_retries() - retries, total_vram_bytes=total_vram,
                    update_weights=did_bwd,
                )
            has_signal_grad |= did_bwd
            if batch_error is not None:
                max_error = batch_error if max_error is None else max(max_error, batch_error)

        for cohort, adjoint in zip(memory_plan.cohorts, credit.adjoints, strict=True):
            h_bwd_base = h_retries0 = 0
            if track_mem:
                h_bwd_base = memory_active()
                h_retries0 = memory_alloc_retries()
                sample_memory_peak()
            contraction = adjoint.backward_history() if train_history else None
            if contraction is not None:
                if debug_validation and not isfinite(float(contraction.item())):
                    raise RLOOError("Nonfinite RLOO history gradient")
                adjoint_cohorts += 1
                if track_mem and calibrator is not None:
                    bwd_peak = sample_memory_peak()
                    bwd_delta = max(0, bwd_peak - h_bwd_base)
                    observed_delta = max(adjoint.prepare_delta, bwd_delta)
                    overall_peak = max(adjoint.prepare_peak, bwd_peak)
                    calibrator.observe(
                        "history", cohort.history_features,
                        base_bytes=max(0, overall_peak - observed_delta),
                        peak_bytes=overall_peak,
                        retries_delta=adjoint.prepare_retries + (memory_alloc_retries() - h_retries0),
                        total_vram_bytes=total_vram,
                    )
            del adjoint
    finally:
        if pending_future is not None:
            pending_future.cancel()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    policy_loss = difference_loss = 0.0
    combat_ent_sum = between_ent_sum = combat_prob_sum = between_prob_sum = 0.0
    combat_choice_sum = between_choice_sum = 0.0
    rows = _read_metrics(reports.policy)
    for row in rows:
        policy_loss += row[1]
        difference_loss += row[2]
        combat_ent_sum += row[3]
        between_ent_sum += row[4]
        combat_prob_sum += row[5]
        between_prob_sum += row[6]
        combat_choice_sum += row[7]
        between_choice_sum += row[8]

    combat_ce = combat_sq = combat_res = between_ce = between_sq = between_res = 0.0
    value_rows = _read_metrics(reports.critic)
    for c_ce, c_sq, c_res, b_ce, b_sq, b_res in value_rows:
        combat_ce += c_ce
        combat_sq += c_sq
        combat_res += c_res
        between_ce += b_ce
        between_sq += b_sq
        between_res += b_res

    value_loss = combat_ce * critic_scales[0] + between_ce * critic_scales[1]
    explained_variance = critic_explained_variance(
        (combat_mc_targets, between_mc_targets), critic_decisions, combat_sq + between_sq, combat_res + between_res,
    )
    objective_value = checked_objective(options, policy_loss, difference_loss, value_loss)
    diff_grad_cos = diff_grad_conflict = diff_grad_raw = diff_grad_eff = None
    pcgrad_summed: list[float] | None = None
    if reports.pcgrad:
        pcgrad_summed, = _read_metrics(reports.pcgrad, reduce=True)
        active_batches = pcgrad_summed[4]
        if active_batches > 0:
            diff_grad_cos = pcgrad_summed[0] / active_batches
            diff_grad_conflict = pcgrad_summed[1] / active_batches
            diff_grad_raw = pcgrad_summed[2] / active_batches
            diff_grad_eff = pcgrad_summed[3] / active_batches

    has_grads = has_signal_grad and any(p.grad is not None for p in model.parameters())
    trunk_cos = trunk_ratio = None
    if reports.critic_trunk:
        (dot, policy_sq, critic_sq), = _read_metrics(reports.critic_trunk, reduce=True)
        if policy_sq > 0:
            trunk_ratio = sqrt(critic_sq / policy_sq)
            if critic_sq > 0:
                trunk_cos = dot / sqrt(critic_sq * policy_sq)
    advantages = tuple(
        weights[i] for e in episodes if (weights := credit.advantages.get(e.index)) is not None
        for i, choice in enumerate(e.choices) if choice
    )
    return RLOOMetrics(
        objective_value, policy_loss, difference_loss, max_error, len(groups), tied_groups, policy_decisions,
        reports.policy_objective_decisions, difference_decisions, difference_decisions - reports.policy_and_difference,
        has_grads, len(batches), multi_episode_batches, max_width, adjoint_cohorts,
        estimated_peak_active_bytes=memory_plan.peak_bytes,
        critic_value_loss=value_loss if critic_decisions else None,
        critic_explained_variance=explained_variance,
        critic_decisions=critic_decisions,
        critic_combat_value_loss=combat_ce / combat_count if combat_count else None,
        critic_combat_explained_variance=critic_explained_variance(
            (combat_mc_targets,), combat_count, combat_sq, combat_res,
        ),
        critic_combat_decisions=combat_count,
        critic_between_combat_value_loss=between_ce / between_count if between_count else None,
        critic_between_combat_explained_variance=critic_explained_variance(
            (between_mc_targets,), between_count, between_sq, between_res,
        ),
        critic_between_combat_decisions=between_count,
        critic_device_batch_count=len(reports.critic),
        critic_trunk_grad_cos=trunk_cos, critic_trunk_grad_ratio=trunk_ratio,
        difference_grad_cos=diff_grad_cos,
        difference_grad_conflict_fraction=diff_grad_conflict,
        difference_grad_raw_ratio=diff_grad_raw,
        difference_grad_effective_ratio=diff_grad_eff,
        combat_entropy=combat_ent_sum / combat_choice_sum if combat_choice_sum > 0 else None,
        between_combat_entropy=between_ent_sum / between_choice_sum if between_choice_sum > 0 else None,
        combat_mean_prob=combat_prob_sum / combat_choice_sum if combat_choice_sum > 0 else None,
        between_combat_mean_prob=between_prob_sum / between_choice_sum if between_choice_sum > 0 else None,
        credit_diagnostics=credit.diagnostics.summary(),
        mean_abs_advantage=fsum(map(abs, advantages)) / len(advantages) if advantages else None,
        nonzero_advantage_fraction=sum(value != 0 for value in advantages) / len(advantages) if advantages else None,
    ), has_grads


def _clip_gradients(grads: list[torch.Tensor], limit: float | None, debug: bool) -> tuple[float | None, float | None]:
    if not grads:
        return None, None
    if limit is None and not debug:
        if not _all_finite(grads):
            raise RLOOError("Nonfinite RLOO gradient")
        return None, None
    norm = _gradient_norm(grads)
    scale = limit / norm if limit is not None and norm > limit else 1.0
    if scale < 1.0:
        with torch.no_grad():
            if 0.0 < scale < 2**-126:
                root = sqrt(scale)
                torch._foreach_mul_(grads, root)
                torch._foreach_mul_(grads, root)
            else:
                torch._foreach_mul_(grads, scale)
    return norm, scale


def _validate_and_publish(
    model: nn.Module, optimizer: AnyOptimizer, metrics: RLOOMetrics, options: RLOOOptions, *, debug_validation: bool,
) -> RLOOMetrics:
    if not metrics.did_update:
        return metrics
    actor, critic = [], []
    for name, param in model.named_parameters():
        if param.grad is not None:
            (critic if name.startswith("critic.") else actor).append(param.grad)
    actor_norm, actor_scale = _clip_gradients(actor, options.max_grad_norm, debug_validation)
    critic_norm, critic_scale = _clip_gradients(critic, options.critic_max_grad_norm, debug_validation)
    # Leave absent experts untouched. Zero-fill other parameters for global optimizer decay.
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is None and ".character_experts." not in name:
            param.grad = torch.zeros_like(param)
    _publish_update(model, optimizer, debug_validation=debug_validation)
    return replace(
        metrics, actor_gradient_norm=actor_norm, actor_gradient_clip_scale=actor_scale,
        critic_gradient_norm=critic_norm, critic_gradient_clip_scale=critic_scale,
    )


def _critic_for_update[Step: RLOOStep](
    model: RLOOModel[Step], options: RLOOOptions,
) -> _CriticRLOOModel[Step] | None:
    if not options.critic_value_weight:
        return None
    if not isinstance(model, _CriticRLOOModel):
        raise RLOOError("Critic updates require a model with a value head")
    return model


def train_rloo[Step: RLOOStep](
    model: RLOOModel[Step], optimizer: AnyOptimizer, groups: Sequence[Sequence[Rollout[Step]]], *,
    options: RLOOOptions, training_memory_budget_bytes: int, auxiliary: Sequence[Sequence[Step]] = (),
    debug_validation: bool = False, visible_round: VisibleRound | None = None,
    calibrator: MemoryCalibrator | None = None,
) -> RLOOMetrics:
    """Accumulate one on-policy batch and publish at most one optimizer step."""
    if not isinstance(model, nn.Module):
        raise TypeError("RLOO model must be a PyTorch nn.Module")
    if type(training_memory_budget_bytes) is not int or training_memory_budget_bytes <= 0:
        raise RLOOError("Training memory planning requires a positive byte budget")
    critic_model = _critic_for_update(model, options)
    episodes, tied_groups, policy_decisions = _prepare(
        groups, auxiliary, options, debug_validation=debug_validation,
    )
    device = _model_device(model)
    encoder_ema = model if isinstance(model, SceneEncoderEMA) else None
    gradients_bytes = 4 * sum(param.numel() for param in model.parameters() if param.requires_grad)
    _refresh_training_weights(model)
    memory = model.training_memory(memory_active(), gradients_bytes)
    # CUDA memory_allocated includes the full capacity, including unused
    # rows after growth. The optimizer and joint pass never hold this buffer.
    visible_bytes = visible_round.rows.nbytes if visible_round is not None and visible_round.rows.is_cuda else 0
    if visible_bytes or calibrator is not None:
        memory = replace(
            memory, active_bytes=memory.active_bytes - visible_bytes, calibrator=calibrator or memory.calibrator,
        )
    memory_plan = _plan_recipe_update(
        model, episodes, memory=memory, budget_bytes=training_memory_budget_bytes,
        optimizer_peak_bytes=memory.optimizer_peak(muon=isinstance(optimizer, MoonlightOptimizer)),
        visible_bytes=visible_bytes,
    )

    _zero_all_grads(model, optimizer)
    try:
        metrics, has_grads = _compute_update(
            model, episodes, groups=groups, tied_groups=tied_groups,
            policy_decisions=policy_decisions, options=options,
            debug_validation=debug_validation, memory_plan=memory_plan, critic_model=critic_model,
            device=device,
            visible_round=visible_round, calibrator=calibrator,
        )
        metrics = _validate_and_publish(model, optimizer, metrics, options, debug_validation=debug_validation)
    finally:
        _zero_all_grads(model, optimizer)
    if has_grads and encoder_ema is not None and options.difference_enabled:
        encoder_ema.advance_scene_ema(options.scene_encoder_ema_decay)

    return metrics

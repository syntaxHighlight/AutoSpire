"""PyTorch whole-run RLOO/PPO executor with history adjoints and HL-Gauss Critic updates."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import chain, repeat
from math import exp, fsum, isfinite, sqrt
from operator import attrgetter
from typing import Protocol, cast, runtime_checkable

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer

from autospire.config import normalize_character_name
from autospire.critic_inputs import CriticInputs
from autospire.json_types import JSONObject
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
from autospire.training.batching import (
    Column,
    MemoryCalibrator,
    RecipeDecisionWork,
    RecipeTrainingMemory,
    work_columns,
)
from autospire.training.credit_diagnostics import CreditDiagnostics
from autospire.training.critic_credit import CriticCreditResult, blend_credit_advantages, critic_credit_and_targets
from autospire.training.lag_diagnostics import LagDiagnostics
from autospire.training.optimizing import MoonlightOptimizer
from autospire.training.rloo_math import (
    CriticEpisodeData as _CriticEpisode,
)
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
    RunningNormalization,
    TrainingBatchLosses,
    TrainingLossRequest,
    build_policy_advantages,
    checked_objective,
    compute_credit_gae_factors,
    compute_policy_scales,
    critic_explained_variance,
    group_advantages,
    phase_rloo_gae_sq,
)
from autospire.training.rloo_math import (
    prepare_episodes as _prepare,
)
from kernels.torch_device import pack_indices_to_device, to_device

__all__ = [
    "RLOOBehaviorAuditError", "RLOOError", "RLOOMetrics", "RLOOModel", "RLOOOptions",
    "RLOOStep", "Rollout", "RunningNormalization", "StreamingRLOOAccumulator", "TrainingLossRequest",
    "group_advantages", "train_rloo",
]

_MAX_PPO_LOG_RATIO = 20.0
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
    ) -> _ModelLosses: ...

    def training_memory_work(
        self, steps: Sequence[Step], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
    ) -> tuple[RecipeDecisionWork, ...]: ...

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory: ...


@runtime_checkable
class _CriticRLOOModel[Step: RLOOStep](RLOOModel[Step], Protocol):
    def training_critic_values(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[torch.Tensor],
        critic_inputs: Sequence[CriticInputs], visible_round: VisibleRound | None = None,
    ) -> torch.Tensor: ...


@runtime_checkable
class _CachingCriticRLOOModel[Step: RLOOStep](_CriticRLOOModel[Step], Protocol):
    def training_critic_values_and_cache(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[torch.Tensor],
        critic_inputs: Sequence[CriticInputs], visible_round: VisibleRound | None = None, compare_visible: bool = False,
    ) -> tuple[torch.Tensor, object]: ...

    def training_critic_values_cached(
        self, cached: object, requests: Sequence[TrainingLossRequest[Step]], *,
        readout_rows: Sequence[torch.Tensor], critic_inputs: Sequence[CriticInputs],
    ) -> torch.Tensor: ...


@runtime_checkable
class _FrozenWeightsModel(Protocol):
    def frozen_weights(self, *, history_only: bool = False) -> AbstractContextManager[None]: ...


def _frozen_forward(model: object, *, history_only: bool = False) -> AbstractContextManager[None]:
    return model.frozen_weights(history_only=history_only) if isinstance(model, _FrozenWeightsModel) else torch.no_grad()


@runtime_checkable
class _PreparedHistoryModel[Step: RLOOStep](Protocol):
    def prepare_history_batch(self, episodes: Sequence[tuple[Sequence[Step], int]]) -> object: ...

    def encode_prepared_history(self, prepared: object) -> list[torch.Tensor]: ...


@runtime_checkable
class _CharacterExpertModel(Protocol):
    @property
    def has_character_experts(self) -> bool: ...


@runtime_checkable
class _HistoryGradModel(Protocol):
    def history_requires_grad(self) -> bool: ...


@runtime_checkable
class _PCGradModel[Step: RLOOStep](Protocol):
    supports_pcgrad: bool

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[torch.Tensor],
        pcgrad_cap: float | None = None, pcgrad_stats_sink: list[torch.Tensor] | None = None,
        pcgrad_stops: tuple[int, ...] = (),
    ) -> _ModelLosses: ...


@runtime_checkable
class _PrefetchTrainingModel[Step: RLOOStep](Protocol):
    def prepare_training_batch(
        self, requests: Sequence[TrainingLossRequest[Step]],
    ) -> object: ...


@runtime_checkable
class _PolicyLogProbsModel[Step: RLOOStep](Protocol):
    def training_policy_log_probs(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[torch.Tensor],
        prepared: object | None = None,
    ) -> torch.Tensor: ...


@dataclass(frozen=True, slots=True)
class _Block[Step: RLOOStep]:
    episode: _Episode[Step]
    positions: tuple[int, ...]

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
    # Exclusive decision offsets of logical PCGrad groups inside this pack (empty = whole batch).
    pcgrad_stops: tuple[int, ...]
    peak_bytes: int
    features: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(slots=True)
class _RecipeCohort[Step: RLOOStep]:
    episodes: tuple[_Block[Step], ...]
    batches: tuple[_ActorBatch[Step], ...]
    critic_batches: tuple[tuple[_Block[Step], ...], ...]
    retain_history: bool
    cache_history_layout: bool
    prepared_history: object | None = None
    critic_features: tuple[tuple[float, float, float], ...] = ()
    history_features: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True, slots=True)
class _RecipeMemoryPlan[Step: RLOOStep]:
    cohorts: tuple[_RecipeCohort[Step], ...]
    peak_bytes: int


@runtime_checkable
class _ColumnModel(Protocol):
    def training_memory_columns(
        self, records: bytes, policy: np.ndarray, difference: np.ndarray,
    ) -> Column: ...


@dataclass(slots=True)
class _RoundWork[Step: RLOOStep]:
    episodes: list[_RecipeEpisodeWork[Step]]
    shapes: Column
    actor: np.ndarray
    cache: Column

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
    model: RLOOModel[Step], episodes: Sequence[_Episode[Step]], memory: RecipeTrainingMemory, experts: bool,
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
    if experts:
        grouped: dict[str | None, list[_Block[Step]]] = {}
        for block in blocks:
            key = _step_character_key(block.episode.steps[block.positions[0]])
            grouped.setdefault(key, []).append(block)
        blocks = list(chain.from_iterable(grouped.values()))
    if not blocks:
        return _RoundWork([], np.empty((0, 0), np.int64), np.empty(0, bool), np.empty(0, np.int64))

    runs = [block.episode for block in blocks]
    count = sum(len(e.steps) for e in runs)
    choices = np.fromiter(chain.from_iterable(e.choices for e in runs), dtype=np.bool_, count=count)
    covered = np.fromiter(chain.from_iterable(e.covered for e in runs), dtype=np.bool_, count=count)
    actor = choices | covered
    if isinstance(model, _ColumnModel):
        records = b"".join(map(attrgetter("planning"), chain.from_iterable(e.steps for e in runs)))
        shapes = model.training_memory_columns(records, choices, covered)
    else:
        shapes = work_columns([
            shape for e in runs
            for shape in model.training_memory_work(e.steps, include_policy=e.choices, include_difference=e.covered)
        ])
    rows, pool, scenes, _, _, tokens, successors, _, public, _, _, _, _, records_count, *_ = shapes
    inputs = chain.from_iterable(e.critic.inputs for e in runs if e.critic is not None)
    private = b"".join(map(attrgetter("planning"), inputs))
    if private:
        counts = np.frombuffer(private, np.uint32).reshape(-1, 2)
        targets = np.repeat([e.critic is not None for e in runs], [len(e.steps) for e in runs])
        tokens[targets] = public[targets] + memory.history_slots + counts[:, 0]
        records_count[targets] = counts[:, 1]

    cache = np.zeros(len(actor), np.int64)
    if memory.triton_attention:
        cache = np.where(tokens, memory.critic_cache_bytes(tokens, public, records_count), 0)
    peaks = memory.singleton_peaks(shapes)
    peaks[~(actor | (tokens > 0))] = 0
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
    return _RoundWork(work, shapes, actor, cache)


def _actor_groups[Step: RLOOStep](
    cohort: Sequence[_RecipeEpisodeWork[Step]], actor: np.ndarray, experts: bool,
) -> list[Column]:
    start = cohort[0].start
    if not experts:
        return [np.flatnonzero(actor[start:cohort[-1].stop]) + start]
    groups: dict[str | None, list[Column]] = {}
    for item in cohort:
        steps = item.block.episode.steps
        chosen = np.flatnonzero(actor[item.start:item.stop])
        if not chosen.size:
            continue
        # Normal trajectories have one character. Keep mixed expert episodes
        # in their original per-character order as well.
        character = getattr(steps[0], "character", None)
        characters = list(map(getattr, steps, repeat("character"), repeat(None), strict=False))
        if characters.count(character) == len(steps):
            groups.setdefault(_step_character_key(steps[0]), []).append(chosen + item.start)
        else:
            for pos in chosen.tolist():
                groups.setdefault(_step_character_key(steps[pos]), []).append(np.array([item.start + pos]))
    return [np.concatenate(parts) for parts in groups.values()]


def _plan_history(
    work: Sequence[_RecipeEpisodeWork], memory: RecipeTrainingMemory, budget: int,
) -> tuple[BatchCandidate, ...]:
    """Price contiguous cohorts in strips. The DP consumes one start at a time in reverse order."""
    count = len(work)
    if not count:
        return ()
    lengths, rows, pools, longest_pool, scenes, short = np.asarray([
        (w.block.positions[-1], w.history_rows, w.history_pool_rows, w.history_pool_length,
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


def _plan_recipe_update[Step: RLOOStep](
    model: RLOOModel[Step], episodes: Sequence[_Episode[Step]], *, memory: RecipeTrainingMemory,
    budget_bytes: int, optimizer_peak_bytes: int,
) -> _RecipeMemoryPlan[Step]:
    """Plan consecutive history cohorts, then O(N) greedy device sweeps within each cohort."""
    use_character_groups = isinstance(model, _CharacterExpertModel) and model.has_character_experts
    round_work = _round_work(model, episodes, memory, use_character_groups)
    work = round_work.episodes
    peak = memory.active_bytes
    if any(row.has_signal for row in work):
        peak = optimizer_peak_bytes
        if peak > budget_bytes:
            raise RLOOError(
                f"Training memory budget {budget_bytes} bytes cannot fit the estimated optimizer peak of {peak} bytes"
            )

    # All Critic caches survive until Pass 2 consumes each cohort, before its Actor backward.
    total_cache = int(round_work.cache.sum())
    # Only immutable layouts survive across cohorts and optimizer epochs.
    # Charge all of them even to the first batch and the optimizer peak.
    cache_layout = memory.triton_attention and isinstance(model, _PreparedHistoryModel)
    if cache_layout:
        layout_bytes = sum(
            memory.history_layout_bytes(item.history_rows, item.block.positions[-1], item.history_pool_rows)
            for item in work
        )
        peak += layout_bytes
        if peak > budget_bytes:
            raise RLOOError("Training memory budget cannot fit optimizer and cached history layouts")
        total_cache += layout_bytes
    if total_cache >= budget_bytes:
        raise RLOOError("Training memory budget cannot fit history and cached Critic inputs")

    history = _plan_history(work, memory, budget_bytes - total_cache)
    pending_cache = total_cache
    can_retain = (
        memory.triton_attention and not memory.history_pool_pads_keys
        and (not isinstance(model, _HistoryGradModel) or model.history_requires_grad())
    )
    cohorts = []
    start = 0
    for history_batch in history:
        cohort = work[start:history_batch.stop]
        longest = max(item.block.positions[-1] for item in cohort)
        steps = sum(item.block.positions[-1] for item in cohort)
        history_rows = sum(item.history_rows for item in cohort)
        pool_rows = sum(item.history_pool_rows for item in cohort)
        resident = memory.history_resident_bytes(len(cohort), longest)
        activation = memory.history_activation_bytes(
            len(cohort), longest, history_rows, steps, pool_rows,
        ) if can_retain and steps and any(item.has_signal for item in cohort) else 0
        first, last = cohort[0].start, cohort[-1].stop
        critic_positions = np.flatnonzero(round_work.shapes[5, first:last]) + first
        critic_resident = resident + total_cache
        if memory.triton_attention:
            pending_cache -= int(round_work.cache[first:last].sum())

        def _plan_actor_batches(
            actor_res: int, current_cohort: Sequence[_RecipeEpisodeWork[Step]] = cohort,
        ) -> list[_ActorBatch[Step]] | None:
            groups = _actor_groups(current_cohort, round_work.actor, use_character_groups)
            planned: list[_ActorBatch[Step]] = []
            for group in groups:
                group_shapes = round_work.shapes[:, group].T
                cuts = memory.plan_scenes(group_shapes, resident_bytes=actor_res, budget_bytes=budget_bytes)
                if cuts is None:
                    return None
                packed = round_work.pack(group, cuts)
                offset = 0
                for blocks, cut in zip(packed, cuts, strict=True):
                    chunk = group_shapes[offset:cut.stop]
                    features = (
                        float(chunk[:, 2].sum()),
                        float(chunk[:, 6].sum()),
                        float(chunk[:, 3].sum() + chunk[:, 7].sum()),
                    )
                    planned.append(_ActorBatch(blocks, (), cut.peak_bytes, features))
                    offset = cut.stop
            return planned

        actor_batches: list[_ActorBatch[Step]] = []
        if round_work.actor[first:last].any():
            actor_resident = resident + pending_cache
            batches = _plan_actor_batches(actor_resident + activation)
            if batches is None and activation:
                activation = 0
                batches = _plan_actor_batches(actor_resident)
            if batches is None:
                raise RLOOError("Training memory budget cannot fit a policy batch and cached Critic inputs")
            actor_batches = batches
        start = history_batch.stop

        critic_shapes = round_work.shapes[:, critic_positions].T
        critic_plan = memory.plan_critic(
            critic_shapes, resident_bytes=critic_resident + activation, budget_bytes=budget_bytes,
        ) if critic_positions.size else ()
        if critic_plan is None and activation:
            activation = 0
            critic_plan = memory.plan_critic(
                critic_shapes, resident_bytes=critic_resident, budget_bytes=budget_bytes,
            )
        for actor_batch in actor_batches:
            peak = max(peak, actor_batch.peak_bytes)
        if critic_plan is None:
            raise RLOOError("Training memory budget cannot fit Critic batch and cached inputs")
        critic_features: list[tuple[float, float, float]] = []
        c_offset = 0
        for batch in critic_plan:
            peak = max(peak, batch.peak_bytes)
            chunk = critic_shapes[c_offset:batch.stop]
            tokens = chunk[:, 5]
            critic_features.append((
                float(tokens.sum()),
                float(chunk[:, 13].sum()),
                float((tokens * tokens).sum()),
            ))
            c_offset = batch.stop
        history_peak = history_batch.peak_bytes + total_cache
        if total_cache and history_peak > budget_bytes:
            raise RLOOError("Training memory budget cannot fit history and cached Critic inputs")
        peak = max(peak, history_peak)
        history_features = (
            float(history_rows + pool_rows),
            float(len(cohort) * memory.history_slots * longest),
        )
        cohorts.append(_RecipeCohort(
            tuple(row.block for row in cohort),
            tuple(actor_batches),
            round_work.pack(critic_positions, critic_plan), retain_history=bool(activation),
            cache_history_layout=cache_layout, critic_features=tuple(critic_features),
            history_features=history_features,
        ))
    return _RecipeMemoryPlan(tuple(cohorts), peak)


def _critic_value_report[Step: RLOOStep](
    entries: Sequence[tuple[_Block[Step], _CriticEpisode]], td_targets: Mapping[int, tuple[float, ...]],
    logits: torch.Tensor, weight: float, scales: tuple[float, float], prediction: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # All blocks in this device batch share phase weights and normalization.
    targets = [
        (td_targets[block.episode.index][pos], data.mc_targets[pos], float(data.credit[pos].in_combat))
        for block, data in entries for pos in block.positions
    ]
    target_td, target_mc, combat = to_device(np.asarray(targets, dtype=np.float32), logits.device).unbind(1)
    ce = hl_gauss_cross_entropy(logits, target_td)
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
    *, debug_validation: bool, audit_behavior: bool,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales, device: torch.device,
    lag_diagnostics: LagDiagnostics | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    # Only the audit needs original block boundaries. The optimizer and metrics
    # consume sums, with episode and phase normalizations applied per choice.
    columns: list[tuple[float, ...]] = []
    for block in blocks:
        episode = block.episode
        credit = episode.critic.credit if episode.critic is not None else None
        adv = advantages_by_episode.get(episode.index)
        need_logs = audit_behavior or (episode.policy_signal and options.uses_importance_ratio)
        for pos in block.positions:
            if not episode.choices[pos]:
                continue
            combat = credit is None or credit[pos].in_combat
            scale = policy_scales.combat_policy if combat else policy_scales.between_policy
            if options.policy_reduction == "episodeSum":
                scale = episode.policy_scale
            entropy_scale = policy_scales.combat_entropy if combat else policy_scales.between_entropy
            columns.append((
                float(combat), episode.advantage if adv is None else adv[pos],
                episode.behavior_logs[pos] if need_logs else 0.0,
                float(episode.policy_signal), scale if episode.policy_signal else 0.0,
                entropy_scale if episode.policy_signal else 0.0, float(episode.lag),
            ))

    current, differences, ent = (column.float() for column in losses)
    if debug_validation:
        covered = sum(block.episode.covered[pos] for block in blocks for pos in block.positions)
        if current.shape != (len(columns),) or ent.shape != current.shape or differences.shape != (covered,):
            raise RLOOError("RLOO model results must correspond to requested choices and covered decisions")

    zero = torch.zeros((), dtype=torch.float32, device=device)
    policy_loss = zero
    combat_ent_sum = between_ent_sum = combat_prob_sum = between_prob_sum = zero
    combat_choice_count = between_choice_count = zero
    kl_sum = kl_count = clip_sum = clip_denom = zero
    errors = None
    difference_loss = differences.sum() * difference_scale if differences.numel() else zero
    if columns:
        metadata = to_device(np.asarray(columns, dtype=np.float32).T, device)
        combat_mask, adv, behavior, signal, p_scale, ent_scale, lag = metadata.unbind(0)
        between_mask = 1.0 - combat_mask
        probs = current.detach().clamp_max(0.0).exp()
        combat_choice_count = combat_mask.sum()
        between_choice_count = between_mask.sum()
        combat_ent_sum = (ent.detach() * combat_mask).sum()
        between_ent_sum = (ent.detach() * between_mask).sum()
        combat_prob_sum = (probs * combat_mask).sum()
        between_prob_sum = (probs * between_mask).sum()

        if any(block.episode.policy_signal for block in blocks):
            if options.policy_objective == "cispo" and options.effective_cispo_clip_high is not None:
                eps_high = options.effective_cispo_clip_high
                log_ratio = (current - behavior).clamp(-_MAX_PPO_LOG_RATIO, _MAX_PPO_LOG_RATIO)
                ratio = log_ratio.exp()
                # Strict MiniMax-M1 / ScaleRL CISPO: lower bound 0 prevents negative-advantage over-penalization.
                weight = ratio.detach().clamp(0.0, 1.0 + eps_high)
                if lag_diagnostics is not None:
                    lag_diagnostics.add(
                        lag, signal, adv, log_ratio, ratio, weight,
                        {block.episode.lag for block in blocks if block.episode.policy_signal},
                    )
                per_step_policy = -weight * adv * current
                delta = ratio.detach() - 1.0
                kl_sum = ((delta - log_ratio.detach()) * signal).sum()
                kl_count = signal.sum()
                active_adv = (adv.abs() > 0.0) * signal
                clip_sum = ((ratio.detach() > 1.0 + eps_high) * active_adv).sum()
                clip_denom = active_adv.sum()
            elif options.ppo_clip_epsilon is not None:
                eps = options.ppo_clip_epsilon
                log_ratio = (current - behavior).clamp(-_MAX_PPO_LOG_RATIO, _MAX_PPO_LOG_RATIO)
                ratio = log_ratio.exp()
                per_step_policy = -torch.minimum(ratio * adv, ratio.clamp(1.0 - eps, 1.0 + eps) * adv)
                delta = ratio.detach() - 1.0
                kl_sum = ((delta - log_ratio.detach()) * signal).sum()
                kl_count = signal.sum()
                active_adv = (adv.abs() > 0.0) * signal
                clip_sum = ((delta.abs() > eps) * active_adv).sum()
                clip_denom = active_adv.sum()
            else:
                per_step_policy = -current * adv
            policy_loss = (per_step_policy * p_scale).sum()
            if options.entropy_enabled:
                policy_loss = policy_loss - (ent * ent_scale).sum()

        if audit_behavior:
            errors = (current.detach() - behavior).abs()
            errors = torch.where(torch.isfinite(errors), errors, float("inf"))

    total = policy_loss + options.difference_weight * difference_loss
    return total, torch.stack((
        total.detach(), policy_loss.detach(), difference_loss.detach(),
        combat_ent_sum, between_ent_sum, combat_prob_sum, between_prob_sum,
        combat_choice_count, between_choice_count,
        kl_sum, kl_count, clip_sum, clip_denom,
    )).unsqueeze(0), errors


@dataclass(slots=True)
class _CohortAdjoint[Step: RLOOStep]:
    model: RLOOModel[Step]
    queries: tuple[tuple[Sequence[Step], int], ...]
    episode_indices: dict[int, int]
    readouts: list[torch.Tensor]
    cotangents: list[torch.Tensor | None]
    prepared_history: object | None = None
    graph_readouts: list[torch.Tensor] | None = None
    prepare_delta: int = 0
    prepare_peak: int = 0
    prepare_retries: int = 0

    @classmethod
    def prepare(
        cls, model: RLOOModel[Step], cohort: _RecipeCohort[Step], *, debug_validation: bool, retain_graph: bool,
        track_memory: bool = False,
    ) -> _CohortAdjoint[Step]:
        episodes = cohort.episodes
        queries = tuple((block.episode.steps, block.positions[-1]) for block in episodes)
        base_bytes = retries_start = prepare_peak = prepare_delta = prepare_retries = 0
        if track_memory:
            base_bytes = memory_active()
            retries_start = memory_alloc_retries()
            sample_memory_peak()
        # The outer frozen Critic pass stays detached. Only the history graph
        # needs to survive, and its detached readouts share the same storage.
        with torch.set_grad_enabled(retain_graph):
            if isinstance(model, _PreparedHistoryModel):
                prepared_history = cohort.prepared_history
                if prepared_history is None:
                    prepared_history = model.prepare_history_batch(queries)
                    if cohort.cache_history_layout:
                        cohort.prepared_history = prepared_history
                raw_readouts = model.encode_prepared_history(prepared_history)
            else:
                prepared_history = None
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
        indices = {block.episode.index: index for index, block in enumerate(episodes)}
        return cls(
            model, queries, indices, readouts, [None] * len(episodes),
            prepared_history, raw_readouts if retain_graph else None,
            prepare_delta, prepare_peak, prepare_retries,
        )

    def select(
        self, blocks: Sequence[_Block[Step]], positions: Sequence[torch.Tensor], *, requires_grad: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        selected: list[torch.Tensor] = []
        for block, rows in zip(blocks, positions, strict=True):
            part = self.readouts[self.episode_indices[block.episode.index]][rows].detach()
            if requires_grad and block.has_signal:
                part.requires_grad_(True)
            selected.append(part)
        return tuple(selected)

    def accumulate(
        self, blocks: Sequence[_Block[Step]], positions: Sequence[torch.Tensor], leaves: Sequence[torch.Tensor],
    ) -> list[torch.Tensor]:
        updated: list[torch.Tensor] = []
        for block, rows, leaf in zip(blocks, positions, leaves, strict=True):
            if not block.has_signal or leaf.grad is None:
                continue
            index = self.episode_indices[block.episode.index]
            total = self.cotangents[index]
            if total is None:
                total = torch.zeros_like(self.readouts[index])
                self.cotangents[index] = total
            total.index_add_(0, rows, leaf.grad.detach().float())
            updated.append(total)
        return updated

    def backward_history(self) -> torch.Tensor | None:
        if not any(value is not None for value in self.cotangents):
            return None
        if self.graph_readouts is not None:
            readouts, self.graph_readouts = self.graph_readouts, None
        elif self.prepared_history is not None and isinstance(self.model, _PreparedHistoryModel):
            readouts = self.model.encode_prepared_history(self.prepared_history)
        else:
            readouts = self.model.training_history_readouts(self.queries)
        active_readouts: list[torch.Tensor] = []
        active_cotangents: list[torch.Tensor] = []
        for readout, cotangent in zip(readouts, self.cotangents, strict=True):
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
class _CriticForward:
    logits: torch.Tensor
    prediction: torch.Tensor
    leaves: tuple[torch.Tensor, ...]
    base_bytes: int = 0
    fwd_peak: int = 0
    retries_start: int = 0


type _CriticCache = dict[tuple[int, int], tuple[object, tuple[torch.Tensor, ...]]]


def _single_pass_critic(plan: _RecipeMemoryPlan, options: RLOOOptions) -> bool:
    # GAE needs complete episodes. The planner charges for only one live Critic
    # graph, so never carry an earlier graph into another batch or cohort.
    return options.update_epochs == 1 and len(plan.cohorts) == 1 and len(plan.cohorts[0].critic_batches) == 1


def _collect_critic_credit_and_targets[Step: RLOOStep](
    model: _CriticRLOOModel[Step], memory_plan: _RecipeMemoryPlan[Step], options: RLOOOptions,
    *, debug_validation: bool, device: torch.device, visible_round: VisibleRound | None = None,
    calibrator: MemoryCalibrator | None = None,
) -> tuple[
    dict[int, list[float]], dict[int, CriticCreditResult], _CohortAdjoint[Step] | None, _CriticCache, int,
]:
    """Compute frozen Critic values once per round to derive two-timescale GAE/V-trace and TD(lambda) targets."""
    values: dict[int, list[float]] = {}
    episode_ratios: dict[int, list[float]] = {}
    reused_adjoint: _CohortAdjoint[Step] | None = None
    cached_batches: _CriticCache = {}
    caching_model = model if isinstance(model, _CachingCriticRLOOModel) else None
    vtrace_log_probs_model = model if isinstance(model, _PolicyLogProbsModel) else None
    prefetch_model = (
        model if vtrace_log_probs_model is not None and isinstance(model, _PrefetchTrainingModel) else None
    )
    predictions: list[torch.Tensor] = []
    spans: list[tuple[int, int]] = []
    vtrace_logps: list[torch.Tensor] = []
    vtrace_spans: list[tuple[_Episode[Step], tuple[int, ...]]] = []
    single_cohort = len(memory_plan.cohorts) == 1
    single_pass = _single_pass_critic(memory_plan, options)
    train_history = single_pass and (not isinstance(model, _HistoryGradModel) or model.history_requires_grad())
    use_vtrace = options.vtrace_rho_bar is not None
    cohort_vtrace_jobs: list[list[tuple[tuple[_Block[Step], ...], tuple[TrainingLossRequest[Step], ...]]]] = []
    for cohort in memory_plan.cohorts:
        jobs: list[tuple[tuple[_Block[Step], ...], tuple[TrainingLossRequest[Step], ...]]] = []
        if cohort.critic_batches:
            cohort_vtrace_eps: set[int] = set()
            for block in cohort.episodes:
                if block.episode.critic is not None:
                    values[block.episode.index] = []
                    if use_vtrace and block.episode.lag >= options.vtrace_min_lag:
                        episode_ratios[block.episode.index] = [1.0] * len(block.episode.steps)
                        cohort_vtrace_eps.add(block.episode.index)
            if cohort_vtrace_eps:
                for actor_batch in cohort.batches:
                    batch_blocks: list[_Block[Step]] = []
                    batch_requests: list[TrainingLossRequest[Step]] = []
                    for block in actor_batch.blocks:
                        episode = block.episode
                        if episode.index not in cohort_vtrace_eps:
                            continue
                        data = episode.critic
                        assert data is not None
                        # V-trace only consumes ratios inside combat spans (critic_credit.py).
                        combat_positions = tuple(
                            pos for pos in block.positions if episode.choices[pos] and data.credit[pos].in_combat
                        )
                        if not combat_positions:
                            continue
                        batch_blocks.append(_Block(episode, combat_positions))
                        batch_requests.append(
                            (episode.steps, combat_positions, (True,) * len(combat_positions), False)
                        )
                    if batch_blocks:
                        jobs.append((tuple(batch_blocks), tuple(batch_requests)))
        cohort_vtrace_jobs.append(jobs)

    has_vtrace_prefetch = prefetch_model is not None and any(cohort_vtrace_jobs)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rloo-vtrace") if has_vtrace_prefetch else None
    pending_vtrace: Future[object] | None = None
    try:
        with torch.enable_grad() if single_pass else _frozen_forward(model):
            for cohort_index, (cohort, vtrace_jobs) in enumerate(
                zip(memory_plan.cohorts, cohort_vtrace_jobs, strict=True),
            ):
                if not cohort.critic_batches:
                    continue
                if executor is not None and prefetch_model is not None and vtrace_jobs:
                    pending_vtrace = executor.submit(prefetch_model.prepare_training_batch, vtrace_jobs[0][1])
                track_mem = calibrator is not None and device.type == "cuda"
                total_vram = memory_device_total() if track_mem else 0
                adjoint = _CohortAdjoint.prepare(
                    model, cohort, debug_validation=debug_validation, retain_graph=single_cohort and cohort.retain_history,
                    track_memory=track_mem,
                )
                if vtrace_jobs:
                    with torch.no_grad():
                        for job_index, (vtrace_blocks, vtrace_requests) in enumerate(vtrace_jobs):
                            prepared_vtrace = None
                            if pending_vtrace is not None:
                                prepared_vtrace = pending_vtrace.result()
                                pending_vtrace = None
                            if executor is not None and prefetch_model is not None and job_index + 1 < len(vtrace_jobs):
                                pending_vtrace = executor.submit(
                                    prefetch_model.prepare_training_batch, vtrace_jobs[job_index + 1][1],
                                )
                            vtrace_pos = pack_indices_to_device([b.positions for b in vtrace_blocks], device)
                            vtrace_readouts = adjoint.select(vtrace_blocks, vtrace_pos, requires_grad=False)
                            if vtrace_log_probs_model is not None:
                                logps = vtrace_log_probs_model.training_policy_log_probs(
                                    vtrace_requests, readout_rows=vtrace_readouts, prepared=prepared_vtrace,
                                )
                            else:
                                logps = model.training_batch_losses(
                                    vtrace_requests, readout_rows=vtrace_readouts,
                                ).log_probs
                            expected_count = sum(len(b.positions) for b in vtrace_blocks)
                            if logps.shape != (expected_count,):
                                raise RLOOError("Invalid frozen vtrace log probabilities")
                            vtrace_logps.append(logps.detach().float())
                            vtrace_spans.extend((b.episode, b.positions) for b in vtrace_blocks)
                for batch_index, blocks in enumerate(cohort.critic_batches):
                    entries = tuple((block, data) for block in blocks if (data := block.episode.critic) is not None)
                    assert len(entries) == len(blocks)
                    positions = pack_indices_to_device([block.positions for block in blocks], device)
                    c_base = c_retries0 = c_fwd_peak = 0
                    if track_mem:
                        c_base = memory_active()
                        c_retries0 = memory_alloc_retries()
                        sample_memory_peak()
                    selected = adjoint.select(blocks, positions, requires_grad=train_history)
                    requests = tuple(block.request for block in blocks)
                    private = tuple(data.inputs[position] for block, data in entries for position in block.positions)
                    if caching_model is not None:
                        logits, cached = caching_model.training_critic_values_and_cache(
                            requests, readout_rows=selected, critic_inputs=private,
                            visible_round=visible_round, compare_visible=debug_validation,
                        )
                        if not single_pass:
                            cached_batches[(cohort_index, batch_index)] = cached, positions
                    else:
                        logits = model.training_critic_values(requests, readout_rows=selected, critic_inputs=private)
                    if logits.ndim != 2 or logits.shape[0] != len(private) or logits.shape[1] < 2:
                        raise RLOOError("Invalid frozen critic predictions")
                    prediction = hl_gauss_expected_value(logits.detach())
                    if track_mem:
                        c_fwd_peak = sample_memory_peak()
                        if not single_pass and calibrator is not None and batch_index < len(cohort.critic_features):
                            calibrator.observe(
                                "critic", cohort.critic_features[batch_index],
                                base_bytes=c_base, peak_bytes=c_fwd_peak,
                                retries_delta=memory_alloc_retries() - c_retries0,
                                total_vram_bytes=total_vram,
                                update_weights=False,
                            )
                    if single_pass:
                        cached_batches[(cohort_index, batch_index)] = (
                            _CriticForward(logits, prediction, selected, c_base, c_fwd_peak, c_retries0),
                            positions,
                        )
                    predictions.append(prediction)
                    spans.extend((block.episode.index, len(block.positions)) for block in blocks)
                if single_cohort:
                    reused_adjoint = adjoint
                else:
                    del adjoint
    finally:
        if pending_vtrace is not None:
            pending_vtrace.cancel()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    if predictions or vtrace_logps:
        combined = [*predictions, *vtrace_logps]
        packed = combined[0] if len(combined) == 1 else torch.cat(combined)
        ordered = cast(list[float], packed.cpu().tolist())
        pred_count = sum(count for _, count in spans)
        if not all(map(isfinite, ordered[:pred_count])):
            raise RLOOError("Invalid frozen critic predictions")
        if not all(map(isfinite, ordered[pred_count:])):
            raise RLOOError("Invalid frozen vtrace log probabilities")
        offset = 0
        for index, count in spans:
            values[index].extend(ordered[offset:offset + count])
            offset += count
        for ep, combat_positions in vtrace_spans:
            target_ratios = episode_ratios[ep.index]
            for pos, lp in zip(combat_positions, ordered[offset:offset + len(combat_positions)], strict=True):
                diff = max(-_MAX_PPO_LOG_RATIO, min(_MAX_PPO_LOG_RATIO, lp - ep.behavior_logs[pos]))
                target_ratios[pos] = exp(diff)
            offset += len(combat_positions)

    plans: dict[int, CriticCreditResult] = {}
    rho_bar = options.vtrace_rho_bar if options.vtrace_rho_bar is not None else 1.0
    c_bar = options.effective_vtrace_c_bar if options.effective_vtrace_c_bar is not None else rho_bar
    for cohort in memory_plan.cohorts:
        for block in cohort.episodes:
            episode = block.episode
            if (data := episode.critic) is not None:
                plans[episode.index] = critic_credit_and_targets(
                    data.credit, values[episode.index], score=data.score, group_advantage=episode.advantage,
                    combat_lambda=options.combat_lambda, between_combat_lambda=options.between_combat_lambda,
                    credit_weight=options.critic_credit_weight,
                    combat_credit_weight=options.combat_credit_weight,
                    between_combat_credit_weight=options.between_combat_credit_weight,
                    ratios=episode_ratios.get(episode.index),
                    vtrace_rho_bar=rho_bar,
                    vtrace_c_bar=c_bar,
                )
    return values, plans, reused_adjoint, cached_batches, len(episode_ratios)


def _finalize_critic_credit[Step: RLOOStep](
    memory_plan: _RecipeMemoryPlan[Step],
    values: Mapping[int, Sequence[float]],
    plans: Mapping[int, CriticCreditResult],
    options: RLOOOptions,
    *,
    diagnostics: CreditDiagnostics,
    gae_factors: tuple[float, float] = (1.0, 1.0),
) -> tuple[dict[int, tuple[float, ...]], dict[int, tuple[float, ...]]]:
    combat_weight, between_weight = options.critic_credit_weights
    combat_factor, between_factor = gae_factors
    rescale = (combat_factor != 1.0 and combat_weight != 0.0) or (between_factor != 1.0 and between_weight != 0.0)
    raw_advantages: dict[int, tuple[float, ...]] = {}
    td_targets: dict[int, tuple[float, ...]] = {}
    for cohort in memory_plan.cohorts:
        for block in cohort.episodes:
            episode = block.episode
            if (data := episode.critic) is None:
                continue
            plan = plans[episode.index]
            if rescale:
                blended = blend_credit_advantages(
                    data.credit, episode.advantage, plan.gae,
                    combat_weight=combat_weight, between_combat_weight=between_weight,
                    combat_gae_factor=combat_factor, between_combat_gae_factor=between_factor,
                )
                plan = replace(plan, advantages=blended)
            diagnostics.add(episode, values[episode.index], plan, options)
            raw_advantages[episode.index] = plan.advantages
            td_targets[episode.index] = plan.value_targets
    return raw_advantages, td_targets


def _cohort_critic_backward[Step: RLOOStep](
    model: _CriticRLOOModel[Step],
    cohort: _RecipeCohort[Step], adjoint: _CohortAdjoint[Step],
    options: RLOOOptions, critic_scales: tuple[float, float], td_targets: Mapping[int, tuple[float, ...]],
    *, debug_validation: bool, device: torch.device, train_history: bool, cohort_index: int = 0,
    cached_critic_batches: _CriticCache | None = None, visible_round: VisibleRound | None = None,
    calibrator: MemoryCalibrator | None = None,
) -> tuple[list[torch.Tensor], bool]:
    """Train HL-Gauss Critic cross-entropy against TD(lambda) targets in bounded device batches."""
    caching_model = model if isinstance(model, _CachingCriticRLOOModel) else None
    track_mem = calibrator is not None and device.type == "cuda"
    total_vram = memory_device_total() if track_mem else 0
    reports: list[torch.Tensor] = []
    did_backward = False
    for batch_index, blocks in enumerate(cohort.critic_batches):
        entries = tuple((block, data) for block in blocks if (data := block.episode.critic) is not None)
        assert len(entries) == len(blocks)
        cached = cached_critic_batches.pop((cohort_index, batch_index), None) if cached_critic_batches is not None else None
        positions = cached[1] if cached is not None else pack_indices_to_device([block.positions for block in blocks], device)
        c_base = c_retries0 = c_fwd_peak = 0
        try:
            if cached is not None and isinstance(cached[0], _CriticForward):
                fwd = cached[0]
                logits, prediction, leaves = fwd.logits, fwd.prediction, fwd.leaves
                if track_mem:
                    c_base, c_fwd_peak, c_retries0 = fwd.base_bytes, fwd.fwd_peak, fwd.retries_start
                    sample_memory_peak()
            else:
                if track_mem:
                    c_base = memory_active()
                    c_retries0 = memory_alloc_retries()
                    sample_memory_peak()
                leaves = adjoint.select(blocks, positions, requires_grad=train_history)
                requests = tuple(block.request for block in blocks)
                private = tuple(data.inputs[position] for block, data in entries for position in block.positions)
                if cached is not None and caching_model is not None:
                    logits = caching_model.training_critic_values_cached(
                        cached[0], requests, readout_rows=leaves, critic_inputs=private,
                    )
                elif visible_round is not None:
                    # Later epochs keep behavior H but refresh hidden anchors and history.
                    logits = model.training_critic_values(
                        requests, readout_rows=leaves, critic_inputs=private, visible_round=visible_round,
                    )
                else:
                    logits = model.training_critic_values(requests, readout_rows=leaves, critic_inputs=private)
                if logits.ndim != 2 or logits.shape[0] != len(private) or logits.shape[1] < 2:
                    raise RLOOError("Invalid critic logits shape")
                prediction = hl_gauss_expected_value(logits.detach())
            total, stats = _critic_value_report(
                entries, td_targets, logits, options.critic_value_weight, critic_scales, prediction,
            )
            if debug_validation and (not bool(torch.isfinite(total).item()) or not bool(torch.all(torch.isfinite(stats)).item())):
                raise RLOOError("Nonfinite RLOO objective or metrics")
            if total.requires_grad:
                total.backward()
                did_backward = True
            cotangents = adjoint.accumulate(blocks, positions, leaves)
            if debug_validation and not all(bool(torch.all(torch.isfinite(c)).item()) for c in cotangents):
                raise RLOOError("Nonfinite RLOO history cotangent")
            if track_mem and calibrator is not None and batch_index < len(cohort.critic_features):
                peak = max(c_fwd_peak, sample_memory_peak())
                calibrator.observe(
                    "critic", cohort.critic_features[batch_index],
                    base_bytes=c_base, peak_bytes=peak,
                    retries_delta=memory_alloc_retries() - c_retries0,
                    total_vram_bytes=total_vram,
                )
            reports.append(stats)
        finally:
            del cached
    return reports, did_backward


def _differentiate_device_batch[Step: RLOOStep](
    blocks: tuple[_Block[Step], ...],
    difference_scale: float, options: RLOOOptions, adjoint: _CohortAdjoint[Step],
    *, pcgrad_stops: tuple[int, ...], debug_validation: bool, audit_behavior: bool, train_history: bool,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales, device: torch.device,
    lag_diagnostics: LagDiagnostics | None,
    prepared_batch: object | None = None,
) -> tuple[torch.Tensor, bool, float | None, torch.Tensor | None]:
    positions = pack_indices_to_device([block.positions for block in blocks], device)
    requests = tuple(block.request for block in blocks)

    model = adjoint.model
    has_diff_request = any(req[3] for req in requests)
    pcgrad_model = model if isinstance(model, _PCGradModel) and model.supports_pcgrad else None
    use_pcgrad = (
        pcgrad_model is not None
        and options.difference_grad_cap is not None
        and options.difference_grad_cap > 0
        and has_diff_request
    )

    def report(
        readouts: Sequence[torch.Tensor], stats_sink: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        extra = {"prepared": prepared_batch} if prepared_batch is not None else {}
        if stats_sink is not None and pcgrad_model is not None:
            losses = pcgrad_model.training_batch_losses(
                requests, readout_rows=readouts,
                pcgrad_cap=options.difference_grad_cap, pcgrad_stats_sink=stats_sink,
                pcgrad_stops=pcgrad_stops, **extra,
            )
        else:
            losses = model.training_batch_losses(requests, readout_rows=readouts, **extra)
        return _batch_report(
            blocks, losses, difference_scale, options,
            debug_validation=debug_validation, audit_behavior=audit_behavior,
            advantages_by_episode=advantages_by_episode,
            policy_scales=policy_scales, device=device, lag_diagnostics=lag_diagnostics,
        )

    did_backward = False
    pcgrad_stats: torch.Tensor | None = None
    total_finite = True
    cotangents_finite = True
    actor_signal = any(block.has_actor_signal for block in blocks)
    if not actor_signal:
        with torch.no_grad():
            _, values, audit_errors = report(adjoint.select(blocks, positions, requires_grad=False))
    else:
        leaves = adjoint.select(blocks, positions, requires_grad=train_history)
        stats_sink: list[torch.Tensor] | None = [] if use_pcgrad else None
        total, values, audit_errors = report(leaves, stats_sink)
        if debug_validation:
            total_finite = bool(torch.isfinite(total).item())
        if total.requires_grad and total_finite:
            total.backward()
            did_backward = True
            cotangents = adjoint.accumulate(blocks, positions, leaves)
            if debug_validation:
                cotangents_finite = all(bool(torch.all(torch.isfinite(c)).item()) for c in cotangents)
        if stats_sink:
            pcgrad_stats = torch.sum(torch.stack(stats_sink), dim=0)

    max_error: float | None = None
    if audit_errors is not None:
        # The packed choice axis includes stale groups for PPO. Consume their
        # offsets too, but never compare them with the current policy.
        remaining = iter(cast(list[float], audit_errors.cpu().tolist()))
        for block in blocks:
            episode = block.episode
            worst, position = max(
                ((next(remaining), pos) for pos in block.positions if episode.choices[pos]),
                key=lambda pair: pair[0], default=(0.0, -1),
            )
            if episode.lag or position < 0:
                continue
            max_error = worst if max_error is None else max(max_error, worst)
            if worst > options.behavior_log_probability_tolerance:
                raise RLOOBehaviorAuditError(
                    episode.index, position, sum(episode.choices[:position]),
                    worst, options.behavior_log_probability_tolerance, batch_context=_batch_context(blocks),
                )
    if debug_validation:
        if not total_finite:
            raise RLOOError("Nonfinite RLOO objective or metrics")
        if not cotangents_finite:
            raise RLOOError("Nonfinite RLOO history cotangent")
        if not bool(torch.all(torch.isfinite(values)).item()):
            raise RLOOError("Nonfinite RLOO objective or metrics")
    return values, did_backward, max_error, pcgrad_stats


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


def _publish_update(model: nn.Module, optimizer: AnyOptimizer) -> None:
    saved_params = _snapshot(dict(model.named_parameters()))
    if isinstance(optimizer, MoonlightOptimizer):
        saved_lr = optimizer.learning_rate
        saved_opt = _snapshot(optimizer.state_views())
    else:
        saved_lr = None
        saved_opt = deepcopy(optimizer.state_dict())
    try:
        optimizer.step()
        clear_cache = getattr(model, "_clear_frozen_cache", None)
        if callable(clear_cache):
            clear_cache()
        params_list = [param.detach() for param in model.parameters()]
        if not _all_finite(params_list + _optimizer_state_tensors(optimizer)):
            raise RLOOError("Nonfinite RLOO optimizer update")
        _refresh_training_weights(model)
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
    """Materialize the end-of-epoch statistics at a single measurable boundary."""
    if not batches:
        return []
    rows = torch.stack(batches).sum(dim=0, keepdim=True) if reduce else torch.cat(batches, dim=0)
    return cast(list[list[float]], rows.cpu().tolist())


def _compute_update[Step: RLOOStep](
    model: RLOOModel[Step], episodes: Sequence[_Episode[Step]], *, group_count: int, tied_groups: int,
    policy_decisions: int, options: RLOOOptions, debug_validation: bool,
    memory_plan: _RecipeMemoryPlan[Step], critic_model: _CriticRLOOModel[Step] | None, first_epoch: bool,
    advantages_by_episode: Mapping[int, tuple[float, ...]],
    td_targets: Mapping[int, tuple[float, ...]],
    policy_scales: _PolicyScales,
    device: torch.device,
    reused_adjoint: _CohortAdjoint[Step] | None = None,
    cached_critic_batches: _CriticCache | None = None, visible_round: VisibleRound | None = None,
    fixed_critic_scales: tuple[float, float] | None = None,
    fixed_difference_scale: float | None = None,
    lag_diagnostics: LagDiagnostics | None,
    stats_out: dict[str, object] | None = None,
    calibrator: MemoryCalibrator | None = None,
) -> tuple[RLOOMetrics, bool]:
    """Accumulate gradients over all device batches at the frozen learner weights."""
    audit_behavior = debug_validation and first_epoch and policy_decisions > 0
    policy_objective_decisions = 0
    difference_decisions = sum(sum(episode.covered) for episode in episodes)
    policy_and_difference = 0
    difference_scale = (
        fixed_difference_scale if fixed_difference_scale is not None
        else (1 / difference_decisions if difference_decisions else 0.0)
    )
    combat_mc_targets: list[float] = []
    between_mc_targets: list[float] = []
    if critic_model is not None:
        for episode in episodes:
            if (data := episode.critic) is not None:
                for target, step in zip(data.mc_targets, data.credit, strict=True):
                    (combat_mc_targets if step.in_combat else between_mc_targets).append(target)
    combat_count, between_count = len(combat_mc_targets), len(between_mc_targets)
    critic_decisions = combat_count + between_count
    if fixed_critic_scales is not None:
        critic_scales = fixed_critic_scales
    else:
        critic_scale = 1 / critic_decisions if critic_decisions else 0.0
        critic_scales = (critic_scale, critic_scale)
        if options.critic_value_reduction == "balancedByPhase" and combat_count and between_count:
            critic_scales = (0.5 / combat_count, 0.5 / between_count)

    train_history = model.history_requires_grad() if isinstance(model, _HistoryGradModel) else True
    has_signal_grad = False
    metrics_batches: list[torch.Tensor] = []
    critic_batches: list[torch.Tensor] = []
    pcgrad_batches: list[torch.Tensor] = []
    max_error: float | None = None
    device_batches = critic_device_batches = multi_episode_batches = max_width = adjoint_cohorts = 0
    prefetch_model = model if isinstance(model, _PrefetchTrainingModel) else None
    has_overlap = prefetch_model is not None and any(
        len(cohort.batches) > 1 or (critic_model is not None and bool(cohort.critic_batches) and bool(cohort.batches))
        for cohort in memory_plan.cohorts
    )
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rloo-prefetch") if has_overlap else None
    pending_future: Future[object] | None = None
    track_mem = calibrator is not None and device.type == "cuda"
    total_vram = memory_device_total() if track_mem else 0
    try:
        for cohort_index, cohort in enumerate(memory_plan.cohorts):
            if cohort_index == 0 and reused_adjoint is not None:
                adjoint = reused_adjoint
            else:
                with nullcontext() if cohort.retain_history else _frozen_forward(model, history_only=True):
                    adjoint = _CohortAdjoint.prepare(
                        model, cohort, debug_validation=debug_validation, retain_graph=cohort.retain_history,
                        track_memory=track_mem,
                    )
            if executor is not None and prefetch_model is not None and cohort.batches:
                first_batch = cohort.batches[0]
                first_requests = tuple(block.request for block in first_batch.blocks)
                pending_future = executor.submit(prefetch_model.prepare_training_batch, first_requests)
            if critic_model is not None and cohort.critic_batches:
                value_reports, did_bwd = _cohort_critic_backward(
                    critic_model, cohort, adjoint, options, critic_scales, td_targets,
                    debug_validation=debug_validation, device=device, train_history=train_history,
                    cohort_index=cohort_index, cached_critic_batches=cached_critic_batches, visible_round=visible_round,
                    calibrator=calibrator,
                )
                has_signal_grad = has_signal_grad or did_bwd
                critic_batches.extend(value_reports)
                critic_device_batches += len(cohort.critic_batches)
            for block in cohort.episodes:
                episode = block.episode
                if episode.policy_signal:
                    weights = advantages_by_episode.get(episode.index)
                    for position, choice in enumerate(episode.choices):
                        if choice and (
                            (weights is not None and weights[position] != 0)
                            or (weights is None and episode.advantage != 0)
                            or options.entropy_enabled
                        ):
                            policy_objective_decisions += 1
                            policy_and_difference += episode.covered[position]
            for batch_index, batch in enumerate(cohort.batches):
                blocks, stops = batch.blocks, batch.pcgrad_stops
                prepared_batch = None
                if pending_future is not None:
                    prepared_batch = pending_future.result()
                    pending_future = None
                if executor is not None and prefetch_model is not None and batch_index + 1 < len(cohort.batches):
                    next_batch = cohort.batches[batch_index + 1]
                    next_requests = tuple(block.request for block in next_batch.blocks)
                    pending_future = executor.submit(prefetch_model.prepare_training_batch, next_requests)
                device_batches += 1
                width = len({block.episode.index for block in blocks}) if stops else len(blocks)
                multi_episode_batches += width > 1
                max_width = max(max_width, width)
                a_base = a_retries0 = 0
                if track_mem:
                    a_base = memory_active()
                    a_retries0 = memory_alloc_retries()
                    sample_memory_peak()
                values, did_bwd, batch_error, batch_pcgrad = _differentiate_device_batch(
                    blocks, difference_scale, options, adjoint, pcgrad_stops=stops,
                    debug_validation=debug_validation, train_history=train_history,
                    audit_behavior=audit_behavior and any(block.episode.lag == 0 for block in blocks),
                    advantages_by_episode=advantages_by_episode,
                    policy_scales=policy_scales, device=device,
                    prepared_batch=prepared_batch, lag_diagnostics=lag_diagnostics,
                )
                if track_mem and calibrator is not None:
                    calibrator.observe(
                        "actor", batch.features,
                        base_bytes=a_base, peak_bytes=sample_memory_peak(),
                        retries_delta=memory_alloc_retries() - a_retries0,
                        total_vram_bytes=total_vram,
                        update_weights=did_bwd,
                    )
                has_signal_grad = has_signal_grad or did_bwd
                metrics_batches.append(values)
                if batch_pcgrad is not None:
                    pcgrad_batches.append(batch_pcgrad)
                if batch_error is not None:
                    max_error = batch_error if max_error is None else max(max_error, batch_error)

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
    kl_sum = kl_count = clip_sum = clip_denom = 0.0
    rows = _read_metrics(metrics_batches)
    for row in rows:
        policy_loss += row[1]
        difference_loss += row[2]
        combat_ent_sum += row[3]
        between_ent_sum += row[4]
        combat_prob_sum += row[5]
        between_prob_sum += row[6]
        combat_choice_sum += row[7]
        between_choice_sum += row[8]
        kl_sum += row[9]
        kl_count += row[10]
        clip_sum += row[11]
        clip_denom += row[12]

    combat_ce = combat_sq = combat_res = between_ce = between_sq = between_res = 0.0
    value_rows = _read_metrics(critic_batches)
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
    if pcgrad_batches:
        pcgrad_summed, = _read_metrics(pcgrad_batches, reduce=True)
        active_batches = pcgrad_summed[4]
        if active_batches > 0:
            diff_grad_cos = pcgrad_summed[0] / active_batches
            diff_grad_conflict = pcgrad_summed[1] / active_batches
            diff_grad_raw = pcgrad_summed[2] / active_batches
            diff_grad_eff = pcgrad_summed[3] / active_batches

    if stats_out is not None:
        stats_out.update(
            policy_loss=policy_loss,
            difference_loss=difference_loss,
            value_loss=value_loss,
            combat_ent_sum=combat_ent_sum,
            between_ent_sum=between_ent_sum,
            combat_prob_sum=combat_prob_sum,
            between_prob_sum=between_prob_sum,
            combat_choice_sum=combat_choice_sum,
            between_choice_sum=between_choice_sum,
            kl_sum=kl_sum,
            kl_count=kl_count,
            clip_sum=clip_sum,
            clip_denom=clip_denom,
            combat_ce=combat_ce,
            combat_sq=combat_sq,
            combat_res=combat_res,
            between_ce=between_ce,
            between_sq=between_sq,
            between_res=between_res,
            combat_mc_targets=combat_mc_targets,
            between_mc_targets=between_mc_targets,
            pcgrad_summed=pcgrad_summed,
            policy_and_difference=policy_and_difference,
        )

    has_grads = has_signal_grad and any(p.grad is not None for p in model.parameters())
    return RLOOMetrics(
        objective_value, policy_loss, difference_loss, max_error, group_count, tied_groups, policy_decisions,
        policy_objective_decisions, difference_decisions, difference_decisions - policy_and_difference,
        has_grads, device_batches, multi_episode_batches, max_width, adjoint_cohorts,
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
        critic_device_batch_count=critic_device_batches,
        difference_grad_cos=diff_grad_cos,
        difference_grad_conflict_fraction=diff_grad_conflict,
        difference_grad_raw_ratio=diff_grad_raw,
        difference_grad_effective_ratio=diff_grad_eff,
        combat_entropy=combat_ent_sum / combat_choice_sum if combat_choice_sum > 0 else None,
        between_combat_entropy=between_ent_sum / between_choice_sum if between_choice_sum > 0 else None,
        combat_mean_prob=combat_prob_sum / combat_choice_sum if combat_choice_sum > 0 else None,
        between_combat_mean_prob=between_prob_sum / between_choice_sum if between_choice_sum > 0 else None,
        ppo_clip_fraction=clip_sum / clip_denom if clip_denom > 0 else None,
        approx_kl=kl_sum / kl_count if kl_count > 0 else None,
    ), has_grads


def _validate_and_publish(
    model: nn.Module, optimizer: AnyOptimizer, has_grads: bool,
    *, max_grad_norm: float | None, debug_validation: bool,
) -> tuple[float | None, float | None]:
    norm = clip_scale = None
    if has_grads:
        grads = [param.grad for param in model.parameters() if param.grad is not None]
        report_norm = max_grad_norm is not None or debug_validation
        if report_norm:
            norm = _gradient_norm(grads)
            clip_scale = max_grad_norm / norm if max_grad_norm is not None and norm > max_grad_norm else 1.0
        elif not _all_finite(grads):
            raise RLOOError("Nonfinite RLOO gradient")
        if clip_scale is not None and clip_scale < 1.0:
            with torch.no_grad():
                if 0.0 < clip_scale < 2**-126:
                    root = sqrt(clip_scale)
                    torch._foreach_mul_(grads, root)
                    torch._foreach_mul_(grads, root)
                else:
                    torch._foreach_mul_(grads, clip_scale)
        # Keep absent character experts at grad=None so weight/momentum decay skips them;
        # zero-fill untouched non-expert parameters so global decay matches full-graph autograd.
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is None and ".character_experts." not in name:
                param.grad = torch.zeros_like(param)
        _publish_update(model, optimizer)
    return norm, clip_scale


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
    debug_validation: bool = False, group_lags: Sequence[int] | None = None, visible_round: VisibleRound | None = None,
    calibrator: MemoryCalibrator | None = None,
) -> RLOOMetrics:
    """Apply whole-run RLOO/PPO + two-timescale HL-Gauss Critic updates over one or more epochs."""
    if not isinstance(model, nn.Module):
        raise TypeError("RLOO model must be a PyTorch nn.Module")
    if type(training_memory_budget_bytes) is not int or training_memory_budget_bytes <= 0:
        raise RLOOError("Training memory planning requires a positive byte budget")
    critic_model = _critic_for_update(model, options)
    episodes, tied_groups, policy_decisions = _prepare(
        groups, auxiliary, options, debug_validation=debug_validation, group_lags=group_lags,
    )
    device = _model_device(model)
    encoder_ema = model if isinstance(model, SceneEncoderEMA) else None
    gradients_bytes = 4 * sum(param.numel() for param in model.parameters() if param.requires_grad)
    _refresh_training_weights(model)
    memory = model.training_memory(memory_active(), gradients_bytes)
    if calibrator is not None:
        memory = replace(memory, calibrator=calibrator)
    memory_plan = _plan_recipe_update(
        model, episodes, memory=memory, budget_bytes=training_memory_budget_bytes,
        optimizer_peak_bytes=memory.optimizer_peak(muon=isinstance(optimizer, MoonlightOptimizer)),
    )

    reused_adjoint: _CohortAdjoint[Step] | None = None
    cached_critic_batches: _CriticCache = {}
    raw_advantages: dict[int, tuple[float, ...]] = {}
    td_targets: dict[int, tuple[float, ...]] = {}
    vtrace_episodes = 0
    credit_diagnostics = CreditDiagnostics()
    lag_diagnostics = LagDiagnostics(options)
    if visible_round is not None:
        visible_round.wait()
    if critic_model is not None:
        critic_values, critic_plans, reused_adjoint, cached_critic_batches, vtrace_episodes = (
            _collect_critic_credit_and_targets(
                critic_model, memory_plan, options, debug_validation=debug_validation, device=device,
                # Only Lag 0 admits a numerical comparison at identical weights.
                visible_round=None if debug_validation and any(e.lag for e in episodes) else visible_round,
                calibrator=calibrator,
            )
        )
        gae_factors = (
            compute_credit_gae_factors(episodes, critic_plans, options.advantage_norm_floor)
            if options.advantage_norm_floor is not None and any(options.critic_credit_weights)
            else (1.0, 1.0)
        )
        raw_advantages, td_targets = _finalize_critic_credit(
            memory_plan, critic_values, critic_plans, options,
            diagnostics=credit_diagnostics, gae_factors=gae_factors,
        )
    advantages_by_episode = build_policy_advantages(episodes, raw_advantages, options)
    policy_scales = compute_policy_scales(episodes, options)

    first_max_error: float | None = None
    final_metrics: RLOOMetrics | None = None
    gradient_norm: float | None = None
    gradient_clip_scale: float | None = None
    any_did_update = False

    _zero_all_grads(model, optimizer)
    for epoch in range(options.update_epochs):
        try:
            metrics, has_grads = _compute_update(
                model, episodes, group_count=len(groups), tied_groups=tied_groups,
                policy_decisions=policy_decisions, options=options,
                debug_validation=debug_validation, memory_plan=memory_plan,
                critic_model=critic_model, first_epoch=epoch == 0,
                lag_diagnostics=lag_diagnostics if epoch == 0 else None,
                advantages_by_episode=advantages_by_episode,
                td_targets=td_targets,
                policy_scales=policy_scales,
                device=device,
                reused_adjoint=reused_adjoint if epoch == 0 else None,
                cached_critic_batches=cached_critic_batches if epoch == 0 else None,
                visible_round=None if debug_validation else visible_round,
                calibrator=calibrator if epoch <= 1 else None,
            )
            if epoch == 0:
                reused_adjoint = None
                first_max_error = metrics.max_behavior_log_probability_error
            gradient_norm, gradient_clip_scale = _validate_and_publish(
                model, optimizer, has_grads,
                max_grad_norm=options.max_grad_norm, debug_validation=debug_validation,
            )
        finally:
            _zero_all_grads(model, optimizer)
            cached_critic_batches.clear()
        final_metrics = metrics
        if not metrics.did_update:
            break
        any_did_update = True
        if encoder_ema is not None and options.difference_enabled:
            encoder_ema.advance_scene_ema(options.scene_encoder_ema_decay)

    assert final_metrics is not None
    qualified = sum(map(len, groups))
    advantages = tuple(episode.advantage for episode in episodes[:qualified])
    max_lag = max(group_lags) if group_lags else None
    mean_lag = fsum(group_lags) / len(group_lags) if group_lags else None
    return replace(
        final_metrics,
        did_update=any_did_update,
        credit_diagnostics=credit_diagnostics.summary(), policy_lag_diagnostics=lag_diagnostics.summary(),
        max_behavior_log_probability_error=first_max_error,
        mean_abs_advantage=fsum(map(abs, advantages)) / qualified if qualified else None,
        nonzero_advantage_fraction=sum(value != 0 for value in advantages) / qualified if qualified else None,
        gradient_norm=gradient_norm, gradient_clip_scale=gradient_clip_scale,
        max_group_lag=max_lag, mean_group_lag=mean_lag, vtrace_episodes=vtrace_episodes,
    )


class StreamingRLOOAccumulator[Step: RLOOStep]:
    """Accumulates gradients across streaming microbatches with frozen round-level EMA scales."""

    def __init__(
        self, model: RLOOModel[Step], optimizer: AnyOptimizer, *, training_memory_budget_bytes: int,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("RLOO model must be a PyTorch nn.Module")
        if type(training_memory_budget_bytes) is not int or training_memory_budget_bytes <= 0:
            raise RLOOError("Training memory planning requires a positive byte budget")
        self.model = model
        self.optimizer = optimizer
        self.budget_bytes = training_memory_budget_bytes
        self.device = _model_device(model)
        self._calibrator: MemoryCalibrator | None = None
        self._round: tuple[RLOOOptions, RunningNormalization] | None = None
        self._visible_seen = False

    def _reset_counters(self) -> None:
        self._has_grads = False
        self._microbatches = 0
        self._group_count = 0
        self._tied_groups = 0
        self._policy_decisions = 0
        self._policy_objective_decisions = 0
        self._difference_decisions = 0
        self._policy_and_difference = 0
        self._device_batches = 0
        self._critic_device_batches = 0
        self._multi_episode_batches = 0
        self._max_width = 0
        self._adjoint_cohorts = 0
        self._peak_bytes = 0
        self._max_error: float | None = None
        self._vtrace_episodes = 0
        self._policy_loss = 0.0
        self._difference_loss = 0.0
        self._value_loss = 0.0
        self._combat_ent_sum = 0.0
        self._between_ent_sum = 0.0
        self._combat_prob_sum = 0.0
        self._between_prob_sum = 0.0
        self._combat_choice_sum = 0.0
        self._between_choice_sum = 0.0
        self._kl_sum = 0.0
        self._kl_count = 0.0
        self._clip_sum = 0.0
        self._clip_denom = 0.0
        self._combat_ce = 0.0
        self._combat_sq = 0.0
        self._combat_res = 0.0
        self._between_ce = 0.0
        self._between_sq = 0.0
        self._between_res = 0.0
        self._combat_mc_targets: list[float] = []
        self._between_mc_targets: list[float] = []
        self._pcgrad_totals: list[float] = [0.0, 0.0, 0.0, 0.0, 0.0]
        self._episode_advantages: list[float] = []
        self._group_lags: list[int] = []
        self._raw_combat_adv_sq: list[float] = []
        self._raw_between_adv_sq: list[float] = []
        self._raw_combat_rloo_sq: list[float] = []
        self._raw_between_rloo_sq: list[float] = []
        self._raw_combat_gae_sq: list[float] = []
        self._raw_between_gae_sq: list[float] = []
        self._round_policy_combat = 0
        self._round_policy_between = 0
        self._visible_seen = False
        self._visible_stored_rows = 0
        self._visible_capacity = 0
        self._visible_reused_rows = 0
        self._visible_compared_rows = 0
        self._visible_max_abs_error: float | None = None
        self._visible_sq_error = 0.0
        self._visible_norm_sq = 0.0

    def begin_round(
        self, options: RLOOOptions, *, target_groups: int, running_norm: RunningNormalization,
        debug_validation: bool = False,
    ) -> None:
        self._critic_model = _critic_for_update(self.model, options)
        self._gradient_bytes = 4 * sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self._target_groups = target_groups
        self._debug_validation = debug_validation
        self._round_policy_scales: _PolicyScales | None = None
        self._round_critic_scales: tuple[float, float] | None = None
        self._round_difference_scale: float | None = None
        self._round_adv_scales: tuple[float, float] | None = None
        self._round_credit_gae_factors: tuple[float, float] = (1.0, 1.0)
        self._credit_diagnostics = CreditDiagnostics()
        self._lag_diagnostics = LagDiagnostics(options)
        self._reset_counters()
        _zero_all_grads(self.model, self.optimizer)
        _refresh_training_weights(self.model)
        self._round = options, running_norm

    def accumulate_microbatch(
        self, groups: Sequence[Sequence[Rollout[Step]]], *, auxiliary: Sequence[Sequence[Step]] = (),
        group_lags: Sequence[int] | None = None, visible_round: VisibleRound | None = None,
    ) -> None:
        assert self._round is not None, "Call begin_round before updating"
        options, running_norm = self._round
        critic_model = self._critic_model
        episodes, tied_groups, policy_decisions = _prepare(
            groups, auxiliary, options, debug_validation=self._debug_validation, group_lags=group_lags,
        )
        memory = self.model.training_memory(memory_active(), self._gradient_bytes)
        if self.device.type == "cuda":
            if self._calibrator is None:
                self._calibrator = memory.make_calibrator()
            memory = replace(memory, calibrator=self._calibrator)
        memory_plan = _plan_recipe_update(
            self.model, episodes, memory=memory, budget_bytes=self.budget_bytes,
            optimizer_peak_bytes=memory.optimizer_peak(muon=isinstance(self.optimizer, MoonlightOptimizer)),
        )
        reused_adjoint: _CohortAdjoint[Step] | None = None
        cached_critic_batches: _CriticCache = {}
        raw_advantages: dict[int, tuple[float, ...]] = {}
        td_targets: dict[int, tuple[float, ...]] = {}
        vtrace_eps = 0
        if visible_round is not None:
            visible_round.wait()
        try:
            if critic_model is not None:
                critic_values, critic_plans, reused_adjoint, cached_critic_batches, vtrace_eps = (
                    _collect_critic_credit_and_targets(
                        critic_model, memory_plan, options, debug_validation=self._debug_validation,
                        device=self.device,
                        visible_round=None if self._debug_validation and any(e.lag for e in episodes) else visible_round,
                        calibrator=self._calibrator,
                    )
                )
                mb_c_rloo, mb_b_rloo, mb_c_gae, mb_b_gae = phase_rloo_gae_sq(episodes, critic_plans)
                self._raw_combat_rloo_sq.extend(mb_c_rloo)
                self._raw_between_rloo_sq.extend(mb_b_rloo)
                self._raw_combat_gae_sq.extend(mb_c_gae)
                self._raw_between_gae_sq.extend(mb_b_gae)
                if self._round_policy_scales is None:
                    running_norm.bootstrap_credit_if_needed(
                        combat_rloo_sq_mean=fsum(mb_c_rloo) / len(mb_c_rloo) if mb_c_rloo else None,
                        between_rloo_sq_mean=fsum(mb_b_rloo) / len(mb_b_rloo) if mb_b_rloo else None,
                        combat_gae_sq_mean=fsum(mb_c_gae) / len(mb_c_gae) if mb_c_gae else None,
                        between_gae_sq_mean=fsum(mb_b_gae) / len(mb_b_gae) if mb_b_gae else None,
                    )
                    self._round_credit_gae_factors = (
                        running_norm.credit_gae_factors(options.advantage_norm_floor)
                        if options.advantage_norm_floor is not None and any(options.critic_credit_weights)
                        else (1.0, 1.0)
                    )
                raw_advantages, td_targets = _finalize_critic_credit(
                    memory_plan, critic_values, critic_plans, options,
                    diagnostics=self._credit_diagnostics, gae_factors=self._round_credit_gae_factors,
                )
            mb_policy_combat = mb_policy_between = mb_critic_combat = mb_critic_between = 0
            mb_diff = sum(sum(ep.covered) for ep in episodes)
            mb_combat_sq: list[float] = []
            mb_between_sq: list[float] = []
            for ep in episodes:
                if ep.critic is not None:
                    for step in ep.critic.credit:
                        if step.in_combat:
                            mb_critic_combat += 1
                        else:
                            mb_critic_between += 1
                if ep.policy_signal:
                    advs = raw_advantages.get(ep.index)
                    for pos, chosen in enumerate(ep.choices):
                        if not chosen:
                            continue
                        val = ep.advantage if advs is None else advs[pos]
                        if ep.critic is None or ep.critic.credit[pos].in_combat:
                            mb_policy_combat += 1
                            mb_combat_sq.append(val * val)
                        else:
                            mb_policy_between += 1
                            mb_between_sq.append(val * val)
            self._round_policy_combat += mb_policy_combat
            self._round_policy_between += mb_policy_between
            self._raw_combat_adv_sq.extend(mb_combat_sq)
            self._raw_between_adv_sq.extend(mb_between_sq)

            if self._round_policy_scales is None:
                running_norm.bootstrap_if_needed(
                    max(1, len(groups)),
                    policy_combat=mb_policy_combat,
                    policy_between=mb_policy_between,
                    critic_combat=mb_critic_combat,
                    critic_between=mb_critic_between,
                    difference_count=mb_diff,
                    combat_adv_sq_mean=fsum(mb_combat_sq) / len(mb_combat_sq) if mb_combat_sq else None,
                    between_adv_sq_mean=fsum(mb_between_sq) / len(mb_between_sq) if mb_between_sq else None,
                )
                self._round_policy_scales = running_norm.policy_scales(self._target_groups, options)
                self._round_critic_scales = running_norm.critic_scales(self._target_groups, options)
                self._round_difference_scale = running_norm.difference_scale(self._target_groups)
                if options.advantage_norm_floor is not None:
                    self._round_adv_scales = running_norm.advantage_scales(options.advantage_norm_floor)

            advantages_by_episode = build_policy_advantages(
                episodes, raw_advantages, options, fixed_scales=self._round_adv_scales,
            )
            stats: dict[str, object] = {}
            metrics, has_grads = _compute_update(
                self.model, episodes, group_count=len(groups), tied_groups=tied_groups,
                policy_decisions=policy_decisions, options=options,
                debug_validation=self._debug_validation, memory_plan=memory_plan,
                critic_model=critic_model, first_epoch=True,
                advantages_by_episode=advantages_by_episode,
                td_targets=td_targets,
                policy_scales=self._round_policy_scales,
                device=self.device,
                reused_adjoint=reused_adjoint,
                cached_critic_batches=cached_critic_batches,
                visible_round=None if self._debug_validation else visible_round,
                fixed_critic_scales=self._round_critic_scales,
                fixed_difference_scale=self._round_difference_scale,
                stats_out=stats, lag_diagnostics=self._lag_diagnostics,
                calibrator=self._calibrator,
            )
            reused_adjoint = None
            cached_critic_batches.clear()

            self._microbatches += 1
            self._has_grads = self._has_grads or has_grads
            self._group_count += len(groups)
            self._tied_groups += tied_groups
            self._policy_decisions += policy_decisions
            self._policy_objective_decisions += metrics.policy_objective_decision_count
            self._difference_decisions += metrics.difference_decision_count
            self._policy_and_difference += cast(int, stats["policy_and_difference"])
            self._device_batches += metrics.device_batch_count
            self._critic_device_batches += metrics.critic_device_batch_count
            self._multi_episode_batches += metrics.multi_episode_batch_count
            self._max_width = max(self._max_width, metrics.max_episode_batch_width)
            self._adjoint_cohorts += metrics.history_adjoint_cohort_count
            self._peak_bytes = max(self._peak_bytes, memory_plan.peak_bytes)
            self._vtrace_episodes += vtrace_eps
            if metrics.max_behavior_log_probability_error is not None:
                self._max_error = (
                    metrics.max_behavior_log_probability_error if self._max_error is None
                    else max(self._max_error, metrics.max_behavior_log_probability_error)
                )
            self._policy_loss += cast(float, stats["policy_loss"])
            self._difference_loss += cast(float, stats["difference_loss"])
            self._value_loss += cast(float, stats["value_loss"])
            self._combat_ent_sum += cast(float, stats["combat_ent_sum"])
            self._between_ent_sum += cast(float, stats["between_ent_sum"])
            self._combat_prob_sum += cast(float, stats["combat_prob_sum"])
            self._between_prob_sum += cast(float, stats["between_prob_sum"])
            self._combat_choice_sum += cast(float, stats["combat_choice_sum"])
            self._between_choice_sum += cast(float, stats["between_choice_sum"])
            self._kl_sum += cast(float, stats["kl_sum"])
            self._kl_count += cast(float, stats["kl_count"])
            self._clip_sum += cast(float, stats["clip_sum"])
            self._clip_denom += cast(float, stats["clip_denom"])
            self._combat_ce += cast(float, stats["combat_ce"])
            self._combat_sq += cast(float, stats["combat_sq"])
            self._combat_res += cast(float, stats["combat_res"])
            self._between_ce += cast(float, stats["between_ce"])
            self._between_sq += cast(float, stats["between_sq"])
            self._between_res += cast(float, stats["between_res"])
            self._combat_mc_targets.extend(cast(list[float], stats["combat_mc_targets"]))
            self._between_mc_targets.extend(cast(list[float], stats["between_mc_targets"]))
            pcgrad_summed = cast(list[float] | None, stats["pcgrad_summed"])
            if pcgrad_summed is not None:
                for i in range(5):
                    self._pcgrad_totals[i] += pcgrad_summed[i]
            qualified = sum(map(len, groups))
            self._episode_advantages.extend(ep.advantage for ep in episodes[:qualified])
            if group_lags is not None:
                self._group_lags.extend(group_lags)
            if visible_round is not None:
                self._visible_seen = True
                self._visible_stored_rows = max(self._visible_stored_rows, visible_round.used)
                self._visible_capacity = max(self._visible_capacity, visible_round.capacity())
                self._visible_reused_rows += visible_round.reused_rows
                self._visible_compared_rows += visible_round.compared_rows
                audit = visible_round.audit_summary()
                if audit is not None:
                    peak, squared, norm = audit
                    self._visible_max_abs_error = (
                        peak if self._visible_max_abs_error is None else max(self._visible_max_abs_error, peak)
                    )
                    self._visible_sq_error += squared
                    self._visible_norm_sq += norm
        finally:
            cached_critic_batches.clear()
            if visible_round is not None:
                visible_round.release()

    def visible_metrics(self) -> JSONObject | None:
        if not self._visible_seen:
            return None
        result: JSONObject = {
            "stored_rows": self._visible_stored_rows,
            "capacity": self._visible_capacity,
            "reused_rows": self._visible_reused_rows,
            "compared_rows": self._visible_compared_rows,
        }
        if self._visible_max_abs_error is not None:
            result.update(
                max_abs_error=self._visible_max_abs_error,
                relative_l2=(
                    sqrt(self._visible_sq_error / self._visible_norm_sq)
                    if self._visible_norm_sq else sqrt(self._visible_sq_error)
                ),
            )
        return result

    def abort_round(self) -> None:
        if self._round is not None:
            _zero_all_grads(self.model, self.optimizer)
            self._round = None

    def finalize_round(self) -> RLOOMetrics:
        assert self._round is not None, "Call begin_round before updating"
        options, running_norm = self._round
        encoder_ema = self.model if isinstance(self.model, SceneEncoderEMA) else None
        try:
            running_norm.update(
                self._group_count,
                policy_combat=self._round_policy_combat,
                policy_between=self._round_policy_between,
                critic_combat=len(self._combat_mc_targets),
                critic_between=len(self._between_mc_targets),
                difference_count=self._difference_decisions,
                combat_adv_sq_mean=(
                    fsum(self._raw_combat_adv_sq) / len(self._raw_combat_adv_sq)
                    if self._raw_combat_adv_sq else None
                ),
                between_adv_sq_mean=(
                    fsum(self._raw_between_adv_sq) / len(self._raw_between_adv_sq)
                    if self._raw_between_adv_sq else None
                ),
                combat_rloo_sq_mean=(
                    fsum(self._raw_combat_rloo_sq) / len(self._raw_combat_rloo_sq)
                    if self._raw_combat_rloo_sq else None
                ),
                between_rloo_sq_mean=(
                    fsum(self._raw_between_rloo_sq) / len(self._raw_between_rloo_sq)
                    if self._raw_between_rloo_sq else None
                ),
                combat_gae_sq_mean=(
                    fsum(self._raw_combat_gae_sq) / len(self._raw_combat_gae_sq)
                    if self._raw_combat_gae_sq else None
                ),
                between_gae_sq_mean=(
                    fsum(self._raw_between_gae_sq) / len(self._raw_between_gae_sq)
                    if self._raw_between_gae_sq else None
                ),
            )
            gradient_norm, gradient_clip_scale = _validate_and_publish(
                self.model, self.optimizer, self._has_grads,
                max_grad_norm=options.max_grad_norm, debug_validation=self._debug_validation,
            )
        finally:
            _zero_all_grads(self.model, self.optimizer)
            self._round = None
        if self._has_grads and encoder_ema is not None and options.difference_enabled:
            encoder_ema.advance_scene_ema(options.scene_encoder_ema_decay)

        combat_count = len(self._combat_mc_targets)
        between_count = len(self._between_mc_targets)
        critic_decisions = combat_count + between_count
        explained_variance = critic_explained_variance(
            (self._combat_mc_targets, self._between_mc_targets),
            critic_decisions, self._combat_sq + self._between_sq, self._combat_res + self._between_res,
        )
        objective_value = checked_objective(options, self._policy_loss, self._difference_loss, self._value_loss)
        diff_grad_cos = diff_grad_conflict = diff_grad_raw = diff_grad_eff = None
        if self._pcgrad_totals[4] > 0:
            active_batches = self._pcgrad_totals[4]
            diff_grad_cos = self._pcgrad_totals[0] / active_batches
            diff_grad_conflict = self._pcgrad_totals[1] / active_batches
            diff_grad_raw = self._pcgrad_totals[2] / active_batches
            diff_grad_eff = self._pcgrad_totals[3] / active_batches
        qualified = len(self._episode_advantages)
        return RLOOMetrics(
            objective_value, self._policy_loss, self._difference_loss, self._max_error,
            self._group_count, self._tied_groups, self._policy_decisions,
            self._policy_objective_decisions, self._difference_decisions,
            self._difference_decisions - self._policy_and_difference,
            self._has_grads, self._device_batches, self._multi_episode_batches, self._max_width,
            self._adjoint_cohorts,
            estimated_peak_active_bytes=self._peak_bytes,
            credit_diagnostics=self._credit_diagnostics.summary(),
            policy_lag_diagnostics=self._lag_diagnostics.summary(),
            mean_abs_advantage=fsum(map(abs, self._episode_advantages)) / qualified if qualified else None,
            nonzero_advantage_fraction=sum(v != 0 for v in self._episode_advantages) / qualified if qualified else None,
            critic_value_loss=self._value_loss if critic_decisions else None,
            critic_explained_variance=explained_variance,
            critic_decisions=critic_decisions,
            critic_combat_value_loss=self._combat_ce / combat_count if combat_count else None,
            critic_combat_explained_variance=critic_explained_variance(
                (self._combat_mc_targets,), combat_count, self._combat_sq, self._combat_res,
            ),
            critic_combat_decisions=combat_count,
            critic_between_combat_value_loss=self._between_ce / between_count if between_count else None,
            critic_between_combat_explained_variance=critic_explained_variance(
                (self._between_mc_targets,), between_count, self._between_sq, self._between_res,
            ),
            critic_between_combat_decisions=between_count,
            gradient_norm=gradient_norm,
            gradient_clip_scale=gradient_clip_scale,
            critic_device_batch_count=self._critic_device_batches,
            difference_grad_cos=diff_grad_cos,
            difference_grad_conflict_fraction=diff_grad_conflict,
            difference_grad_raw_ratio=diff_grad_raw,
            difference_grad_effective_ratio=diff_grad_eff,
            combat_entropy=self._combat_ent_sum / self._combat_choice_sum if self._combat_choice_sum > 0 else None,
            between_combat_entropy=self._between_ent_sum / self._between_choice_sum if self._between_choice_sum > 0 else None,
            combat_mean_prob=self._combat_prob_sum / self._combat_choice_sum if self._combat_choice_sum > 0 else None,
            between_combat_mean_prob=self._between_prob_sum / self._between_choice_sum if self._between_choice_sum > 0 else None,
            ppo_clip_fraction=self._clip_sum / self._clip_denom if self._clip_denom > 0 else None,
            approx_kl=self._kl_sum / self._kl_count if self._kl_count > 0 else None,
            max_group_lag=max(self._group_lags) if self._group_lags else None,
            mean_group_lag=fsum(self._group_lags) / len(self._group_lags) if self._group_lags else None,
            vtrace_episodes=self._vtrace_episodes,
            microbatch_count=max(1, self._microbatches),
        )

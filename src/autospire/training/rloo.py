"""Synchronous RLOO and GAE updates with history adjoints and an HL-Gauss Critic."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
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
from autospire.training.critic_credit import critic_credit_and_targets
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
# A complete-segment GAE dispatch also launches and drains one Critic
# forward and backward. Trade some scan padding for fewer host round trips.
_GAE_DISPATCH_COST = 16384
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
class _PrefetchCriticModel[Step: RLOOStep](_CachingCriticRLOOModel[Step], Protocol):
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


@dataclass(frozen=True, slots=True)
class _Block[Step: RLOOStep]:
    episode: _Episode[Step]
    positions: tuple[int, ...]

    @property
    def history_length(self) -> int:
        return len(self.episode.history_prefix) + self.positions[-1]

    @property
    def history_query(self) -> tuple[Sequence[Step], int]:
        prefix = self.episode.history_prefix
        steps = self.episode.steps
        return ((*prefix, *steps) if prefix else steps, self.history_length)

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
    # A GAE round can share detached history readouts across all Actor batches.
    shared_batches: tuple[_ActorBatch[Step], ...] | None = None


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
    *, sort_history: bool = False,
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
    if sort_history:
        blocks.sort(key=lambda block: (block.history_length, block.episode.index))
    elif experts:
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
    # Prefix steps condition the trajectory. Keep them off the decision axis entirely.
    prefix_count = sum(len(e.history_prefix) for e in runs)
    if prefix_count:
        if isinstance(model, _ColumnModel):
            records = b"".join(map(attrgetter("planning"), chain.from_iterable(e.history_prefix for e in runs)))
            unused = np.zeros(prefix_count, np.bool_)
            prefix_rows, prefix_pool = model.training_memory_columns(records, unused, unused)[:2]
        else:
            prefix_rows, prefix_pool = work_columns([
                shape for e in runs if e.history_prefix
                for shape in model.training_memory_work(
                    e.history_prefix, include_policy=(False,) * len(e.history_prefix),
                    include_difference=(False,) * len(e.history_prefix),
                )
            ])[:2]
    else:
        prefix_rows = prefix_pool = np.empty(0, np.int64)
    work = []
    start = prefix_start = 0
    for block in blocks:
        stop = start + len(block.episode.steps)
        history = slice(start, start + block.positions[-1])
        prefix_stop = prefix_start + len(block.episode.history_prefix)
        prefix = slice(prefix_start, prefix_stop)
        prefix_start = prefix_stop
        selected = slice(start, stop)
        mostly_short = bool(4 * np.count_nonzero(short[selected]) > 3 * np.count_nonzero(scenes[selected]))
        work.append(_RecipeEpisodeWork(
            block, start, stop, int(rows[history].sum() + prefix_rows[prefix].sum()),
            int(pool[history].sum() + prefix_pool[prefix].sum()),
            int(max(pool[history].max(initial=0), prefix_pool[prefix].max(initial=0))),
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
    *, critic_bytes: Column | None = None,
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
        if critic_bytes is not None:
            # One live Critic graph for complete segments. Its TD targets can
            # then be formed and consumed without waiting for the next cohort.
            peak = np.maximum(peak, memory.active_bytes + 2 * memory.gradient_bytes + total(critic_bytes) + resident)
        premium = total(runs) + (short - runs)[first:first + strip, None]
        dispatch = _GAE_DISPATCH_COST if critic_bytes is not None else _HISTORY_DISPATCH_COST
        return np.maximum(peak, largest(scenes) + resident), (
            cost + dispatch + premium * _SHORT_SCENE_HISTORY_DISPATCH_PREMIUM
        )

    def candidates(start: int) -> Iterator[BatchCandidate]:
        row = start % strip
        peak, cost = prices(start - row)
        # Cohort peak never decreases as another episode is admitted.
        size = int(peak[row, row:].searchsorted(budget, side="right"))
        if not size:
            if critic_bytes is not None:
                return  # This segment needs a split Critic pass.
            raise RLOOError(
                f"Training memory budget {budget} bytes cannot fit episode "
                f"{work[start].block.episode.index} with its causal history and smallest scene batches "
                f"(estimated {peak[row, row]} bytes)"
            )
        selected = slice(row, row + size)
        yield from map(BatchCandidate, range(start + 1, start + 1 + size),
                       peak[row, selected].tolist(), cost[row, selected].tolist(), strict=True)

    result = plan_batches(tuple(candidates(i) for i in range(count)), budget)
    if result is None and critic_bytes is not None:
        return ()
    assert result is not None
    return result


def _plan_actor_batches[Step: RLOOStep](
    round_work: _RoundWork[Step], current_cohort: Sequence[_RecipeEpisodeWork[Step]], use_character_groups: bool,
    memory: RecipeTrainingMemory, budget_bytes: int, actor_res: int,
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


def _critic_features(shapes: Column) -> tuple[float, float, float]:
    tokens = shapes[:, 5]
    return float(tokens.sum()), float(shapes[:, 13].sum()), float((tokens * tokens).sum())


def _plan_shared_gae[Step: RLOOStep](
    work: _RoundWork[Step], memory: RecipeTrainingMemory, budget: int, optimizer_peak: int,
    *, experts: bool, can_retain: bool, prepared_history: bool,
) -> _RecipeMemoryPlan[Step] | None:
    """Pack complete segments for the Critic, then sweep Actor rows across history boundaries."""
    rows = work.episodes
    # Only compact FP32 readouts, their cotangents and prepared history layouts
    # need to survive across cohorts. Frozen Critic inputs die with their graph.
    resident = sum(memory.history_resident_bytes(1, item.block.history_length) for item in rows)
    if prepared_history:
        resident += sum(
            memory.history_layout_bytes(item.history_rows, item.block.history_length, item.history_pool_rows)
            for item in rows
        )
    critic_bytes = np.add.reduceat(
        np.ceil(memory.critic_workspace(work.shapes)).astype(np.int64) + work.cache,
        [item.start for item in rows],
    )
    history = _plan_history(rows, memory, budget - resident, critic_bytes=critic_bytes)
    if not history:
        return None
    # Charge retained graphs to every later dispatch. Limit their share so
    # avoiding a history replay does not crowd out the larger Actor batches.
    peak = max(batch.peak_bytes for batch in history) + resident
    headroom = min(budget - peak, budget // 8) if can_retain else 0
    cohorts: list[_RecipeCohort[Step]] = []
    start = 0
    for batch in history:
        items = rows[start:batch.stop]
        start = batch.stop
        longest = items[-1].block.history_length
        history_rows = sum(item.history_rows for item in items)
        pool_rows = sum(item.history_pool_rows for item in items)
        activation = memory.history_activation_bytes(
            len(items), longest, history_rows, sum(item.block.history_length for item in items), pool_rows,
        ) if longest and headroom else 0
        retain = 0 < activation <= headroom
        if retain:
            headroom -= activation
            peak += activation
            resident += activation
        blocks = tuple(item.block for item in items)
        shapes = work.shapes[:, items[0].start:items[-1].stop].T
        cohorts.append(_RecipeCohort(
            blocks, (), (blocks,), retain_history=retain, cache_history_layout=False,
            critic_features=(_critic_features(shapes),),
            history_features=(float(history_rows + pool_rows), float(len(items) * memory.history_slots * longest)),
        ))
    actors = _plan_actor_batches(work, rows, experts, memory, budget, resident)
    if actors is None:
        return None
    peak = max(peak, optimizer_peak, *(batch.peak_bytes for batch in actors))
    return _RecipeMemoryPlan(tuple(cohorts), peak, tuple(actors))


def _plan_recipe_update[Step: RLOOStep](
    model: RLOOModel[Step], episodes: Sequence[_Episode[Step]], *, memory: RecipeTrainingMemory,
    budget_bytes: int, optimizer_peak_bytes: int, cache_critic: bool = True,
) -> _RecipeMemoryPlan[Step]:
    """Plan consecutive history cohorts, then O(N) greedy device sweeps within each cohort."""
    use_character_groups = isinstance(model, _CharacterExpertModel) and model.has_character_experts
    # PCGrad projects each logical Actor batch independently. Keep its original
    # partition whenever auxiliary gradients can reach the trunk.
    pack_gae = cache_critic and all(e.critic is not None and not any(e.covered) for e in episodes)
    round_work = _round_work(model, episodes, memory, use_character_groups, sort_history=pack_gae)
    work = round_work.episodes
    peak = memory.active_bytes
    if any(row.has_signal for row in work):
        peak = optimizer_peak_bytes
        if peak > budget_bytes:
            raise RLOOError(
                f"Training memory budget {budget_bytes} bytes cannot fit the estimated optimizer peak of {peak} bytes"
            )

    can_retain = (
        memory.triton_attention and not memory.history_pool_pads_keys
        and (not isinstance(model, _HistoryGradModel) or model.history_requires_grad())
    )
    if pack_gae and work:
        shared = _plan_shared_gae(
            round_work, memory, budget_bytes, peak, experts=use_character_groups, can_retain=can_retain,
            prepared_history=isinstance(model, _PreparedHistoryModel),
        )
        if shared is not None:
            return shared

    # Split segments require all values before the Critic can train. RLOO
    # trains with known MC targets directly.
    total_cache = int(round_work.cache.sum()) if cache_critic else 0
    # Only immutable layouts survive across cohorts.
    # Charge all of them even to the first batch and the optimizer peak.
    cache_layout = cache_critic and memory.triton_attention and isinstance(model, _PreparedHistoryModel)
    if cache_layout:
        layout_bytes = sum(
            memory.history_layout_bytes(item.history_rows, item.block.history_length, item.history_pool_rows)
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
    cohorts = []
    start = 0
    for history_batch in history:
        cohort = work[start:history_batch.stop]
        longest = max(item.block.history_length for item in cohort)
        steps = sum(item.block.history_length for item in cohort)
        history_rows = sum(item.history_rows for item in cohort)
        pool_rows = sum(item.history_pool_rows for item in cohort)
        resident = memory.history_resident_bytes(len(cohort), longest)
        activation = memory.history_activation_bytes(
            len(cohort), longest, history_rows, steps, pool_rows,
        ) if can_retain and steps and any(item.has_signal for item in cohort) else 0
        first, last = cohort[0].start, cohort[-1].stop
        critic_positions = np.flatnonzero(round_work.shapes[5, first:last]) + first
        critic_resident = resident + total_cache
        if cache_critic and memory.triton_attention:
            pending_cache -= int(round_work.cache[first:last].sum())

        actor_batches: list[_ActorBatch[Step]] = []
        if round_work.actor[first:last].any():
            actor_resident = resident + pending_cache
            batches = _plan_actor_batches(
                round_work, cohort, use_character_groups, memory, budget_bytes, actor_resident + activation,
            )
            if batches is None and activation:
                activation = 0
                batches = _plan_actor_batches(
                    round_work, cohort, use_character_groups, memory, budget_bytes, actor_resident,
                )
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
            critic_features.append(_critic_features(critic_shapes[c_offset:batch.stop]))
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    # Only the audit needs original block boundaries. The optimizer and metrics
    # consume sums, with episode and phase normalizations applied per choice.
    columns: list[tuple[float, ...]] = []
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
            columns.append((
                float(combat), episode.advantage if adv is None else adv[pos],
                scale if episode.policy_signal else 0.0, entropy_scale if episode.policy_signal else 0.0,
                *((episode.behavior_logs[pos],) if audit_behavior else ()),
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
    errors = None
    difference_loss = differences.sum() * difference_scale if differences.numel() else zero
    if columns:
        metadata = to_device(np.asarray(columns, dtype=np.float32).T, device)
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
    graph_readouts: list[torch.Tensor] | None = None
    prepare_delta: int = 0
    prepare_peak: int = 0
    prepare_retries: int = 0
    history_range: slice = field(default_factory=lambda: slice(None))

    @classmethod
    def prepare(
        cls, model: RLOOModel[Step], cohort: _RecipeCohort[Step], *, debug_validation: bool, retain_graph: bool,
        track_memory: bool = False, shared: _CohortAdjoint[Step] | None = None,
    ) -> _CohortAdjoint[Step]:
        episodes = cohort.episodes
        queries = tuple(block.history_query for block in episodes)
        base_bytes = retries_start = prepare_peak = prepare_delta = prepare_retries = 0
        if track_memory:
            base_bytes = memory_active()
            retries_start = memory_alloc_retries()
            sample_memory_peak()
        # The detached readouts share storage with retained history graphs.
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
            prepared_history, raw_readouts if retain_graph else None,
            prepare_delta, prepare_peak, prepare_retries, slice(start, len(indices)),
        )

    def select(
        self, blocks: Sequence[_Block[Step]], positions: Sequence[torch.Tensor | None], *, requires_grad: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        selected: list[torch.Tensor] = []
        for block, rows in zip(blocks, positions, strict=True):
            readout = self.readouts[self.episode_indices[block.episode.index]]
            part = readout[len(block.episode.history_prefix):]
            part = (part if rows is None else part[rows]).detach()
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
            prefix = len(block.episode.history_prefix)
            if rows is None and total is None and not prefix:
                # A complete segment already has the desired packed layout.
                # Its detached leaf is private to this backward pass.
                total = grad.contiguous()
                self.cotangents[index] = total
                updated.append(total)
                continue
            if total is None:
                total = torch.zeros_like(self.readouts[index])
                self.cotangents[index] = total
            if rows is None:
                total[prefix:].add_(grad)
            else:
                total[prefix:].index_add_(0, rows, grad)
            updated.append(total)
        return updated

    def backward_history(self) -> torch.Tensor | None:
        cotangents = self.cotangents[self.history_range]
        if not any(value is not None for value in cotangents):
            return None
        if self.graph_readouts is not None:
            readouts, self.graph_readouts = self.graph_readouts, None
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


type _CriticCache = dict[tuple[int, int], tuple[object, tuple[torch.Tensor, ...]]]


@dataclass(slots=True)
class _RoundCredit[Step: RLOOStep]:
    advantages: dict[int, tuple[float, ...]] = field(default_factory=dict)
    targets: dict[int, tuple[float, ...]] = field(default_factory=dict)
    diagnostics: CreditDiagnostics = field(default_factory=CreditDiagnostics)
    adjoints: dict[int, _CohortAdjoint[Step]] = field(default_factory=dict)
    cached_inputs: _CriticCache = field(default_factory=dict)
    reports: list[torch.Tensor] = field(default_factory=list)
    did_backward: bool = False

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
            plan = critic_credit_and_targets(
                data.credit, values, score=data.score, bootstrap_value=data.bootstrap_value,
                combat_lambda=options.combat_lambda, between_combat_lambda=options.between_combat_lambda,
            )
            self.diagnostics.add(episode, values, plan)
            self.advantages[episode.index] = plan.advantages
            self.targets[episode.index] = plan.value_targets


def _single_pass_critic(plan: _RecipeMemoryPlan) -> bool:
    return plan.shared_batches is not None or (
        len(plan.cohorts) == 1 and len(plan.cohorts[0].critic_batches) == 1
    )


def _prefetch_gae_cohort[Step: RLOOStep](
    model: _PreparedHistoryModel[Step], cohort: _RecipeCohort[Step], visible: VisibleRound | None,
) -> tuple[object, object | None]:
    """Build host layouts only. No stream or device storage belongs to the worker."""
    history = model.prepare_history_batch(tuple(block.history_query for block in cohort.episodes))
    if visible is None or not isinstance(model, _PrefetchCriticModel):
        return history, None
    steps = tuple(chain.from_iterable(block.episode.steps for block in cohort.episodes))
    inputs = tuple(chain.from_iterable(
        data.inputs for block in cohort.episodes if (data := block.episode.critic) is not None
    ))
    return history, model._pack_visible_critic(steps, inputs, visible)


def _gae_credit[Step: RLOOStep](
    model: _CriticRLOOModel[Step], memory_plan: _RecipeMemoryPlan[Step], options: RLOOOptions,
    *, debug_validation: bool, device: torch.device, visible_round: VisibleRound | None,
    calibrator: MemoryCalibrator | None, critic_scales: tuple[float, float], executor: ThreadPoolExecutor | None,
) -> _RoundCredit[Step]:
    """Train complete segments immediately, keeping all weights frozen for global Actor normalization."""
    credit = _RoundCredit[Step]()
    caching_model = model if isinstance(model, _CachingCriticRLOOModel) else None
    predictions: list[torch.Tensor] = []
    single_pass = _single_pass_critic(memory_plan)
    reuse_history = len(memory_plan.cohorts) == 1 or memory_plan.shared_batches is not None
    train_history = not isinstance(model, _HistoryGradModel) or model.history_requires_grad()
    track_mem = calibrator is not None and device.type == "cuda"
    total_vram = memory_device_total() if track_mem else 0
    pending: Future[tuple[object, object | None]] | None = None
    with torch.enable_grad() if single_pass else _frozen_forward(model):
        for cohort_index, cohort in enumerate(memory_plan.cohorts):
            if not cohort.critic_batches:
                continue
            prefetched_critic = None
            if pending is not None:
                cohort.prepared_history, prefetched_critic = pending.result()
                pending = None
            if (
                device.type == "cuda" and executor is not None and memory_plan.shared_batches is not None
                and cohort_index + 1 < len(memory_plan.cohorts) and isinstance(model, _PreparedHistoryModel)
            ):
                # Prepare one CPU layout while the current Critic runs and
                # its values return to the host. Device binding stays here.
                following = memory_plan.cohorts[cohort_index + 1]
                pending = executor.submit(
                    _prefetch_gae_cohort, model, following, None if debug_validation else visible_round,
                )
            adjoint = _CohortAdjoint.prepare(
                model, cohort, debug_validation=debug_validation, retain_graph=reuse_history and cohort.retain_history,
                track_memory=track_mem, shared=credit.adjoints.get(0),
            )
            if memory_plan.shared_batches is not None:
                cohort.prepared_history = None
            if reuse_history:
                credit.adjoints[cohort_index] = adjoint
            if single_pass:
                reports, did_backward = _cohort_critic_backward(
                    model, cohort, adjoint, options, critic_scales, credit.targets,
                    debug_validation=debug_validation, device=device, train_history=train_history,
                    visible_round=visible_round, calibrator=calibrator, credit=credit, prefetched_critic=prefetched_critic,
                )
                credit.reports.extend(reports)
                credit.did_backward |= did_backward
                continue

            # A segment may straddle device batches. Preserve contiguous
            # prediction order and compute its two traces only once complete.
            for batch_index, blocks in enumerate(cohort.critic_batches):
                entries = tuple((block, data) for block in blocks if (data := block.episode.critic) is not None)
                assert len(entries) == len(blocks)
                positions = pack_indices_to_device([block.positions for block in blocks], device)
                c_base = c_retries0 = 0
                if track_mem:
                    c_base = memory_active()
                    c_retries0 = memory_alloc_retries()
                    sample_memory_peak()
                selected = adjoint.select(blocks, positions)
                requests = tuple(block.request for block in blocks)
                private = tuple(data.inputs[position] for block, data in entries for position in block.positions)
                if caching_model is not None:
                    logits, cached = caching_model.training_critic_values_and_cache(
                        requests, readout_rows=selected, critic_inputs=private,
                        visible_round=visible_round, compare_visible=debug_validation,
                    )
                    credit.cached_inputs[(cohort_index, batch_index)] = cached, positions
                else:
                    logits = model.training_critic_values(requests, readout_rows=selected, critic_inputs=private)
                if logits.ndim != 2 or logits.shape[0] != len(private) or logits.shape[1] < 2:
                    raise RLOOError("Invalid frozen critic predictions")
                predictions.append(hl_gauss_expected_value(logits.detach()))
                if track_mem and calibrator is not None:
                    calibrator.observe(
                        "critic", cohort.critic_features[batch_index],
                        base_bytes=c_base, peak_bytes=sample_memory_peak(),
                        retries_delta=memory_alloc_retries() - c_retries0,
                        total_vram_bytes=total_vram,
                        update_weights=False,
                    )
            del adjoint
    if predictions:
        blocks = tuple(block for cohort in memory_plan.cohorts for block in cohort.episodes)
        credit.add(blocks, predictions[0] if len(predictions) == 1 else torch.cat(predictions), options)
    return credit


def _cohort_critic_backward[Step: RLOOStep](
    model: _CriticRLOOModel[Step],
    cohort: _RecipeCohort[Step], adjoint: _CohortAdjoint[Step],
    options: RLOOOptions, critic_scales: tuple[float, float], td_targets: Mapping[int, tuple[float, ...]],
    *, debug_validation: bool, device: torch.device, train_history: bool, cohort_index: int = 0,
    cached_critic_batches: _CriticCache | None = None, visible_round: VisibleRound | None = None,
    calibrator: MemoryCalibrator | None = None, credit: _RoundCredit[Step] | None = None,
    prefetched_critic: object | None = None,
) -> tuple[list[torch.Tensor], bool]:
    """Train the HL-Gauss Critic against MC or TD(lambda) targets in bounded device batches."""
    caching_model = model if isinstance(model, _CachingCriticRLOOModel) else None
    track_mem = calibrator is not None and device.type == "cuda"
    total_vram = memory_device_total() if track_mem else 0
    reports: list[torch.Tensor] = []
    did_backward = False
    for batch_index, blocks in enumerate(cohort.critic_batches):
        entries = tuple((block, data) for block in blocks if (data := block.episode.critic) is not None)
        assert len(entries) == len(blocks)
        cached = cached_critic_batches.pop((cohort_index, batch_index), None) if cached_critic_batches is not None else None
        positions: Sequence[torch.Tensor | None]
        if credit is not None:
            # The single-pass planner supplies only complete ordered segments.
            positions = (None,) * len(blocks)
        else:
            positions = cached[1] if cached is not None else pack_indices_to_device([block.positions for block in blocks], device)
        c_base = c_retries0 = 0
        if track_mem:
            c_base = memory_active()
            c_retries0 = memory_alloc_retries()
            sample_memory_peak()
        leaves = adjoint.select(blocks, positions, requires_grad=train_history)
        requests = tuple(block.request for block in blocks)
        private = tuple(data.inputs[position] for block, data in entries for position in block.positions)
        prepared = cached[0] if cached is not None else prefetched_critic
        if prepared is not None and caching_model is not None:
            logits = caching_model.training_critic_values_cached(
                prepared, requests, readout_rows=leaves, critic_inputs=private,
            )
        elif visible_round is not None and debug_validation and caching_model is not None:
            logits, _ = caching_model.training_critic_values_and_cache(
                requests, readout_rows=leaves, critic_inputs=private,
                visible_round=visible_round, compare_visible=True,
            )
        elif visible_round is not None:
            logits = model.training_critic_values(
                requests, readout_rows=leaves, critic_inputs=private, visible_round=visible_round,
            )
        else:
            logits = model.training_critic_values(requests, readout_rows=leaves, critic_inputs=private)
        if logits.ndim != 2 or logits.shape[0] != len(private) or logits.shape[1] < 2:
            raise RLOOError("Invalid critic logits shape")
        prediction = hl_gauss_expected_value(logits.detach())
        if credit is not None:
            credit.add(blocks, prediction, options)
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
            peak = sample_memory_peak()
            calibrator.observe(
                "critic", cohort.critic_features[batch_index],
                base_bytes=c_base, peak_bytes=peak,
                retries_delta=memory_alloc_retries() - c_retries0,
                total_vram_bytes=total_vram,
            )
        reports.append(stats)
        del cached, prepared
    return reports, did_backward


def _differentiate_device_batch[Step: RLOOStep](
    blocks: tuple[_Block[Step], ...],
    difference_scale: float, options: RLOOOptions, adjoint: _CohortAdjoint[Step],
    *, pcgrad_stops: tuple[int, ...], debug_validation: bool, audit_behavior: bool, train_history: bool,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales, device: torch.device,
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
            policy_scales=policy_scales, device=device,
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
    policy_objective_decisions = 0
    difference_decisions = sum(sum(episode.covered) for episode in episodes)
    policy_and_difference = 0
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
    shared = memory_plan.shared_batches
    has_overlap = prefetch_model is not None and (
        bool(shared) if shared is not None else any(
            len(cohort.batches) > 1 or (bool(cohort.critic_batches) and bool(cohort.batches))
            for cohort in memory_plan.cohorts
        )
    )
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rloo-prefetch") if has_overlap else None
    pending_future: Future[object] | None = None
    track_mem = calibrator is not None and device.type == "cuda"
    total_vram = memory_device_total() if track_mem else 0
    try:
        if device.type == "cuda" and visible_round is not None and executor is not None and prefetch_model is not None and shared:
            # Live Actors initialize the native scene packer on their owner
            # thread. Standalone models must first run the Critic here.
            from autospire.engine.native_ext import load_native_extension

            load_native_extension()
            requests = tuple(block.request for block in shared[0].blocks)
            pending_future = executor.submit(prefetch_model.prepare_training_batch, requests)
        if visible_round is not None:
            visible_round.wait()
        if options.mode == "gae":
            assert critic_model is not None
            credit = _gae_credit(
                critic_model, memory_plan, options, debug_validation=debug_validation, device=device,
                visible_round=visible_round, calibrator=calibrator, critic_scales=critic_scales, executor=executor,
            )
        else:
            credit = _RoundCredit[Step](targets={e.index: e.critic.mc_targets for e in episodes if e.critic is not None})
        advantages_by_episode = build_policy_advantages(episodes, credit.advantages, options)
        policy_scales = compute_policy_scales(episodes, options)
        train_history = model.history_requires_grad() if isinstance(model, _HistoryGradModel) else True
        has_signal_grad = credit.did_backward
        metrics_batches: list[torch.Tensor] = []
        critic_batches = credit.reports
        critic_trained = bool(critic_batches)
        pcgrad_batches: list[torch.Tensor] = []
        max_error: float | None = None
        device_batches = multi_episode_batches = max_width = adjoint_cohorts = 0
        critic_device_batches = len(critic_batches)
        for cohort_index, cohort in enumerate(memory_plan.cohorts):
            adjoint = credit.adjoints.pop(cohort_index, None)
            if adjoint is None:
                with nullcontext() if cohort.retain_history else _frozen_forward(model, history_only=True):
                    adjoint = _CohortAdjoint.prepare(
                        model, cohort, debug_validation=debug_validation, retain_graph=cohort.retain_history,
                        track_memory=track_mem,
                    )
            batches = cohort.batches
            if shared is not None:
                # All Critic cotangents are present. Finish all Actor batches
                # before releasing any of the shared history graphs.
                batches = shared if cohort_index == 0 else ()
            if executor is not None and prefetch_model is not None and batches and pending_future is None:
                first_batch = batches[0]
                first_requests = tuple(block.request for block in first_batch.blocks)
                pending_future = executor.submit(prefetch_model.prepare_training_batch, first_requests)
            if not critic_trained and critic_model is not None and cohort.critic_batches:
                value_reports, did_bwd = _cohort_critic_backward(
                    critic_model, cohort, adjoint, options, critic_scales, credit.targets,
                    debug_validation=debug_validation, device=device, train_history=train_history,
                    cohort_index=cohort_index, cached_critic_batches=credit.cached_inputs, visible_round=visible_round,
                    calibrator=calibrator,
                )
                has_signal_grad = has_signal_grad or did_bwd
                critic_batches.extend(value_reports)
                critic_device_batches += len(cohort.critic_batches)
            for block in cohort.episodes:
                episode = block.episode
                if episode.policy_signal:
                    weights = advantages_by_episode[episode.index]
                    for position, choice in enumerate(episode.choices):
                        if choice and (weights[position] != 0 or options.entropy_enabled):
                            policy_objective_decisions += 1
                            policy_and_difference += episode.covered[position]
            for batch_index, batch in enumerate(batches):
                blocks, stops = batch.blocks, batch.pcgrad_stops
                prepared_batch = None
                if pending_future is not None:
                    prepared_batch = pending_future.result()
                    pending_future = None
                if executor is not None and prefetch_model is not None and batch_index + 1 < len(batches):
                    next_batch = batches[batch_index + 1]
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
                    audit_behavior=audit_behavior,
                    advantages_by_episode=advantages_by_episode,
                    policy_scales=policy_scales, device=device,
                    prepared_batch=prepared_batch,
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

    has_grads = has_signal_grad and any(p.grad is not None for p in model.parameters())
    if options.mode == "gae":
        advantages = tuple(
            credit.advantages[e.index][i] for e in episodes if e.index in credit.advantages
            for i, choice in enumerate(e.choices) if choice
        )
    else:
        advantages = tuple(e.advantage for e in episodes[:sum(map(len, groups))])
    group_count = len(groups) if options.mode == "rloo" else 0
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
        mode=options.mode,
        credit_diagnostics=credit.diagnostics.summary() if options.mode == "gae" else {},
        mean_abs_advantage=fsum(map(abs, advantages)) / len(advantages) if advantages else None,
        nonzero_advantage_fraction=sum(value != 0 for value in advantages) / len(advantages) if advantages else None,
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
    if calibrator is not None:
        memory = replace(memory, calibrator=calibrator)
    memory_plan = _plan_recipe_update(
        model, episodes, memory=memory, budget_bytes=training_memory_budget_bytes,
        optimizer_peak_bytes=memory.optimizer_peak(muon=isinstance(optimizer, MoonlightOptimizer)),
        cache_critic=options.mode == "gae",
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
        gradient_norm, gradient_clip_scale = _validate_and_publish(
            model, optimizer, has_grads, max_grad_norm=options.max_grad_norm, debug_validation=debug_validation,
        )
    finally:
        _zero_all_grads(model, optimizer)
    if has_grads and encoder_ema is not None and options.difference_enabled:
        encoder_ema.advance_scene_ema(options.scene_encoder_ema_decay)

    return replace(metrics, gradient_norm=gradient_norm, gradient_clip_scale=gradient_clip_scale)

"""Memory and batch planning for whole-run Route B RLOO updates."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import chain
from typing import Any

import numpy as np

from autospire.critic_inputs import CriticInputs
from autospire.representation.planning import WORK_COLUMN, Column, add_critic_columns, work_columns
from autospire.representation.recipe_steps import RecipeStep
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.training.batching import (
    BatchCandidate,
    RecipeTrainingMemory,
    critic_feature_columns,
    joint_feature_columns,
)
from autospire.training.rloo_math import (
    AuxiliaryEpisode,
    PlannedEpisode,
    PreparedEpisode,
    RLOOError,
    TrainingLossRequest,
)


@dataclass(frozen=True, slots=True)
class Block:
    episode: PlannedEpisode[RecipeStep]
    positions: tuple[int, ...]

    @property
    def has_actor_signal(self) -> bool:
        if isinstance(self.episode, AuxiliaryEpisode):
            return any(self.episode.covered[position] for position in self.positions)
        return any(
            self.episode.covered[position] or (self.episode.policy_signal and self.episode.choices[position])
            for position in self.positions
        )

    @property
    def has_signal(self) -> bool:
        return (
            (isinstance(self.episode, PreparedEpisode) and self.episode.critic is not None)
            or self.has_actor_signal
        )

    @property
    def request(self) -> TrainingLossRequest[RecipeStep]:
        if isinstance(self.episode, AuxiliaryEpisode):
            choices = (False,) * len(self.positions)
        else:
            choices = tuple(self.episode.choices[position] for position in self.positions)
        return (
            self.episode.steps,
            self.positions,
            choices,
            any(self.episode.covered[position] for position in self.positions),
        )


@dataclass(frozen=True, slots=True)
class RecipeEpisodeWork:
    block: Block
    start: int
    stop: int
    has_signal: bool


@dataclass(frozen=True, slots=True)
class ActorBatch:
    blocks: tuple[Block, ...]
    peak_bytes: int
    features: tuple[float, ...]
    private: tuple[CriticInputs, ...] | None

    @property
    def requests(self) -> tuple[TrainingLossRequest[RecipeStep], ...]:
        return tuple(block.request for block in self.blocks)


@dataclass(frozen=True, slots=True)
class RecipeMemoryPlan:
    episodes: tuple[Block, ...]
    critic_batches: tuple[tuple[Block, ...], ...]
    critic_features: tuple[tuple[float, float, float], ...]
    peak_bytes: int
    shared_batches: tuple[ActorBatch, ...]


@dataclass(slots=True)
class RoundWork:
    episodes: list[RecipeEpisodeWork]
    shapes: Column

    def pack(self, indices: Column, plan: Sequence[BatchCandidate]) -> tuple[tuple[Block, ...], ...]:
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
                blocks.append(Block(item.block.episode, positions))
                start = end
            batches.append(tuple(blocks))
        return tuple(batches)


def private_inputs(blocks: Sequence[Block]) -> tuple[CriticInputs, ...]:
    out: list[CriticInputs] = []
    for block in blocks:
        if isinstance(block.episode, AuxiliaryEpisode) or (data := block.episode.critic) is None:
            continue
        if len(block.positions) == len(block.episode.steps):
            out.extend(data.inputs)
        else:
            inputs = data.inputs
            out.extend(inputs[pos] for pos in block.positions)
    return tuple(out)


def round_work(
    model: RecipePolicy, episodes: Sequence[PlannedEpisode[RecipeStep]], memory: RecipeTrainingMemory,
) -> RoundWork:
    blocks = []
    for episode in episodes:
        if isinstance(episode, AuxiliaryEpisode):
            positions = tuple(i for i, covered in enumerate(episode.covered) if covered)
        elif episode.critic is not None:
            positions = tuple(range(len(episode.steps)))
        else:
            positions = tuple(
                i for i, (choice, covered) in enumerate(zip(episode.choices, episode.covered, strict=True))
                if choice or covered
            )
        if positions:
            blocks.append(Block(episode, positions))
    blocks.sort(key=lambda block: block.episode.index)
    if not blocks:
        return RoundWork([], work_columns(()))

    runs = [block.episode for block in blocks]
    count = sum(len(e.steps) for e in runs)
    choices = np.fromiter(
        chain.from_iterable(
            (False,) * len(e.steps) if isinstance(e, AuxiliaryEpisode) else e.choices
            for e in runs
        ),
        dtype=np.bool_,
        count=count,
    )
    covered = np.fromiter(chain.from_iterable(e.covered for e in runs), dtype=np.bool_, count=count)
    if all(hasattr(e.steps, "planning_counts") for e in runs):
        records: Any = np.concatenate([cast_counts(e.steps) for e in runs], axis=0)
    else:
        records = [step.planning for e in runs for step in e.steps]
    shapes = model.training_memory_columns(records, choices, covered)
    private = []
    for episode in runs:
        if isinstance(episode, AuxiliaryEpisode) or episode.critic is None:
            continue
        for step, item in zip(episode.steps, episode.critic.inputs, strict=True):
            native = step.scene._native
            assert native is not None
            private.append(item.planning(hidden_map_count=native._raw.critic_hidden_map_count))
    if private:
        targets = np.repeat(
            [isinstance(e, PreparedEpisode) and e.critic is not None for e in runs],
            [len(e.steps) for e in runs],
        )
        forced = targets & ~(choices | covered)
        add_critic_columns(shapes, private, targets, forced)

    work = []
    start = 0
    for block in blocks:
        stop = start + len(block.episode.steps)
        work.append(RecipeEpisodeWork(block, start, stop, block.has_signal))
        start = stop
    return RoundWork(work, shapes)


def cast_counts(steps: Any) -> Any:
    return steps.planning_counts


def _actor_groups(work: Sequence[RecipeEpisodeWork]) -> list[Column]:
    """Group only by private-target presence so mixed-character batches merge adaptively."""
    groups: dict[bool, list[Column]] = {}
    for item in work:
        episode = item.block.episode
        chosen = np.asarray(item.block.positions, dtype=np.int64)
        private = isinstance(episode, PreparedEpisode) and episode.critic is not None
        groups.setdefault(private, []).append(chosen + item.start)
    return [np.concatenate(parts) for parts in groups.values()]


def _plan_actor_batches(
    work: RoundWork, memory: RecipeTrainingMemory, budget: int, resident: int = 0,
) -> tuple[ActorBatch, ...]:
    planned = []
    for group in _actor_groups(work.episodes):
        slices = (
            [part for part in np.array_split(group, 4) if part.size]
            if len(group) >= 512
            else [group]
        )
        for sub_group in slices:
            shapes = work.shapes.take(sub_group, axis=1)
            cuts = memory.plan_scenes(shapes, resident_bytes=resident, budget_bytes=budget)
            if cuts is None:
                raise RLOOError("Training memory budget cannot fit a joint training batch")
            offset = 0
            for blocks, cut in zip(work.pack(sub_group, cuts), cuts, strict=True):
                chunk = shapes[:, offset:cut.stop]
                features = tuple(float(column.sum()) for column in joint_feature_columns(chunk))
                planned.append(ActorBatch(blocks, cut.peak_bytes, features, private_inputs(blocks) or None))
                offset = cut.stop
    return tuple(planned)


def _critic_features(shapes: Column) -> tuple[float, float, float]:
    tokens, records, pairs = critic_feature_columns(shapes)
    return float(tokens.sum()), float(records.sum()), float(pairs.sum())


def plan_recipe_update(
    model: RecipePolicy, episodes: Sequence[PlannedEpisode[RecipeStep]], *, memory: RecipeTrainingMemory,
    budget_bytes: int, optimizer_peak_bytes: int, visible_bytes: int = 0,
    precomputed_work: RoundWork | None = None,
) -> RecipeMemoryPlan:
    """Pack frozen Critic batches and adaptive mixed-character joint batches."""
    work = precomputed_work if precomputed_work is not None else round_work(model, episodes, memory)
    rows = work.episodes
    peak = optimizer_peak_bytes if any(row.has_signal for row in rows) else memory.active_bytes
    if peak > budget_bytes:
        raise RLOOError(f"Training memory budget {budget_bytes} bytes cannot fit the estimated optimizer peak of {peak} bytes")

    frozen = replace(memory, active_bytes=memory.active_bytes + visible_bytes, gradient_bytes=0)
    indices = np.flatnonzero(work.shapes[WORK_COLUMN.critic_tokens]) if rows else np.empty(0, dtype=np.int64)
    critic_slices = (
        [part for part in np.array_split(indices, 4) if part.size]
        if indices.size >= 512
        else ([indices] if indices.size else [])
    )
    critic_batches_list: list[tuple[Block, ...]] = []
    features: list[tuple[float, float, float]] = []
    for sub_indices in critic_slices:
        shapes = work.shapes.take(sub_indices, axis=1)
        cuts = frozen.plan_critic(shapes, resident_bytes=0, budget_bytes=budget_bytes)
        if cuts is None:
            raise RLOOError("Training memory budget cannot fit frozen Critic batch")
        offset = 0
        for cut in cuts:
            features.append(_critic_features(shapes[:, offset:cut.stop]))
            peak = max(peak, cut.peak_bytes)
            offset = cut.stop
        critic_batches_list.extend(work.pack(sub_indices, cuts))
    critic_batches = tuple(critic_batches_list)
    batches = _plan_actor_batches(work, memory, budget_bytes, resident=0)
    return RecipeMemoryPlan(
        tuple(item.block for item in rows),
        critic_batches,
        tuple(features),
        max((peak, *(batch.peak_bytes for batch in batches))),
        batches,
    )

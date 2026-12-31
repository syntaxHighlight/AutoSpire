"""Memory and batch planning for whole-run Route B RLOO updates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from random import Random

import numpy as np

from autospire.config import DEFAULT_CHARACTER_EXPERT_CHARACTERS, normalize_character_name
from autospire.representation.critic_inputs import CriticInputs
from autospire.representation.planning import Column, add_critic_columns, work_columns
from autospire.representation.recipe_steps import RecipeStep
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.training.batching import (
    BatchCandidate,
    RecipeTrainingMemory,
    joint_feature_columns,
)
from autospire.training.rloo_math import (
    PreparedEpisode,
    RLOOError,
    TrainingLossRequest,
)

_DEFAULT_CHAR_RANK = {
    normalize_character_name(name): idx
    for idx, name in enumerate(DEFAULT_CHARACTER_EXPERT_CHARACTERS)
}
_MIN_PREFETCH_SPLIT_STEPS = 512
_MIN_PREFETCH_BATCHES = 2
_MAX_MICROBATCH_DECISIONS = 4096
_MAX_MICROBATCH_WORKSPACE_BYTES = 24 << 30


@dataclass(frozen=True, slots=True)
class Block:
    episode: PreparedEpisode[RecipeStep]
    positions: tuple[int, ...]

    @property
    def has_actor_signal(self) -> bool:
        return any(
            self.episode.policy_signal and self.episode.choices[position]
            for position in self.positions
        )

    @property
    def has_signal(self) -> bool:
        return self.episode.critic is not None or self.has_actor_signal

    @property
    def request(self) -> TrainingLossRequest[RecipeStep]:
        choices = tuple(self.episode.choices[position] for position in self.positions)
        return (self.episode.steps, self.positions, choices)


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
    peak_bytes: int
    shared_batches: tuple[ActorBatch, ...]


@dataclass(slots=True)
class RoundWork:
    episodes: list[RecipeEpisodeWork]
    shapes: Column

    def pack(self, indices: Column, plan: Sequence[BatchCandidate]) -> tuple[tuple[Block, ...], ...]:
        """Map clustered round offsets to per-episode sorted local positions."""
        if not plan:
            return ()
        stops = np.asarray([item.stop for item in self.episodes], dtype=np.int64)
        batches: list[tuple[Block, ...]] = []
        start = 0
        for batch in plan:
            chunk = indices[start:batch.stop]
            start = batch.stop
            if not chunk.size:
                batches.append(())
                continue
            # Sort within each microbatch so each episode yields one Block with strictly
            # increasing local positions while preserving the outer (character, scene) clustering.
            ordered = np.sort(chunk)
            episode_ends = ordered.searchsorted(stops)
            blocks: list[Block] = []
            pos = 0
            first = 0
            chunk_len = int(ordered.size)
            while pos < chunk_len:
                while episode_ends[first] <= pos:
                    first += 1
                item = self.episodes[first]
                end = int(episode_ends[first])
                positions = tuple((ordered[pos:end] - item.start).tolist())
                blocks.append(Block(item.block.episode, positions))
                pos = end
            batches.append(tuple(blocks))
        return tuple(batches)


def private_inputs(blocks: Sequence[Block]) -> tuple[CriticInputs, ...]:
    out: list[CriticInputs] = []
    for block in blocks:
        if (data := block.episode.critic) is None:
            continue
        if len(block.positions) == len(block.episode.steps):
            out.extend(data.inputs)
        else:
            inputs = data.inputs
            out.extend(inputs[pos] for pos in block.positions)
    return tuple(out)


def round_work(
    model: RecipePolicy, episodes: Sequence[PreparedEpisode[RecipeStep]], memory: RecipeTrainingMemory,
) -> RoundWork:
    blocks = []
    for episode in episodes:
        if episode.critic is not None:
            positions = tuple(range(len(episode.steps)))
        else:
            positions = tuple(i for i, choice in enumerate(episode.choices) if choice)
        if positions:
            blocks.append(Block(episode, positions))
    blocks.sort(key=lambda block: block.episode.index)
    if not blocks:
        return RoundWork([], work_columns(()))

    runs = [block.episode for block in blocks]
    count = sum(len(e.steps) for e in runs)
    choices = np.fromiter(
        chain.from_iterable(e.choices for e in runs),
        dtype=np.bool_,
        count=count,
    )
    records = [step.planning for e in runs for step in e.steps]
    shapes = model.training_memory_columns(records, choices)
    private = []
    for episode in runs:
        if episode.critic is None:
            continue
        for step, item in zip(episode.steps, episode.critic.inputs, strict=True):
            native = step.scene._native
            assert native is not None
            private.append(item.planning(hidden_map_count=native._raw.critic_hidden_map_count))
    if private:
        targets = np.repeat(
            [e.critic is not None for e in runs],
            [len(e.steps) for e in runs],
        )
        forced = targets & ~choices
        add_critic_columns(shapes, private, targets, forced)

    work = []
    start = 0
    for block in blocks:
        stop = start + len(block.episode.steps)
        work.append(RecipeEpisodeWork(block, start, stop, block.has_signal))
        start = stop
    return RoundWork(work, shapes)


def _character_rank(
    character: str | None,
    character_order: Mapping[str, int] | None,
) -> tuple[int, int | str]:
    if character is None:
        return (0, 0)
    norm = normalize_character_name(character)
    if character_order is not None:
        if character in character_order:
            return (0, character_order[character])
        if norm in character_order:
            return (0, character_order[norm])
    idx = _DEFAULT_CHAR_RANK.get(norm)
    return (0, idx) if idx is not None else (1, norm)


def _actor_groups(
    work: Sequence[RecipeEpisodeWork],
    *,
    character_order: Mapping[str, int] | None = None,
) -> list[Column]:
    """Group by private-target presence; split per character when character MoE is active so every device batch is dense GEMM."""
    if character_order is not None:
        groups: dict[tuple[bool, tuple[int, int | str]], dict[int, list[Column]]] = {}
        for item in work:
            episode = item.block.episode
            positions = item.block.positions
            if not positions:
                continue
            private = episode.critic is not None
            char_key = _character_rank(episode.character, character_order)
            offsets = np.asarray(positions, dtype=np.int64) + item.start
            steps = episode.steps
            scene_kinds = np.fromiter((steps[p].scene_kind for p in positions), dtype=np.int32, count=len(positions))
            clusters = groups.setdefault((private, char_key), {})
            first_scene = int(scene_kinds[0])
            if bool(np.all(scene_kinds == first_scene)):
                clusters.setdefault(first_scene, []).append(offsets)
            else:
                for sk in np.unique(scene_kinds):
                    sk_int = int(sk)
                    clusters.setdefault(sk_int, []).append(offsets[scene_kinds == sk_int])
        ordered_groups: list[Column] = []
        for group_key in sorted(groups):
            clusters = groups[group_key]
            parts = [part for sk in sorted(clusters) for part in clusters[sk]]
            if parts:
                ordered_groups.append(np.concatenate(parts))
        return ordered_groups

    dense_groups: dict[bool, dict[tuple[tuple[int, int | str], int], list[Column]]] = {}
    for item in work:
        episode = item.block.episode
        positions = item.block.positions
        if not positions:
            continue
        private = episode.critic is not None
        char_key = _character_rank(episode.character, None)
        offsets = np.asarray(positions, dtype=np.int64) + item.start
        steps = episode.steps
        scene_kinds = np.fromiter((steps[p].scene_kind for p in positions), dtype=np.int32, count=len(positions))
        clusters_d = dense_groups.setdefault(private, {})
        first_scene = int(scene_kinds[0])
        if bool(np.all(scene_kinds == first_scene)):
            clusters_d.setdefault((char_key, first_scene), []).append(offsets)
        else:
            for sk in np.unique(scene_kinds):
                sk_int = int(sk)
                clusters_d.setdefault((char_key, sk_int), []).append(offsets[scene_kinds == sk_int])
    ordered_dense: list[Column] = []
    for clusters_d in dense_groups.values():
        parts = [part for key in sorted(clusters_d) for part in clusters_d[key]]
        if parts:
            ordered_dense.append(np.concatenate(parts))
    return ordered_dense


def _sort_group_by_action_count(group: Column, shapes: Column) -> Column:
    """Sort decisions by action count K so rare high-K outliers never inflate `[B, K_max]` padding."""
    if group.size <= 1:
        return group
    from autospire.representation.planning import WORK_COLUMN

    action_bytes = shapes[WORK_COLUMN.root_score_bytes, group]
    order = np.argsort(action_bytes, kind="stable")
    return group[order]


def _emit_planned_batches(
    work: RoundWork,
    indices: Column,
    shapes: Column,
    cuts: Sequence[BatchCandidate],
    out: list[ActorBatch],
) -> None:
    offset = 0
    for blocks, cut in zip(work.pack(indices, cuts), cuts, strict=True):
        chunk = shapes[:, offset:cut.stop]
        features = tuple(float(column.sum()) for column in joint_feature_columns(chunk))
        out.append(ActorBatch(blocks, cut.peak_bytes, features, private_inputs(blocks) or None))
        offset = cut.stop


def _plan_actor_batches(
    work: RoundWork, memory: RecipeTrainingMemory, budget: int, resident: int = 0,
    *, character_order: Mapping[str, int] | None = None,
    min_prefetch_batches: int = _MIN_PREFETCH_BATCHES,
) -> tuple[ActorBatch, ...]:
    planned: list[ActorBatch] = []
    groups = _actor_groups(work.episodes, character_order=character_order)
    need_prefetch_split = len(groups) < min_prefetch_batches
    # Cap single-microbatch workspace on large-VRAM GPUs (e.g. 96 GB G4) so greedy cuts never
    # stuff 95%+ of VRAM into Cut #1 and OOM on high-K or long-episode variance.
    soft_cap = max(memory.step_base + _MAX_MICROBATCH_WORKSPACE_BYTES, memory.step_base * 2)
    effective_budget = min(budget, soft_cap)
    for raw_group in groups:
        group = _sort_group_by_action_count(raw_group, work.shapes)
        shapes = work.shapes.take(group, axis=1)
        cuts = memory.plan_scenes(shapes, resident_bytes=resident, budget_bytes=effective_budget)
        if cuts is None:
            raise RLOOError("Training memory budget cannot fit a joint training batch")
        count_splits = (len(group) + _MAX_MICROBATCH_DECISIONS - 1) // _MAX_MICROBATCH_DECISIONS
        prefetch_splits = (
            min(
                max(min_prefetch_batches, 3 if len(group) >= 3 * _MIN_PREFETCH_SPLIT_STEPS else 2),
                max(2, len(group) // 256),
            )
            if need_prefetch_split and len(group) >= _MIN_PREFETCH_SPLIT_STEPS
            else 1
        )
        target_splits = max(len(cuts), count_splits, prefetch_splits)
        if target_splits > 1:
            slices = [part for part in np.array_split(group, target_splits) if part.size]
            for sub_group in slices:
                sub_shapes = work.shapes.take(sub_group, axis=1)
                sub_cuts = memory.plan_scenes(sub_shapes, resident_bytes=resident, budget_bytes=effective_budget)
                if sub_cuts is None:
                    raise RLOOError("Training memory budget cannot fit a joint training batch")
                _emit_planned_batches(work, sub_group, sub_shapes, sub_cuts, planned)
        else:
            _emit_planned_batches(work, group, shapes, cuts, planned)
    return tuple(planned)


def partition_groups_minibatches(
    groups: Sequence[Sequence[object]],
    episodes: Sequence[PreparedEpisode[RecipeStep]],
    num_minibatches: int,
    *,
    shuffle_seed: int = 0,
) -> tuple[tuple[PreparedEpisode[RecipeStep], ...], ...]:
    """Partition episodes into (character, ascension)-stratified, deterministically shuffled minibatches."""
    if num_minibatches <= 1 or len(groups) < 2:
        return (tuple(episodes),)
    m = min(num_minibatches, len(groups))
    group_slices: list[tuple[tuple[str, int], tuple[PreparedEpisode[RecipeStep], ...]]] = []
    cursor = 0
    for group in groups:
        size = len(group)
        ep_slice = tuple(episodes[cursor : cursor + size])
        cursor += size
        if not ep_slice:
            continue
        stratum = (ep_slice[0].character or "", -1 if ep_slice[0].ascension is None else int(ep_slice[0].ascension))
        group_slices.append((stratum, ep_slice))
    if len(group_slices) < 2:
        return (tuple(episodes),)
    m = min(m, len(group_slices))
    # Stratify by (character, ascension), shuffle within each stratum, and rotate start bucket
    # so deterministic retention slots never couple to a fixed minibatch index.
    by_stratum: dict[tuple[str, int], list[tuple[PreparedEpisode[RecipeStep], ...]]] = {}
    for stratum, ep_slice in group_slices:
        by_stratum.setdefault(stratum, []).append(ep_slice)
    rng = Random(shuffle_seed)
    ordered_groups: list[tuple[PreparedEpisode[RecipeStep], ...]] = []
    for stratum in sorted(by_stratum):
        items = by_stratum[stratum]
        rng.shuffle(items)
        ordered_groups.extend(items)
    offset = rng.randrange(m)
    buckets: list[list[PreparedEpisode[RecipeStep]]] = [[] for _ in range(m)]
    for idx, ep_slice in enumerate(ordered_groups):
        buckets[(idx + offset) % m].extend(ep_slice)
    return tuple(tuple(bucket) for bucket in buckets if bucket)


def plan_recipe_update(
    model: RecipePolicy, episodes: Sequence[PreparedEpisode[RecipeStep]], *, memory: RecipeTrainingMemory,
    budget_bytes: int, optimizer_peak_bytes: int,
    precomputed_work: RoundWork | None = None,
) -> RecipeMemoryPlan:
    """Plan (character, scene)-clustered joint training microbatches."""
    work = precomputed_work if precomputed_work is not None else round_work(model, episodes, memory)
    rows = work.episodes
    peak = optimizer_peak_bytes if any(row.has_signal for row in rows) else memory.active_bytes
    if peak > budget_bytes:
        raise RLOOError(f"Training memory budget {budget_bytes} bytes cannot fit the estimated optimizer peak of {peak} bytes")

    batches = _plan_actor_batches(
        work, memory, budget_bytes, resident=0,
        character_order=model._character_order or None,
    )
    return RecipeMemoryPlan(
        tuple(item.block for item in rows),
        max((peak, *(batch.peak_bytes for batch in batches))),
        batches,
    )


def plan_recipe_minibatches(
    model: RecipePolicy,
    episodes: Sequence[PreparedEpisode[RecipeStep]],
    groups: Sequence[Sequence[object]],
    *,
    num_minibatches: int,
    memory: RecipeTrainingMemory,
    budget_bytes: int,
    optimizer_peak_bytes: int,
    precomputed_work: RoundWork | None = None,
    shuffle_seed: int = 0,
) -> tuple[tuple[Block, ...], int, tuple[tuple[tuple[PreparedEpisode[RecipeStep], ...], RecipeMemoryPlan], ...]]:
    """Plan full-round episode list plus one or more stratified shuffled minibatch memory plans."""
    work = precomputed_work if precomputed_work is not None else round_work(model, episodes, memory)
    rows = work.episodes
    full_blocks = tuple(item.block for item in rows)
    base_peak = optimizer_peak_bytes if any(row.has_signal for row in rows) else memory.active_bytes
    if base_peak > budget_bytes:
        raise RLOOError(
            f"Training memory budget {budget_bytes} bytes cannot fit the estimated optimizer peak of {base_peak} bytes",
        )
    partitions = partition_groups_minibatches(groups, episodes, num_minibatches, shuffle_seed=shuffle_seed)
    if len(partitions) == 1:
        batches = _plan_actor_batches(
            work, memory, budget_bytes, resident=0,
            character_order=model._character_order or None,
        )
        peak = max((base_peak, *(batch.peak_bytes for batch in batches)))
        return full_blocks, peak, ((partitions[0], RecipeMemoryPlan(full_blocks, peak, batches)),)

    mb_plans: list[tuple[tuple[PreparedEpisode[RecipeStep], ...], RecipeMemoryPlan]] = []
    peak = base_peak
    for mb_eps in partitions:
        ep_ids = {ep.index for ep in mb_eps}
        # Preserve work.episodes ascending start/stop order so RoundWork.pack searchsorted stays exact.
        mb_rows = [row for row in rows if row.block.episode.index in ep_ids]
        mb_work = RoundWork(mb_rows, work.shapes)
        mb_batches = _plan_actor_batches(
            mb_work, memory, budget_bytes, resident=0,
            character_order=model._character_order or None,
        )
        mb_peak = max((base_peak, *(batch.peak_bytes for batch in mb_batches)))
        peak = max(peak, mb_peak)
        mb_plans.append((mb_eps, RecipeMemoryPlan(tuple(row.block for row in mb_rows), mb_peak, mb_batches)))
    return full_blocks, peak, tuple(mb_plans)

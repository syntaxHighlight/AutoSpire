"""Packed recipe training shapes, empirical memory estimates, and O(N) greedy batch planning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from operator import attrgetter
from typing import cast

import numpy as np
from numpy.typing import NDArray

from autospire.representation.packing import scene_capacity
from autospire.training.batch_planning import BatchCandidate

type Column = NDArray[np.int64]
type Count = int | Column

# Enumerate the same capacity breakpoints as the packer, with eight
# tile-aligned buckets per doubling above 512.
def _buckets() -> Column:
    result = [0]
    while result[-1] < 1 << 62:
        result.append(scene_capacity(result[-1] + 1))
    return np.asarray(result, dtype=np.int64)


_BUCKETS = _buckets()


def _capacity(rows: Count) -> Count:
    if isinstance(rows, int):
        return scene_capacity(rows)
    return _BUCKETS[_BUCKETS.searchsorted(rows)]


def _maximum(left: Count, right: Count) -> Count:
    if isinstance(left, int) and isinstance(right, int):
        return max(left, right)
    return np.maximum(left, right)


def _minimum(left: Count, right: Count) -> Count:
    if isinstance(left, int) and isinstance(right, int):
        return min(left, right)
    return np.minimum(left, right)


def _cuda_attention_workspace(rows: Count, pairs: Count, width: int, heads: int, *, backward: bool) -> Count:
    row_bytes = (32 if backward else 16) * width
    score_bytes = (16 if backward else 4) * heads
    return 2 * rows * row_bytes + 4 * pairs * score_bytes


@dataclass(frozen=True, slots=True)
class RecipeDecisionWork:
    history_rows: int
    history_pool_rows: int
    scene_rows: int
    scene_pairs: int
    scene_auxiliary_rows: int
    critic_tokens: int = 0
    successor_rows: int = 0
    successor_pairs: int = 0
    public_rows: int = 0
    successor_readout_rows: int = 0
    teacher_rows: int = 0
    teacher_auxiliary_rows: int = 0
    root_score_bytes: int = 0
    critic_pool_records: int = 0
    critic_entity_rows: int = 0
    critic_stage_messages: int = 0
    critic_message_count: int = 0


_WORK_VALUES = attrgetter(*(field.name for field in fields(RecipeDecisionWork)))


def work_columns(shapes: Sequence[RecipeDecisionWork]) -> Column:
    return np.asarray(list(map(_WORK_VALUES, shapes)), dtype=np.int64).T


@dataclass(frozen=True, slots=True)
class RecipeTrainingMemory:
    active_bytes: int
    gradient_bytes: int
    width: int
    heads: int
    scene_layers: int
    scene_hidden: int
    scene_compute_bytes: int
    history_slots: int
    history_layers: int
    history_pool_pads_keys: bool
    successor_layers: int = 0
    critic_width: int = 0
    critic_heads: int = 0
    critic_layers: int = 0
    critic_feed_forward: int = 0
    critic_readout: int = 0
    history_width: int | None = None
    history_heads: int | None = None
    embedding_width: int | None = None
    cuda: bool = False
    scene_fusion: int = 1
    triton_attention: bool = False

    def logical_budget(self, budget_bytes: int) -> int:
        """Preserve the 8 GiB PCGrad grouping when enlarging physical CUDA packs."""
        return min(budget_bytes, 8 << 30) if self.triton_attention else budget_bytes

    def _cuda_workspace(self, workspace: Count) -> Count:
        """Reserve centralized CUDA workspace margin for unfused embeddings and bucketed SDPA."""
        return workspace + (workspace >> 1) if self.cuda else workspace

    def history_resident_bytes[T: (int, Column)](self, episodes: T, longest: T) -> T:
        return cast(T, 8 * episodes * (longest + 1) * self.history_slots * self.width)

    def history_layout_bytes(self, rows: int, steps: int, pool_rows: int) -> int:
        # Settled before/after and pick columns, pooled record positions and
        # readout tile tables, plus two int64 episode gather/scatter positions.
        return 64 * rows + 96 * pool_rows + (64 + 8 * self.history_slots) * steps

    def history_activation_bytes(
        self, episodes: int, longest: int, rows: int, steps: int, pool_rows: int,
    ) -> int:
        """Additional saved tensors kept across device sweeps, excluding readouts and cotangents."""
        hw = self.history_width or self.width
        heads = self.history_heads or self.heads
        embedding = max(self.width, self.embedding_width or self.width)
        queries = steps * self.history_slots
        cells = episodes * self.history_slots * longest
        # Embedding bag, normalization and settled projections. Pooling saves records,
        # K/V, query, output, LSE and the inputs to the final normalization/projection.
        saved = 24 * embedding * rows + pool_rows * (12 * self.width + 8 * hw + 16)
        saved += queries * (28 * hw + 4 * heads + 8)
        # Each FP32 scan layer saves its input, gate, candidate, state and hidden sequence.
        saved += self.history_layers * (16 * cells + 4 * episodes * self.history_slots) * hw
        return saved

    def history_peak[T: (int, Column)](
        self, episodes: T, longest: T, rows: T, steps: T, pool_length: T, *,
        pool_rows: T, logical: bool = False,
    ) -> tuple[T, T]:
        scan_batches = episodes * self.history_slots * (longest > 0)
        scan_cells = scan_batches * longest
        resident = self.history_resident_bytes(episodes, longest)
        padded_pool = pool_length * steps if self.history_pool_pads_keys else 0
        pool_queries = steps * self.history_slots
        history_width = self.history_width or self.width
        history_heads = self.history_heads or self.heads
        embedding_width = max(self.width, self.embedding_width or self.width)
        scratch = (48 * embedding_width * rows
                   + pool_rows * (16 * self.width + 16 * history_width + 4)
                   + padded_pool * (16 * history_width + 16 * history_heads * self.history_slots + 5)
                   + pool_queries * (32 * history_width + 4 * history_heads))
        scratch += self.history_layers * (scan_cells * (64 * history_width + 4)
                                          + scan_batches * 8 * history_width)
        scratch += 8 * scan_cells * history_width
        scratch += 8 * (steps + episodes) * self.history_slots * self.width
        scratch += 8 * steps * self.history_slots * (history_width + self.width)
        workspace = scratch if self.triton_attention and not logical else self._cuda_workspace(scratch)
        peak = self.active_bytes + 4 * self.gradient_bytes + resident + workspace
        attention_keys = padded_pool if self.history_pool_pads_keys else pool_rows
        work = 2 * self.history_layers * scan_cells + attention_keys * self.history_slots // 32
        return cast(tuple[T, T], (peak, work))

    def _device_peak(self, workspace: Count, resident_bytes: int, *, tiled: bool = False) -> Count:
        scratch = workspace if tiled else self._cuda_workspace(workspace)
        return self.active_bytes + 6 * self.gradient_bytes + (64 << 20) + scratch + resident_bytes

    def scene(
        self, stop: int, rows: int, pairs: int, auxiliary_rows: int, resident_bytes: int, *,
        successor_rows: int = 0, successor_pairs: int = 0,
        successor_readout: tuple[int, int, int] = (0, 0, 0),
        teacher_rows: int = 0, teacher_auxiliary: int = 0, root_score_bytes: int = 0,
    ) -> BatchCandidate:
        """Logical PCGrad boundaries retain the original padded attention budget."""
        linear = self._scene_linear(
            rows, pairs, auxiliary_rows, successor_rows, successor_pairs, teacher_rows, teacher_auxiliary, root_score_bytes,
        )
        peak = self._scene_peak(rows, successor_rows, successor_readout, linear, resident_bytes)
        return BatchCandidate(stop, int(peak), 0)

    def _scene_linear(
        self, rows: Count, pairs: Count, auxiliary_rows: Count, successor_rows: Count, successor_pairs: Count,
        teacher_rows: Count, teacher_auxiliary: Count, root_score_bytes: Count,
    ) -> Count:
        """These terms add across decisions and can be priced once before the greedy scan."""
        workspace = auxiliary_rows * 32 * self.width
        workspace += (pairs + successor_pairs) * 8 * self.heads
        if self.cuda:
            workspace += self.scene_layers * _cuda_attention_workspace(
                rows, pairs, self.width, self.heads, backward=True,
            )
            workspace += max(0, self.successor_layers - 1) * _cuda_attention_workspace(
                successor_rows, successor_pairs, self.width, self.heads, backward=True,
            )
        workspace += root_score_bytes
        excess_embedding = max(0, (self.embedding_width or self.width) - self.width)
        workspace += 16 * (rows + auxiliary_rows) * excess_embedding
        workspace += (teacher_rows * (16 * self.width + 4 * excess_embedding)
                      + teacher_auxiliary * 24 * self.width)
        return workspace

    def _scene_peak(
        self, rows: Count, successor_rows: Count, successor_readout: tuple[Count, Count, Count],
        linear: Count, resident_bytes: int,
    ) -> Count:
        capacity = _capacity(rows)
        successor_capacity = _capacity(successor_rows)
        row_bytes = 44 * self.width + self.scene_compute_bytes * (14 * self.width + 10 * self.scene_hidden)
        workspace = linear + (capacity * self.scene_layers + successor_capacity * self.successor_layers) * row_bytes
        scenes, max_keys, max_queries = successor_readout
        workspace += scenes * (32 * self.width * (max_keys + max_queries)
                               + 16 * self.heads * max_keys * max_queries)
        workspace += (scenes > 1) * scenes * max_queries * (16 * self.width + 4)
        workspace += (4 - self.scene_compute_bytes) * (
            14 * self.width * successor_capacity + 10 * self.scene_hidden * scenes * max_queries
        )
        return self._device_peak(workspace, resident_bytes)

    def _tiled_stack(
        self, rows: Count, layers: int, hidden: int, *, readout_keys: Count, queries: Count,
    ) -> Count:
        """Packed residuals and RMSNorm in FP32, QKV, attention output, FFN and row LSE."""
        width, size = self.width, self.scene_compute_bytes
        saved = 16 * width + size * (6 * width + 4 * hidden) + 4 * self.heads
        # The final readout projects all K/V, but only runs Q, output and SwiGLU on selected rows.
        readout = 16 * width * readout_keys + queries * (24 * width + 16 * hidden + 4 * self.heads)
        # FP32 attention gradients or temporary SwiGLU gradients for one layer at a time.
        scratch = _maximum(16 * width * _maximum(rows, readout_keys), _maximum(4 * size * hidden * rows, 16 * hidden * queries))
        return rows * layers * saved + readout + scratch

    def fused_scene_peak(self, shapes: Sequence[RecipeDecisionWork] | Column, resident_bytes: int) -> int:
        """Reprice only the physical pack. Keep the original PCGrad plan unchanged."""
        columns = shapes.T if isinstance(shapes, np.ndarray) else work_columns(shapes)
        (_, _, rows, _, auxiliary, _, successor_rows, _, _, queries, teacher, teacher_aux,
         root_bytes, *_) = columns.sum(axis=1).tolist()
        successor = scene_capacity(successor_rows)
        excess = max(0, (self.embedding_width or self.width) - self.width)
        workspace = self._tiled_stack(
            scene_capacity(rows), self.scene_layers, self.scene_hidden, readout_keys=0, queries=0,
        )
        if successor:
            workspace += self._tiled_stack(
                successor, max(0, self.successor_layers - 1), self.scene_hidden,
                readout_keys=successor, queries=queries,
            )
        workspace += auxiliary * 32 * self.width + 16 * (rows + auxiliary) * excess
        workspace += root_bytes + teacher * (16 * self.width + 4 * excess) + teacher_aux * 24 * self.width
        return int(self._device_peak(workspace, resident_bytes, tiled=True))

    def critic_cache_bytes(self, rows: Count, public_rows: Count, records: Count) -> Count:
        # Detached H, possible enemy/room anchors, gather, private indices and tile tables.
        return 4 * self.width * (public_rows + records) + 32 * rows + 48 * records

    def _tiled_critic_workspace(
        self, count: Count, rows: Count, records: Count, public_rows: Count, encoding_bytes: Count,
    ) -> Count:
        # Critic inherits the scene width and heads. Only its final layer is query-only.
        critic = self._tiled_stack(
            rows, max(0, self.critic_layers - 1), self.critic_feed_forward, readout_keys=rows, queries=count,
        )
        embedding = max(self.width, self.embedding_width or self.width)
        critic += 16 * self.width * rows + 32 * self.critic_readout * count
        critic += records * (16 * embedding + 32 * self.width + 24)
        # Pass 1 executes the Actor without gradients. At most one layer is live.
        actor_rows = _capacity(public_rows + count * self.history_slots)
        actor = actor_rows * (32 * self.width + 8 * embedding
                              + self.scene_compute_bytes * (6 * self.width + 4 * self.scene_hidden))
        return _maximum(_maximum(critic, actor), encoding_bytes)

    def _critic_workspace(self, count: Count, longest: Count, pool_records: Count, *, public_rows: Count = 0) -> Count:
        excess_embedding = max(0, (self.embedding_width or self.width) - self.width)
        per_token = (32 * self.width + 64 * self.critic_width + 4 * excess_embedding
                     + self.critic_layers * (96 * self.critic_width + 40 * self.critic_feed_forward) + 16)
        per_token_sq = self.critic_layers * 16 * self.critic_heads
        per_item = 32 * self.critic_readout
        per_record = 16 * (self.width + excess_embedding) + 48 * self.critic_width + 24
        critic_ws = count * (longest * per_token + per_token_sq * longest * longest + per_item) + pool_records * per_record
        if isinstance(public_rows, int) and not public_rows:
            return critic_ws
        # Pass 1 runs stop-gradient Actor trunk forward to produce H and caches packed_visible across Pass 1 -> 2.
        actor_rows = public_rows + count * self.history_slots
        actor_fwd_ws = (
            _capacity(actor_rows) * self.scene_layers
            * (8 * self.width + self.scene_compute_bytes * (4 * self.width + 2 * self.scene_hidden))
        )
        if self.cuda:
            actor_pairs = _minimum(actor_rows * actor_rows, count * longest * longest)
            actor_fwd_ws += self.scene_layers * _cuda_attention_workspace(
                actor_rows, actor_pairs, self.width, self.heads, backward=False,
            )
        cache_bytes = 4 * self.width * public_rows
        return _maximum(critic_ws, actor_fwd_ws * (public_rows != 0)) + cache_bytes

    def critic(
        self, stop: int, count: int, longest: int, rows: int, resident_bytes: int, *,
        pool_records: int = 0, public_rows: int = 0, encoding_bytes: int = 0,
    ) -> BatchCandidate:
        if self.triton_attention:
            workspace = self._tiled_critic_workspace(count, rows, pool_records, public_rows, encoding_bytes)
            return BatchCandidate(stop, int(self._device_peak(workspace, resident_bytes, tiled=True)), 0)
        workspace = self._critic_workspace(count, longest, pool_records, public_rows=public_rows)
        return BatchCandidate(stop, int(self._device_peak(workspace, resident_bytes)), 0)

    def singleton_peaks(self, shapes: Column) -> Column:
        """Price all singletons at once using the logical (unfused) budget."""
        (_, _, rows, pairs, aux, tokens, succ, succ_pairs, public, queries, teacher, teacher_aux,
         root, records, *_) = shapes
        linear = self._scene_linear(rows, pairs, aux, succ, succ_pairs, teacher, teacher_aux, root)
        actor = self._scene_peak(rows, succ, ((queries > 0).astype(np.int64), succ, queries), linear, 0)
        critic = self._device_peak(self._critic_workspace(1, tokens, records, public_rows=public), 0)
        return np.maximum(actor, np.where(tokens, critic, 0))

    def plan_scenes(
        self, shapes: Sequence[RecipeDecisionWork] | Column, *, resident_bytes: int, budget_bytes: int,
    ) -> tuple[BatchCandidate, ...] | None:
        return self._sweep(shapes, resident_bytes, budget_bytes, actor=True)

    def plan_critic(
        self, shapes: Sequence[RecipeDecisionWork] | Column, *, resident_bytes: int, budget_bytes: int,
    ) -> tuple[BatchCandidate, ...] | None:
        return self._sweep(shapes, resident_bytes, budget_bytes, actor=False)

    def _sweep(
        self, shapes: Sequence[RecipeDecisionWork] | Column, resident: int, budget: int, *, actor: bool,
    ) -> tuple[BatchCandidate, ...] | None:
        """Scan candidate prefixes in chunks. Double on a miss, adapt to the last cut on a hit."""
        columns = shapes.T if isinstance(shapes, np.ndarray) else work_columns(shapes)
        if not columns.size:
            return ()
        size = columns.shape[1]
        if actor:
            (_, _, rows, pairs, aux, _, succ, succ_pairs, _, queries, teacher, teacher_aux, root, *_) = columns
            linear = self._scene_linear(rows, pairs, aux, succ, succ_pairs, teacher, teacher_aux, root)
            assert isinstance(linear, np.ndarray)
        batches = []
        start, span = 0, 128 if actor else 1024
        while start < size:
            stop = min(size, start + span)
            if actor:
                rows, succ, queries = columns[2, start:stop], columns[6, start:stop], columns[9, start:stop]
                selected = queries > 0
                readout = selected.cumsum(), np.maximum.accumulate(succ * selected), np.maximum.accumulate(queries)
                peaks = self._scene_peak(
                    rows.cumsum(), succ.cumsum(), readout, linear[start:stop].cumsum(), resident,
                )
            else:
                (_, _, _, _, _, tokens, _, _, public, _, _, _, _, records, entities, stage, messages) = columns[:, start:stop]
                count = np.arange(1, stop - start + 1, dtype=np.int64)
                if self.triton_attention:
                    # The sum of per-decision maxima bounds every packed stage.
                    embedding = max(self.width, self.embedding_width or self.width)
                    encoding = entities * (24 * self.width + 8 * embedding) + stage * (32 * self.width) + messages * 40
                    workspace = self._tiled_critic_workspace(
                        count, tokens.cumsum(), records.cumsum(), public.cumsum(), encoding.cumsum(),
                    )
                else:
                    workspace = self._critic_workspace(
                        count, np.maximum.accumulate(tokens), records.cumsum(), public_rows=public.cumsum(),
                    )
                peaks = self._device_peak(workspace, resident, tiled=self.triton_attention)
            assert isinstance(peaks, np.ndarray)
            width = int(peaks.searchsorted(budget, side="right"))
            if width == 0:
                return None
            if width == span and stop < size:
                span *= 2
                continue
            start += width
            batches.append(BatchCandidate(start, int(peaks[width - 1]), 0))
            span = width + max(1, width // 4)
        return tuple(batches)

    def optimizer_peak(self, *, muon: bool) -> int:
        return self.active_bytes + (16 if muon else 9) * self.gradient_bytes

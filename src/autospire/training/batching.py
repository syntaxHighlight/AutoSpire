"""Packed recipe training shapes, empirical memory estimates, and O(N) greedy batch planning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from autospire.representation.packing import scene_capacity
from autospire.training.batch_planning import BatchCandidate


def _cuda_attention_workspace(rows: int, pairs: int, width: int, heads: int, *, backward: bool) -> int:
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

    def _cuda_workspace(self, workspace: int) -> int:
        """Reserve centralized CUDA workspace margin for unfused embeddings and bucketed SDPA."""
        return workspace + (workspace >> 1) if self.cuda else workspace

    def history_resident_bytes(self, episodes: int, longest: int) -> int:
        return 8 * episodes * (longest + 1) * self.history_slots * self.width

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

    def history_peak(
        self, episodes: int, longest: int, rows: int, steps: int, pool_length: int, *,
        pool_rows: int,
    ) -> tuple[int, int]:
        scan_batches = episodes * self.history_slots if longest else 0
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
        workspace = scratch if self.triton_attention else self._cuda_workspace(scratch)
        peak = self.active_bytes + 4 * self.gradient_bytes + resident + workspace
        attention_keys = padded_pool if self.history_pool_pads_keys else pool_rows
        work = 2 * self.history_layers * scan_cells + attention_keys * self.history_slots // 32
        return peak, work

    def _device_peak(self, workspace: int, resident_bytes: int, *, tiled: bool = False) -> int:
        scratch = workspace if tiled else self._cuda_workspace(workspace)
        return self.active_bytes + 6 * self.gradient_bytes + (64 << 20) + scratch + resident_bytes

    def scene(
        self, stop: int, rows: int, pairs: int, auxiliary_rows: int, resident_bytes: int, *,
        successor_rows: int = 0, successor_pairs: int = 0,
        successor_readout: tuple[int, int, int] = (0, 0, 0),
        teacher_rows: int = 0, teacher_auxiliary: int = 0, root_score_bytes: int = 0,
    ) -> BatchCandidate:
        """Logical PCGrad boundaries retain the original padded attention budget."""
        capacity = scene_capacity(rows)
        successor_capacity = scene_capacity(successor_rows)
        row_bytes = 44 * self.width + self.scene_compute_bytes * (14 * self.width + 10 * self.scene_hidden)
        workspace = (capacity * self.scene_layers + successor_capacity * self.successor_layers) * row_bytes
        workspace += auxiliary_rows * 32 * self.width
        workspace += (pairs + successor_pairs) * 8 * self.heads
        if self.cuda:
            workspace += self.scene_layers * _cuda_attention_workspace(
                rows, pairs, self.width, self.heads, backward=True,
            )
            workspace += max(0, self.successor_layers - 1) * _cuda_attention_workspace(
                successor_rows, successor_pairs, self.width, self.heads, backward=True,
            )
        workspace += root_score_bytes
        scenes, max_keys, max_queries = successor_readout
        workspace += scenes * (32 * self.width * (max_keys + max_queries)
                               + 16 * self.heads * max_keys * max_queries)
        if scenes > 1:
            workspace += scenes * max_queries * (16 * self.width + 4)
        workspace += (4 - self.scene_compute_bytes) * (
            14 * self.width * successor_capacity + 10 * self.scene_hidden * scenes * max_queries
        )
        excess_embedding = max(0, (self.embedding_width or self.width) - self.width)
        workspace += 16 * (rows + auxiliary_rows) * excess_embedding
        workspace += (teacher_rows * (16 * self.width + 4 * excess_embedding)
                      + teacher_auxiliary * 24 * self.width)
        return BatchCandidate(stop, self._device_peak(workspace, resident_bytes), 0)

    def _tiled_stack(
        self, rows: int, layers: int, hidden: int, *, readout_keys: int, queries: int,
    ) -> int:
        """Packed residuals and RMSNorm in FP32, QKV, attention output, FFN and row LSE."""
        width, size = self.width, self.scene_compute_bytes
        saved = 16 * width + size * (6 * width + 4 * hidden) + 4 * self.heads
        # The final readout projects all K/V, but only runs Q, output and SwiGLU on selected rows.
        readout = 16 * width * readout_keys + queries * (24 * width + 16 * hidden + 4 * self.heads)
        # FP32 attention gradients or temporary SwiGLU gradients for one layer at a time.
        scratch = max(16 * width * max(rows, readout_keys), 4 * size * hidden * rows, 16 * hidden * queries)
        return rows * layers * saved + readout + scratch

    def fused_scene_peak(self, shapes: Sequence[RecipeDecisionWork], resident_bytes: int) -> int:
        """Reprice only the physical pack. Keep the original PCGrad plan unchanged."""
        rows = sum(s.scene_rows for s in shapes)
        successor = scene_capacity(sum(s.successor_rows for s in shapes))
        auxiliary = sum(s.scene_auxiliary_rows for s in shapes)
        excess = max(0, (self.embedding_width or self.width) - self.width)
        workspace = self._tiled_stack(
            scene_capacity(rows), self.scene_layers, self.scene_hidden, readout_keys=0, queries=0,
        )
        if successor:
            workspace += self._tiled_stack(
                successor, max(0, self.successor_layers - 1), self.scene_hidden,
                readout_keys=successor, queries=sum(s.successor_readout_rows for s in shapes),
            )
        workspace += auxiliary * 32 * self.width + 16 * (rows + auxiliary) * excess
        workspace += sum(s.root_score_bytes + s.teacher_rows * (16 * self.width + 4 * excess)
                         + s.teacher_auxiliary_rows * 24 * self.width for s in shapes)
        return self._device_peak(workspace, resident_bytes, tiled=True)

    def critic_cache_bytes(self, rows: int, public_rows: int, records: int) -> int:
        # Detached H, possible enemy/room anchors, gather, private indices and tile tables.
        return 4 * self.width * (public_rows + records) + 32 * rows + 48 * records

    def _critic_encoding_workspace(self, shape: RecipeDecisionWork) -> int:
        # Before folding, raw embeddings coexist with FP32 projections and scatter buffers.
        # All edge metadata stays live, but message vectors are reused across stages.
        embedding = max(self.width, self.embedding_width or self.width)
        return (
            shape.critic_entity_rows * (24 * self.width + 8 * embedding)
            + shape.critic_stage_messages * 32 * self.width + shape.critic_message_count * 40
        )

    def _tiled_critic_workspace(
        self, count: int, rows: int, records: int, public_rows: int, encoding_bytes: int,
    ) -> int:
        # Critic inherits the scene width and heads. Only its final layer is query-only.
        critic = self._tiled_stack(
            rows, max(0, self.critic_layers - 1), self.critic_feed_forward, readout_keys=rows, queries=count,
        )
        embedding = max(self.width, self.embedding_width or self.width)
        critic += 16 * self.width * rows + 32 * self.critic_readout * count
        critic += records * (16 * embedding + 32 * self.width + 24)
        # Pass 1 executes the Actor without gradients. At most one layer is live.
        actor_rows = scene_capacity(public_rows + count * self.history_slots)
        actor = actor_rows * (32 * self.width + 8 * embedding
                              + self.scene_compute_bytes * (6 * self.width + 4 * self.scene_hidden))
        return max(critic, actor, encoding_bytes)

    def _critic_workspace(self, count: int, longest: int, pool_records: int, *, public_rows: int = 0) -> int:
        excess_embedding = max(0, (self.embedding_width or self.width) - self.width)
        per_token = (32 * self.width + 64 * self.critic_width + 4 * excess_embedding
                     + self.critic_layers * (96 * self.critic_width + 40 * self.critic_feed_forward) + 16)
        per_token_sq = self.critic_layers * 16 * self.critic_heads
        per_item = 32 * self.critic_readout
        per_record = 16 * (self.width + excess_embedding) + 48 * self.critic_width + 24
        critic_ws = count * (longest * per_token + per_token_sq * longest * longest + per_item) + pool_records * per_record
        if not public_rows:
            return critic_ws
        # Pass 1 runs stop-gradient Actor trunk forward to produce H and caches packed_visible across Pass 1 -> 2.
        actor_rows = public_rows + count * self.history_slots
        actor_fwd_ws = (
            scene_capacity(actor_rows) * self.scene_layers
            * (8 * self.width + self.scene_compute_bytes * (4 * self.width + 2 * self.scene_hidden))
        )
        if self.cuda:
            actor_pairs = min(actor_rows * actor_rows, count * longest * longest)
            actor_fwd_ws += self.scene_layers * _cuda_attention_workspace(
                actor_rows, actor_pairs, self.width, self.heads, backward=False,
            )
        cache_bytes = 4 * self.width * public_rows
        return max(critic_ws, actor_fwd_ws) + cache_bytes

    def critic(
        self, stop: int, count: int, longest: int, rows: int, resident_bytes: int, *,
        pool_records: int = 0, public_rows: int = 0, encoding_bytes: int = 0,
    ) -> BatchCandidate:
        if self.triton_attention:
            workspace = self._tiled_critic_workspace(count, rows, pool_records, public_rows, encoding_bytes)
            return BatchCandidate(stop, self._device_peak(workspace, resident_bytes, tiled=True), 0)
        workspace = self._critic_workspace(count, longest, pool_records, public_rows=public_rows)
        return BatchCandidate(stop, self._device_peak(workspace, resident_bytes), 0)

    def plan_scenes(
        self, shapes: Sequence[RecipeDecisionWork], *, resident_bytes: int, budget_bytes: int,
    ) -> tuple[BatchCandidate, ...] | None:
        """Partition scene steps greedily in O(N), packing each contiguous batch up to budget_bytes."""
        if not shapes:
            return ()
        batches: list[BatchCandidate] = []
        rows = pairs = aux = succ_rows = succ_pairs = 0
        succ_scenes = succ_max_keys = succ_max_queries = 0
        teacher_rows = teacher_aux = root_bytes = 0
        current: BatchCandidate | None = None

        for index, shape in enumerate(shapes):
            has_succ = shape.successor_readout_rows > 0
            next_rows = rows + shape.scene_rows
            next_pairs = pairs + shape.scene_pairs
            next_aux = aux + shape.scene_auxiliary_rows
            next_succ_rows = succ_rows + shape.successor_rows
            next_succ_pairs = succ_pairs + shape.successor_pairs
            next_succ_scenes = succ_scenes + int(has_succ)
            next_succ_keys = max(succ_max_keys, shape.successor_rows) if has_succ else succ_max_keys
            next_succ_queries = max(succ_max_queries, shape.successor_readout_rows) if has_succ else succ_max_queries
            next_teacher_rows = teacher_rows + shape.teacher_rows
            next_teacher_aux = teacher_aux + shape.teacher_auxiliary_rows
            next_root_bytes = root_bytes + shape.root_score_bytes
            candidate = self.scene(
                index + 1, next_rows, next_pairs, next_aux, resident_bytes,
                successor_rows=next_succ_rows, successor_pairs=next_succ_pairs,
                successor_readout=(next_succ_scenes, next_succ_keys, next_succ_queries),
                teacher_rows=next_teacher_rows, teacher_auxiliary=next_teacher_aux,
                root_score_bytes=next_root_bytes,
            )
            if candidate.peak_bytes <= budget_bytes:
                rows, pairs, aux = next_rows, next_pairs, next_aux
                succ_rows, succ_pairs = next_succ_rows, next_succ_pairs
                succ_scenes, succ_max_keys, succ_max_queries = next_succ_scenes, next_succ_keys, next_succ_queries
                teacher_rows, teacher_aux, root_bytes = next_teacher_rows, next_teacher_aux, next_root_bytes
                current = candidate
                continue
            if current is None:
                return None
            batches.append(current)
            rows, pairs, aux = shape.scene_rows, shape.scene_pairs, shape.scene_auxiliary_rows
            succ_rows, succ_pairs = shape.successor_rows, shape.successor_pairs
            succ_scenes = int(has_succ)
            succ_max_keys = shape.successor_rows if has_succ else 0
            succ_max_queries = shape.successor_readout_rows if has_succ else 0
            teacher_rows, teacher_aux, root_bytes = shape.teacher_rows, shape.teacher_auxiliary_rows, shape.root_score_bytes
            singleton = self.scene(
                index + 1, rows, pairs, aux, resident_bytes,
                successor_rows=succ_rows, successor_pairs=succ_pairs,
                successor_readout=(succ_scenes, succ_max_keys, succ_max_queries),
                teacher_rows=teacher_rows, teacher_auxiliary=teacher_aux,
                root_score_bytes=root_bytes,
            )
            if singleton.peak_bytes > budget_bytes:
                return None
            current = singleton

        assert current is not None
        batches.append(current)
        return tuple(batches)

    def plan_critic(
        self, shapes: Sequence[RecipeDecisionWork], *, resident_bytes: int, budget_bytes: int,
    ) -> tuple[BatchCandidate, ...] | None:
        """Partition critic steps greedily in O(N), packing each contiguous batch up to budget_bytes."""
        if not shapes:
            return ()
        batches: list[BatchCandidate] = []
        count = longest = rows = records = public_rows = encoding_bytes = 0
        current: BatchCandidate | None = None

        for index, shape in enumerate(shapes):
            next_count = count + 1
            next_longest = max(longest, shape.critic_tokens)
            next_rows = rows + shape.critic_tokens
            next_records = records + shape.critic_pool_records
            next_public = public_rows + shape.public_rows
            # The sum of the per-decision maxima bounds every packed stage.
            encoding = self._critic_encoding_workspace(shape) if self.triton_attention else 0
            candidate = self.critic(
                index + 1, next_count, next_longest, next_rows, resident_bytes,
                pool_records=next_records, public_rows=next_public, encoding_bytes=encoding_bytes + encoding,
            )
            if candidate.peak_bytes <= budget_bytes:
                encoding_bytes += encoding
                count, longest, rows, records, public_rows = (
                    next_count, next_longest, next_rows, next_records, next_public,
                )
                current = candidate
                continue
            if current is None:
                return None
            batches.append(current)
            count, longest, rows = 1, shape.critic_tokens, shape.critic_tokens
            records, public_rows = shape.critic_pool_records, shape.public_rows
            encoding_bytes = encoding
            singleton = self.critic(
                index + 1, count, longest, rows, resident_bytes,
                pool_records=records, public_rows=public_rows, encoding_bytes=encoding_bytes,
            )
            if singleton.peak_bytes > budget_bytes:
                return None
            current = singleton

        assert current is not None
        batches.append(current)
        return tuple(batches)

    def optimizer_peak(self, *, muon: bool) -> int:
        return self.active_bytes + (16 if muon else 9) * self.gradient_bytes

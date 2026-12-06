"""Packed recipe training shapes and empirical MLX memory estimates."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from autospire.config import scene_feed_forward_width
from autospire.training.batch_planning import BatchCandidate, plan_batches

from .scene_layout import CompressionWork

_SCENE_COST_SCALE = 8192
_SCENE_DISPATCH_COST = 2048
_ACTOR_DISPATCH_COST = 32768
_CRITIC_DISPATCH_COST = 8192
_NO_COMPRESSION = CompressionWork()


def scene_capacity(rows: int) -> int:
    quantum = max(32, 1 << max(0, rows.bit_length() - 4))
    return (rows + quantum - 1) // quantum * quantum


def _cuda_attention_workspace(rows: int, pairs: int, width: int, heads: int, *, backward: bool) -> int:
    # Power-of-two length buckets have fewer than 2x the valid rows and 4x
    # the valid score cells. The native backward may materialize the scores.
    row_bytes = (32 if backward else 16) * width
    score_bytes = (16 if backward else 4) * heads
    return 2 * rows * row_bytes + 4 * pairs * score_bytes


def compression_cost(
    work: CompressionWork, scene_width: int, width: int, hidden: int, full_layers: int, *, tiled: bool, padded: bool,
) -> int:
    # The final block projects K/V on every row. Its query projection,
    # output projection, and FFN run on readout rows.
    cost_scale = 16 * scene_width**2
    projection_cost = max(1, _SCENE_COST_SCALE * width**2 // cost_scale)
    ffn_cost = max(1, _SCENE_COST_SCALE * 3 * width * hidden // cost_scale)
    full_row_cost = 4 * projection_cost + ffn_cost
    readout_row_cost = 2 * projection_cost + ffn_cost
    row_cost = (full_layers * full_row_cost + 2 * projection_cost) * work.rows + readout_row_cost * work.queries
    full_pairs = work.tiled_pairs if tiled else work.pairs
    keys = work.groups * work.longest
    readout_pairs = keys * work.max_queries if padded else work.readout_pairs
    padded_rows = keys + work.groups * work.max_queries if padded else 0
    return row_cost + 8 * (full_layers * full_pairs + readout_pairs) + _SCENE_COST_SCALE * padded_rows


def rollout_work_units(cost: int) -> int:
    return (cost + _SCENE_COST_SCALE - 1) // _SCENE_COST_SCALE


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
    critic_map_rows: int = 0
    critic_pool_records: int = 0
    scene_compression: CompressionWork = _NO_COMPRESSION
    teacher_compression: CompressionWork = _NO_COMPRESSION
    history_recipe_terms: int = 0
    scene_recipe_terms: int = 0
    teacher_recipe_terms: int = 0
    public_recipe_terms: int = 0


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
    compression_width: int = 0
    compression_heads: int = 0
    compression_layers: int = 0
    compression_readout_pads_keys: bool = False
    cuda_attention: bool = False
    cuda_recipe_embedding: bool = False

    def _recipe_workspace(self, terms: int, *, backward: bool) -> int:
        if not self.cuda_recipe_embedding:
            return 0
        width = max(self.width, self.embedding_width or self.width)
        # Allow the FP32 gathers, cast and multiply intermediates, and CSR
        # routing columns. The VJP gathers and rounds a cotangent per term.
        return terms * ((32 if backward else 16) * width + 16)

    def history_resident_bytes(self, episodes: int, longest: int) -> int:
        # A readout and its FP32 cotangent may both back a padded cohort.
        return 8 * episodes * (longest + 1) * self.history_slots * self.width

    def history_peak(
        self, episodes: int, longest: int, rows: int, steps: int, pool_length: int, *,
        pool_rows: int, recipe_terms: int = 0,
    ) -> tuple[int, int]:
        scan_batches = episodes * self.history_slots if longest else 0
        scan_cells = scan_batches * longest
        resident = self.history_resident_bytes(episodes, longest)
        padded_pool = pool_length * steps if self.history_pool_pads_keys else 0
        pool_queries = steps * self.history_slots
        history_width = self.history_width or self.width
        history_heads = self.history_heads or self.heads
        embedding_width = max(self.width, self.embedding_width or self.width)
        # Assemble and project valid records once. Budget packed records, K/V
        # projections and their adjoints, then the MLX fallback's padded K/V,
        # indices, mask and attention workspace.
        scratch = (48 * embedding_width * rows
                   + pool_rows * (16 * self.width + 16 * history_width + 4)
                   + padded_pool * (16 * history_width + 16 * history_heads * self.history_slots + 5)
                   + pool_queries * (32 * history_width + 4 * history_heads))
        scratch += self._recipe_workspace(recipe_terms, backward=True)
        # Each slot has an independent scan over the cohort's padded time axis.
        # Budget FP32 layer activations and adjoints, the byte masks and their
        # adjoints, and the initial carry and its adjoint per episode and slot.
        scratch += self.history_layers * (scan_cells * (64 * history_width + 4)
                                          + scan_batches * 8 * history_width)
        # The scan and the scene use different axis orders. Allow a dense
        # history-width buffer and adjoint when materializing the layout change.
        scratch += 8 * scan_cells * history_width
        # History backward rebuilds the valid readouts and contracts them with the
        # saved cotangents. The rebuilt buffers overlap the resident pair.
        scratch += 8 * (steps + episodes) * self.history_slots * self.width
        if history_width != self.width:
            # The shared readout projects to scene width after packing the
            # valid history positions.
            scratch += 8 * steps * self.history_slots * (history_width + self.width)
        peak = self.active_bytes + 4 * self.gradient_bytes + resident + scratch
        attention_keys = padded_pool if self.history_pool_pads_keys else pool_rows
        work = 2 * self.history_layers * scan_cells + attention_keys * self.history_slots // 32
        return peak, work

    def scene(
        self, stop: int, rows: int, pairs: int, auxiliary_rows: int, resident_bytes: int, *,
        critic_count: int = 0, critic_tokens: int = 0, successor_rows: int = 0, successor_pairs: int = 0,
        successor_readout: tuple[int, int, int] = (0, 0, 0), dispatch_cost: int = _SCENE_DISPATCH_COST,
        teacher_rows: int = 0, teacher_auxiliary: int = 0, root_score_bytes: int = 0, critic_pool_records: int = 0,
        scene_compression: CompressionWork = _NO_COMPRESSION, teacher_compression: CompressionWork = _NO_COMPRESSION,
        recipe_terms: int = 0, teacher_recipe_terms: int = 0,
    ) -> BatchCandidate:
        capacity = scene_capacity(rows)
        successor_capacity = scene_capacity(successor_rows)
        # The coefficient allows for the forward activations and their backward workspace.
        # The pair term is an empirical allowance for attention tile work.
        row_bytes = 44 * self.width + self.scene_compute_bytes * (14 * self.width + 10 * self.scene_hidden)
        workspace = (capacity * self.scene_layers + successor_capacity * self.successor_layers) * row_bytes
        workspace += (pairs + successor_pairs) * 8 * self.heads + auxiliary_rows * 32 * self.width
        if self.cuda_attention:
            workspace += self.scene_layers * _cuda_attention_workspace(
                rows, pairs, self.width, self.heads, backward=True,
            )
            workspace += max(0, self.successor_layers - 1) * _cuda_attention_workspace(
                successor_rows, successor_pairs, self.width, self.heads, backward=True,
            )
        workspace += root_score_bytes
        scenes, max_keys, max_queries = successor_readout
        # Readout SDPA gathers a rectangle of full K/V and sparse Q, all in FP32.
        # Include its adjoints and the native fallback's attention matrix.
        workspace += scenes * (32 * self.width * (max_keys + max_queries)
                               + 16 * self.heads * max_keys * max_queries)
        if scenes > 1:
            # Two readout buckets fit within the same rectangle bound. Allow
            # FP32 concatenation and reordering buffers, cotangents, and row indices.
            workspace += scenes * max_queries * (16 * self.width + 4)
        workspace += (4 - self.scene_compute_bytes) * (
            14 * self.width * successor_capacity + 10 * self.scene_hidden * scenes * max_queries
        )
        excess_embedding = max(0, (self.embedding_width or self.width) - self.width)
        workspace += 16 * (rows + auxiliary_rows) * excess_embedding
        actor_bytes, actor_cost = self._compression(scene_compression, backward=True)
        teacher_bytes, teacher_cost = self._compression(teacher_compression, backward=False)
        workspace += actor_bytes + teacher_bytes
        workspace += (teacher_rows * (16 * self.width + 4 * excess_embedding)
                      + teacher_auxiliary * 24 * self.width)
        workspace += self._recipe_workspace(recipe_terms, backward=True)
        workspace += self._recipe_workspace(teacher_recipe_terms, backward=False)
        if critic_count:
            workspace += self._critic_workspace(critic_count, critic_tokens, critic_pool_records)
        # The dispatch weight was tuned on fixed M4 Pro replays. Keep the
        # convex penalty for working sets whose marginal throughput falls.
        cost = (_SCENE_COST_SCALE * (dispatch_cost + capacity + successor_capacity)
                + rows * rows + successor_rows * successor_rows + (pairs + successor_pairs) * 8
                + _SCENE_COST_SCALE * (teacher_rows + critic_pool_records) + actor_cost + teacher_cost)
        return BatchCandidate(stop, self._device_peak(workspace, resident_bytes), cost)

    def _compression(self, work: CompressionWork, *, backward: bool) -> tuple[int, int]:
        if not work.groups:
            return 0, 0
        width = self.compression_width
        heads = self.compression_heads
        hidden = scene_feed_forward_width(width, self.scene_hidden if width == self.width else None)
        full_layers = self.compression_layers - 1
        padded = self.compression_readout_pads_keys
        # CPU also promotes the full blocks to FP32 for their FFN.
        compute_bytes = self.scene_compute_bytes if self.cuda_attention or not padded else 4
        tiled = not padded and width // heads in range(8, 65, 8)

        # Gather and assemble group inputs, project between widths and restore
        # the readouts. The actor also keeps the saved rows and their adjoints.
        packing_bytes = (16 if backward else 8) * (self.width + width)
        workspace = (work.rows + work.queries) * (packing_bytes + 8) + 8 * work.groups
        if backward:
            full_row_bytes = 44 * width + compute_bytes * (14 * width + 10 * hidden) + 12 * heads
            final_key_bytes = 48 * width
            final_query_bytes = 52 * width + 40 * hidden + 8 * heads
            score_bytes_per_head = 16
        else:
            full_row_bytes = 16 * width + compute_bytes * (7 * width + 4 * hidden) + 4 * heads
            final_key_bytes = 16 * width
            final_query_bytes = 28 * width + 16 * hidden + 4 * heads
            score_bytes_per_head = 4
        workspace += full_layers * full_row_bytes * work.rows
        if self.cuda_attention:
            workspace += full_layers * _cuda_attention_workspace(work.rows, work.pairs, width, heads, backward=backward)
        elif not tiled:
            workspace += full_layers * score_bytes_per_head * heads * work.pairs

        # The FP32 final layer builds K/V from every row and runs Q, output
        # projection and SwiGLU on the readout rows.
        workspace += final_key_bytes * work.rows + final_query_bytes * work.queries
        if padded:
            keys = work.groups * work.longest
            queries = work.groups * work.max_queries
            readout_pairs = keys * work.max_queries
            # A shared rectangle also bounds the sum of the per-group stacks'
            # fallback rectangles when weights are separate.
            buffer_scale = 2 if backward else 1
            workspace += buffer_scale * width * (8 * keys + 8 * queries)
            workspace += 5 * keys + 8 * queries + score_bytes_per_head * heads * readout_pairs

        cost = compression_cost(work, self.width, width, hidden, full_layers, tiled=tiled, padded=padded)
        return workspace, cost

    def _device_peak(self, workspace: int, resident_bytes: int) -> int:
        return self.active_bytes + 6 * self.gradient_bytes + (64 << 20) + workspace + resident_bytes

    def _critic_workspace(self, count: int, longest: int, pool_records: int) -> int:
        # Use the densest batch shape and FP32 even for mixed-precision Critic blocks.
        excess_embedding = max(0, (self.embedding_width or self.width) - self.width)
        per_token = (32 * self.width + 64 * self.critic_width + 4 * excess_embedding
                     + self.critic_layers * (96 * self.critic_width + 40 * self.critic_feed_forward) + 16)
        # Packed pool inputs use gathers, projections and a segmented reduction before attention.
        per_record = 16 * (self.width + excess_embedding) + 48 * self.critic_width + 24
        return (count * (longest * per_token + self.critic_layers * 16 * self.critic_heads * longest**2
                         + 32 * self.critic_readout)
                + pool_records * per_record)

    def critic(
        self, stop: int, count: int, longest: int, rows: int, resident_bytes: int, *,
        pool_records: int = 0, recipe_terms: int = 0,
    ) -> BatchCandidate:
        cost = _SCENE_COST_SCALE * (_CRITIC_DISPATCH_COST + rows + pool_records) + rows * rows
        workspace = self._critic_workspace(count, longest, pool_records)
        workspace += self._recipe_workspace(recipe_terms, backward=True)
        return BatchCandidate(stop, self._device_peak(workspace, resident_bytes), cost)

    def plan_scenes(
        self, shapes: Sequence[RecipeDecisionWork], *, resident_bytes: int, budget_bytes: int,
        separate_critic: bool = False,
    ) -> tuple[BatchCandidate, ...] | None:
        dispatch = _ACTOR_DISPATCH_COST if separate_critic else _SCENE_DISPATCH_COST

        def candidates(start: int) -> Iterator[BatchCandidate]:
            rows = pairs = auxiliary = split_rows = critic_count = critic_tokens = successor_rows = successor_pairs = 0
            successor_count = max_successor_keys = max_successor_queries = 0
            teacher_rows = teacher_auxiliary = 0
            scene_compression = teacher_compression = _NO_COMPRESSION
            root_score_bytes = critic_pool_records = 0
            recipe_terms = teacher_recipe_terms = 0
            for index in range(start, len(shapes)):
                shape = shapes[index]
                rows += shape.scene_rows
                pairs += shape.scene_pairs
                auxiliary += shape.scene_auxiliary_rows
                root_score_bytes += shape.root_score_bytes
                successor_rows += shape.successor_rows
                successor_pairs += shape.successor_pairs
                teacher_rows += shape.teacher_rows
                teacher_auxiliary += shape.teacher_auxiliary_rows
                recipe_terms += shape.scene_recipe_terms
                teacher_recipe_terms += shape.teacher_recipe_terms
                scene_compression += shape.scene_compression
                teacher_compression += shape.teacher_compression
                if shape.successor_readout_rows:
                    successor_count += 1
                    max_successor_keys = max(max_successor_keys, shape.successor_rows)
                    max_successor_queries = max(max_successor_queries, shape.successor_readout_rows)
                if not separate_critic and shape.critic_tokens:
                    critic_count += 1
                    critic_tokens = max(critic_tokens, shape.critic_tokens)
                    critic_pool_records += shape.critic_pool_records
                # Each half pads by at most 31 + rows/8. Once the saved
                # quadratic work beats that padding plus a second dispatch,
                # the split stays cheaper for every longer feasible candidate.
                padding = 124 if successor_rows else 62
                split_overhead = (dispatch + padding) * _SCENE_COST_SCALE + (
                    rows + successor_rows
                ) * (_SCENE_COST_SCALE // 8)
                if split_rows and 2 * split_rows * (rows - split_rows) > split_overhead:
                    break
                candidate = self.scene(index + 1, rows, pairs, auxiliary, resident_bytes,
                                       critic_count=critic_count, critic_tokens=critic_tokens,
                                       successor_rows=successor_rows, successor_pairs=successor_pairs,
                                       successor_readout=(successor_count, max_successor_keys, max_successor_queries),
                                       teacher_rows=teacher_rows, teacher_auxiliary=teacher_auxiliary,
                                       dispatch_cost=dispatch, root_score_bytes=root_score_bytes,
                                       critic_pool_records=critic_pool_records,
                                       scene_compression=scene_compression, teacher_compression=teacher_compression,
                                       recipe_terms=recipe_terms, teacher_recipe_terms=teacher_recipe_terms)
                if candidate.peak_bytes > budget_bytes:
                    break
                yield candidate
                if not split_rows and rows >= 2048:
                    split_rows = rows

        return plan_batches(tuple(candidates(i) for i in range(len(shapes))), budget_bytes)

    def plan_critic(
        self, shapes: Sequence[RecipeDecisionWork], *, resident_bytes: int, budget_bytes: int,
    ) -> tuple[BatchCandidate, ...] | None:
        def candidates(start: int) -> Iterator[BatchCandidate]:
            rows = longest = split_rows = pool_records = recipe_terms = 0
            for index in range(start, len(shapes)):
                shape = shapes[index]
                rows += shape.critic_tokens
                longest = max(longest, shape.critic_tokens)
                pool_records += shape.critic_pool_records
                recipe_terms += shape.public_recipe_terms
                # Once the quadratic savings exceed one dispatch, the prefix and tail
                # are also cheaper for every longer feasible candidate.
                if split_rows and 2 * split_rows * (rows - split_rows) > _CRITIC_DISPATCH_COST * _SCENE_COST_SCALE:
                    break
                candidate = self.critic(index + 1, index - start + 1, longest, rows, resident_bytes,
                                        pool_records=pool_records, recipe_terms=recipe_terms)
                if candidate.peak_bytes > budget_bytes:
                    break
                yield candidate
                if not split_rows and rows * rows >= _CRITIC_DISPATCH_COST * _SCENE_COST_SCALE // 2:
                    split_rows = rows

        return plan_batches(tuple(candidates(i) for i in range(len(shapes))), budget_bytes)

    def optimizer_peak(self, *, muon: bool) -> int:
        # Old and new optimizer slots coexist while the update is evaluated.
        # Muon also retains intermediates of the Newton–Schulz iterations.
        return self.active_bytes + (16 if muon else 9) * self.gradient_bytes

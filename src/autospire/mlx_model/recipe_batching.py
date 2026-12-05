"""Packed recipe training shapes and empirical MLX memory estimates."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from autospire.training.batch_planning import BatchCandidate, plan_batches

_SCENE_COST_SCALE = 8192
_SCENE_DISPATCH_COST = 2048
_ACTOR_DISPATCH_COST = 32768
_CRITIC_DISPATCH_COST = 8192


def scene_capacity(rows: int) -> int:
    quantum = max(32, 1 << max(0, rows.bit_length() - 4))
    return (rows + quantum - 1) // quantum * quantum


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
    history_hidden: int
    successor_layers: int = 0
    critic_width: int = 0
    critic_heads: int = 0
    critic_layers: int = 0
    critic_feed_forward: int = 0
    critic_readout: int = 0
    history_width: int | None = None
    history_heads: int | None = None
    embedding_width: int | None = None

    def history_resident_bytes(self, episodes: int, longest: int) -> int:
        # A readout and its FP32 cotangent may both back a padded cohort.
        return 8 * episodes * (longest + 1) * self.history_slots * self.width

    def history_peak(
        self, episodes: int, longest: int, rows: int, steps: int, pool_length: int,
    ) -> tuple[int, int]:
        cells = episodes * longest
        resident = self.history_resident_bytes(episodes, longest)
        # History gathers one padded FP32 batch and pools it before padding the
        # temporal prefixes. Its gather adjoint accumulates into the shared rows.
        padded_pool = pool_length * steps
        # The per-record allowance includes query-side work up to the padded key
        # length. Extra queries add four FP32 buffers in each of forward and backward:
        # projected queries, attended values, output projection and pooled values.
        extra_pool_queries = max(0, self.history_slots - pool_length) * steps
        history_width = self.history_width or self.width
        history_heads = self.history_heads or self.heads
        embedding_width = max(self.width, self.embedding_width or self.width)
        scratch = (48 * embedding_width * rows
                   + padded_pool * (48 * history_width + 16 * history_heads * self.history_slots + 4)
                   + 32 * history_width * extra_pool_queries
                   + steps * 24 * self.history_hidden
                   + self.history_layers * cells * (64 * history_width + 8 * history_heads))
        if history_width != self.width:
            scratch += 8 * padded_pool * self.width
        peak = self.active_bytes + 4 * self.gradient_bytes + resident + scratch
        return peak, 2 * cells + padded_pool // 32

    def scene(
        self, stop: int, rows: int, pairs: int, auxiliary_rows: int, resident_bytes: int, *,
        critic_count: int = 0, critic_tokens: int = 0, successor_rows: int = 0, successor_pairs: int = 0,
        successor_readout: tuple[int, int, int] = (0, 0, 0), dispatch_cost: int = _SCENE_DISPATCH_COST,
    ) -> BatchCandidate:
        capacity = scene_capacity(rows)
        successor_capacity = scene_capacity(successor_rows)
        # The coefficient allows for the forward activations and their backward workspace.
        # The pair term is an empirical allowance for attention tile work.
        row_bytes = 44 * self.width + self.scene_compute_bytes * (14 * self.width + 10 * self.scene_hidden)
        workspace = (capacity * self.scene_layers + successor_capacity * self.successor_layers) * row_bytes
        workspace += (pairs + successor_pairs) * 8 * self.heads + auxiliary_rows * 32 * self.width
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
        if critic_count:
            workspace += self._critic_workspace(critic_count, critic_tokens)
        # The dispatch weight was tuned on fixed M4 Pro replays. Keep the
        # convex penalty for working sets whose marginal throughput falls.
        cost = (_SCENE_COST_SCALE * (dispatch_cost + capacity + successor_capacity)
                + rows * rows + successor_rows * successor_rows + (pairs + successor_pairs) * 8)
        return BatchCandidate(stop, self._device_peak(workspace, resident_bytes), cost)

    def _device_peak(self, workspace: int, resident_bytes: int) -> int:
        return self.active_bytes + 6 * self.gradient_bytes + (64 << 20) + workspace + resident_bytes

    def _critic_workspace(self, count: int, longest: int) -> int:
        # Use the densest batch shape and FP32 even for mixed-precision Critic blocks.
        excess_embedding = max(0, (self.embedding_width or self.width) - self.width)
        per_token = (32 * self.width + 64 * self.critic_width + 4 * excess_embedding
                     + self.critic_layers * (96 * self.critic_width + 40 * self.critic_feed_forward) + 16)
        return count * (longest * per_token + self.critic_layers * 16 * self.critic_heads * longest**2
                        + 32 * self.critic_readout)

    def critic(self, stop: int, count: int, longest: int, rows: int, resident_bytes: int) -> BatchCandidate:
        cost = _SCENE_COST_SCALE * (_CRITIC_DISPATCH_COST + rows) + rows * rows
        return BatchCandidate(stop, self._device_peak(self._critic_workspace(count, longest), resident_bytes), cost)

    def plan_scenes(
        self, shapes: Sequence[RecipeDecisionWork], *, resident_bytes: int, budget_bytes: int,
        separate_critic: bool = False,
    ) -> tuple[BatchCandidate, ...] | None:
        dispatch = _ACTOR_DISPATCH_COST if separate_critic else _SCENE_DISPATCH_COST

        def candidates(start: int) -> Iterator[BatchCandidate]:
            rows = pairs = auxiliary = split_rows = critic_count = critic_tokens = successor_rows = successor_pairs = 0
            successor_count = max_successor_keys = max_successor_queries = 0
            for index in range(start, len(shapes)):
                shape = shapes[index]
                rows += shape.scene_rows
                pairs += shape.scene_pairs
                auxiliary += shape.scene_auxiliary_rows
                successor_rows += shape.successor_rows
                successor_pairs += shape.successor_pairs
                if shape.successor_readout_rows:
                    successor_count += 1
                    max_successor_keys = max(max_successor_keys, shape.successor_rows)
                    max_successor_queries = max(max_successor_queries, shape.successor_readout_rows)
                if not separate_critic and shape.critic_tokens:
                    critic_count += 1
                    critic_tokens = max(critic_tokens, shape.critic_tokens)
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
                                       dispatch_cost=dispatch)
                if candidate.peak_bytes > budget_bytes:
                    break
                yield candidate
                if not split_rows and rows >= 2048:
                    split_rows = rows

        return plan_batches(tuple(candidates(i) for i in range(len(shapes))), budget_bytes)

    def plan_critic(
        self, lengths: Sequence[int], *, resident_bytes: int, budget_bytes: int,
    ) -> tuple[BatchCandidate, ...] | None:
        def candidates(start: int) -> Iterator[BatchCandidate]:
            rows = longest = split_rows = 0
            for index in range(start, len(lengths)):
                rows += lengths[index]
                longest = max(longest, lengths[index])
                # Once the quadratic savings exceed one dispatch, the prefix and tail
                # are also cheaper for every longer feasible candidate.
                if split_rows and 2 * split_rows * (rows - split_rows) > _CRITIC_DISPATCH_COST * _SCENE_COST_SCALE:
                    break
                candidate = self.critic(index + 1, index - start + 1, longest, rows, resident_bytes)
                if candidate.peak_bytes > budget_bytes:
                    break
                yield candidate
                if not split_rows and rows * rows >= _CRITIC_DISPATCH_COST * _SCENE_COST_SCALE // 2:
                    split_rows = rows

        return plan_batches(tuple(candidates(i) for i in range(len(lengths))), budget_bytes)

    def optimizer_peak(self, *, muon: bool) -> int:
        # Old and new optimizer slots coexist while the update is evaluated.
        # Muon also retains intermediates of the Newton–Schulz iterations.
        return self.active_bytes + (16 if muon else 9) * self.gradient_bytes

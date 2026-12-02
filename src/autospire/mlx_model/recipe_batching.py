"""Packed recipe training shapes and empirical MLX memory estimates."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from autospire.training.batch_planning import BatchCandidate, plan_batches

_SCENE_COST_SCALE = 8192
_SCENE_DISPATCH_COST = 2048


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
    policy_head_rows: int = 0
    successor_head_rows: int = 0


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
    critic_width: int = 0
    critic_heads: int = 0
    critic_layers: int = 0
    critic_feed_forward: int = 0
    critic_readout: int = 0
    history_width: int | None = None
    history_heads: int | None = None
    embedding_width: int | None = None
    policy_readout: int = 0
    successor_readout: int = 0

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
        critic_count: int = 0, critic_tokens: int = 0, policy_head_rows: int = 0, successor_head_rows: int = 0,
    ) -> BatchCandidate:
        capacity = scene_capacity(rows)
        # The coefficient allows for the forward activations and their backward workspace.
        # The pair term is an empirical allowance for attention tile work.
        row_bytes = self.scene_layers * (44 * self.width
                                         + self.scene_compute_bytes * (14 * self.width + 10 * self.scene_hidden))
        workspace = capacity * row_bytes + pairs * 8 * self.heads + auxiliary_rows * 32 * self.width
        workspace += 24 * (policy_head_rows * self.policy_readout + successor_head_rows * self.successor_readout)
        excess_embedding = max(0, (self.embedding_width or self.width) - self.width)
        workspace += 16 * (rows + auxiliary_rows) * excess_embedding
        if critic_count:
            # The padded FP32 Critic includes its attention mask and both SwiGLU projections.
            per_token = (32 * self.width + 64 * self.critic_width + 4 * excess_embedding
                         + self.critic_layers * (96 * self.critic_width + 40 * self.critic_feed_forward) + 16)
            workspace += critic_count * (
                critic_tokens * per_token + self.critic_layers * 16 * self.critic_heads * critic_tokens**2
                + 32 * self.critic_readout
            )
        peak = self.active_bytes + 6 * self.gradient_bytes + (64 << 20) + workspace + resident_bytes
        # The dispatch weight was tuned on fixed M4 Pro replays. Keep the
        # convex penalty for working sets whose marginal throughput falls.
        cost = _SCENE_COST_SCALE * (_SCENE_DISPATCH_COST + capacity) + rows * rows + pairs * 8
        return BatchCandidate(stop, peak, cost)

    def plan_scenes(
        self, shapes: Sequence[RecipeDecisionWork], *, resident_bytes: int, budget_bytes: int,
    ) -> tuple[BatchCandidate, ...] | None:
        def candidates(start: int) -> Iterator[BatchCandidate]:
            rows = pairs = auxiliary = split_rows = critic_count = critic_tokens = policy_rows = successor_rows = 0
            for index in range(start, len(shapes)):
                shape = shapes[index]
                rows += shape.scene_rows
                pairs += shape.scene_pairs
                auxiliary += shape.scene_auxiliary_rows
                policy_rows += shape.policy_head_rows
                successor_rows += shape.successor_head_rows
                if shape.critic_tokens:
                    critic_count += 1
                    critic_tokens = max(critic_tokens, shape.critic_tokens)
                # Each half pads by at most 31 + rows/8. Once the saved
                # quadratic work beats that padding plus a second dispatch,
                # the split stays cheaper for every longer feasible candidate.
                split_overhead = (_SCENE_DISPATCH_COST + 62) * _SCENE_COST_SCALE + rows * (_SCENE_COST_SCALE // 8)
                if split_rows and 2 * split_rows * (rows - split_rows) > split_overhead:
                    break
                candidate = self.scene(index + 1, rows, pairs, auxiliary, resident_bytes,
                                       critic_count=critic_count, critic_tokens=critic_tokens,
                                       policy_head_rows=policy_rows, successor_head_rows=successor_rows)
                if candidate.peak_bytes > budget_bytes:
                    break
                yield candidate
                if not split_rows and rows >= 2048:
                    split_rows = rows

        return plan_batches(tuple(candidates(i) for i in range(len(shapes))), budget_bytes)

    def optimizer_peak(self, *, muon: bool) -> int:
        # Old and new optimizer slots coexist while the update is evaluated.
        # Muon also retains intermediates of the Newton–Schulz iterations.
        return self.active_bytes + (16 if muon else 9) * self.gradient_bytes

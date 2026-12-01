"""Packed recipe training shapes and empirical MLX memory estimates."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from autospire.batch_planning import BatchCandidate, plan_batches
from autospire.config import HistoryArchitecture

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
    history_architecture: HistoryArchitecture

    def history_resident_bytes(self, episodes: int, longest: int) -> int:
        # A readout and its FP32 cotangent may both back a padded cohort.
        return 8 * episodes * (longest + 1) * self.history_slots * self.width

    def history_peak(
        self, episodes: int, longest: int, rows: int, steps: int, pool_length: int, *, backward: bool,
    ) -> tuple[int, int]:
        cells = episodes * longest
        pairs = cells * (longest if self.history_architecture == "transformer" else 1)
        resident = self.history_resident_bytes(episodes, longest)
        # History gathers one padded FP32 batch and pools it before padding the
        # temporal prefixes. Its gather adjoint accumulates into the shared rows.
        padded_pool = pool_length * steps
        scratch = (48 * self.width * rows + padded_pool * (48 * self.width + 16 * self.heads * self.history_slots + 4)
                   + steps * 24 * self.history_hidden
                   + self.history_layers * (64 * self.width * cells + 8 * self.heads * pairs))
        if self.history_architecture == "transformer":
            scratch += 32 * self.history_hidden * cells * self.history_layers
        elif backward and self.history_architecture == "gru":
            # The unrolled GRU retains per-step weight intermediates.
            scratch += 88 * self.width * self.width * steps * self.history_layers
        peak = self.active_bytes + 4 * self.gradient_bytes + resident + scratch
        return peak, cells + pairs + padded_pool // 32

    def scene(self, stop: int, rows: int, pairs: int, auxiliary_rows: int, resident_bytes: int) -> BatchCandidate:
        capacity = scene_capacity(rows)
        # The coefficient allows for the forward activations and their backward workspace.
        # The pair term is an empirical allowance for attention tile work.
        row_bytes = self.scene_layers * (44 * self.width
                                         + self.scene_compute_bytes * (14 * self.width + 10 * self.scene_hidden))
        workspace = capacity * row_bytes + pairs * 8 * self.heads + auxiliary_rows * 32 * self.width
        peak = self.active_bytes + 6 * self.gradient_bytes + (64 << 20) + workspace + resident_bytes
        # The dispatch weight was tuned on fixed M4 Pro replays. Keep the
        # convex penalty for working sets whose marginal throughput falls.
        cost = _SCENE_COST_SCALE * (_SCENE_DISPATCH_COST + capacity) + rows * rows + pairs * 8
        return BatchCandidate(stop, peak, cost)

    def plan_scenes(
        self, shapes: Sequence[RecipeDecisionWork], *, resident_bytes: int, budget_bytes: int,
    ) -> tuple[BatchCandidate, ...] | None:
        def candidates(start: int) -> Iterator[BatchCandidate]:
            rows = pairs = auxiliary = split_rows = 0
            for index in range(start, len(shapes)):
                shape = shapes[index]
                rows += shape.scene_rows
                pairs += shape.scene_pairs
                auxiliary += shape.scene_auxiliary_rows
                # Each half pads by at most 31 + rows/8. Once the saved
                # quadratic work beats that padding plus a second dispatch,
                # the split stays cheaper for every longer feasible candidate.
                split_overhead = (_SCENE_DISPATCH_COST + 62) * _SCENE_COST_SCALE + rows * (_SCENE_COST_SCALE // 8)
                if split_rows and 2 * split_rows * (rows - split_rows) > split_overhead:
                    break
                candidate = self.scene(index + 1, rows, pairs, auxiliary, resident_bytes)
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

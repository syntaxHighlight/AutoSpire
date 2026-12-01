"""Bounded sampled history readouts for a frozen round's first update."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import mlx.core as mx

    from autospire.history import DecisionRef
    from autospire.mlx_model.transitions import PolicyTrainingStep


class HistoryReadoutCheckpoints:
    """Owned by the round's serialized device dispatcher during collection and training."""

    def __init__(self, policy_id: str, maximum_bytes: int) -> None:
        self._policy_id = policy_id
        self._maximum_bytes = maximum_bytes
        self._rows: dict[tuple[int, int], tuple[DecisionRef, mx.array]] = {}
        self._bytes = 0
        self._peak_bytes = 0
        self._admitted = 0
        self._skipped = 0
        self._prefix_hits = 0
        self._prefix_misses = 0

    def for_policy(self, policy_id: str) -> HistoryReadoutCheckpoints | None:
        if self._policy_id == policy_id:
            return self
        self.clear()
        return None

    def remember(self, ref: DecisionRef, position: int, readout: mx.array) -> None:
        """Keep the evaluated per-decision output independently of its causal state."""
        # A retry can reuse the run and revision. Holding the actual ref keeps its identity unique.
        key = (id(ref), position)
        if key in self._rows:
            return
        size = readout.nbytes
        if self._bytes + size > self._maximum_bytes:
            self._skipped += 1
            return
        self._rows[key] = ref, readout
        self._bytes += size
        self._peak_bytes = max(self._peak_bytes, self._bytes)
        self._admitted += 1

    def take_prefix(self, steps: Sequence[PolicyTrainingStep], position: int) -> list[mx.array] | None:
        """Move a complete prefix of sampled outputs to the training cohort, excluding the empty row."""
        if not position:
            return None
        rows: list[mx.array] = []
        for index in range(1, position + 1):
            ref = steps[index].decision_ref
            if ref is not None and (match := self._rows.pop((id(ref), index), None)) is not None:
                readout = match[1]
                self._bytes -= readout.nbytes
                rows.append(readout)
        if len(rows) == position:
            self._prefix_hits += 1
            return rows
        self._prefix_misses += 1
        return None

    def clear(self) -> None:
        self._rows.clear()
        self._bytes = 0

    def metrics(self) -> dict[str, int]:
        return {
            "bytes": self._bytes, "peakBytes": self._peak_bytes, "maximumBytes": self._maximum_bytes,
            "admitted": self._admitted, "skipped": self._skipped,
            "prefixHits": self._prefix_hits, "prefixMisses": self._prefix_misses,
        }

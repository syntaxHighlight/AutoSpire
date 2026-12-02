"""Minimum-cost contiguous batch partitions under a peak-memory budget."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BatchCandidate:
    stop: int
    peak_bytes: int
    cost: int


def plan_batches(
    candidates: Sequence[Iterable[BatchCandidate]], budget_bytes: int,
) -> tuple[BatchCandidate, ...] | None:
    """Minimize total cost, then dispatches, then prefer longer earlier batches."""
    size = len(candidates)
    ranks: list[tuple[int, int, int] | None] = [None] * size + [(0, 0, 0)]
    selected: list[BatchCandidate | None] = [None] * size

    for start in range(size - 1, -1, -1):
        best = None
        for batch in candidates[start]:
            suffix = ranks[batch.stop]
            if batch.peak_bytes > budget_bytes or suffix is None:
                continue
            rank = (batch.cost + suffix[0], 1 + suffix[1], -batch.stop)
            if best is None or rank < best:
                best = rank
                selected[start] = batch
        ranks[start] = best

    if ranks[0] is None:
        return None
    result = []
    start = 0
    while start < size:
        batch = selected[start]
        assert batch is not None
        result.append(batch)
        start = batch.stop
    return tuple(result)

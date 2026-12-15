"""Behavior-policy scene rows shared by Actor collections and Critic updates."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt

import torch

from autospire.json_types import JSONObject
from autospire.representation.recipe_steps import PreparedRecipeDecision, RecipeStep


@dataclass(frozen=True, slots=True, eq=False)
class VisibleSnapshot:
    """A fixed prefix of an append-only Actor buffer, sealed on its writer stream."""

    source: VisibleRound
    rows: torch.Tensor
    spans: dict[PreparedRecipeDecision, tuple[int, int]]
    ready: torch.cuda.Event | None
    capacity: int


class VisibleRound:
    """One slot in the round ring. Only the Actor writes, only the Learner gathers.

    A committed step carries the exact PreparedRecipeDecision returned by its
    Actor draw. Keying by that identity avoids depending on completion order,
    expert order, run IDs reused by retries or the Learner's batch partition.
    """

    def __init__(
        self, device: torch.device, width: int, history_slots: int, capacity: int, *, dtype: torch.dtype = torch.float32,
    ) -> None:
        self.rows = torch.empty((capacity, width), dtype=dtype, device=device)
        self.history_slots = history_slots
        self._spans: dict[PreparedRecipeDecision, tuple[int, int]] = {}
        self._snapshots: tuple[VisibleSnapshot, ...] = ()
        self._owners: dict[PreparedRecipeDecision, VisibleSnapshot] = {}
        self._readers: set[int] = set()
        self.used = 0
        self._ready: torch.cuda.Event | None = None
        self._consumed: torch.cuda.Event | None = None
        self._audit: list[torch.Tensor] = []
        self.compared_rows = 0
        self.reused_rows = 0

    def begin(self) -> None:
        if self._readers:
            raise RuntimeError("Visible buffer is still in use by the Learner")
        if self._consumed is not None:
            torch.cuda.current_stream(self.rows.device).wait_event(self._consumed)
        self._spans.clear()
        self.used = 0

    def has_readers(self) -> bool:
        return bool(self._readers)

    def has_step(self, step: RecipeStep) -> bool:
        prepared = step.prepared
        if prepared is None:
            return False
        return prepared in (self._owners if self._snapshots else self._spans)

    @torch.no_grad()
    def append(self, items: Sequence[PreparedRecipeDecision], visible: torch.Tensor) -> None:
        """Copy only real summary + entity rows, excluding any graph padding."""
        start = self.used
        for item in items:
            stop = self.used + 1 + item.scene.token_count
            self._spans[item] = self.used, stop
            self.used = stop
        if self.used > len(self.rows):
            # Long games can exceed the estimate. Grow on the Actor stream
            # outside graph capture; existing spans stay valid.
            with torch.inference_mode(False):
                larger = self.rows.new_empty((max(self.used, len(self.rows) * 3 // 2), self.rows.size(1)))
            larger[:start].copy_(self.rows[:start])
            self.rows = larger
        self.rows[start:self.used].copy_(visible[:self.used - start])

    @torch.no_grad()
    def append_context(
        self, items: Sequence[PreparedRecipeDecision], context: torch.Tensor, spans: Sequence[tuple[int, int]],
    ) -> None:
        """Eager fallback for an uncaptured shape. Spans are in original decision order."""
        self.append(items, torch.cat([
            part for start, stop in spans
            for part in (context[start:start + 1], context[start + 1 + self.history_slots:stop])
        ]))

    def seal(self) -> None:
        if self.rows.is_cuda:
            self._ready = torch.cuda.current_stream(self.rows.device).record_event()

    def snapshot(self) -> VisibleSnapshot:
        # Capture on the Actor thread. New groups can append or even replace
        # self.rows during growth without invalidating this prefix.
        self.seal()
        snapshot = VisibleSnapshot(self, self.rows[:self.used], self._spans.copy(), self._ready, len(self.rows))
        self._readers.add(id(snapshot))
        return snapshot

    @classmethod
    def batch(cls, snapshots: Sequence[VisibleSnapshot]) -> VisibleRound:
        """Join version-local indexes without concatenating or cloning H."""
        first = snapshots[0]
        result = cls(first.rows.device, first.rows.size(1), first.source.history_slots, 0, dtype=first.rows.dtype)
        result._snapshots = tuple(dict.fromkeys(snapshots))
        for snapshot in result._snapshots:
            result._owners.update(dict.fromkeys(snapshot.spans, snapshot))
            result.used += len(snapshot.rows)
        return result

    def wait(self) -> None:
        for snapshot in self._snapshots:
            if snapshot.ready is not None:
                stream = torch.cuda.current_stream(snapshot.rows.device)
                stream.wait_event(snapshot.ready)
                snapshot.rows.record_stream(stream)
        if self._ready is not None:
            stream = torch.cuda.current_stream(self.rows.device)
            stream.wait_event(self._ready)
            # Also protect storage if an update aborts before retirement.
            self.rows.record_stream(stream)
        self._audit.clear()
        self.compared_rows = self.reused_rows = 0

    def spans(self, steps: Sequence[RecipeStep]) -> list[tuple[int, int]]:
        spans = []
        for step in steps:
            assert step.prepared is not None
            index = self._owners[step.prepared].spans if self._snapshots else self._spans
            spans.append(index[step.prepared])
        return spans

    def gather(
        self, steps: Sequence[RecipeStep], starts: Sequence[int], indices: torch.Tensor,
    ) -> torch.Tensor:
        """Gather H in Critic order, coalescing adjacent steps from one version."""
        if not self._snapshots:
            return self.rows.index_select(0, indices)
        if len(self._snapshots) == 1:
            return self._snapshots[0].rows.index_select(0, indices)
        output = self.rows.new_empty((len(indices), self.rows.size(1)))
        source = None
        start = 0
        for i, step in enumerate(steps):
            assert step.prepared is not None
            rows = self._owners[step.prepared].rows
            if rows is not source:
                if source is not None:
                    stop = starts[i]
                    torch.index_select(source, 0, indices[start:stop], out=output[start:stop])
                start = starts[i]
                source = rows
        if source is not None:
            torch.index_select(source, 0, indices[start:], out=output[start:])
        return output

    def compare(self, actual: torch.Tensor, expected: torch.Tensor) -> None:
        actual_f = actual.float()
        expected_f = expected.float()
        error = actual_f - expected_f
        self._audit.append(torch.stack((error.abs().amax(), error.square().sum(), expected_f.square().sum())))
        self.compared_rows += len(actual)

    def capacity(self) -> int:
        return sum(s.capacity for s in self._snapshots) or len(self.rows)

    def audit_summary(self) -> tuple[float, float, float] | None:
        if not self._audit:
            return None
        errors = torch.stack(self._audit)
        peak, squared, norm = torch.stack((errors[:, 0].amax(), errors[:, 1].sum(), errors[:, 2].sum())).tolist()
        return float(peak), float(squared), float(norm)

    def metrics(self) -> JSONObject:
        result: JSONObject = {
            "stored_rows": self.used, "capacity": self.capacity(),
            "reused_rows": self.reused_rows, "compared_rows": self.compared_rows,
        }
        audit = self.audit_summary()
        if audit is not None:
            peak, squared, norm = audit
            result.update(max_abs_error=peak, relative_l2=sqrt(squared / norm) if norm else sqrt(squared))
        return result

    def release(self) -> None:
        if self._readers:
            raise RuntimeError("Visible buffer is still in use by the Learner")
        if self.rows.is_cuda:
            stream = torch.cuda.current_stream(self.rows.device)
            if self._consumed is not None:
                stream.wait_event(self._consumed)
            self._consumed = stream.record_event()
        for snapshot in self._snapshots:
            # All updates run serially on the same Learner stream.
            snapshot.source._consumed = self._consumed
            snapshot.source._readers.remove(id(snapshot))
        self._snapshots = ()
        self._owners.clear()
        self._spans.clear()
        self._audit.clear()

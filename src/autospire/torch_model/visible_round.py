"""Behavior-policy scene rows for the frozen Critic pass."""

from __future__ import annotations

from collections.abc import Sequence
from math import sqrt

import torch

from autospire.json_types import JSONObject
from autospire.representation.recipe_steps import PreparedRecipeDecision, RecipeStep


class VisibleRound:
    """A single synchronous batch. Only the Actor writes, only the Learner gathers.

    A committed step carries the exact PreparedRecipeDecision returned by its
    Actor draw. Keying by that identity avoids depending on completion order,
    expert order, run IDs reused by retries or the Learner's batch partition.
    """

    def __init__(
        self, device: torch.device, width: int, capacity: int, *, dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self._capacity = capacity
        self.rows = torch.empty((capacity, width), dtype=dtype, device=device)
        self._spans: dict[int | PreparedRecipeDecision, tuple[int, int]] = {}
        self.used = 0
        self._ready: torch.cuda.Event | None = None
        self._audit: list[torch.Tensor] = []
        self.compared_rows = 0
        self.reused_rows = 0

    def begin(self) -> None:
        if not len(self.rows):
            with torch.inference_mode(False):
                self.rows = self.rows.new_empty((self._capacity, self.rows.size(1)))
        self._ready = None
        self._spans.clear()
        self._audit.clear()
        self.compared_rows = self.reused_rows = 0
        self.used = 0

    def has_step(self, step: RecipeStep) -> bool:
        vk = step.visible_key
        if vk is not None and vk in self._spans:
            return True
        prepared = step.prepared
        return prepared is not None and prepared in self._spans

    @torch.no_grad()
    def _append_entries(
        self, entries: Sequence[tuple[int | PreparedRecipeDecision, int]], visible: torch.Tensor,
    ) -> None:
        start = self.used
        for key, token_count in entries:
            stop = self.used + 1 + token_count
            self._spans[key] = self.used, stop
            self.used = stop
        if self.used > len(self.rows):
            # Long games can exceed the estimate. Grow on the Actor stream
            # outside graph capture; existing spans stay valid.
            with torch.inference_mode(False):
                larger = self.rows.new_empty((max(self.used, len(self.rows) * 3 // 2), self.rows.size(1)))
            larger[:start].copy_(self.rows[:start])
            self.rows = larger
            self._capacity = len(larger)
        self.rows[start:self.used].copy_(visible[:self.used - start])

    @torch.no_grad()
    def append(self, items: Sequence[PreparedRecipeDecision], visible: torch.Tensor) -> None:
        """Copy only real summary + entity rows, excluding any graph padding."""
        self._append_entries([(item, item.scene.token_count) for item in items], visible)

    @torch.no_grad()
    def append_keys(
        self, keys: Sequence[int], token_counts: Sequence[int], visible: torch.Tensor,
    ) -> None:
        """Copy real summary + entity rows keyed by native visible_key integers."""
        self._append_entries(list(zip(keys, token_counts, strict=True)), visible)

    @torch.no_grad()
    def append_context(
        self, items: Sequence[PreparedRecipeDecision], context: torch.Tensor, spans: Sequence[tuple[int, int]],
    ) -> None:
        """Eager fallback for an uncaptured shape. Spans are in original decision order."""
        self.append(items, torch.cat([context[start:stop] for start, stop in spans]))

    @torch.no_grad()
    def append_context_keys(
        self, keys: Sequence[int], token_counts: Sequence[int],
        context: torch.Tensor, spans: Sequence[tuple[int, int]],
    ) -> None:
        """Eager fallback for native batched rollouts keyed by visible_key integers."""
        self.append_keys(keys, token_counts, torch.cat([context[start:stop] for start, stop in spans]))

    def seal(self) -> None:
        if self.rows.is_cuda:
            self._ready = torch.cuda.current_stream(self.rows.device).record_event()

    def wait(self) -> None:
        if self._ready is not None:
            stream = torch.cuda.current_stream(self.rows.device)
            stream.wait_event(self._ready)
            # release() drops the Actor allocation while Learner gathers can
            # still be queued. The allocator must wait for this stream too.
            self.rows.record_stream(stream)

    def spans(self, steps: Sequence[RecipeStep]) -> list[tuple[int, int]]:
        spans = []
        for step in steps:
            vk = step.visible_key
            if vk is not None and vk in self._spans:
                spans.append(self._spans[vk])
            else:
                assert step.prepared is not None
                spans.append(self._spans[step.prepared])
        return spans

    def gather(self, indices: torch.Tensor) -> torch.Tensor:
        return self.rows.index_select(0, indices)

    @torch.no_grad()
    def compare(self, actual: torch.Tensor, expected: torch.Tensor) -> None:
        actual_f = actual.float()
        expected_f = expected.float()
        error = actual_f - expected_f
        self._audit.append(torch.stack((error.abs().amax(), error.square().sum(), expected_f.square().sum())))
        self.compared_rows += len(actual)

    def capacity(self) -> int:
        return self._capacity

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
        """Drop the full row storage before backpropagation, preserving audit metrics."""
        self.rows = self.rows.new_empty((0, self.rows.size(1)))
        self._spans.clear()
        self._ready = None

    def clear(self) -> None:
        """Drop all storage, indices, and audit state."""
        self.rows = self.rows.new_empty((0, self.rows.size(1)))
        self._spans.clear()
        self._ready = None
        self._audit.clear()
        self.used = self.compared_rows = self.reused_rows = 0

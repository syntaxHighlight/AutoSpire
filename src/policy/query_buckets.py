"""Fixed-capacity action logits shared by training and detached diagnostics."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import overload

import torch
from torch import Tensor

from policy.action_numerics import action_cross_entropy
from policy.greedy import greedy_argmax

type ScoreRow = Tensor | Callable[[], Tensor]


@dataclass(frozen=True)
class QueryBucket:
    """A score table with CPU row identities and device candidate validity.

    Inactive slots have identity -1. Their first candidate is made numerically
    safe during reductions, without treating them as actual choices.
    """

    logits: Tensor
    indices: tuple[int, ...]
    lengths: tuple[int, ...]
    legal: Tensor
    active: Tensor

    @classmethod
    def create(cls, logits: Tensor, indices: Sequence[int], lengths: Sequence[int]) -> 'QueryBucket':
        indices, lengths = tuple(indices), tuple(lengths)
        if logits.ndim != 2 or len(indices) != logits.shape[0] or len(lengths) != len(indices):
            raise ValueError('query bucket metadata must match its fixed score shape')
        width = logits.shape[1]
        if width < 1 or any(length < 0 or length > width for length in lengths):
            raise ValueError('query bucket candidate capacity cannot truncate legal options')
        if any(index >= 0 and length < 1 for index, length in zip(indices, lengths, strict=True)):
            raise ValueError('active query requires a legal candidate')
        # Construct independently sized masks on CPU. Device arange/comparison
        # would create another graph for every logical row/candidate count.
        legal = torch.tensor([[slot < length for slot in range(width)] for length in lengths],
                             dtype=torch.bool, device='cpu').to(logits.device)
        active = torch.tensor([index >= 0 for index in indices], dtype=torch.bool,
                              device='cpu').to(logits.device)
        return cls(logits, indices, lengths, legal, active)

    def _masked_distribution(self) -> tuple[Tensor, Tensor]:
        values = torch.where(self.active[:, None], self.logits.float(), 0)
        dummy = torch.tensor([[True] + [False] * (values.shape[1] - 1)],
                             dtype=torch.bool, device='cpu').to(values.device)
        legal = (self.legal & self.active[:, None]) | (~self.active[:, None] & dummy)
        return values.masked_fill(~legal, -float('inf')), legal

    def masked_logits(self) -> Tensor:
        """FP32 legal logits, with a finite dummy distribution in inactive rows."""
        return self._masked_distribution()[0]

    def selected_statistics(self, targets: Sequence[int], *,
                            ranks: Sequence[Sequence[int]] | None = None,
                            ) -> tuple[Tensor, Tensor]:
        labels = torch.tensor([targets[index] if index >= 0 else 0 for index in self.indices],
                              dtype=torch.long, device='cpu').to(self.logits.device)
        logits, legal = self._masked_distribution()
        losses = action_cross_entropy(logits, labels, legal)
        selected = logits.argmax(-1) if ranks is None else greedy_argmax(logits, [
            ranks[index] if index >= 0 else (0,) for index in self.indices])
        return -losses, selected.eq(labels)


class QueryScores(Sequence[ScoreRow]):
    """Keep bucket tensors intact until a caller explicitly requests a row."""

    def __init__(self, count: int, buckets: Sequence[QueryBucket], *,
                 overrides: Mapping[int, ScoreRow] | None = None) -> None:
        self.buckets = tuple(buckets)
        self.overrides = {} if overrides is None else dict(overrides)
        self._locations = {index: (bucket, slot)
                           for bucket in self.buckets
                           for slot, index in enumerate(bucket.indices) if index >= 0}
        self._count = count
        if set(self._locations) | set(self.overrides) != set(range(count)):
            raise ValueError('query score rows must cover all requested choices')

    def __len__(self) -> int:
        return self._count

    @overload
    def __getitem__(self, index: int) -> ScoreRow: ...

    @overload
    def __getitem__(self, index: slice) -> list[ScoreRow]: ...

    def __getitem__(self, index: int | slice) -> ScoreRow | list[ScoreRow]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        if index in self.overrides:
            return self.overrides[index]
        bucket, slot = self._locations[index]
        # Public row inspection may happen under no_grad/inference_mode before
        # that row is reused in a differentiable loss. Preserve the bucket's
        # existing graph rather than returning a disconnected view.
        with torch.inference_mode(False), torch.set_grad_enabled(bucket.logits.requires_grad):
            return bucket.logits[slot, :bucket.lengths[slot]]

    def __iter__(self) -> Iterator[ScoreRow]:
        return (self[index] for index in range(len(self)))

    def remap(self, count: int, bindings: Sequence[tuple[int, int, tuple[int, ...] | None]], *,
              overrides: Mapping[int, ScoreRow] | None = None) -> 'QueryScores':
        """Bind shared selection jobs without unbinding or padding scored rows."""
        direct = {job: destination for destination, job, selected in bindings if selected is None}
        buckets = [QueryBucket.create(bucket.logits,
                   tuple(direct.get(index, -1) if index >= 0 else -1 for index in bucket.indices),
                   bucket.lengths) for bucket in self.buckets
                   if any(index in direct for index in bucket.indices)]
        selections: dict[tuple[int, int], list[tuple[int, int, tuple[int, ...]]]] = {}
        for destination, job, selected in bindings:
            if selected is not None:
                source, slot = self._locations[job]
                width = 1 << (len(selected) - 1).bit_length()
                selections.setdefault((id(source), width), []).append((destination, slot, selected))
        by_identity = {id(bucket): bucket for bucket in self.buckets}
        for (identity, width), mappings in selections.items():
            source = by_identity[identity]
            budget = max(1, min(128, 8192 // width))
            size = 1 << (budget.bit_length() - 1)
            for start in range(0, len(mappings), size):
                group = mappings[start:start + size]
                capacity = 1 << (len(group) - 1).bit_length()
                missing = capacity - len(group)
                rows = torch.tensor([slot for _, slot, _ in group] + [0] * missing,
                                    dtype=torch.long, device='cpu').to(source.logits.device)
                candidates = torch.tensor([
                    list(selected) + [0] * (width - len(selected)) for _, _, selected in group
                ] + [[0] * width] * missing, dtype=torch.long, device='cpu').to(source.logits.device)
                values = source.logits.index_select(0, rows).gather(1, candidates)
                buckets.append(QueryBucket.create(values,
                    [destination for destination, _, _ in group] + [-1] * missing,
                    [len(selected) for _, _, selected in group] + [0] * missing))
        final_overrides = {} if overrides is None else dict(overrides)
        for destination, job, selected in bindings:
            if job in self.overrides:
                if selected is not None:
                    raise ValueError('selection remapping requires a score bucket')
                final_overrides[destination] = self.overrides[job]
        return QueryScores(count, buckets, overrides=final_overrides)

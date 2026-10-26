"""Keep encoded Scene objects in padded buckets until a consumer gathers them."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import overload

import torch
from torch import Tensor


@dataclass(frozen=True)
class _ObjectBucket:
    values: Tensor
    lengths: tuple[int, ...]


class SceneObjectBank(Sequence[Tensor]):
    """Scene-local pointer rows backed by whole differentiable bucket tensors.

    Integer indexing preserves the legacy ragged interface. Training consumers
    use ``gather`` or ``gather_objects`` without materializing those row views.
    Routing metadata belongs to this encoded batch, never to a global cache.
    """

    def __init__(self, buckets: Sequence[_ObjectBucket],
                 locations: Sequence[tuple[int, int]], anchor: Tensor) -> None:
        self._buckets = tuple(buckets)
        self._locations = tuple(locations)
        self._anchor = anchor
        self.lengths = tuple(self._buckets[bucket].lengths[row]
                             for bucket, row in self._locations)

    @classmethod
    def from_groups(cls, groups: Sequence[Tensor], lengths: Sequence[Sequence[int]],
                    ) -> 'SceneObjectBank':
        """Compact independently padded record/map/attachment groups as a batch."""
        if not groups or len(groups) != len(lengths):
            raise ValueError('object groups and lengths must have matching nonempty layouts')
        batch, _, dimension = groups[0].shape
        if any(value.ndim != 3 or value.shape[0] != batch or value.shape[2] != dimension
               for value in groups):
            raise ValueError('object groups must share batch and feature dimensions')
        if any(len(rows) != batch or any(size < 0 or size > value.shape[1] for size in rows)
               for value, rows in zip(groups, lengths, strict=True)):
            raise ValueError('object group lengths exceed their bucket capacities')
        sizes = tuple(sum(rows[row] for rows in lengths) for row in range(batch))
        maximum = max(sizes, default=0)
        capacity = 1 << (maximum - 1).bit_length() if maximum else 0
        offsets = []
        offset = 0
        for value in groups:
            offsets.append(offset)
            offset += value.shape[1]
        selections = [
            [offset + index for offset, rows in zip(offsets, lengths, strict=True)
             for index in range(rows[row])] + [0] * (capacity - sizes[row])
            for row in range(batch)
        ]
        values = torch.cat(tuple(groups), dim=1)
        indices = torch.tensor(selections, dtype=torch.long, device=values.device).reshape(
            batch, capacity)
        valid = torch.arange(capacity, device=values.device)[None] < torch.tensor(
            sizes, device=values.device)[:, None]
        objects = values.gather(1, indices[..., None].expand(-1, -1, dimension))
        objects = objects.masked_fill(~valid[..., None], 0)
        return cls((_ObjectBucket(objects, sizes),),
                   tuple((0, row) for row in range(batch)), objects)

    @classmethod
    def from_rows(cls, rows: Sequence[Tensor], anchor: Tensor) -> 'SceneObjectBank':
        """Adapt legacy public memories and the specialized Crystal encoder."""
        if not rows:
            return cls((), (), anchor)
        grouped: dict[tuple[torch.dtype, torch.device], list[tuple[int, Tensor]]] = {}
        for index, row in enumerate(rows):
            grouped.setdefault((row.dtype, row.device), []).append((index, row))
        buckets = []
        locations = [(-1, -1)] * len(rows)
        for bucket_index, members in enumerate(grouped.values()):
            tensors = [row for _, row in members]
            with torch.inference_mode(False), torch.set_grad_enabled(
                any(row.requires_grad for row in tensors)
            ):
                values = torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True)
            buckets.append(_ObjectBucket(values, tuple(len(row) for row in tensors)))
            for row_index, (index, _) in enumerate(members):
                locations[index] = (bucket_index, row_index)
        return cls(buckets, locations, buckets[0].values)

    @classmethod
    def combine(cls, scenes: Sequence[tuple['SceneObjectBank', int]],
                anchor: Tensor) -> 'SceneObjectBank':
        """Restore global scene order by metadata, retaining each source bucket."""
        buckets: list[_ObjectBucket] = []
        locations = []
        offsets: dict[int, int] = {}
        for bank, scene in scenes:
            offset = offsets.get(id(bank))
            if offset is None:
                offset = len(buckets)
                offsets[id(bank)] = offset
                buckets.extend(bank._buckets)
            bucket, row = bank._locations[scene]
            locations.append((offset + bucket, row))
        return cls(buckets, locations, anchor)

    def __len__(self) -> int:
        return len(self._locations)

    @cached_property
    def _rows(self) -> tuple[Tensor, ...]:
        # Unbind once per bucket, including when first inspected under no_grad.
        differentiable = any(bucket.values.requires_grad for bucket in self._buckets)
        with torch.inference_mode(False), torch.set_grad_enabled(differentiable):
            rows = tuple(bucket.values.unbind(0) for bucket in self._buckets)
            return tuple(rows[bucket][row][:length] for (bucket, row), length in zip(
                self._locations, self.lengths, strict=True))

    @overload
    def __getitem__(self, index: int) -> Tensor: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[Tensor, ...]: ...

    def __getitem__(self, index: int | slice) -> Tensor | tuple[Tensor, ...]:
        return self._rows[index]

    def __iter__(self) -> Iterator[Tensor]:
        return iter(self._rows)

    def gather(self, indices: Sequence[int], target_capacity: int, *,
               batch_capacity: int | None = None) -> tuple[Tensor, Tensor]:
        """Route source buckets directly into the final query capacities."""
        count = len(indices) if batch_capacity is None else batch_capacity
        if target_capacity < 0 or count < len(indices):
            raise ValueError('object gather capacities cannot truncate requested rows')
        if any(self.lengths[index] > target_capacity for index in indices):
            raise ValueError('object gather capacity cannot truncate a scene')
        by_bucket: dict[int, list[tuple[int, int]]] = {}
        valid = torch.zeros((count, target_capacity), dtype=torch.bool, device='cpu')
        for position, index in enumerate(indices):
            bucket, row = self._locations[index]
            by_bucket.setdefault(bucket, []).append((position, row))
            valid[position, :self.lengths[index]] = True
        anchor = (self._buckets[self._locations[indices[0]][0]].values if indices else
                  self._buckets[0].values if self._buckets else self._anchor)
        result: Tensor | None = None
        for bucket, requests in by_bucket.items():
            values = self._buckets[bucket].values
            _, width, dimension = values.shape
            # Build full-capacity routes on the CPU. No feature tensor or device
            # index/mask shape depends on the number of live rows in this bucket.
            selected = torch.zeros((count, target_capacity), dtype=torch.long, device='cpu')
            bucket_valid = torch.zeros_like(valid)
            for position, row in requests:
                length = self._buckets[bucket].lengths[row]
                selected[position, :length] = row * width + torch.arange(length, device='cpu')
                bucket_valid[position, :length] = True
            if width:
                contribution = values.reshape(-1, dimension).index_select(
                    0, selected.flatten().to(values.device)).reshape(
                        count, target_capacity, dimension)
                contribution = contribution.masked_fill(
                    ~bucket_valid.to(values.device)[..., None], 0)
            else:
                # Empty object buckets still retain their zero source gradient.
                contribution = values.new_zeros((count, target_capacity, dimension)) + values.sum() * 0
            # Legacy public memories may mix precisions/devices. Match the old
            # row batcher's first-request conversion only at the gather boundary.
            if contribution.dtype != anchor.dtype or contribution.device != anchor.device:
                contribution = contribution.to(dtype=anchor.dtype, device=anchor.device)
            result = contribution if result is None else result + contribution
        if result is None:
            result = anchor.new_zeros((count, target_capacity, anchor.shape[-1]))
        return result, valid.to(result.device)

    def gather_objects(self, indices: Sequence[tuple[int, int]]) -> Tensor:
        """Gather pointer references directly, including repeated scene/object pairs."""
        by_bucket: dict[int, list[tuple[int, int]]] = {}
        for position, (scene, index) in enumerate(indices):
            if index < 0 or index >= self.lengths[scene]:
                raise IndexError('object reference lies outside its scene')
            bucket, row = self._locations[scene]
            width = self._buckets[bucket].values.shape[1]
            by_bucket.setdefault(bucket, []).append((position, row * width + index))
        groups = []
        positions: list[int] = []
        for bucket, requests in by_bucket.items():
            values = self._buckets[bucket].values
            selected = torch.tensor([index for _, index in requests], device=values.device)
            groups.append(values.reshape(-1, values.shape[-1]).index_select(0, selected))
            positions.extend(position for position, _ in requests)
        if not groups:
            return self._anchor.new_empty((0, self._anchor.shape[-1]))
        if len(groups) == 1:
            return groups[0]
        combined = torch.cat(groups)
        restore = torch.tensor(sorted(range(len(positions)), key=positions.__getitem__),
                               device=combined.device)
        return combined.index_select(0, restore)

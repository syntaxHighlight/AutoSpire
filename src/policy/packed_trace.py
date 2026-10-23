"""Capacity-bounded contiguous Trace storage and runtime segment descriptors.

Only metadata and final query restoration use the original batch/time axes.
All trainable layers consume the same single row of contiguous valid tokens.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


def capacity_bucket(size: int) -> int:
    """Use the WY 1, 2, 3, 4, 6, 8, ... physical capacity buckets."""
    if size < 1:
        return 1
    upper = 1 << (size - 1).bit_length()
    middle = 3 * upper // 4
    return middle if size <= middle else upper


@dataclass(frozen=True)
class PackedTraceLayout:
    """Runtime boundaries, fixed chunk slots, and dense query restoration map.

    Descriptors are [segment, packed start, valid length]; unused slots have
    segment -1. Empty real sequences retain their initial state. Unused sequence
    slots have zero output state and never propagate an initial-state gradient.
    """

    cu_seqlens: Tensor
    descriptors: Tensor
    valid_tokens: Tensor
    valid_sequences: Tensor
    restore_indices: Tensor
    padding: Tensor
    chunk_size: int

    @property
    def token_capacity(self) -> int:
        return self.valid_tokens.numel()

    @property
    def sequence_capacity(self) -> int:
        return self.valid_sequences.numel()

    @property
    def chunk_capacity(self) -> int:
        return self.descriptors.shape[0]

    def restore(self, packed: Tensor) -> Tensor:
        """Restore [batch,time,...] query positions, zeroing gaps and tail slots."""
        if packed.ndim < 3 or packed.shape[:2] != (1, self.token_capacity):
            raise ValueError('packed output must have shape [1, token capacity, ...]')
        output = packed[0, self.restore_indices]
        mask = self.padding.reshape(*self.padding.shape, *((1,) * (output.ndim - 2)))
        return output.masked_fill(mask, 0)


def pack_trace(inputs: Tensor, padding: Tensor, *, chunk_size: int,
               token_capacity: int | None = None, sequence_capacity: int | None = None,
               chunk_capacity: int | None = None,
               lengths: Sequence[int] | None = None) -> tuple[Tensor, PackedTraceLayout]:
    """Pack valid rows without reading device boundaries back to Python.

    CPU callers can infer exact capacities from padding. Device callers provide
    host-side trajectory lengths for compact capacity selection, or use the
    conservative batch*time upper bound. Lengths describe valid positions, not
    observation fields: missing observation values remain ordinary input data.
    """
    if inputs.ndim != 3 or padding.shape != inputs.shape[:2] or padding.dtype != torch.bool:
        raise ValueError('inputs [batch,time,dimension] require matching bool padding')
    if inputs.device != padding.device:
        raise ValueError('inputs and padding must use the same device')
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('chunk size must be a positive integer')
    batch, time, dimension = inputs.shape
    if batch < 1:
        raise ValueError('packed Trace requires at least one sequence slot')
    valid = ~padding
    counts = valid.sum(dim=1, dtype=torch.int64)
    known_lengths = lengths
    if known_lengths is None and inputs.device.type == 'cpu':
        known_lengths = counts.tolist()
    if known_lengths is not None:
        if len(known_lengths) != batch or any(type(n) is not int or not 0 <= n <= time
                                              for n in known_lengths):
            raise ValueError('lengths must describe each original sequence')
        if inputs.device.type == 'cpu' and list(known_lengths) != counts.tolist():
            raise ValueError('lengths must match valid input positions')
        tokens = sum(known_lengths)
        chunks = sum((n + chunk_size - 1) // chunk_size for n in known_lengths)
    else:
        tokens = batch * time
        chunks = batch * ((time + chunk_size - 1) // chunk_size)
    tc = capacity_bucket(tokens) if token_capacity is None else token_capacity
    sc = capacity_bucket(batch) if sequence_capacity is None else sequence_capacity
    nc = capacity_bucket(chunks) if chunk_capacity is None else chunk_capacity
    if any(type(capacity) is not int or capacity < 1 for capacity in (tc, sc, nc)):
        raise ValueError('packed capacities must be positive integers')
    if tc < max(1, tokens):
        raise ValueError('token capacity would truncate a trajectory; supply host lengths on device')
    if sc < batch or nc < max(1, chunks):
        raise ValueError('sequence/chunk capacity would truncate a trajectory')
    counts = torch.cat((counts, counts.new_zeros(sc - batch)))
    cu = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    token_ids = torch.arange(tc, device=inputs.device)
    token_valid = token_ids < cu[-1]
    # Scatter into an extra sink row instead of nonzero(), whose dynamic shape
    # would synchronize MPS. Every valid source has a unique destination.
    positions = valid.flatten().cumsum(0) - 1
    destination = torch.where(valid.flatten(), positions, tc)
    packed = inputs.new_zeros((tc + 1, dimension)).index_add(
        0, destination, inputs.reshape(-1, dimension) * valid.flatten()[:, None])[:tc][None]
    restore = positions.clamp_min(0).reshape(batch, time)
    chunk_counts = (counts + chunk_size - 1) // chunk_size
    chunk_cu = torch.cat((counts.new_zeros(1), chunk_counts.cumsum(0)))
    slots = torch.arange(nc, device=inputs.device)
    segment = (slots[:, None] >= chunk_cu[None, 1:]).sum(dim=1).clamp_max(sc - 1)
    start = cu[segment] + (slots - chunk_cu[segment]) * chunk_size
    length = (cu[segment + 1] - start).clamp(0, chunk_size)
    active = slots < chunk_cu[-1]
    descriptors = torch.stack((torch.where(active, segment, -1),
                               torch.where(active, start, 0),
                               torch.where(active, length, 0)), dim=1).to(torch.int32)
    layout = PackedTraceLayout(cu.to(torch.int32), descriptors, token_valid,
                                torch.arange(sc, device=inputs.device) < batch,
                                restore, padding, chunk_size)
    return packed, layout

"""Capacity-bounded contiguous Trace storage and runtime segment descriptors.

Only metadata and final query restoration use the original batch/time axes.
All trainable layers consume the same single row of contiguous valid tokens.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.autograd.function import FunctionCtx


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

    def gather(self, packed: Tensor, batch: Tensor, positions: Tensor) -> Tensor:
        """Read paired original query positions without restoring dense hidden rows."""
        if packed.ndim < 3 or packed.shape[:2] != (1, self.token_capacity):
            raise ValueError('packed output must have shape [1, token capacity, ...]')
        if batch.shape != positions.shape:
            raise ValueError('query batch and positions must have the same shape')
        output = packed[0, self.restore_indices[batch, positions]]
        padding = self.padding[batch, positions]
        mask = padding.reshape(*padding.shape, *((1,) * (output.ndim - padding.ndim)))
        return output.masked_fill(mask, 0)


class _PackRowsContext(FunctionCtx):
    lengths: tuple[int, ...]
    dtypes: tuple[torch.dtype, ...]


class _PackRows(torch.autograd.Function):
    @staticmethod
    def forward(capacity: int, *rows: Tensor) -> Tensor:
        packed = rows[0].new_zeros((1, capacity, rows[0].shape[1]))
        start = 0
        for row in rows:
            end = start + row.shape[0]
            packed[0, start:end].copy_(row)
            start = end
        return packed

    @staticmethod
    def setup_context(ctx: _PackRowsContext, inputs: tuple[object, ...], output: Tensor) -> None:
        rows = tuple(value for value in inputs[1:] if isinstance(value, Tensor))
        ctx.lengths = tuple(row.shape[0] for row in rows)
        ctx.dtypes = tuple(row.dtype for row in rows)

    @staticmethod
    def backward(ctx: _PackRowsContext, gradient: Tensor) -> tuple[Tensor | None, ...]:
        gradients: list[Tensor | None] = [None]
        start = 0
        for length, dtype in zip(ctx.lengths, ctx.dtypes, strict=True):
            end = start + length
            row = gradient[0, start:end]
            gradients.append(row if row.dtype == dtype else row.to(dtype=dtype))
            start = end
        return tuple(gradients)


def pack_trace_rows(rows: Sequence[Tensor], *, chunk_size: int,
                    token_capacity: int | None = None, sequence_capacity: int | None = None,
                    chunk_capacity: int | None = None) -> tuple[Tensor, PackedTraceLayout]:
    """Copy trajectory rows directly into their final contiguous capacity bucket.

    Boundaries come from host-side row shapes. All metadata is built on the CPU
    and transferred together, without reading any device values. The first row
    selects the output dtype, matching native row batching. Backward only crops
    each row's gradient, so it never constructs a padded [batch,time,dimension].
    """
    if not rows:
        raise ValueError('packed Trace requires at least one sequence slot')
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('chunk size must be a positive integer')
    first = rows[0]
    if first.ndim != 2 or any(row.ndim != 2 or row.shape[1] != first.shape[1] for row in rows):
        raise ValueError('trajectory rows must have shape [time,dimension] with matching dimension')
    if any(row.device != first.device for row in rows):
        raise ValueError('trajectory rows must use the same device')
    lengths = [row.shape[0] for row in rows]
    batch, time, tokens = len(rows), max(lengths), sum(lengths)
    chunks = sum((length + chunk_size - 1) // chunk_size for length in lengths)
    tc = capacity_bucket(tokens) if token_capacity is None else token_capacity
    sc = capacity_bucket(batch) if sequence_capacity is None else sequence_capacity
    nc = capacity_bucket(chunks) if chunk_capacity is None else chunk_capacity
    if any(type(capacity) is not int or capacity < 1 for capacity in (tc, sc, nc)):
        raise ValueError('packed capacities must be positive integers')
    if tc < max(1, tokens):
        raise ValueError('token capacity would truncate a trajectory')
    if sc < batch or nc < max(1, chunks):
        raise ValueError('sequence/chunk capacity would truncate a trajectory')
    cu = [0]
    descriptors: list[int] = []
    restore: list[int] = []
    padding: list[int] = []
    for segment, length in enumerate(lengths):
        start = cu[-1]
        cu.append(start + length)
        for offset in range(0, length, chunk_size):
            descriptors.extend((segment, start + offset, min(chunk_size, length - offset)))
        restore.extend(max(0, start + min(position, length - 1)) for position in range(time))
        padding.extend(int(position >= length) for position in range(time))
    cu.extend([tokens] * (sc - batch))
    descriptors.extend([-1, 0, 0] * (nc - chunks))
    metadata = torch.tensor(
        [*cu, *descriptors, *(int(i < tokens) for i in range(tc)),
         *(int(i < batch) for i in range(sc)), *restore, *padding],
        dtype=torch.int32, device='cpu').to(device=first.device)
    cu_tensor, descriptor_tensor, valid_tokens, valid_sequences, restore_tensor, padding_tensor = (
        torch.split(metadata, [sc + 1, nc * 3, tc, sc, batch * time, batch * time]))
    layout = PackedTraceLayout(
        cu_tensor, descriptor_tensor.reshape(nc, 3), valid_tokens.bool(), valid_sequences.bool(),
        restore_tensor.reshape(batch, time).long(), padding_tensor.reshape(batch, time).bool(),
        chunk_size)
    packed: Tensor = _PackRows.apply(tc, *rows)
    return packed, layout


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

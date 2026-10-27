"""Internal batching for differentiable, variable-length policy rows."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.autograd.function import FunctionCtx


def _pad_batch_rows(value: Tensor, capacity: int) -> Tensor:
    """Zero-pad the batch axis without a shape-specific MPS padding graph."""
    missing = capacity - value.shape[0]
    if missing < 0:
        raise ValueError('batch capacity cannot truncate rows')
    if not missing:
        return value
    return torch.cat((value, value.new_zeros((missing, *value.shape[1:]))), dim=0)


class _PadRowsContext(FunctionCtx):
    lengths: tuple[int, ...]
    dtypes: tuple[torch.dtype, ...]


class _PadRows(torch.autograd.Function):
    @staticmethod
    def forward(padding_value: float, length: int | None, *rows: Tensor) -> Tensor:
        if length is not None:
            if not rows:
                raise ValueError('row batching requires at least one row')
            if length < max(row.shape[0] for row in rows):
                raise ValueError('row bucket cannot truncate input rows')
            result = rows[0].new_full((len(rows), length, *rows[0].shape[1:]), padding_value)
            for target, row in zip(result.unbind(0), rows, strict=True):
                target[:len(row)].copy_(row)
            return result
        result = nn.utils.rnn.pad_sequence(list(rows), batch_first=True,
                                          padding_value=padding_value)
        return result

    @staticmethod
    def setup_context(ctx: _PadRowsContext, inputs: tuple[object, ...], output: Tensor) -> None:
        rows = tuple(value for value in inputs[2:] if isinstance(value, Tensor))
        ctx.lengths = tuple(row.shape[0] for row in rows)
        ctx.dtypes = tuple(row.dtype for row in rows)

    @staticmethod
    def backward(ctx: _PadRowsContext, gradient: Tensor) -> tuple[Tensor | None, ...]:
        rows = gradient.unbind(0)
        # Each input receives just its own unpadded row. Casting restores the
        # input dtype when native forward converted it to the first row's dtype.
        gradients = tuple(row[:length] if row.dtype == dtype else row[:length].to(dtype=dtype)
                          for row, length, dtype in zip(rows, ctx.lengths, ctx.dtypes, strict=True))
        return (None, None, *gradients)


def _pad_rows(rows: Sequence[Tensor], padding_value: float = 0.0, *,
              length: int | None = None) -> Tensor:
    """Stack a nonempty batch, padding only each row's leading dimension.

    Without a bucket length, keep native ``pad_sequence`` forward, including
    its first-row dtype and zero-length semantics. An explicit bucket allocates
    the final size directly. Native backward copies a full padded batch for
    each input row; this linear operation only needs to unbind and crop each
    row's gradient. No input tensors need to be saved for backward.
    """
    result: Tensor = _PadRows.apply(padding_value, length, *rows)
    return result

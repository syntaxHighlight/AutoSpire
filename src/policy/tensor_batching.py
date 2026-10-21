"""Internal batching for differentiable, variable-length policy rows."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.autograd.function import FunctionCtx


class _PadRowsContext(FunctionCtx):
    lengths: tuple[int, ...]
    dtypes: tuple[torch.dtype, ...]


class _PadRows(torch.autograd.Function):
    @staticmethod
    def forward(padding_value: float, *rows: Tensor) -> Tensor:
        result: Tensor = nn.utils.rnn.pad_sequence(list(rows), batch_first=True,
                                                  padding_value=padding_value)
        return result

    @staticmethod
    def setup_context(ctx: _PadRowsContext, inputs: tuple[object, ...], output: Tensor) -> None:
        rows = tuple(value for value in inputs[1:] if isinstance(value, Tensor))
        ctx.lengths = tuple(row.shape[0] for row in rows)
        ctx.dtypes = tuple(row.dtype for row in rows)

    @staticmethod
    def backward(ctx: _PadRowsContext, gradient: Tensor) -> tuple[Tensor | None, ...]:
        rows = gradient.unbind(0)
        # Each input receives just its own unpadded row. Casting restores the
        # input dtype when native forward converted it to the first row's dtype.
        gradients = tuple(row[:length] if row.dtype == dtype else row[:length].to(dtype=dtype)
                          for row, length, dtype in zip(rows, ctx.lengths, ctx.dtypes, strict=True))
        return (None, *gradients)


def _pad_rows(rows: Sequence[Tensor], padding_value: float = 0.0) -> Tensor:
    """Stack a nonempty batch, padding only each row's leading dimension.

    Keep native ``pad_sequence`` forward, including its first-row dtype and
    zero-length semantics. Its native backward copies a full padded batch for
    each input row; this linear operation only needs to unbind and crop each
    row's gradient. No input tensors need to be saved for backward.
    """
    result: Tensor = _PadRows.apply(padding_value, *rows)
    return result

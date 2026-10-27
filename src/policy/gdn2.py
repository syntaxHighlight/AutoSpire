"""Trainable GDN-2: independent CPU reference and TileLang WY kernels on MPS."""

from typing import Protocol

import torch
from torch import Tensor

from policy.gdn2_layout import workspace_shapes
from policy.gdn2_reference import (
    gdn2_chunked_reference,
    gdn2_packed_reference,
    validate_gdn2_inputs,
)
from policy.packed_trace import PackedTraceLayout

ForwardResult = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
Gradients = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]


class _Context(Protocol):
    saved_tensors: tuple[Tensor, ...]
    scale: float
    chunk: int

    def save_for_backward(self, *tensors: Tensor) -> None: ...
    def mark_non_differentiable(self, *tensors: Tensor) -> None: ...
    def set_materialize_grads(self, value: bool) -> None: ...


# Bucketed WY workspaces have different shapes from the original exact-length
# ABI. Distinct names prevent persisted AOT graphs reusing the old metadata.
@torch.library.custom_op('autospire::gdn2_wy_bucket_forward', mutates_args=())
def _metal_forward(q: Tensor, k: Tensor, v: Tensor, decay: Tensor, erase: Tensor,
                   write: Tensor, initial: Tensor, padding: Tensor, scale: float,
                   chunk: int) -> ForwardResult:
    try:
        from policy.gdn2_tilelang import forward
    except ModuleNotFoundError as error:
        if error.name == 'tilelang':
            raise RuntimeError(
                'GDN-2 on MPS requires TileLang; install with uv sync --extra gdn2'
            ) from error
        raise
    return forward(q, k, v, decay, erase, write, initial, padding, scale, chunk)


@_metal_forward.register_fake
def _forward_fake(q: Tensor, k: Tensor, v: Tensor, decay: Tensor, erase: Tensor,
                  write: Tensor, initial: Tensor, padding: Tensor, scale: float,
                  chunk: int) -> ForwardResult:
    b, t, h, dk = q.shape
    shapes = workspace_shapes(b, t, h, dk, v.shape[-1], chunk)
    prefix, inverse, scores, residual, boundaries = (
        initial.new_empty(shape) for shape in shapes
    )
    return (v.new_empty(v.shape, dtype=torch.float32), initial.new_empty(initial.shape),
            prefix, inverse, scores, residual, boundaries)


# The VJP no longer takes the original decay tensor. Version the custom-op ABI
# so persisted AOT graphs cannot reuse the previous argument metadata.
@torch.library.custom_op('autospire::gdn2_wy_bucket_backward_v2', mutates_args=())
def _metal_backward(q: Tensor, k: Tensor, v: Tensor, erase: Tensor,
                    write: Tensor, padding: Tensor, prefix: Tensor, inverse: Tensor,
                    scores: Tensor, residual: Tensor, boundaries: Tensor,
                    dy: Tensor, dfinal: Tensor, scale: float, chunk: int) -> Gradients:
    from policy.gdn2_tilelang import backward
    return backward(q, k, v, erase, write, padding, prefix, inverse, scores,
                    residual, boundaries, dy, dfinal, scale, chunk)


@_metal_backward.register_fake
def _backward_fake(q: Tensor, k: Tensor, v: Tensor, erase: Tensor,
                   write: Tensor, padding: Tensor, prefix: Tensor, inverse: Tensor,
                   scores: Tensor, residual: Tensor, boundaries: Tensor,
                   dy: Tensor, dfinal: Tensor, scale: float, chunk: int) -> Gradients:
    dq, dk, dv, dd, de, dw, di = (x.new_empty(x.shape, dtype=torch.float32)
                                 for x in (q, k, v, q, erase, write, dfinal))
    return dq, dk, dv, dd, de, dw, di


def _setup_context(ctx: _Context,
                   inputs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor,
                                 Tensor, float, int],
                   output: ForwardResult) -> None:
    q, k, v, _, erase, write, _, padding, scale, chunk = inputs
    # The prefix workspace already contains decay's contribution. Its original
    # values are not read by the analytic VJP; q supplies the identical shape.
    ctx.save_for_backward(q, k, v, erase, write, padding, *output[2:])
    ctx.scale = scale
    ctx.chunk = chunk
    ctx.mark_non_differentiable(*output[2:])
    ctx.set_materialize_grads(False)


def _backward(ctx: _Context, dy: Tensor | None, dfinal: Tensor | None,
              dprefix: Tensor | None, dinverse: Tensor | None, dscores: Tensor | None,
              dresidual: Tensor | None, dboundaries: Tensor | None) -> tuple[Tensor | None, ...]:
    q, k, v, erase, write, padding, prefix, inverse, scores, residual, boundaries = (
        ctx.saved_tensors
    )
    if dy is None and dfinal is None:
        return (None,) * 10
    # Only the two differentiable outputs need zero adjoints when unused. Never
    # materialize gradients for the five potentially large WY workspaces.
    if dy is None:
        dy = v.new_zeros(v.shape, dtype=torch.float32)
    if dfinal is None:
        dfinal = q.new_zeros((q.shape[0], q.shape[2], q.shape[3], v.shape[-1]),
                             dtype=torch.float32)
    gradients = _metal_backward(q, k, v, erase, write, padding,
                                prefix, inverse, scores, residual, boundaries,
                                dy, dfinal, ctx.scale, ctx.chunk)
    return (*gradients, None, None, None)


_metal_forward.register_autograd(_backward, setup_context=_setup_context)


def gdn2(q: Tensor, k: Tensor, v: Tensor, log_decay: Tensor, erase: Tensor, write: Tensor,
         initial_state: Tensor | None = None, padding: Tensor | None = None,
         scale: float | None = None, *, chunk_size: int = 32) -> tuple[Tensor, Tensor]:
    """Return outputs and FP32 state; MPS executes TileLang's native WY kernels."""
    if q.device.type not in ('cpu', 'mps'):
        raise ValueError('GDN-2 supports CPU reference or MPS Metal execution')
    if q.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError('GDN-2 production inputs require FP32 or BF16')
    validate_gdn2_inputs(q, k, v, log_decay, erase, write, initial_state, padding, scale)
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('chunk_size must be a positive integer')
    if q.device.type == 'cpu' or q.shape[1] == 0:
        return gdn2_chunked_reference(q, k, v, log_decay, erase, write,
                                     initial_state, padding, scale, chunk_size=chunk_size)
    b, t, h, dk = q.shape
    initial = (torch.zeros((b, h, dk, v.shape[-1]), device=q.device, dtype=torch.float32)
               if initial_state is None else initial_state)
    pad = (torch.zeros((b, t), device=q.device, dtype=torch.bool)
           if padding is None else padding)
    output, final, *_ = _metal_forward(q, k, v, log_decay, erase, write, initial, pad,
                                      dk**-0.5 if scale is None else scale, chunk_size)
    return output.to(q.dtype), final


def gdn2_execution_path(device: torch.device) -> str:
    """Report the selected execution path without inspecting tensor contents."""
    if device.type == 'mps':
        return 'tilelang-metal-wy'
    if device.type == 'cpu':
        return 'torch-chunked-reference'
    raise ValueError('GDN-2 supports CPU reference or MPS Metal execution')


# V2 retains only the incoming boundary state per packed chunk.
# Version both custom-op ABIs so persisted AOT graphs cannot reuse V1 shapes.
@torch.library.custom_op('autospire::gdn2_packed_wy_forward_v2', mutates_args=())
def _packed_metal_forward(q: Tensor, k: Tensor, v: Tensor, decay: Tensor, erase: Tensor,
                          write: Tensor, initial: Tensor, descriptors: Tensor,
                          valid_sequences: Tensor, scale: float, chunk: int) -> ForwardResult:
    try:
        from policy.gdn2_packed_tilelang import forward
    except ModuleNotFoundError as error:
        if error.name == 'tilelang':
            raise RuntimeError('GDN-2 on MPS requires TileLang; install with uv sync --extra gdn2'
                               ) from error
        raise
    return forward(q, k, v, decay, erase, write, initial, descriptors,
                   valid_sequences, scale, chunk)


@_packed_metal_forward.register_fake
def _packed_forward_fake(q: Tensor, k: Tensor, v: Tensor, decay: Tensor, erase: Tensor,
                         write: Tensor, initial: Tensor, descriptors: Tensor,
                         valid_sequences: Tensor, scale: float, chunk: int) -> ForwardResult:
    from policy.gdn2_layout import tile_dimensions
    _, c, kp, vp = tile_dimensions(q.shape[1], q.shape[-1], v.shape[-1], chunk)
    h, n = q.shape[2], descriptors.shape[0]
    shapes = ((h, n, c, kp), (h, n, c, c), (h, n, c, c),
              (h, n, c, vp), (h, n, kp, vp))
    prefix, inverse, scores, residual, boundaries = (initial.new_empty(shape) for shape in shapes)
    return (v.new_empty(v.shape, dtype=torch.float32), torch.empty_like(initial),
            prefix, inverse, scores, residual, boundaries)


@torch.library.custom_op('autospire::gdn2_packed_wy_backward_v2', mutates_args=())
def _packed_metal_backward(q: Tensor, k: Tensor, v: Tensor, erase: Tensor, write: Tensor,
                           descriptors: Tensor, valid_sequences: Tensor, prefix: Tensor,
                           inverse: Tensor, scores: Tensor, residual: Tensor, boundaries: Tensor,
                           dy: Tensor, dfinal: Tensor, scale: float, chunk: int) -> Gradients:
    from policy.gdn2_packed_tilelang import backward
    return backward(q, k, v, erase, write, descriptors, valid_sequences,
                    prefix, inverse, scores, residual, boundaries, dy, dfinal, scale, chunk)


@_packed_metal_backward.register_fake
def _packed_backward_fake(q: Tensor, k: Tensor, v: Tensor, erase: Tensor, write: Tensor,
                          descriptors: Tensor, valid_sequences: Tensor, prefix: Tensor,
                          inverse: Tensor, scores: Tensor, residual: Tensor, boundaries: Tensor,
                          dy: Tensor, dfinal: Tensor, scale: float, chunk: int) -> Gradients:
    dq, dk, dv, dd, de, dw, di = (t.new_empty(t.shape, dtype=torch.float32)
                                  for t in (q, k, v, q, erase, write, dfinal))
    return dq, dk, dv, dd, de, dw, di


def _packed_setup_context(ctx: _Context,
                          inputs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor,
                                        Tensor, Tensor, Tensor, float, int],
                          output: ForwardResult) -> None:
    q, k, v, _, erase, write, _, descriptors, valid_sequences, scale, chunk = inputs
    ctx.save_for_backward(q, k, v, erase, write, descriptors, valid_sequences, *output[2:])
    ctx.scale, ctx.chunk = scale, chunk
    ctx.mark_non_differentiable(*output[2:])
    ctx.set_materialize_grads(False)


def _packed_backward(ctx: _Context, dy: Tensor | None, dfinal: Tensor | None,
                     dprefix: Tensor | None, dinverse: Tensor | None, dscores: Tensor | None,
                     dresidual: Tensor | None, dboundaries: Tensor | None
                     ) -> tuple[Tensor | None, ...]:
    q, k, v, erase, write, descriptors, valid_sequences, *workspaces = ctx.saved_tensors
    if dy is None and dfinal is None:
        return (None,) * 11
    if dy is None:
        dy = v.new_zeros(v.shape, dtype=torch.float32)
    if dfinal is None:
        dfinal = q.new_zeros((valid_sequences.numel(), q.shape[2], q.shape[-1], v.shape[-1]),
                             dtype=torch.float32)
    gradients = _packed_metal_backward(q, k, v, erase, write, descriptors, valid_sequences,
                                       *workspaces, dy, dfinal, ctx.scale, ctx.chunk)
    return (*gradients, None, None, None, None)


_packed_metal_forward.register_autograd(_packed_backward, setup_context=_packed_setup_context)


def gdn2_packed(q: Tensor, k: Tensor, v: Tensor, log_decay: Tensor, erase: Tensor,
                write: Tensor, layout: PackedTraceLayout, initial_state: Tensor | None = None,
                scale: float | None = None) -> tuple[Tensor, Tensor]:
    """Apply GDN-2 to contiguous runtime segments with independent FP32 states."""
    validate_gdn2_inputs(q, k, v, log_decay, erase, write, scale=scale)
    if q.shape[:2] != (1, layout.token_capacity):
        raise ValueError('packed GDN-2 requires [1, token capacity, heads, dimension]')
    if layout.cu_seqlens.device != q.device:
        raise ValueError('packed metadata and inputs must use the same device')
    shape = (layout.sequence_capacity, q.shape[2], q.shape[3], v.shape[-1])
    initial = q.new_zeros(shape, dtype=torch.float32) if initial_state is None else initial_state
    if initial.shape != shape or initial.dtype != torch.float32 or initial.device != q.device:
        raise ValueError('initial state must be FP32 [sequence capacity, heads, Dk, Dv]')
    if q.device.type == 'cpu':
        return gdn2_packed_reference(q, k, v, log_decay, erase, write, layout, initial, scale)
    if q.device.type != 'mps':
        raise ValueError('GDN-2 supports CPU reference or MPS Metal execution')
    output, final, *_ = _packed_metal_forward(
        q, k, v, log_decay, erase, write, initial, layout.descriptors,
        layout.valid_sequences, q.shape[-1]**-0.5 if scale is None else scale,
        layout.chunk_size)
    return output.to(q.dtype), final

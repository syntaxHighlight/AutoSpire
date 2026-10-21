"""Trainable GDN-2 operator: CPU reference and explicit chunked Metal execution."""

from functools import lru_cache
from pathlib import Path
from typing import Protocol, cast

import torch
from torch import Tensor

from policy.gdn2_reference import gdn2_chunked_reference, validate_gdn2_inputs


class _Context(Protocol):
    saved_tensors: tuple[Tensor, ...]
    scale: float
    chunk: int

    def save_for_backward(self, *tensors: Tensor) -> None: ...
    def mark_non_differentiable(self, *tensors: Tensor) -> None: ...


class _Kernel(Protocol):
    def __call__(self, *args: Tensor | float, threads: tuple[int, ...],
                 group_size: tuple[int, ...]) -> None: ...


class _Library(Protocol):
    prepare: _Kernel
    scan: _Kernel
    output: _Kernel
    local_adjoint: _Kernel
    reverse_scan: _Kernel
    backward: _Kernel


@lru_cache(maxsize=32)
def _library(k: int, v: int, h: int, t: int, chunk: int) -> _Library:
    source = (Path(__file__).parent / 'kernels' / 'gdn2.metal').read_text()
    for name, value in dict(K=k, V=v, H=h, T=t, C=chunk, N=(t + chunk - 1)//chunk).items():
        source = source.replace(f'@{name}@', str(value))
    # compile_shader returns a dynamically named native shader library. This
    # protocol describes exactly the entry points in the source above.
    return cast(_Library, torch.mps.compile_shader(source))


def _grid(width: int, *rest: int) -> dict[str, tuple[int, ...]]:
    return dict(threads=(width, *rest), group_size=(min(width, 32), *(1 for _ in rest)))


@torch.library.custom_op('autospire::gdn2_forward', mutates_args=())
def _metal_forward(q: Tensor, k: Tensor, v: Tensor, decay: Tensor, erase: Tensor,
                   write: Tensor, initial: Tensor, padding: Tensor, scale: float,
                   chunk: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    b, t, h, dk = q.shape
    dv = v.shape[-1]
    n = (t + chunk - 1)//chunk
    lib = _library(dk, dv, h, t, chunk)
    q, k, v = (x.float().contiguous() for x in (q, k, v))
    decay, erase, write, initial, padding = (
        x.contiguous() for x in (decay, erase, write, initial, padding))
    affine = q.new_empty((b*h, n, dk, dk+dv))
    boundaries = q.new_empty((b*h, n+1, dk, dv))
    final = initial.new_empty(initial.shape)
    result = v.new_empty(v.shape)
    lib.prepare(k, v, decay, erase, write, padding, affine, **_grid(dk+dv, n, b*h))
    lib.scan(affine, initial, boundaries, final, **_grid(dv, b*h))
    lib.output(q, k, v, decay, erase, write, padding, boundaries, result, scale,
               **_grid(dv, n, b*h))
    return result, final, boundaries, affine


@_metal_forward.register_fake
def _forward_fake(q: Tensor, k: Tensor, v: Tensor, decay: Tensor, erase: Tensor,
                  write: Tensor, initial: Tensor, padding: Tensor, scale: float,
                  chunk: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    b, t, h, dk = q.shape
    dv = v.shape[-1]
    n = (t+chunk-1)//chunk
    return (v.new_empty(v.shape, dtype=torch.float32), torch.empty_like(initial),
            initial.new_empty((b*h, n+1, dk, dv)),
            initial.new_empty((b*h, n, dk, dk+dv)))


@torch.library.custom_op('autospire::gdn2_backward', mutates_args=())
def _metal_backward(q: Tensor, k: Tensor, v: Tensor, decay: Tensor, erase: Tensor,
                    write: Tensor, padding: Tensor, boundaries: Tensor, affine: Tensor,
                    dy: Tensor, dfinal: Tensor, scale: float, chunk: int
                    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    b, t, h, dk = q.shape
    dv = v.shape[-1]
    n = (t+chunk-1)//chunk
    lib = _library(dk, dv, h, t, chunk)
    q, k, v, dy = (x.float().contiguous() for x in (q, k, v, dy))
    decay, erase, write, padding, dfinal = (
        x.contiguous() for x in (decay, erase, write, padding, dfinal))
    local = q.new_empty((b*h, n, dk, dv))
    adjoints = torch.empty_like(boundaries)
    dinitial = torch.empty_like(dfinal)
    dq, dk_, dv_, dd, de, dw = (torch.zeros_like(x) for x in (q, k, v, decay, erase, write))
    lib.local_adjoint(q, k, decay, erase, padding, dy, local, scale, **_grid(dv, n, b*h))
    lib.reverse_scan(affine, local, dfinal, adjoints, dinitial, **_grid(dv, b*h))
    lib.backward(q, k, v, decay, erase, write, padding, boundaries, adjoints, dy,
                 dq, dk_, dv_, dd, de, dw, scale, **_grid(dv, n, b*h))
    return dq, dk_, dv_, dd, de, dw, dinitial


@_metal_backward.register_fake
def _backward_fake(q: Tensor, k: Tensor, v: Tensor, decay: Tensor, erase: Tensor,
                   write: Tensor, padding: Tensor, boundaries: Tensor, affine: Tensor,
                   dy: Tensor, dfinal: Tensor, scale: float, chunk: int
                   ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    dq, dk, dv, dd, de, dw, di = (torch.empty_like(x, dtype=torch.float32)
                                 for x in (q, k, v, decay, erase, write, dfinal))
    return dq, dk, dv, dd, de, dw, di


def _setup_context(ctx: _Context, inputs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float, int],
                   output: tuple[Tensor, Tensor, Tensor, Tensor]) -> None:
    q, k, v, decay, erase, write, initial, padding, scale, chunk = inputs
    ctx.save_for_backward(q, k, v, decay, erase, write, padding, output[2], output[3])
    ctx.scale = scale
    ctx.chunk = chunk
    ctx.mark_non_differentiable(output[2], output[3])


def _backward(ctx: _Context, dy: Tensor, dfinal: Tensor,
              dboundaries: Tensor, daffine: Tensor) -> tuple[Tensor | None, ...]:
    q, k, v, decay, erase, write, padding, boundaries, affine = ctx.saved_tensors
    gradients = _metal_backward(q, k, v, decay, erase, write, padding, boundaries,
                                affine, dy, dfinal, ctx.scale, ctx.chunk)
    return (*gradients[:6], gradients[6], None, None, None)


_metal_forward.register_autograd(_backward, setup_context=_setup_context)


def gdn2(q: Tensor, k: Tensor, v: Tensor, log_decay: Tensor, erase: Tensor, write: Tensor,
         initial_state: Tensor | None = None, padding: Tensor | None = None,
         scale: float | None = None, *, chunk_size: int = 32) -> tuple[Tensor, Tensor]:
    """Return outputs and FP32 state; MPS always executes native Metal kernels."""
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
    output, final, _, _ = _metal_forward(q, k, v, log_decay, erase, write, initial, pad,
                                        dk**-0.5 if scale is None else scale, chunk_size)
    return output.to(q.dtype), final


def gdn2_execution_path(device: torch.device) -> str:
    """Report the selected execution path without inspecting tensor contents."""
    if device.type == 'mps':
        return 'metal-chunk-affine-recompute'
    if device.type == 'cpu':
        return 'torch-chunked-reference'
    raise ValueError('GDN-2 supports CPU reference or MPS Metal execution')

# BSD 2-CLAUSE LICENSE
# Copyright 2024 LinkedIn Corporation
# All Rights Reserved.
# Redistribution and use in source and binary forms, with or
# without modification, are permitted provided that the following
# conditions are met:
# 1. Redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above
# copyright notice, this list of conditions and the following
# disclaimer in the documentation and/or other materials provided
# with the distribution.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Shared SiLU/multiply fusion with a native Torch fallback.

The fusion boundary follows Liger's SwiGLU operator at commit
1ab779ff0990d205e6003fa34c7618f0e8c50337 (BSD-2-Clause, Copyright 2024 LinkedIn
Corporation; full notice in docs/licenses/Liger-Kernel-LICENSE). Unlike its fused VJP,
we retain the existing Torch BF16 intermediate rounding in both directions.
Linear projections and FP32 master parameters remain owned by the caller.
"""

from functools import lru_cache
from typing import Callable, Protocol

import torch
from torch import Tensor
from torch.nn import functional as F


class _Kernel(Protocol):
    def __call__(self, *args: Tensor | int, threads: int, group_size: int) -> None: ...


class _Library(Protocol):
    swiglu_forward: _Kernel
    swiglu_backward: _Kernel


@lru_cache(maxsize=2)
def _library(dtype: torch.dtype) -> _Library:
    scalar = 'bfloat' if dtype == torch.bfloat16 else 'float'
    source = r'''
#include <metal_stdlib>
using namespace metal;
typedef SCALAR scalar_t;

kernel void swiglu_forward(device const scalar_t* gate,
                           device const scalar_t* up,
                           device scalar_t* output,
                           constant uint& width,
                           constant uint& gate_row, constant uint& gate_col,
                           constant uint& up_row, constant uint& up_col,
                           uint i [[thread_position_in_grid]]) {
    const uint row = i / width, col = i % width;
    const float g = float(gate[row * gate_row + col * gate_col]);
    const float sigmoid = 1.0f / (1.0f + exp(-g));
    const scalar_t activated = scalar_t(g * sigmoid);
    output[i] = scalar_t(float(activated) * float(up[row * up_row + col * up_col]));
}

kernel void swiglu_backward(device const scalar_t* gate,
                            device const scalar_t* up,
                            device const scalar_t* dy,
                            device scalar_t* dgate,
                            device scalar_t* dup,
                            constant uint& width,
                            constant uint& gate_row, constant uint& gate_col,
                            constant uint& up_row, constant uint& up_col,
                            constant uint& dy_row, constant uint& dy_col,
                            uint i [[thread_position_in_grid]]) {
    const uint row = i / width, col = i % width;
    const float g = float(gate[row * gate_row + col * gate_col]);
    const float u = float(up[row * up_row + col * up_col]);
    const float gradient = float(dy[row * dy_row + col * dy_col]);
    const float sigmoid = 1.0f / (1.0f + exp(-g));
    const scalar_t activated = scalar_t(g * sigmoid);
    // MulBackward rounds before passing its gradient to SiluBackward.
    const scalar_t dsilu = scalar_t(gradient * u);
    dgate[i] = scalar_t(float(dsilu) * sigmoid * (1.0f + g * (1.0f - sigmoid)));
    dup[i] = scalar_t(gradient * float(activated));
}
'''.replace('SCALAR', scalar)
    compile_shader: Callable[[str], _Library] = torch.mps.compile_shader
    return compile_shader(source)


def _row_layout(value: Tensor) -> tuple[int, int] | None:
    """Flatten outer axes without copying contiguous rows or packed chunk views."""
    if value.ndim == 0:
        return None
    column_stride = value.stride(-1)
    row_stride = value.shape[-1] * column_stride
    for size, stride in zip(reversed(value.shape[:-1]), reversed(value.stride()[:-1]),
                            strict=True):
        if size > 1:
            row_stride = stride
            break
    expected_stride = row_stride
    for size, stride in zip(reversed(value.shape[:-1]), reversed(value.stride()[:-1]),
                            strict=True):
        if size > 1 and stride != expected_stride:
            return None
        expected_stride *= size
    return row_stride, column_stride


def _required_layout(value: Tensor) -> tuple[int, int]:
    layout = _row_layout(value)
    if layout is None:
        raise ValueError('SwiGLU kernel requires flattenable rows')
    return layout


@torch.library.custom_op('autospire::swiglu_forward', mutates_args=())
def _forward(gate: Tensor, up: Tensor) -> Tensor:
    output = torch.empty(gate.shape, device=gate.device, dtype=gate.dtype)
    _library(gate.dtype).swiglu_forward(
        gate, up, output, gate.shape[-1], *_required_layout(gate), *_required_layout(up),
        threads=gate.numel(), group_size=256)
    return output


@_forward.register_fake
def _forward_fake(gate: Tensor, up: Tensor) -> Tensor:
    return torch.empty(gate.shape, device=gate.device, dtype=gate.dtype)


@torch.library.custom_op('autospire::swiglu_backward', mutates_args=())
def _backward_kernel(gate: Tensor, up: Tensor, dy: Tensor) -> tuple[Tensor, Tensor]:
    dgate = torch.empty(gate.shape, device=gate.device, dtype=gate.dtype)
    dup = torch.empty(up.shape, device=up.device, dtype=up.dtype)
    # Gradients supplied by arbitrary downstream operators need not have
    # flattenable rows. Packed gate/up inputs themselves never need a copy.
    if _row_layout(dy) is None:
        dy = dy.contiguous()
    _library(gate.dtype).swiglu_backward(
        gate, up, dy, dgate, dup, gate.shape[-1],
        *_required_layout(gate), *_required_layout(up), *_required_layout(dy),
        threads=gate.numel(), group_size=256)
    return dgate, dup


@_backward_kernel.register_fake
def _backward_fake(gate: Tensor, up: Tensor, dy: Tensor) -> tuple[Tensor, Tensor]:
    return (torch.empty(gate.shape, device=gate.device, dtype=gate.dtype),
            torch.empty(up.shape, device=up.device, dtype=up.dtype))


class _Context(Protocol):
    saved_tensors: tuple[Tensor, ...]

    def save_for_backward(self, *tensors: Tensor) -> None: ...


def _setup_context(ctx: _Context, inputs: tuple[Tensor, Tensor], output: Tensor) -> None:
    ctx.save_for_backward(*inputs)


def _backward(ctx: _Context, dy: Tensor) -> tuple[Tensor, Tensor]:
    gate, up = ctx.saved_tensors
    gradients: tuple[Tensor, Tensor] = _backward_kernel(gate, up, dy)
    return gradients


_forward.register_autograd(_backward, setup_context=_setup_context)


def swiglu(gate: Tensor, up: Tensor) -> Tensor:
    """Fuse the supported MPS training path without changing broadcast fallback."""
    if (gate.device.type == 'mps' and gate.device == up.device
            and gate.dtype == up.dtype and gate.dtype in (torch.float32, torch.bfloat16)
            and gate.shape == up.shape and gate.numel() > 0
            and _row_layout(gate) is not None and _row_layout(up) is not None):
        result: Tensor = _forward(gate, up)
        return result
    return F.silu(gate) * up

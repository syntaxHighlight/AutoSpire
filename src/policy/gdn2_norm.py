# MIT License
#
# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Head-local GDN-2 output RMSNorm and SiLU gate, fused on Apple Metal.

The fusion structure follows FLA's fused_norm_gate (df12e6ca5c5941ddc6af96dd31f11ddebeb070cd).
These kernels implement this project's LlamaRMSNorm rounding contract instead:
normalize in FP32, round to the input dtype, multiply FP32 master weights, and
multiply the separately rounded SiLU gate. Backward retains both cast boundaries.
"""

from functools import lru_cache
from typing import Protocol, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _Kernel(Protocol):
    def __call__(self, *args: Tensor | int | float, threads: int, group_size: int) -> object: ...


class _Library(Protocol):
    norm_gate_forward: _Kernel
    norm_gate_backward: _Kernel
    norm_gate_weight: _Kernel


@lru_cache(maxsize=32)
def _library(dimension: int, output_dtype: torch.dtype, gate_dtype: torch.dtype) -> _Library:
    x_type = 'bfloat' if output_dtype == torch.bfloat16 else 'float'
    g_type = 'bfloat' if gate_dtype == torch.bfloat16 else 'float'
    source = r'''
#include <metal_stdlib>
using namespace metal;
constant uint D = DIMENSION;
using X = XTYPE;
using G = GTYPE;

kernel void norm_gate_forward(device const X* x, device const G* g,
                              device const float* w, device float* y,
                              device float* rstd, constant uint& rows,
                              constant float& eps,
                              uint index [[thread_position_in_grid]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    uint row = index / 32;
    if (row >= rows) return;
    float square = 0.0f;
    for (uint d = lane; d < D; d += 32) {
        float value = float(x[row * D + d]);
        square += value * value;
    }
    float r = rsqrt(simd_sum(square) / float(D) + eps);
    if (lane == 0) rstd[row] = r;
    for (uint d = lane; d < D; d += 32) {
        uint i = row * D + d;
        float normalized = float(X(float(x[i]) * r));
        float gate = float(g[i]);
        float sigmoid = 1.0f / (1.0f + exp(-gate));
        float activated = float(G(gate * sigmoid));
        y[i] = (w[d] * normalized) * activated;
    }
}

kernel void norm_gate_backward(device const X* x, device const G* g,
                               device const float* w, device const float* rstd,
                               device const float* dy, device X* dx, device G* dg,
                               device float* dw_rows, constant uint& rows,
                               uint index [[thread_position_in_grid]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    uint row = index / 32;
    if (row >= rows) return;
    float r = rstd[row];
    float dot = 0.0f;
    for (uint d = lane; d < D; d += 32) {
        uint i = row * D + d;
        float value = float(x[i]);
        float normalized = float(X(value * r));
        float gate = float(g[i]);
        float sigmoid = 1.0f / (1.0f + exp(-gate));
        float activated = float(G(gate * sigmoid));
        float upstream = dy[i] * activated;
        float dn = float(X(upstream * w[d]));
        dot += dn * value;
        dw_rows[i] = upstream * normalized;
        float ds = float(G(dy[i] * (w[d] * normalized)));
        dg[i] = G((ds * sigmoid) * (1.0f + gate * (1.0f - sigmoid)));
    }
    float correction = simd_sum(dot) * (r * r) / float(D);
    for (uint d = lane; d < D; d += 32) {
        uint i = row * D + d;
        float gate = float(g[i]);
        float sigmoid = 1.0f / (1.0f + exp(-gate));
        float activated = float(G(gate * sigmoid));
        float dn = float(X((dy[i] * activated) * w[d]));
        dx[i] = X(r * (dn - float(x[i]) * correction));
    }
}

kernel void norm_gate_weight(device const float* dw_rows, device float* dw,
                             constant uint& rows,
                             uint channel [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    float total = 0.0f;
    for (uint row = tid; row < rows; row += 256) total += dw_rows[row * D + channel];
    total = simd_sum(total);
    if (lane == 0) partial[group] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        float value = lane < 8 ? partial[lane] : 0.0f;
        float result = simd_sum(value);
        if (lane == 0) dw[channel] = result;
    }
}
'''.replace('DIMENSION', str(dimension)).replace('XTYPE', x_type).replace('GTYPE', g_type)
    # compile_shader exposes functions dynamically; the fixed source above
    # defines exactly these typed launch interfaces.
    return cast(_Library, torch.mps.compile_shader(source))


class _Context(Protocol):
    saved_tensors: tuple[Tensor, ...]

    def save_for_backward(self, *tensors: Tensor) -> None: ...
    def mark_non_differentiable(self, *tensors: Tensor) -> None: ...
    def set_materialize_grads(self, value: bool) -> None: ...


@torch.library.custom_op('autospire::gdn2_norm_gate_forward', mutates_args=())
def _metal_forward(output: Tensor, gate: Tensor, weight: Tensor, epsilon: float
                   ) -> tuple[Tensor, Tensor]:
    rows, dimension = output.numel() // output.shape[-1], output.shape[-1]
    result = output.new_empty(output.shape, dtype=torch.float32)
    rstd = output.new_empty((rows,), dtype=torch.float32)
    _library(dimension, output.dtype, gate.dtype).norm_gate_forward(
        output, gate, weight, result, rstd, rows, epsilon,
        threads=((rows + 3) // 4) * 128, group_size=128)
    return result, rstd


@_metal_forward.register_fake
def _forward_fake(output: Tensor, gate: Tensor, weight: Tensor, epsilon: float
                  ) -> tuple[Tensor, Tensor]:
    return (output.new_empty(output.shape, dtype=torch.float32),
            output.new_empty((output.numel() // output.shape[-1],), dtype=torch.float32))


@torch.library.custom_op('autospire::gdn2_norm_gate_backward', mutates_args=())
def _metal_backward(output: Tensor, gate: Tensor, weight: Tensor,
                    rstd: Tensor, gradient: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    rows, dimension = output.numel() // output.shape[-1], output.shape[-1]
    dx, dg, dw = torch.empty_like(output), torch.empty_like(gate), torch.empty_like(weight)
    dw_rows = output.new_empty(output.shape, dtype=torch.float32)
    library = _library(dimension, output.dtype, gate.dtype)
    library.norm_gate_backward(output, gate, weight, rstd, gradient.contiguous(), dx, dg, dw_rows,
                               rows, threads=((rows + 3) // 4) * 128, group_size=128)
    library.norm_gate_weight(dw_rows, dw, rows, threads=dimension * 256, group_size=256)
    return dx, dg, dw


@_metal_backward.register_fake
def _backward_fake(output: Tensor, gate: Tensor, weight: Tensor,
                   rstd: Tensor, gradient: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    return torch.empty_like(output), torch.empty_like(gate), torch.empty_like(weight)


def _setup_context(ctx: _Context, inputs: tuple[Tensor, Tensor, Tensor, float],
                   output: tuple[Tensor, Tensor]) -> None:
    value, gate, weight, _ = inputs
    ctx.save_for_backward(value, gate, weight, output[1])
    ctx.mark_non_differentiable(output[1])
    ctx.set_materialize_grads(False)


def _backward(ctx: _Context, gradient: Tensor | None,
              drstd: Tensor | None) -> tuple[Tensor | None, ...]:
    if gradient is None:
        return None, None, None, None
    output, gate, weight, rstd = ctx.saved_tensors
    gradients: tuple[Tensor, Tensor, Tensor] = _metal_backward(output, gate, weight, rstd, gradient)
    return (*gradients, None)


_metal_forward.register_autograd(_backward, setup_context=_setup_context)


def gdn2_output_norm_gate(output: Tensor, gate: Tensor, norm: nn.Module, epsilon: float) -> Tensor:
    """Fuse the existing head RMSNorm/gate contract; preserve torch fallbacks/hooks."""
    weight = norm.get_parameter('weight')
    supported = (
        output.device.type == 'mps' and output.numel() > 0
        and output.dtype in (torch.float32, torch.bfloat16)
        and gate.dtype in (torch.float32, torch.bfloat16)
        and weight.dtype == torch.float32 and output.shape == gate.shape
        and output.device == gate.device == weight.device
        and output.is_contiguous() and gate.is_contiguous() and weight.is_contiguous()
        and output.ndim > 0 and 0 < output.shape[-1] <= 1024
        and weight.shape == output.shape[-1:]
        and not (norm._forward_hooks or norm._forward_pre_hooks or norm._backward_hooks
                 or norm._backward_pre_hooks)
    )
    if supported:
        result: Tensor
        result, _ = _metal_forward(output, gate, weight, epsilon)
        return result
    normalized = norm(output)
    if not isinstance(normalized, Tensor):
        raise TypeError('GDN-2 RMSNorm must return a tensor')
    return normalized * F.silu(gate)

"""Projection-local GDN-2 preparation, with a fused Metal training boundary.

Projections and master parameters stay in the mixer. The kernel preserves the
SiLU output rounding before FP32 q/k normalization and the gradient rounding
before SiLU backward. Lengths are runtime arguments, avoiding per-length graphs.
Like the existing norm/gate operator, this uses PyTorch's Metal adapter directly;
it requires neither the optional TileLang package nor another tensor allocator.
"""

from functools import lru_cache
from typing import Protocol, cast

import torch
from torch import Tensor
from torch.nn import functional as F

_Prepared = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
_Inputs = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]


class _Kernel(Protocol):
    def __call__(self, *args: Tensor | int, threads: int, group_size: int) -> object: ...


class _Library(Protocol):
    prepare_forward: _Kernel
    prepare_backward: _Kernel
    prepare_parameters: _Kernel


@lru_cache(maxsize=32)
def _library(dk: int, dv: int, dtype: torch.dtype) -> _Library:
    source = r'''
#include <metal_stdlib>
using namespace metal;
using X = SCALAR;
constant uint DK = KEY_DIM;
constant uint DV = VALUE_DIM;
inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }
inline float softplus(float x) {
    // Match Torch's beta=1, threshold=20 branch, including large finite inputs.
    if (x > 20.0f) return x;
    float y = exp(x), u = 1.0f + y;
    // Metal has no log1p intrinsic. Correct the rounding in 1+y and retain
    // exp(x) when 1+y rounds to one, rather than turning small decay into zero.
    return u == 1.0f ? y : log(u) * (y / (u - 1.0f));
}
inline float silu_grad(float x, float dy) {
    float s = sigmoid(x);
    return dy * s * (1.0f + x * (1.0f - s));
}
kernel void prepare_forward(
    device const X* qi, device const X* ki, device const X* vi,
    device const X* fi, device const X* bi, device const X* wi,
    device const float* alog, device const float* dt,
    device X* q, device X* k, device X* v,
    device float* decay, device float* erase, device float* write,
    constant uint& rows, constant uint& heads,
    uint index [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint row = index / 32;
    if (row >= rows) return;
    float qq = 0.0f, kk = 0.0f;
    for (uint d = lane; d < DK; d += 32) {
        uint i = row * DK + d;
        float a = float(X(silu(float(qi[i]))));
        float b = float(X(silu(float(ki[i]))));
        qq += a * a; kk += b * b;
    }
    float qden = max(sqrt(simd_sum(qq)), 1e-6f);
    float kden = max(sqrt(simd_sum(kk)), 1e-6f);
    uint head = row % heads;
    float rate = -exp(alog[head]);
    for (uint d = lane; d < DK; d += 32) {
        uint i = row * DK + d;
        q[i] = X(float(X(silu(float(qi[i])))) / qden);
        k[i] = X(float(X(silu(float(ki[i])))) / kden);
        decay[i] = rate * softplus(float(fi[i]) + dt[head * DK + d]);
        erase[i] = sigmoid(float(bi[i]));
    }
    for (uint d = lane; d < DV; d += 32) {
        uint i = row * DV + d;
        v[i] = X(silu(float(vi[i])));
        write[i] = sigmoid(float(wi[i]));
    }
}
kernel void prepare_backward(
    device const X* qi, device const X* ki, device const X* vi,
    device const X* fi, device const X* bi, device const X* wi,
    device const float* alog, device const float* dt,
    device const X* gq, device const X* gk, device const X* gv,
    device const float* gd, device const float* ge, device const float* gw,
    device X* dqi, device X* dki, device X* dvi,
    device X* dfi, device X* dbi, device X* dwi,
    device float* param_rows, constant uint& rows, constant uint& heads,
    uint index [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint row = index / 32;
    if (row >= rows) return;
    float qq = 0.0f, kk = 0.0f, qdot = 0.0f, kdot = 0.0f;
    for (uint d = lane; d < DK; d += 32) {
        uint i = row * DK + d;
        float a = float(X(silu(float(qi[i]))));
        float b = float(X(silu(float(ki[i]))));
        qq += a * a; kk += b * b;
        qdot += float(gq[i]) * a; kdot += float(gk[i]) * b;
    }
    float qnorm = sqrt(simd_sum(qq)), knorm = sqrt(simd_sum(kk));
    float qden = max(qnorm, 1e-6f), kden = max(knorm, 1e-6f);
    float qc = qnorm >= 1e-6f ? simd_sum(qdot) / (qden * qden * qnorm) : 0.0f;
    float kc = knorm >= 1e-6f ? simd_sum(kdot) / (kden * kden * knorm) : 0.0f;
    uint head = row % heads;
    float rate = -exp(alog[head]);
    for (uint d = lane; d < DK; d += 32) {
        uint i = row * DK + d;
        float a = float(X(silu(float(qi[i]))));
        float b = float(X(silu(float(ki[i]))));
        // Cast backward of SiLU's rounded output precedes SiluBackward.
        dqi[i] = X(silu_grad(float(qi[i]), float(X(float(gq[i]) / qden - a * qc))));
        dki[i] = X(silu_grad(float(ki[i]), float(X(float(gk[i]) / kden - b * kc))));
        float step = float(fi[i]) + dt[head * DK + d];
        float df = (gd[i] * rate) * (step > 20.0f ? 1.0f : sigmoid(step));
        dfi[i] = X(df);
        float e = sigmoid(float(bi[i]));
        dbi[i] = X((ge[i] * (1.0f - e)) * e);
        param_rows[i * 2] = df;
        // MulBackward first multiplies by softplus, then Neg/ExpBackward.
        param_rows[i * 2 + 1] = (gd[i] * softplus(step)) * rate;
    }
    for (uint d = lane; d < DV; d += 32) {
        uint i = row * DV + d;
        dvi[i] = X(silu_grad(float(vi[i]), float(gv[i])));
        float w = sigmoid(float(wi[i]));
        dwi[i] = X((gw[i] * (1.0f - w)) * w);
    }
}
kernel void prepare_parameters(
    device const float* values, device float* ddt, device float* da,
    constant uint& rows, constant uint& heads,
    uint channel [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    bool is_a = channel >= heads * DK;
    uint head = is_a ? channel - heads * DK : channel / DK;
    uint d = channel % DK;
    float total = 0.0f;
    uint width = is_a ? DK : 1;
    uint count = (rows / heads) * width;
    for (uint j = tid; j < count; j += 256) {
        uint token = j / width;
        uint key = is_a ? j % DK : d;
        uint row = token * heads + head;
        total += values[(row * DK + key) * 2 + uint(is_a)];
    }
    total = simd_sum(total);
    if (lane == 0) partial[group] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        float result = simd_sum(lane < 8 ? partial[lane] : 0.0f);
        if (lane == 0) {
            if (is_a) da[head] = result; else ddt[channel] = result;
        }
    }
}
'''.replace('SCALAR', 'bfloat' if dtype == torch.bfloat16 else 'float')
    source = source.replace('KEY_DIM', str(dk)).replace('VALUE_DIM', str(dv))
    # The fixed source defines precisely the three launch interfaces above.
    return cast(_Library, torch.mps.compile_shader(source))


def _allocate(inputs: _Inputs) -> _Prepared:
    q, k, v, f, b, w, _, _ = inputs
    return (torch.empty_like(q), torch.empty_like(k), torch.empty_like(v),
            f.new_empty(f.shape, dtype=torch.float32),
            b.new_empty(b.shape, dtype=torch.float32),
            w.new_empty(w.shape, dtype=torch.float32))


@torch.library.custom_op('autospire::gdn2_prepare_forward', mutates_args=())
def _forward(q: Tensor, k: Tensor, v: Tensor, f: Tensor, b: Tensor, w: Tensor,
             a: Tensor, dt: Tensor) -> _Prepared:
    outputs = _allocate((q, k, v, f, b, w, a, dt))
    rows, heads = q.numel() // q.shape[-1], q.shape[-2]
    _library(q.shape[-1], v.shape[-1], q.dtype).prepare_forward(
        q, k, v, f, b, w, a, dt, *outputs, rows, heads,
        threads=((rows + 3) // 4) * 128, group_size=128)
    return outputs


@_forward.register_fake
def _forward_fake(q: Tensor, k: Tensor, v: Tensor, f: Tensor, b: Tensor, w: Tensor,
                  a: Tensor, dt: Tensor) -> _Prepared:
    return _allocate((q, k, v, f, b, w, a, dt))


@torch.library.custom_op('autospire::gdn2_prepare_backward', mutates_args=())
def _backward_kernel(q: Tensor, k: Tensor, v: Tensor, f: Tensor, b: Tensor, w: Tensor,
                     a: Tensor, dt: Tensor, gq: Tensor, gk: Tensor, gv: Tensor,
                     gd: Tensor, ge: Tensor, gw: Tensor) -> _Inputs:
    inputs = q, k, v, f, b, w, a, dt
    gradients = tuple(torch.empty_like(value) for value in inputs)
    dq, dk, dv, df, db, dw, da, ddt = gradients
    rows, heads = q.numel() // q.shape[-1], q.shape[-2]
    workspace = q.new_empty((rows, q.shape[-1], 2), dtype=torch.float32)
    library = _library(q.shape[-1], v.shape[-1], q.dtype)
    library.prepare_backward(
        *inputs, gq.contiguous(), gk.contiguous(), gv.contiguous(),
        gd.contiguous(), ge.contiguous(), gw.contiguous(), dq, dk, dv, df, db, dw,
        workspace, rows, heads, threads=((rows + 3) // 4) * 128, group_size=128)
    library.prepare_parameters(workspace, ddt, da, rows, heads,
                               threads=(dt.numel() + a.numel()) * 256, group_size=256)
    return dq, dk, dv, df, db, dw, da, ddt


@_backward_kernel.register_fake
def _backward_fake(q: Tensor, k: Tensor, v: Tensor, f: Tensor, b: Tensor, w: Tensor,
                   a: Tensor, dt: Tensor, gq: Tensor, gk: Tensor, gv: Tensor,
                   gd: Tensor, ge: Tensor, gw: Tensor) -> _Inputs:
    return (torch.empty_like(q), torch.empty_like(k), torch.empty_like(v), torch.empty_like(f),
            torch.empty_like(b), torch.empty_like(w), torch.empty_like(a), torch.empty_like(dt))


class _Context(Protocol):
    saved_tensors: tuple[Tensor, ...]

    def save_for_backward(self, *tensors: Tensor) -> None: ...


def _setup_context(ctx: _Context, inputs: _Inputs, output: _Prepared) -> None:
    ctx.save_for_backward(*inputs)


def _backward(ctx: _Context, gq: Tensor, gk: Tensor, gv: Tensor,
              gd: Tensor, ge: Tensor, gw: Tensor) -> _Inputs:
    q, k, v, f, b, w, a, dt = ctx.saved_tensors
    gradients: _Inputs = _backward_kernel(q, k, v, f, b, w, a, dt, gq, gk, gv, gd, ge, gw)
    return gradients


_forward.register_autograd(_backward, setup_context=_setup_context)


def gdn2_prepare(q: Tensor, k: Tensor, v: Tensor, f: Tensor, b: Tensor, w: Tensor,
                 a_log: Tensor, dt_bias: Tensor) -> _Prepared:
    """Prepare [batch, time, head, channel] projections without touching state.

Unsupported layouts/dtypes use the native differentiable expressions. Padding
and initial state remain solely the recurrent operator's responsibility.
"""
    inputs = q, k, v, f, b, w, a_log, dt_bias
    supported = (
        q.device.type == 'mps' and q.ndim == 4 and q.numel() > 0
        and q.dtype in (torch.float32, torch.bfloat16)
        and all(value.device == q.device and value.is_contiguous() for value in inputs)
        and all(value.dtype == q.dtype for value in (k, v, f, b, w))
        and a_log.dtype == dt_bias.dtype == torch.float32
        and q.shape == k.shape == f.shape == b.shape
        and q.shape[:-1] == v.shape[:-1] == w.shape[:-1]
        and v.shape == w.shape and 0 < q.shape[-1] <= 1024 and 0 < v.shape[-1] <= 1024
        and a_log.shape == q.shape[-2:-1] and dt_bias.shape == (q.shape[-2] * q.shape[-1],)
    )
    if supported:
        result: _Prepared = _forward(*inputs)
        return result
    qs, ks = F.silu(q), F.silu(k)
    decay = (-a_log.float()[None, None, :, None].exp()
             * F.softplus(f.float() + dt_bias.float().reshape(q.shape[-2:])))
    return (F.normalize(qs.float(), dim=-1, eps=1e-6).to(q.dtype),
            F.normalize(ks.float(), dim=-1, eps=1e-6).to(k.dtype), F.silu(v),
            decay, b.float().sigmoid(), w.float().sigmoid())

"""FP32 minGRU recurrence with fused Metal (MPS) shader and portable parallel prefix scan."""

from __future__ import annotations

import os
from functools import cache
from typing import Any

import torch

_METAL_SOURCE = r'''
#include <metal_stdlib>
using namespace metal;

struct ForwardStep {
    float a;
    float z;
    float p;
};

inline ForwardStep forward_step(float g, float c) {
    const float a = 1.0f / (1.0f + exp(g));
    const float z = 1.0f / (1.0f + exp(-g));
    const float p = c >= 0.0f ? c + 0.5f : 1.0f / (1.0f + exp(-c));
    return {a, z, p};
}

struct BackwardStep {
    float a;
    float z;
    float s;
    float p;
    float previous;
    bool positive;
};

inline BackwardStep backward_step(float g, float c, float previous) {
    const float a = 1.0f / (1.0f + exp(g));
    const float z = 1.0f / (1.0f + exp(-g));
    const float s = 1.0f / (1.0f + exp(-c));
    const bool positive = c >= 0.0f;
    return {a, z, s, positive ? c + 0.5f : s, previous, positive};
}

inline void pullback(BackwardStep step, thread float& adjoint,
                     device float& d_gate, device float& d_candidate) {
    d_gate = adjoint * step.z * step.a * (step.p - step.previous);
    d_candidate = adjoint * step.z * (step.positive ? 1.0f : step.s * (1.0f - step.s));
    adjoint *= step.a;
}

kernel void trace_affine_forward(
    device const float* gate [[buffer(0)]],
    device const float* candidate [[buffer(1)]],
    device const float* state [[buffer(2)]],
    device float* hidden [[buffer(3)]],
    constant uint& B [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    uint lane [[thread_position_in_grid]]) {
    if (lane >= B * D) return;
    const uint batch = lane / D, feature = lane % D;
    float h = state[lane];
    uint t = 0;
    for (; t + 1 < T; t += 2) {
        const uint i0 = (batch * T + t) * D + feature, i1 = i0 + D;
        const ForwardStep first = forward_step(gate[i0], candidate[i0]);
        const ForwardStep second = forward_step(gate[i1], candidate[i1]);
        h = first.z * first.p + first.a * h;
        hidden[i0] = h;
        h = second.z * second.p + second.a * h;
        hidden[i1] = h;
    }
    if (t < T) {
        const uint i = (batch * T + t) * D + feature;
        const ForwardStep step = forward_step(gate[i], candidate[i]);
        h = step.z * step.p + step.a * h;
        hidden[i] = h;
    }
}

kernel void trace_affine_backward(
    device const float* gate [[buffer(0)]],
    device const float* candidate [[buffer(1)]],
    device const float* state [[buffer(2)]],
    device const float* hidden [[buffer(3)]],
    device const float* dh [[buffer(4)]],
    device float* dg [[buffer(5)]],
    device float* dc [[buffer(6)]],
    device float* ds [[buffer(7)]],
    constant uint& B [[buffer(8)]],
    constant uint& T [[buffer(9)]],
    constant uint& D [[buffer(10)]],
    uint lane [[thread_position_in_grid]]) {
    if (lane >= B * D) return;
    const uint batch = lane / D, feature = lane % D;
    float adjoint = 0.0f;
    int t = int(T) - 1;
    for (; t > 0; t -= 2) {
        const uint i0 = (batch * T + uint(t)) * D + feature, i1 = i0 - D;
        const float dh0 = dh[i0], dh1 = dh[i1];
        const BackwardStep first = backward_step(gate[i0], candidate[i0], hidden[i1]);
        const float previous1 = t == 1 ? state[lane] : hidden[i1 - D];
        const BackwardStep second = backward_step(gate[i1], candidate[i1], previous1);
        adjoint += dh0;
        pullback(first, adjoint, dg[i0], dc[i0]);
        adjoint += dh1;
        pullback(second, adjoint, dg[i1], dc[i1]);
    }
    if (t == 0) {
        const uint i = (batch * T) * D + feature;
        adjoint += dh[i];
        const BackwardStep step = backward_step(gate[i], candidate[i], state[lane]);
        pullback(step, adjoint, dg[i], dc[i]);
    }
    ds[lane] = adjoint;
}
'''


@cache
def _metal_library() -> Any:
    return torch.mps.compile_shader(_METAL_SOURCE)


def _affine_prefix(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    span = 1
    length = a.shape[1]
    while span < length:
        right_a = a[:, span:]
        a = torch.cat([a[:, :span], right_a * a[:, :-span]], dim=1)
        b = torch.cat([b[:, :span], b[:, span:] + right_a * b[:, :-span]], dim=1)
        span *= 2
    return a, b


class _MPSAffineScan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, gate: torch.Tensor, candidate: torch.Tensor, state: torch.Tensor,
    ) -> torch.Tensor:
        g = gate.contiguous()
        c = candidate.contiguous()
        s = state.contiguous()
        batch, steps, width = g.shape
        hidden = torch.empty_like(g)
        threads = batch * width
        _metal_library().trace_affine_forward(
            g, c, s, hidden, batch, steps, width,
            threads=threads, group_size=min(128, threads),
        )
        ctx.save_for_backward(g, c, s, hidden)
        return hidden

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (grad_output,) = grad_outputs
        g, c, s, hidden = ctx.saved_tensors
        dh = grad_output.to(torch.float32).contiguous()
        batch, steps, width = g.shape
        dg = torch.empty_like(g)
        dc = torch.empty_like(c)
        ds = torch.empty_like(s)
        threads = batch * width
        _metal_library().trace_affine_backward(
            g, c, s, hidden, dh, dg, dc, ds, batch, steps, width,
            threads=threads, group_size=min(128, threads),
        )
        return dg, dc, ds


class _PortableAffineScan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, gate: torch.Tensor, candidate: torch.Tensor, state: torch.Tensor,
    ) -> torch.Tensor:
        positive = torch.where(candidate >= 0, candidate + 0.5, torch.sigmoid(candidate))
        a = torch.sigmoid(-gate)
        b = torch.sigmoid(gate) * positive
        pa, pb = _affine_prefix(a, b)
        hidden = pb + pa * state[:, None]
        ctx.save_for_backward(gate, candidate, state, hidden)
        return hidden

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (grad_output,) = grad_outputs
        gate, candidate, state, hidden = ctx.saved_tensors
        cotangent = grad_output.to(torch.float32)
        a = torch.sigmoid(-gate)
        z = torch.sigmoid(gate)
        s = torch.sigmoid(candidate)
        positive = torch.where(candidate >= 0, candidate + 0.5, s)
        next_carry = torch.cat([a[:, 1:], torch.zeros_like(a[:, :1])], dim=1)
        _, adjoint = _affine_prefix(next_carry.flip(1), cotangent.flip(1))
        adjoint = adjoint.flip(1)
        previous = torch.cat([state[:, None], hidden[:, :-1]], dim=1)
        dg = adjoint * z * a * (positive - previous)
        dc = adjoint * z * torch.where(candidate >= 0, 1.0, s * (1.0 - s))
        ds = adjoint[:, 0] * a[:, 0]
        return dg, dc, ds


def affine_scan(gate: torch.Tensor, candidate: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    """Return FP32 hidden ``[batch, time, width]`` from FP32 projected inputs."""
    if gate.ndim != 3 or any(size < 1 for size in gate.shape):
        raise ValueError("affine scan requires nonempty [batch, time, width] projections")
    if candidate.shape != gate.shape or state.shape != (gate.shape[0], gate.shape[2]):
        raise ValueError("affine scan candidate/state shapes must match projections")
    if any(value.dtype != torch.float32 for value in (gate, candidate, state)):
        raise ValueError("affine scan projections and state must be FP32")
    if gate.device.type == "mps":
        result = _MPSAffineScan.apply(gate, candidate, state)
    elif gate.device.type == "cuda" and os.environ.get("AUTOSPIRE_CUDA_TRITON_KERNELS", "1") != "0":
        from kernels._triton_cuda import triton_affine_scan
        return triton_affine_scan(gate, candidate, state)
    else:
        result = _PortableAffineScan.apply(gate, candidate, state)
    assert isinstance(result, torch.Tensor)
    return result

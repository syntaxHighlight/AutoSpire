"""FP32 minGRU recurrence with a fused first-order Metal VJP.

Each lane prepares gates for two steps before applying them in recurrent order.
Padding is an exact identity, and a valid reset cuts the carry and its adjoint.
The Metal path supports first-order reverse differentiation only. CUDA and CPU
execution use native positive affine composition with the same math.
"""

from collections.abc import Callable
from functools import cache
from typing import Protocol, cast

import mlx.core as mx

from .mlx_device import metal_active

_Inputs = tuple[mx.array, mx.array, mx.array, mx.array, mx.array]
_VJP = Callable[[_Inputs, mx.array, mx.array], _Inputs]


class _Kernel(Protocol):
    def __call__(self, *, inputs: list[mx.array], template: list[tuple[str, int]],
                 grid: tuple[int, int, int], threadgroup: tuple[int, int, int],
                 output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype],
                 stream: mx.Stream) -> list[mx.array]: ...


class _Function(Protocol):
    def __call__(self, gate: mx.array, candidate: mx.array, state: mx.array,
                 reset: mx.array, valid: mx.array) -> mx.array: ...
    def vjp(self, function: _VJP) -> _VJP: ...


_METAL_HEADER = r'''
#include <metal_stdlib>

struct ForwardStep {
    float a;
    float z;
    float p;
};

inline ForwardStep forward_step(float g, float c) {
    const float a = 1.0f / (1.0f + metal::exp(g));
    const float z = 1.0f / (1.0f + metal::exp(-g));
    const float p = c >= 0.0f ? c + 0.5f : 1.0f / (1.0f + metal::exp(-c));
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
    // Both sigmoid branches preserve gate gradients at saturation.
    const float a = 1.0f / (1.0f + metal::exp(g));
    const float z = 1.0f / (1.0f + metal::exp(-g));
    const float s = 1.0f / (1.0f + metal::exp(-c));
    const bool positive = c >= 0.0f;
    return {a, z, s, positive ? c + 0.5f : s, previous, positive};
}

inline void pullback(BackwardStep step, bool reset, thread float& adjoint,
                     device float& d_gate, device float& d_candidate) {
    d_gate = adjoint * step.z * step.a * (step.p - step.previous);
    d_candidate = adjoint * step.z * (step.positive ? 1.0f : step.s * (1.0f - step.s));
    adjoint *= reset ? 0.0f : step.a;
}
'''


_FORWARD_SOURCE = r'''
    const uint B = uint(gate_shape[0]);
    const uint T = uint(gate_shape[1]);
    const uint lane = thread_position_in_grid.x;
    if (lane >= B * D) return;
    const uint batch = lane / D, feature = lane % D;
    float h = state[lane];
    uint t = 0;
    for (; t + 1 < T; t += 2) {
        const uint m0 = batch * T + t, m1 = m0 + 1;
        const uint i0 = m0 * D + feature, i1 = i0 + D;
        const bool valid0 = valid[m0], valid1 = valid[m1];
        ForwardStep first{}, second{};
        // Coefficients for both steps are independent of the incoming carry.
        if (valid0) first = forward_step(gate[i0], candidate[i0]);
        if (valid1) second = forward_step(gate[i1], candidate[i1]);

        if (valid0) h = first.z * first.p + (reset[m0] ? 0.0f : first.a * h);
        hidden[i0] = h;
        if (valid1) h = second.z * second.p + (reset[m1] ? 0.0f : second.a * h);
        hidden[i1] = h;
    }
    if (t < T) {
        const uint mask = batch * T + t, i = mask * D + feature;
        if (valid[mask]) {
            const ForwardStep step = forward_step(gate[i], candidate[i]);
            h = step.z * step.p + (reset[mask] ? 0.0f : step.a * h);
        }
        hidden[i] = h;
    }
'''

_BACKWARD_SOURCE = r'''
    const uint B = uint(gate_shape[0]);
    const uint T = uint(gate_shape[1]);
    const uint lane = thread_position_in_grid.x;
    if (lane >= B * D) return;
    const uint batch = lane / D, feature = lane % D;
    float adjoint = 0.0f;
    int t = T - 1;
    for (; t > 0; t -= 2) {
        const uint m0 = batch * T + uint(t), m1 = m0 - 1;
        const uint i0 = m0 * D + feature, i1 = i0 - D;
        const float dh0 = dh[i0], dh1 = dh[i1];
        const bool valid0 = valid[m0], valid1 = valid[m1];
        const bool reset0 = reset[m0], reset1 = reset[m1];
        BackwardStep first{}, second{};
        if (valid0) {
            const float previous = reset0 ? 0.0f : hidden[i1];
            first = backward_step(gate[i0], candidate[i0], previous);
        }
        if (valid1) {
            const float previous = reset1 ? 0.0f : (t == 1 ? state[lane] : hidden[i1 - D]);
            second = backward_step(gate[i1], candidate[i1], previous);
        }

        // Apply each cotangent and reset in reverse time order.
        adjoint += dh0;
        if (valid0) pullback(first, reset0, adjoint, dg[i0], dc[i0]);
        else { dg[i0] = 0.0f; dc[i0] = 0.0f; }
        adjoint += dh1;
        if (valid1) pullback(second, reset1, adjoint, dg[i1], dc[i1]);
        else { dg[i1] = 0.0f; dc[i1] = 0.0f; }
    }
    if (t == 0) {
        const uint mask = batch * T, i = mask * D + feature;
        adjoint += dh[i];
        if (valid[mask]) {
            const bool cut = reset[mask];
            const float previous = cut ? 0.0f : state[lane];
            const BackwardStep step = backward_step(gate[i], candidate[i], previous);
            pullback(step, cut, adjoint, dg[i], dc[i]);
        } else {
            dg[i] = 0.0f;
            dc[i] = 0.0f;
        }
    }
    ds[lane] = adjoint;
'''


@cache
def _kernels() -> tuple[_Kernel, _Kernel]:
    # Lazy construction also permits import and native execution on CPU-only MLX.
    forward, backward = (cast(_Kernel, mx.fast.metal_kernel(
        name=name, input_names=['gate', 'candidate', 'state', 'reset', 'valid'] +
        (['hidden', 'dh'] if backward else []),
        output_names=['dg', 'dc', 'ds'] if backward else ['hidden'],
        source=_BACKWARD_SOURCE if backward else _FORWARD_SOURCE,
        header=_METAL_HEADER, ensure_row_contiguous=True)) for name, backward in (
            ('trace_affine_forward', False), ('trace_affine_backward', True)))
    return forward, backward


def _parameters(gate: mx.array) -> list[tuple[str, int]]:
    return [('D', gate.shape[2])]


def _forward(gate: mx.array, candidate: mx.array, state: mx.array,
             reset: mx.array, valid: mx.array) -> mx.array:
    forward, _ = _kernels()
    hidden, = forward(inputs=[gate, candidate, state, reset, valid],
        template=_parameters(gate), grid=(gate.shape[0] * gate.shape[2], 1, 1),
        threadgroup=(128, 1, 1), output_shapes=[gate.shape], output_dtypes=[mx.float32],
        stream=mx.default_stream(mx.gpu))
    return hidden


_fused = cast(_Function, mx.custom_function(_forward))


@_fused.vjp
def _backward(primals: _Inputs, cotangent: mx.array, hidden: mx.array) -> _Inputs:
    gate, candidate, state, reset, valid = primals
    _, backward = _kernels()
    dg, dc, ds = backward(inputs=[*primals, hidden, cotangent.astype(mx.float32)],
        template=_parameters(gate), grid=(gate.shape[0] * gate.shape[2], 1, 1),
        threadgroup=(128, 1, 1), output_shapes=[gate.shape, candidate.shape, state.shape],
        output_dtypes=[mx.float32] * 3, stream=mx.default_stream(mx.gpu))
    return dg, dc, ds, mx.zeros_like(reset), mx.zeros_like(valid)


def _native(gate: mx.array, candidate: mx.array, state: mx.array,
            reset: mx.array, valid: mx.array) -> mx.array:
    positive = mx.where(candidate >= 0, candidate + .5, mx.sigmoid(candidate))
    zero = mx.array(0., dtype=mx.float32)
    a = mx.where(valid[..., None], mx.exp(-mx.logaddexp(gate, zero)), 1.)
    a = mx.where((reset & valid)[..., None], 0., a)
    b = mx.where(valid[..., None], mx.exp(-mx.logaddexp(-gate, zero)) * positive, 0.)
    a, b = _affine_prefix(a, b)
    return b + a * state[:, None]


def _affine_prefix(a: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
    span = 1
    while span < a.shape[1]:
        right_a = a[:, span:]
        a, b = (mx.concatenate([a[:, :span], right_a * a[:, :-span]], axis=1),
                mx.concatenate([b[:, :span], b[:, span:] + right_a * b[:, :-span]], axis=1))
        span *= 2
    return a, b


_portable = cast(_Function, mx.custom_function(_native))


@_portable.vjp
def _native_backward(primals: _Inputs, cotangent: mx.array, hidden: mx.array) -> _Inputs:
    gate, candidate, state, reset, valid = primals
    zero = mx.array(0., dtype=mx.float32)
    a = mx.exp(-mx.logaddexp(gate, zero))
    z = mx.exp(-mx.logaddexp(-gate, zero))
    s = mx.sigmoid(candidate)
    positive = mx.where(candidate >= 0, candidate + .5, s)
    carry = mx.where(valid[..., None], mx.where(reset[..., None], 0., a), 1.)
    # Reverse affine composition sums all hidden-state cotangents, including
    # those on padding identities. A reset cuts only the preceding adjoint.
    next_carry = mx.concatenate([carry[:, 1:], mx.zeros_like(carry[:, :1])], axis=1)
    _, adjoint = _affine_prefix(next_carry[:, ::-1], cotangent[:, ::-1])
    adjoint = adjoint[:, ::-1]
    previous = mx.concatenate([state[:, None], hidden[:, :-1]], axis=1)
    previous = mx.where(reset[..., None], 0., previous)
    dg = mx.where(valid[..., None], adjoint * z * a * (positive - previous), 0.)
    dc = mx.where(valid[..., None], adjoint * z * mx.where(
        candidate >= 0, 1., s * (1. - s)), 0.)
    return dg, dc, adjoint[:, 0] * carry[:, 0], mx.zeros_like(reset), mx.zeros_like(valid)


def affine_scan(gate: mx.array, candidate: mx.array, state: mx.array,
                reset: mx.array, valid: mx.array) -> mx.array:
    """Return FP32 hidden ``[batch, time, width]`` from FP32 projected inputs.

    State is ``[batch, width]`` and masks are boolean ``[batch, time]``. Empty
    dimensions are rejected at this kernel boundary before dispatch. Inputs
    may be noncontiguous; Metal materializes row-contiguous inputs as needed.
    Native execution follows the active device/stream. Metal errors propagate.
    """
    if gate.ndim != 3 or any(size < 1 for size in gate.shape):
        raise ValueError('affine scan requires nonempty [batch, time, width] projections')
    if candidate.shape != gate.shape or state.shape != (gate.shape[0], gate.shape[2]):
        raise ValueError('affine scan candidate/state shapes must match projections')
    if reset.shape != gate.shape[:2] or valid.shape != gate.shape[:2]:
        raise ValueError('affine scan masks must match [batch, time]')
    if any(value.dtype != mx.float32 for value in (gate, candidate, state)):
        raise ValueError('affine scan projections and state must be FP32')
    if reset.dtype != mx.bool_ or valid.dtype != mx.bool_:
        raise ValueError('affine scan masks must be boolean')
    reset, valid = mx.stop_gradient(reset), mx.stop_gradient(valid)
    if metal_active():
        return _fused(gate, candidate, state, reset, valid)
    return _portable(gate, candidate, state, reset, valid)

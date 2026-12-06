"""BF16 packed Scene FFN operations with fused Metal kernels."""

from collections.abc import Callable
from functools import cache
from typing import Protocol, cast

import mlx.core as mx

from kernels._metal_resources import metal_source
from kernels.mlx_device import metal_active

RMS_NORM_BF16_MAX_WIDTH = 4096


class _Kernel(Protocol):
    def __call__(
        self, *, inputs: list[mx.array], template: list[tuple[str, int | mx.Dtype]],
        grid: tuple[int, int, int], threadgroup: tuple[int, int, int],
        output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype],
    ) -> list[mx.array]: ...


_ArrayPair = tuple[mx.array, mx.array]


class _SwiGLU(Protocol):
    def __call__(self, projected: mx.array) -> mx.array: ...
    def vjp(self, function: Callable[[mx.array, mx.array, mx.array], mx.array]) -> object: ...


class _RMSNorm(Protocol):
    def __call__(self, inputs: mx.array, weights: mx.array) -> mx.array: ...
    def vjp(self, function: Callable[[_ArrayPair, mx.array, mx.array], _ArrayPair]) -> object: ...


@cache
def _swiglu_kernels() -> tuple[_Kernel, _Kernel]:
    header = metal_source('SceneSwiGLU.h')
    forward = cast(_Kernel, mx.fast.metal_kernel(
        name='scene_swiglu_bf16_forward', input_names=['projected'], output_names=['out'],
        source=metal_source('SceneSwiGLUForward.metal'), header=header))
    backward = cast(_Kernel, mx.fast.metal_kernel(
        name='scene_swiglu_bf16_backward', input_names=['projected', 'dy'], output_names=['out'],
        source=metal_source('SceneSwiGLUBackward.metal'), header=header))
    return forward, backward


@cache
def _rms_norm_kernel() -> _Kernel:
    return cast(_Kernel, mx.fast.metal_kernel(
        name='scene_rms_norm_bf16', input_names=['x', 'weights', 'eps'], output_names=['out'],
        source=metal_source('SceneRMSNorm.metal')))


def swiglu_bf16(projected: mx.array) -> mx.array:
    """Apply SwiGLU to paired BF16 gate and up-projection rows."""
    if metal_active():
        return _metal_swiglu(projected)
    gate, up = mx.split(projected, 2, axis=-1)
    return (gate * mx.sigmoid(gate)) * up


def _swiglu_forward(projected: mx.array) -> mx.array:
    rows, packed_width = projected.shape
    width = packed_width // 2
    forward, _ = _swiglu_kernels()
    out, = forward(inputs=[projected], template=[('Width', width), ('Elem', mx.bfloat16)],
        grid=(rows * width, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, width)], output_dtypes=[mx.bfloat16])
    return out


_metal_swiglu = cast(_SwiGLU, mx.custom_function(_swiglu_forward))


@_metal_swiglu.vjp
def _swiglu_vjp(projected: mx.array, dy: mx.array, _output: mx.array) -> mx.array:
    width = projected.shape[1] // 2
    _, backward = _swiglu_kernels()
    out, = backward(inputs=[projected, dy], template=[('Width', width), ('Elem', mx.bfloat16)],
        grid=(dy.size, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[projected.shape], output_dtypes=[mx.bfloat16])
    return out


def rms_norm_bf16(inputs: mx.array, weights: mx.array, epsilon: float) -> mx.array:
    """Normalize FP32 [T,W] rows and cast to BF16 (1 <= W <= 4096)."""
    if metal_active():
        return _rms_norm(epsilon)(inputs, weights)
    return mx.fast.rms_norm(inputs, weights, epsilon).astype(mx.bfloat16)


@cache
def _rms_norm(epsilon: float) -> _RMSNorm:
    eps = mx.array(epsilon, dtype=mx.float32)

    def forward(x: mx.array, w: mx.array) -> mx.array:
        rows, width = x.shape
        groups = (width + 127) // 128
        threads = 32 * groups
        out, = _rms_norm_kernel()(inputs=[x, w, eps],
            template=[('Width', width), ('Groups', groups)],
            grid=(rows * threads, 1, 1), threadgroup=(threads, 1, 1),
            output_shapes=[x.shape], output_dtypes=[mx.bfloat16])
        return out

    norm = cast(_RMSNorm, mx.custom_function(forward))

    @norm.vjp
    def vjp(primals: _ArrayPair, dy: mx.array, _output: mx.array) -> _ArrayPair:
        def reference(x: mx.array, w: mx.array) -> mx.array:
            return mx.fast.rms_norm(x, w, epsilon)

        _, (dx, dw) = mx.vjp(reference, list(primals), [dy.astype(mx.float32)])
        return dx, dw

    return norm

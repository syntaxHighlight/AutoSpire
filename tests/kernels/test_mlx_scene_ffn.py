"""Compare the fused Scene FFN primitives with their MLX compositions."""

import mlx.core as mx
import pytest
from mlx import nn

from kernels.mlx_scene_ffn import rms_norm_bf16, swiglu_bf16

_DEVICES = (
    mx.cpu,
    pytest.param(mx.gpu, marks=pytest.mark.metal if mx.metal.is_available() else
                 pytest.mark.skipif(not mx.cuda.is_available(), reason="CUDA GPU required")),
)


def _assert_equal(actual: mx.array, expected: mx.array) -> None:
    assert actual.dtype == expected.dtype
    assert mx.array_equal(actual, expected).item()


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('width, strided', [(1, False), (35, True), (512, False)])
def test_swiglu_bf16_matches_mlx_forward_and_vjp(device: mx.DeviceType, width: int, strided: bool) -> None:
    def reference(x: mx.array) -> mx.array:
        gate, up = mx.split(x, 2, axis=-1)
        return nn.silu(gate) * up

    rows = 37
    step = 2 if strided else 1
    with mx.stream(device):
        projected = 3 * mx.random.normal((rows, 2 * width * step), key=mx.random.key(11))
        projected = projected.astype(mx.bfloat16)[:, ::step]
        dy = mx.random.normal((rows, width * step), key=mx.random.key(17)).astype(mx.bfloat16)[:, ::step]
        actual, actual_grad = mx.vjp(swiglu_bf16, [projected], [dy])
        expected, expected_grad = mx.vjp(reference, [projected], [dy])
        _assert_equal(actual[0], expected[0])
        _assert_equal(actual_grad[0], expected_grad[0])


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('width, strided', [(1, False), (127, True), (129, False),
                                             (192, False), (352, False), (512, False), (4096, False)])
def test_rms_norm_bf16_matches_mlx_forward_and_vjps(device: mx.DeviceType, width: int, strided: bool) -> None:
    epsilon = 1e-5

    def reference(x: mx.array, weights: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, weights, epsilon).astype(mx.bfloat16)

    def fused(x: mx.array, weights: mx.array) -> mx.array:
        return rms_norm_bf16(x, weights, epsilon)

    rows = 37
    step = 2 if strided else 1
    with mx.stream(device):
        x = mx.random.normal((rows, width * step), key=mx.random.key(23))[:, ::step]
        weights = mx.random.normal((width * step,), key=mx.random.key(31))[::step]
        dy = mx.random.normal((rows, width), key=mx.random.key(47)).astype(mx.bfloat16)
        actual, actual_grads = mx.vjp(fused, [x, weights], [dy])
        expected, expected_grads = mx.vjp(reference, [x, weights], [dy])
        for result, target in zip((*actual, *actual_grads), (*expected, *expected_grads), strict=True):
            _assert_equal(result, target)

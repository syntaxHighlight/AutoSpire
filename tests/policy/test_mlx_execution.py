"""Compiled regions read changing tensors and weights without new Python traces."""

from typing import cast

import mlx.core as mx
from mlx.nn.layers.base import Module

from policy.mlx_execution import configure_execution, execute


class Region(Module):
    def __init__(self) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        self.weight = mx.array(2.)

    def forward_arrays(self, value: mx.array, time: mx.array) -> mx.array:
        return value * self.weight + time


def test_dynamic_values_and_updated_weights_reuse_compiled_region() -> None:
    model = Region()
    runtime = configure_execution(model, 'modules', ['flow'])
    first = cast(mx.array, execute(model, 'flow', 'forward_arrays', mx.array([1., 2.]), mx.array(.1)))
    mx.eval(first)
    # Warm the captured-state callable before measuring new graph variants.
    mx.eval(execute(model, 'flow', 'forward_arrays', mx.array([1., 2.]), mx.array(.1)))
    initial_traces = sum(kernel.traces for kernel in runtime._kernels.values())
    model.weight = mx.array(3.)
    second = cast(mx.array, execute(model, 'flow', 'forward_arrays', mx.array([4., 5.]), mx.array(.9)))
    mx.eval(second)
    assert bool(mx.allclose(first, mx.array([2.1, 4.1])))
    assert bool(mx.allclose(second, mx.array([12.9, 15.9])))
    assert sum(kernel.traces for kernel in runtime._kernels.values()) == initial_traces
    assert '_compile_execution' not in model


def test_compile_policy_is_local_to_model() -> None:
    compiled, eager = Region(), Region()
    runtime = configure_execution(compiled, 'global')
    other = configure_execution(eager, 'off')
    mx.eval(execute(compiled, 'global', 'forward_arrays', mx.array([1.]), mx.array(0.)))
    mx.eval(execute(eager, 'global', 'forward_arrays', mx.array([1.]), mx.array(0.)))
    assert sum(kernel.traces for kernel in runtime._kernels.values()) == 1
    assert not other._kernels

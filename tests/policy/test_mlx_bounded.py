"""Fixed native-VJP regions preserve full recurrent and parameter adjoints."""

import json
from typing import cast

import mlx.core as mx
import numpy as np
import pytest
from mlx.nn.utils import value_and_grad
from mlx.utils import tree_flatten

from policy.mlx_bounded import Tape, Variable
from policy.mlx_execution import configure_execution
from policy.mlx_gdn import GDN_DIMENSION, GDN_HEADS, GDNTrace

States = tuple[tuple[mx.array, mx.array], ...]


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_fixed_chunks_reuse_transformed_graph_and_all_four_loop_boundary_gradients(
    dtype: mx.Dtype,
) -> None:
    from policy.mlx_precision import configure_compute_layers

    mx.random.seed(827)
    trace = GDNTrace(8, loops=4)
    configure_compute_layers(trace, dtype)
    execution = configure_execution(trace, 'modules', ('trace',))
    initial: States = tuple((
        mx.full((1, GDN_HEADS, GDN_DIMENSION, GDN_DIMENSION), .0001),
        mx.full((1, 3, 8), .03, dtype=dtype)) for _ in range(4))
    chunk_size = 4
    traces = None
    for length in (7, 11, 13, 7):
        events = (.1 * mx.sin(mx.arange(length * 8).reshape(1, length, 8) * .013)).astype(dtype)
        reset = mx.array([[index == 5 for index in range(length)]])
        valid = mx.ones((1, length), dtype=mx.bool_)

        def readout(output: mx.array, final: States) -> mx.array:
            weights = mx.cos(mx.arange(output.size).reshape(output.shape) * .17)
            return ((output.astype(mx.float32) * weights).sum()
                    + .01 * sum(row[0].square().sum() for row in final)
                    + .03 * sum(row[1].astype(mx.float32).square().sum() for row in final))

        def objective(values: mx.array, states: States) -> mx.array:
            rows = []
            final = states
            for begin in range(0, length, chunk_size):
                end = min(length, begin + chunk_size)
                part = mx.pad(values[:, begin:end], [(0, 0), (0, chunk_size - end + begin), (0, 0)])
                masks = [(0, 0), (0, chunk_size - end + begin)]
                output, final = trace.forward_arrays(part, final,
                    mx.pad(reset[:, begin:end], masks), mx.pad(valid[:, begin:end], masks))
                rows.append(output)
            output = mx.concatenate(rows, axis=1)
            return readout(output, final)

        expected, parameter_gradients = value_and_grad(trace, objective)(events, initial)
        input_gradients = mx.grad(objective, argnums=(0, 1))(events, initial)
        mx.eval(expected, parameter_gradients, input_gradients)
        tape = Tape(trace)
        source, states = Variable(events, True), Variable(initial, True)
        initial_variable = states
        outputs = []

        def split_events(values: mx.array) -> tuple[mx.array, ...]:
            return tuple(mx.pad(part, [(0, 0), (0, chunk_size - part.shape[1]), (0, 0)])
                for part in mx.split(values, list(range(chunk_size, length, chunk_size)), axis=1))

        chunks = tape.unpack(tape.call(split_events, source))
        for start, part in zip(range(0, length, chunk_size), chunks, strict=True):
            stop = min(length, start + chunk_size)
            chunk_reset = mx.pad(reset[:, start:stop], [(0, 0), (0, chunk_size - stop + start)])
            chunk_valid = mx.pad(valid[:, start:stop], [(0, 0), (0, chunk_size - stop + start)])
            output = tape.call(trace.forward_arrays, part, states, chunk_reset, chunk_valid,
                               module=trace, scope='trace', name='bounded_test_chunk')
            row, states = tape.unpack(output)
            outputs.append(row)

        def loss_arrays(*values: object) -> mx.array:
            rows = cast(tuple[mx.array, ...], values[:-1])
            final = cast(States, values[-1])
            return readout(mx.concatenate(list(rows), axis=1), final)

        loss = tape.call(loss_arrays, *outputs, states)
        gradients = tape.backward(loss)
        tolerance = .02 if dtype == mx.bfloat16 else 2e-4
        np.testing.assert_allclose(np.asarray(loss.value), np.asarray(expected), atol=2e-4, rtol=tolerance)
        for (name, actual), (_, reference) in zip(tree_flatten(gradients),
                                                tree_flatten(parameter_gradients), strict=True):
            np.testing.assert_allclose(np.asarray(actual), np.asarray(reference),
                                       atol=3e-3 if dtype == mx.bfloat16 else 2e-4,
                                       rtol=tolerance, err_msg=name)
        assert source.gradient is not None and initial_variable.gradient is not None
        expected_events, expected_states = input_gradients
        # BF16 adjoints round at explicit region boundaries; compare within a
        # few mantissa steps while FP32 retains the tighter numerical check.
        boundary_tolerance = .02 if dtype == mx.bfloat16 else tolerance
        np.testing.assert_allclose(np.asarray(source.gradient[0].astype(mx.float32)),
                                   np.asarray(expected_events.astype(mx.float32)),
                                   atol=2e-3 if dtype == mx.bfloat16 else 2e-4, rtol=boundary_tolerance)
        assert bool(mx.any(mx.abs(source.gradient[0][:, 0]) > 1e-6))
        boundary_metrics = []
        for actual, reference in zip(initial_variable.gradient,
                                     [array for row in expected_states for array in row], strict=True):
            actual, reference = actual.astype(mx.float32), reference.astype(mx.float32)
            magnitude = float(mx.linalg.norm(reference))
            error = float(mx.linalg.norm(actual - reference))
            boundary_metrics.append(dict(reference_l2=magnitude, error_l2=error,
                relative_l2=error / max(magnitude, 1e-12),
                max_abs=float(mx.max(mx.abs(actual - reference)))))
            assert magnitude > 1e-6
            assert error <= boundary_tolerance * magnitude + 1e-6
            np.testing.assert_allclose(np.asarray(actual.astype(mx.float32)),
                                       np.asarray(reference.astype(mx.float32)),
                                       atol=2e-3 if dtype == mx.bfloat16 else 2e-4, rtol=boundary_tolerance)
        current = {name: kernel.traces for (_, _, name), kernel in execution._kernels.items()}
        if traces is None:
            traces = current
        assert current == traces == {'bounded_test_chunk/forward': 1, 'bounded_test_chunk/vjp': 1}
        print(json.dumps(dict(dtype=str(dtype), length=length, boundaries=boundary_metrics,
                              traces=current)))


def test_structural_tuple_routes_merge_direct_children_and_repeated_aliases() -> None:
    trace = GDNTrace(8, loops=1)
    tape = Tape(trace)
    source = Variable(mx.arange(8, dtype=mx.float32), True)
    pair = tape.call(lambda value: (2 * value, 3 * value), source)
    first, second = tape.unpack(pair)
    assert tape.unpack(pair)[0] is first
    loss = tape.call(lambda pair, first, repeated, second: (
        pair[0].sum() + 2 * pair[1].sum() + first.sum() + repeated.sum() + second.sum()),
        pair, first, first, second)
    tape.backward(loss)
    assert source.gradient is not None
    np.testing.assert_array_equal(np.asarray(source.gradient[0]), np.full((8,), 15.))


def test_production_bc_gradients_and_compiled_regions_reuse_across_complete_lengths() -> None:
    from dataclasses import replace

    from policy.mlx_bounded import bc_gradient
    from policy.mlx_flow import training_noise
    from policy.mlx_model import MLXPolicy
    from tests.policy.test_mlx_policy import decision, model_for

    step = decision()
    base = model_for(step)
    model = MLXPolicy(base.vocabulary, replace(base.policy_config, trace_loops=4))
    model.set_graph_options(4, True)
    execution = configure_execution(model, 'global')
    initial_traces = None
    for length in (33, 65, 97, 33):
        rows = (step,) * length
        prepared = model.prepare_array_trajectory([rows])
        assert prepared.inputs[1].shape == (length,)
        assert prepared.inputs[3][0].shape == (2 * length - 1,)
        noises = tuple(training_noise(layout, item.action or (), mx.random.key(500 + index))
            for index, (layout, item) in enumerate(zip(prepared.layouts, rows, strict=True)))
        groups = tuple(group.inputs for group in model.prepare_array_flow(prepared, noises))
        arguments = (prepared.inputs, groups, mx.array(float(length)))
        expected, reference_gradients = value_and_grad(model, model.bc_objective_arrays)(*arguments)
        (actual, _), gradients = bc_gradient(model, prepared, groups, arguments[2])
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected[0]), atol=3e-5, rtol=3e-5)
        reference_leaves = dict(tree_flatten(reference_gradients))
        assert dict(tree_flatten(gradients)).keys() == reference_leaves.keys()
        for name, actual_gradient in tree_flatten(gradients):
            reference = reference_leaves[name]
            error = float(mx.linalg.norm(actual_gradient - reference))
            magnitude = float(mx.linalg.norm(reference))
            assert error <= .002 * magnitude + 2e-6, name
        traces = {name: kernel.traces for (_, _, name), kernel in execution._kernels.items()
                  if name.startswith('bounded_')}
        if initial_traces is None:
            initial_traces = traces
        assert traces == initial_traces
        assert traces['bounded_chunk/forward'] == traces['bounded_chunk/vjp'] == 1


def test_public_global_features_remain_differentiable_for_eager_callers() -> None:
    from tests.policy.test_mlx_policy import decision, model_for

    step = decision()
    model = model_for(step)

    def objective() -> mx.array:
        features = model.trajectory_features([(step, step, step)], chunk_size=2, recompute=True)
        return mx.sum(features.decisions[-1].state * mx.cos(mx.arange(64) * .1))

    _, expected = value_and_grad(model, objective)()
    configure_execution(model, 'global')
    _, actual = value_and_grad(model, objective)()
    for (name, gradient), (_, reference) in zip(tree_flatten(actual), tree_flatten(expected), strict=True):
        np.testing.assert_allclose(np.asarray(gradient), np.asarray(reference),
                                   atol=2e-5, rtol=5e-4, err_msg=name)

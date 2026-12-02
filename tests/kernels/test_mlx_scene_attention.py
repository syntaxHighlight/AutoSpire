"""Scene kernel checks with a per-scene FP32 reference."""

from itertools import accumulate, pairwise
from math import prod

import mlx.core as mx
import numpy as np
import pytest

from kernels.mlx_scene_attention import (
    compact_relation_bias,
    packed_scene_attention,
    packed_scene_readout_attention,
    scene_attention,
    tiled_attention,
)
from kernels.scene_layout import SceneEdge, build_scene_layout, pack_scene_layout

pytestmark = pytest.mark.metal


def _pattern(shape: tuple[int, ...], stride: int) -> mx.array:
    return ((((mx.arange(prod(shape)) * stride + 17) % 97 - 48) / 64)
            .reshape(shape).astype(mx.bfloat16))


def _assert_close(actual: mx.array, expected: mx.array, atol: float) -> None:
    np.testing.assert_allclose(np.asarray(actual.astype(mx.float32)),
                               np.asarray(expected.astype(mx.float32)),
                               rtol=0, atol=atol)


@pytest.mark.parametrize('width', range(8, 65, 8))
@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_packed_scene_without_bias_forward_and_vjp_with_dynamic_offsets(width: int, dtype: mx.Dtype) -> None:
    capacity, heads = 73, 2
    shape = (capacity, heads, width)
    traces = 0

    @mx.compile
    def compiled(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                 cotangent: mx.array) -> tuple[list[mx.array], list[mx.array]]:
        nonlocal traces
        traces += 1

        def attend(queries: mx.array, keys: mx.array, values: mx.array) -> mx.array:
            return packed_scene_attention(queries, keys, values, offsets)

        return mx.vjp(attend, [q, k, v], [cotangent])

    def reference(q: mx.array, k: mx.array, v: mx.array, offsets: tuple[int, ...]) -> mx.array:
        outputs: list[mx.array] = []
        for start, end in pairwise(offsets):
            if start == end:
                continue
            rows = slice(start, end)
            queries, keys, values = (item[rows].astype(mx.float32).transpose(1, 0, 2)
                                     for item in (q, k, v))
            scores = (queries @ keys.transpose(0, 2, 1)) / width ** 0.5
            result = (mx.softmax(scores, axis=-1, precise=True) @ values).transpose(1, 0, 2)
            outputs.append(result.astype(dtype))
        tail = mx.zeros((capacity - offsets[-1], heads, width), dtype=dtype)
        return mx.concatenate([*outputs, tail])

    q, k, v, cotangent = (_pattern(shape, step).astype(dtype) for step in (7, 41, 83, 23))
    tolerance = 2e-6 if dtype == mx.float32 else 0.004
    for offsets in ((0, 33, 33, 38, 38), (0, 0, 5, 40, 73), (0, 0, 0, 0, 0)):
        outputs, gradients = compiled(q, k, v, mx.array(offsets, dtype=mx.int32), cotangent)
        expected, expected_gradients = mx.vjp(
            lambda a, b, c: reference(a, b, c, offsets), [q, k, v], [cotangent])
        for actual, target in zip((*outputs, *gradients), (*expected, *expected_gradients), strict=True):
            assert actual.dtype == dtype
            _assert_close(actual, target, atol=tolerance)
            assert mx.all(actual[offsets[-1]:] == 0).item()
    assert traces == 1


@pytest.mark.parametrize('device', [mx.cpu, mx.gpu])
@pytest.mark.parametrize('dtype,width', [(mx.float32, 12), (mx.bfloat16, 32)])
@pytest.mark.parametrize('lengths,selections', [
    ((3, 9, 35), ((1,), (3,), (34,))),
    ((7, 7, 7), ((0, 6), (2,), (1, 3, 6))),
    ((7, 16, 35), ((0, 6), (15,), (1, 9, 31))),
])
def test_packed_scene_readout_matches_dense_rows_and_vjp(
    device: mx.DeviceType, dtype: mx.Dtype, width: int,
    lengths: tuple[int, ...], selections: tuple[tuple[int, ...], ...],
) -> None:
    with mx.stream(device):
        key_starts = tuple(accumulate(lengths, initial=0))
        query_starts = tuple(accumulate(map(len, selections), initial=0))
        selected = mx.array([start + row for start, rows in zip(key_starts[:-1], selections, strict=True)
                             for row in rows], dtype=mx.int32)
        shape = (key_starts[-1] + 5, 2, width)
        q, k, v = (_pattern(shape, step).astype(dtype) for step in (7, 41, 83))
        seed = _pattern((query_starts[-1], *shape[1:]), 23).astype(dtype)
        attend = packed_scene_readout_attention(key_starts, query_starts)

        def readout(queries: mx.array, keys: mx.array, values: mx.array) -> mx.array:
            return attend(queries[selected], keys, values)

        def reference(queries: mx.array, keys: mx.array, values: mx.array) -> mx.array:
            results = []
            for (start, stop), rows in zip(pairwise(key_starts), selections, strict=True):
                a, b, c = (x[start:stop].astype(mx.float32).transpose(1, 0, 2)
                           for x in (queries, keys, values))
                probabilities = mx.softmax((a @ b.transpose(0, 2, 1)) * width ** -0.5,
                                           axis=-1, precise=True)
                results.append((probabilities @ c).transpose(1, 0, 2)[mx.array(rows)])
            return mx.concatenate(results).astype(dtype)

        outputs, gradients = mx.vjp(readout, [q, k, v], [seed])
        expected, expected_gradients = mx.vjp(reference, [q, k, v], [seed])
        tolerance = 2e-6 if dtype == mx.float32 else 0.004
        for actual, target in zip((*outputs, *gradients), (*expected, *expected_gradients), strict=True):
            assert actual.dtype == dtype
            _assert_close(actual, target, atol=tolerance)
        assert all(mx.all(x[key_starts[-1]:] == 0).item() for x in gradients)


def test_packed_scene_forward_and_edge_vjp() -> None:
    lengths = (33, 0, 5)
    edges = (SceneEdge(0, 32, 1, 0), SceneEdge(0, 32, 1, 1), SceneEdge(2, 0, 4, 0))
    layout = build_scene_layout(lengths, edges)
    shape = (layout.token_count, 2, 64)
    weights = mx.array([[0.25, -0.4], [0.5, 0.15], [0.2, 0.2]], dtype=mx.float32)
    offsets, bias_offsets = mx.array(layout.offsets), mx.array(layout.bias_offsets)
    positions, segments, kinds = (mx.array(column) for column in
                                  (layout.edge_positions, layout.edge_segments, layout.edge_kinds))
    valid = mx.ones((len(edges),), dtype=mx.bool_)

    def packed(q: mx.array, k: mx.array, v: mx.array, relation_weights: mx.array) -> mx.array:
        values = relation_weights[kinds]
        bias = compact_relation_bias(values, positions, valid, pair_capacity=layout.pair_count,
                                     dtype=mx.float32)
        return scene_attention(q, k, v, offsets, bias, bias_offsets,
                               max_segment_length=layout.max_segment_length,
                               edges=(values, positions, segments, valid))

    def reference(q: mx.array, k: mx.array, v: mx.array, relation_weights: mx.array) -> mx.array:
        outputs: list[mx.array] = []
        start = 0
        for segment, length in enumerate(lengths):
            if length == 0:
                continue
            rows = slice(start, start + length)
            relations = [edge for edge in edges if edge.segment == segment]
            pairs = mx.array([edge.source * length + edge.target for edge in relations],
                             dtype=mx.int32)
            relation_kinds = mx.array([edge.kind for edge in relations], dtype=mx.int32)
            bias = mx.zeros((length * length, shape[1]), dtype=mx.float32)
            bias = bias.at[pairs].add(relation_weights[relation_kinds])
            scores = (q[rows].astype(mx.float32).transpose(1, 0, 2)
                      @ k[rows].astype(mx.float32).transpose(1, 2, 0)) / (shape[2] ** 0.5)
            probabilities = mx.softmax(
                scores + bias.reshape(length, length, shape[1]).transpose(2, 0, 1),
                axis=-1, precise=True)
            outputs.append((probabilities @ v[rows].astype(mx.float32).transpose(1, 0, 2))
                           .transpose(1, 0, 2))
            start += length
        return mx.concatenate(outputs).astype(mx.bfloat16)

    q, k, v = (_pattern(shape, stride) for stride in (7, 41, 83))
    inputs = [q, k, v, weights]
    output_seed = _pattern(shape, 23)
    output, gradients = mx.vjp(packed, inputs, [output_seed])
    expected, expected_gradients = mx.vjp(reference, inputs, [output_seed])
    assert output[0].dtype == mx.bfloat16
    _assert_close(output[0], expected[0], atol=0.002)
    for gradient, expected_gradient in zip(gradients[:3], expected_gradients[:3], strict=True):
        assert gradient.dtype == mx.bfloat16
        _assert_close(gradient, expected_gradient, atol=0.004)
    assert gradients[3].dtype == mx.float32
    _assert_close(gradients[3], expected_gradients[3], atol=0.0001)
    assert gradients[3][2].tolist() == [0.0, 0.0]
    # Changing the final scene must leave the first scene unchanged.
    changed = mx.concatenate([v[:33], (v[33:] * 2).astype(mx.bfloat16)])
    changed_output = packed(q, k, changed, weights)
    _assert_close(changed_output[:33], output[0][:33], atol=0)
    assert mx.max(mx.abs(changed_output[33:] - output[0][33:])).item() > 0.01


@pytest.mark.parametrize("row_dtype", [mx.uint16, mx.uint32])
def test_indexed_scene_bias_preserves_duplicate_edge_vjp_and_tail(row_dtype: mx.Dtype) -> None:
    layout = pack_scene_layout(((33, ((0, 0, 0), (0, 0, 1), (0, 0, 2))), (0, ()), (5, ((4, 3, 0),))))
    offsets, bias_offsets, positions, segments = map(mx.array, (
        layout.offsets, layout.bias_offsets, layout.edge_positions, layout.edge_segments,
    ))
    valid = mx.ones(positions.shape, dtype=mx.bool_)
    values = mx.array([[117, -377], [813, 215], [117, -377], [-63, 561]], dtype=mx.float32) / 4096
    ranks = mx.array([1, 1, 1, 2], dtype=mx.int32)
    pair_rows_host = np.zeros(layout.pair_count, dtype=np.uint32)
    pair_rows_host[layout.edge_positions[[0, 3]]] = (1, 2)
    pair_rows = mx.array(pair_rows_host, dtype=row_dtype)

    def apply(q: mx.array, k: mx.array, v: mx.array, edge_values: mx.array, *, indexed: bool) -> mx.array:
        rows = mx.zeros((3 if indexed else layout.pair_count, 2), dtype=mx.float32)
        bias = rows.at[ranks if indexed else positions].add(edge_values)
        return tiled_attention(q, k, v, offsets, bias, bias_offsets,
                               edges=(edge_values, positions, segments, valid),
                               pair_rows=pair_rows if indexed else None)

    shape = (layout.token_count + 4, 2, 32)
    q, k, v = (_pattern(shape, stride) for stride in (7, 41, 83))
    inputs, cotangent = [q, k, v, values], [_pattern(shape, 23)]
    baseline, baseline_grad = mx.vjp(lambda *args: apply(*args, indexed=False), inputs, cotangent)
    indexed, indexed_grad = mx.vjp(lambda *args: apply(*args, indexed=True), inputs, cotangent)
    for lhs, rhs in zip((*indexed, *indexed_grad), (*baseline, *baseline_grad), strict=True):
        assert mx.array_equal(lhs, rhs).item()
    assert mx.any(indexed_grad[-1][0] != 0).item()
    assert mx.all(indexed_grad[-1][:3] == indexed_grad[-1][0]).item()
    assert all(mx.all(item[layout.token_count:] == 0).item() for item in (*indexed, *indexed_grad[:3]))

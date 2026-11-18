"""Reproduce sparse bias output/gradient checks against same-quantized dense math.

Run: PYTHONPATH=src python tests/kernels/check_sparse_attention.py
Prints JSON Lines; redirect stdout to retain evidence. Uses Metal, no model update.
Pass --metadata-only for NumPy-only layout equivalence checks.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from kernels.sparse_layout import IntArray, SparseLayout, build_sparse_layout

if TYPE_CHECKING:
    import mlx.core as mx
    from kernels.mlx_sparse_attention import sparse_tiled_attention

type _Operation = Callable[[mx.array, mx.array, mx.array, mx.array], mx.array]
type _Result = tuple[mx.array, tuple[mx.array, mx.array, mx.array, mx.array]]
type _ValueGrad = Callable[[mx.array, mx.array, mx.array, mx.array], _Result]


@dataclass(frozen=True)
class Case:
    name: str
    lengths: tuple[int, ...]
    tail: int
    width: int
    no_edges: bool = False
    compiled: bool = False


CASES = (
    Case('direction_multiedge_empty_tail_d32', (0, 1, 7, 0, 65, 2), 5, 32),
    Case('direction_multiedge_d64_compiled', (33, 67), 3, 64, compiled=True),
    Case('empty_edges', (35, 0, 9), 7, 32, no_edges=True),
    Case('all_empty_tail', (0, 0), 7, 64, no_edges=True),
    Case('zero_capacity', (0, 0), 0, 32, no_edges=True),
    Case('no_segments_tail', (), 5, 32, no_edges=True),
)


def maximum_error(actual: mx.array, expected: mx.array) -> float:
    if actual.size == 0:
        return 0.0
    return float(mx.max(mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))))


def evaluate(operation: _Operation, values: tuple[mx.array, mx.array, mx.array, mx.array],
             cotangent: mx.array, *, compiled: bool) -> tuple[mx.array, _Result]:
    def objective(q: mx.array, k: mx.array, v: mx.array, bias: mx.array) -> mx.array:
        return mx.sum(operation(q, k, v, bias).astype(mx.float32) * cotangent)

    # argnums specifies the library's dynamically annotated gradient structure.
    vg = cast(_ValueGrad, mx.value_and_grad(objective, argnums=(0, 1, 2, 3)))
    if compiled:
        vg = cast(_ValueGrad, mx.compile(vg))
        operation = cast(_Operation, mx.compile(operation))
    return operation(*values), vg(*values)


def dense_oracle(layout: SparseLayout, capacity: int) -> _Operation:
    offsets = layout.offsets.tolist()
    lengths = np.diff(layout.offsets)
    dense_offsets = np.concatenate(([0], np.cumsum(lengths.astype(np.int64) ** 2))).tolist()
    positions = mx.array(layout.unique_pair_positions)

    def operation(q: mx.array, k: mx.array, v: mx.array, bias: mx.array) -> mx.array:
        heads = q.shape[1]
        dense = mx.zeros((dense_offsets[-1], heads), dtype=mx.float32)
        if positions.size:
            dense = dense.at[positions].add(bias[:positions.size].astype(mx.float32))
        chunks: list[mx.array] = []
        for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
            length = end - start
            if length == 0:
                continue
            a, b, c = (x[start:end].astype(mx.float32).transpose(1, 0, 2) for x in (q, k, v))
            scores = (a @ b.transpose(0, 2, 1)) * (q.shape[-1] ** -.5)
            scores = scores + dense[dense_offsets[i]:dense_offsets[i + 1]].reshape(
                length, length, heads).transpose(2, 0, 1)
            chunks.append((mx.softmax(scores, axis=-1) @ c).transpose(1, 0, 2))
        if offsets[-1] < capacity:
            chunks.append(mx.zeros((capacity - offsets[-1], *q.shape[1:]), dtype=mx.float32))
        if not chunks:
            return q * 0 + mx.sum(bias) * 0
        return (mx.concatenate(chunks).astype(q.dtype) + mx.sum(bias) * 0).astype(q.dtype)

    return operation


def check(case: Case, dtype: mx.Dtype) -> dict[str, object]:
    offsets = [0]
    edges: list[int] = []
    dense_start = 0
    for length in case.lengths:
        offsets.append(offsets[-1] + length)
        if length and not case.no_edges:
            # Asymmetric pairs, cross-tile directions, duplicates, and self edges.
            pairs = [(0, length - 1), (0, length - 1), (length - 1, 0),
                     (length // 2, 0), (0, 0)]
            edges.extend(dense_start + row * length + col for row, col in pairs)
        dense_start += length * length
    edges.append(-987)  # unused capacity can have arbitrary out-of-range indices
    valid = [True] * (len(edges) - 1) + [False]
    layout = build_sparse_layout(offsets, edges, valid)
    capacity = offsets[-1] + case.tail
    shape = (capacity, 3, case.width)
    values = tuple(mx.random.normal(shape).astype(dtype) for _ in range(3))
    # Additional capacity tests clearing all unused dbias rather than one sentinel.
    bias = mx.random.normal((layout.pair_capacity + 4, shape[1])).astype(dtype)
    cotangent = mx.random.normal(shape)
    off, tile_off, directory, slots = (
        mx.array(x) for x in (layout.offsets, layout.tile_offsets,
                             layout.tile_directory, layout.pair_slots))

    def sparse(q: mx.array, k: mx.array, v: mx.array, b: mx.array) -> mx.array:
        return sparse_tiled_attention(q, k, v, off, b, tile_off, directory, slots)

    oracle = dense_oracle(layout, capacity)
    inputs = (values[0], values[1], values[2], bias)
    actual = evaluate(sparse, inputs, cotangent, compiled=case.compiled)
    expected = evaluate(oracle, inputs, cotangent, compiled=case.compiled)
    mx.eval(actual, expected)
    names = ('output', 'loss', 'dq', 'dk', 'dv', 'dbias')
    errors = {name: maximum_error(a, b) for name, a, b in zip(
        names, (actual[0], actual[1][0], *actual[1][1]),
        (expected[0], expected[1][0], *expected[1][1]), strict=True)}
    tolerance = .016 if dtype == mx.bfloat16 else .0001
    assert all(np.isfinite(e) and e <= tolerance for e in errors.values()), errors
    live = layout.unique_pair_positions.size
    assert maximum_error(actual[1][1][3][live:], mx.zeros_like(bias[live:])) == 0
    for gradient in actual[1][1][:3]:
        assert maximum_error(gradient[offsets[-1]:], mx.zeros_like(gradient[offsets[-1]:])) == 0
    assert maximum_error(actual[0][offsets[-1]:], mx.zeros_like(actual[0][offsets[-1]:])) == 0

    # Check the production weight->FP32 multiedge scatter->Qdtype rounding route.
    kinds = mx.array([i % 7 for i in range(len(edges))], dtype=mx.int32)
    validity = mx.array(valid, dtype=mx.float32)
    route = mx.array(layout.edge_to_pair)
    weights = mx.random.normal((7, shape[1]))

    def weight_operation(attention: _Operation) -> Callable[[mx.array], mx.array]:
        def loss(weight: mx.array) -> mx.array:
            edge_bias = weight[kinds].astype(mx.float32) * validity[:, None]
            unique = mx.zeros((layout.pair_capacity, shape[1]), dtype=mx.float32)
            unique = unique.at[route].add(edge_bias).astype(dtype)
            return mx.sum(attention(values[0], values[1], values[2], unique).astype(mx.float32)
                          * cotangent)
        return loss

    sparse_wgrad = cast(Callable[[mx.array], mx.array], mx.grad(weight_operation(sparse)))
    dense_wgrad = cast(Callable[[mx.array], mx.array], mx.grad(weight_operation(oracle)))
    if case.compiled:
        sparse_wgrad = cast(Callable[[mx.array], mx.array], mx.compile(sparse_wgrad))
        dense_wgrad = cast(Callable[[mx.array], mx.array], mx.compile(dense_wgrad))
    errors['weights'] = maximum_error(sparse_wgrad(weights), dense_wgrad(weights))
    assert errors['weights'] <= tolerance, errors
    return {'case': case.name, 'dtype': str(dtype), 'lengths': case.lengths,
            'tail': case.tail, 'width': case.width, 'compiled': case.compiled,
            'unique_pairs': live, 'active_tiles': layout.pair_slots.shape[0],
            'directory_tiles': layout.tile_directory.size,
            'max_abs_errors': errors, 'tolerance': tolerance}


def check_dynamic_metadata() -> dict[str, object]:
    """One compiled graph must consume new same-shape directory/slot contents."""
    q, k, v = (mx.random.normal((65, 2, 32)) for _ in range(3))
    layouts = (build_sparse_layout([0, 65], [1]), build_sparse_layout([0, 65], [64 * 65]))
    operation = cast(Callable[..., mx.array], mx.compile(sparse_tiled_attention))
    errors = []
    for layout in layouts:
        metadata = tuple(mx.array(x) for x in (
            layout.offsets, layout.tile_offsets, layout.tile_directory, layout.pair_slots))
        bias = mx.array([[3., -2.], [0., 0.]])
        out = operation(q, k, v, metadata[0], bias, *metadata[1:])
        expected = dense_oracle(layout, 65)(q, k, v, bias)
        errors.append(maximum_error(out, expected))
    assert max(errors) < .00001, errors
    return {'case': 'compiled_dynamic_metadata', 'max_abs_errors': errors}


def loop_layout_reference(offsets: list[int], edges: list[int], valid: list[bool]
                          ) -> tuple[IntArray, IntArray, IntArray, IntArray, IntArray, IntArray]:
    """Retain the initial GPU-checked CPU loop to verify vectorization byte for byte."""
    off = np.asarray(offsets, dtype=np.int64)
    lengths = np.diff(off)
    dense = np.concatenate(([0], np.cumsum(lengths * lengths)))
    positions = np.asarray(edges, dtype=np.int64)
    validity = np.asarray(valid, dtype=np.bool_)
    unique, inverse = np.unique(positions[validity], return_inverse=True)
    route = np.full(positions.shape, unique.size, dtype=np.int32)
    route[validity] = inverse
    side = (lengths + 31) // 32
    at = np.concatenate(([0], np.cumsum(side * side)))
    directory = np.full(int(at[-1]), -1, dtype=np.int32)
    active: dict[int, int] = {}
    slots: list[IntArray] = []
    for pair, position in enumerate(unique):
        seg = int(np.searchsorted(dense, position, side='right') - 1)
        row, col = divmod(int(position - dense[seg]), int(lengths[seg]))
        tile = int(at[seg] + (row // 32) * side[seg] + col // 32)
        if tile not in active:
            active[tile] = len(slots)
            directory[tile] = len(slots)
            slots.append(np.full((32, 32), -1, dtype=np.int32))
        slots[active[tile]][row % 32, col % 32] = pair
    pair_slots = np.stack(slots) if slots else np.empty((0, 32, 32), dtype=np.int32)
    return (off.astype(np.int32), np.append(at, unique.size).astype(np.int32),
            directory, pair_slots, route, unique.astype(np.int32))


def metadata_checks() -> list[dict[str, object]]:
    """CPU-only NumPy work; --metadata-only skips every Metal evaluation."""
    def check(offsets: list[int], edges: list[int], valid: list[bool]) -> None:
        expected = loop_layout_reference(offsets, edges, valid)
        got = build_sparse_layout(offsets, edges, valid)
        actual = (got.offsets, got.tile_offsets, got.tile_directory, got.pair_slots,
                  got.edge_to_pair, got.unique_pair_positions)
        assert all(np.array_equal(a, b) for a, b in zip(actual, expected, strict=True))

    rng = np.random.default_rng(719)
    for _ in range(1000):
        lengths = rng.integers(0, 131, size=17)
        offsets = np.concatenate(([0], np.cumsum(lengths))).tolist()
        edges = rng.integers(0, np.sum(lengths * lengths), size=300).tolist() + [-987]
        check(offsets, edges, [True] * 300 + [False])
    for offsets in ([0], [0, 0], [0, 0, 0]):
        check(offsets, [-987], [False])
    return [{'case': 'metadata_random_byte_identical', 'layouts': 1003}]


def main() -> None:
    if '--metadata-only' in sys.argv:
        for result in metadata_checks():
            print(json.dumps(result), flush=True)
        return
    global mx, sparse_tiled_attention
    import mlx.core as mx
    from kernels.mlx_sparse_attention import sparse_tiled_attention

    mx.random.seed(719)
    for dtype in (mx.float32, mx.bfloat16):
        for case in CASES:
            print(json.dumps(check(case, dtype)), flush=True)
    print(json.dumps(check_dynamic_metadata()), flush=True)


if __name__ == '__main__':
    main()

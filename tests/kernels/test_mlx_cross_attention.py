"""Independent rectangular attention references, including differentiable projections."""
from collections.abc import Callable

import mlx.core as mx
import numpy as np
import pytest

from kernels.mlx_cross_attention import cross_attention, serial_cross_attention


def _dense(q: mx.array, k: mx.array, v: mx.array, lengths: tuple[int, ...]) -> mx.array:
    rows: list[mx.array] = []
    start = 0
    for scene, length in enumerate(lengths):
        if length:
            scores = q[scene].astype(mx.float32) @ k[start:start + length].transpose(1, 2, 0).astype(mx.float32)
            p = mx.softmax(scores * q.shape[-1] ** -.5, axis=-1)
            rows.append(p @ v[start:start + length].swapaxes(0, 1).astype(mx.float32))
        else:
            rows.append(q[scene].astype(mx.float32) * 0 + mx.sum(k.astype(mx.float32)) * 0
                        + mx.sum(v.astype(mx.float32)) * 0)
        start += length
    return mx.stack(rows).astype(q.dtype)


def _close(actual: mx.array, expected: mx.array, dtype: mx.Dtype) -> None:
    atol, rtol = (.015, .03) if dtype == mx.bfloat16 else (3e-6, 3e-5)
    np.testing.assert_allclose(np.asarray(actual.astype(mx.float32)),
                               np.asarray(expected.astype(mx.float32)), atol=atol, rtol=rtol)


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
@pytest.mark.parametrize('queries,width,lengths,tail', [
    (12, 32, (3, 129, 0, 0, 32), 9),
    (24, 32, (0, 65, 257), 5),
    (1, 8, (33, 31), 3),
    (16, 24, (0, 0, 0), 128),
    (35, 64, (65, 0, 37), 1),
    (12, 7, (5, 131), 0),
    (24, 32, (0, 0), 0),
    (1, 7, (1,), 1),
])
def test_read_matches_independent_dense_forward_and_qkv_gradients(
        dtype: mx.Dtype, queries: int, width: int, lengths: tuple[int, ...], tail: int) -> None:
    mx.random.seed(318)
    offsets = mx.array([0, *np.cumsum(lengths).tolist()], dtype=mx.int32)
    q = mx.random.normal((len(lengths), 2, queries, width)).astype(dtype)
    k = mx.random.normal((sum(lengths) + tail, 2, width)).astype(dtype)
    v = mx.random.normal(k.shape).astype(dtype)
    weight = mx.random.normal(q.shape)
    def reference(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        return _dense(q, k, v, lengths)
    actual = cross_attention(q, k, v, offsets)
    _close(actual, reference(q, k, v), dtype)
    def gradient(function: Callable[[mx.array, mx.array, mx.array], mx.array]
                 ) -> tuple[mx.array, mx.array, mx.array]:
        result: tuple[mx.array, mx.array, mx.array] = mx.grad(
            lambda q, k, v: (function(q, k, v).astype(mx.float32) * weight).sum(),
            argnums=(0, 1, 2))(q, k, v)
        return result
    grads = gradient(lambda q, k, v: cross_attention(q, k, v, offsets))
    expected = gradient(reference)
    for left, right in zip(grads, expected, strict=True):
        _close(left, right, dtype)
        assert bool(mx.all(mx.isfinite(left)))
    for scene, length in enumerate(lengths):
        if length == 0:
            np.testing.assert_array_equal(np.asarray(actual[scene].astype(mx.float32)), 0)
            np.testing.assert_array_equal(np.asarray(grads[0][scene].astype(mx.float32)), 0)
    for grad in grads[1:]:
        np.testing.assert_array_equal(np.asarray(grad[sum(lengths):].astype(mx.float32)), 0)
    # The serial baseline remains callable, with identical input/output contract.
    _close(serial_cross_attention(q, k, v, offsets), reference(q, k, v), dtype)


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_projection_gradients_and_compiled_repeated_calls(dtype: mx.Dtype) -> None:
    mx.random.seed(95)
    x = mx.random.normal((3, 12, 16))
    entities = mx.random.normal((151, 16))
    weights = [mx.random.normal((16, 32)) * .2 for _ in range(3)]
    lengths = (2, 149, 0)
    offsets = mx.array([0, 2, 151, 151], dtype=mx.int32)
    loss_weight = mx.random.normal((3, 2, 12, 16))
    def loss(wq: mx.array, wk: mx.array, wv: mx.array, *, dense: bool) -> mx.array:
        q = (x @ wq).astype(dtype).reshape(3, 12, 2, 16).swapaxes(1, 2)
        k = (entities @ wk).astype(dtype).reshape(151, 2, 16)
        v = (entities @ wv).astype(dtype).reshape(151, 2, 16)
        out = _dense(q, k, v, lengths) if dense else cross_attention(q, k, v, offsets)
        return (out.astype(mx.float32) * loss_weight).sum()
    actual = mx.grad(lambda a, b, c: loss(a, b, c, dense=False), argnums=(0, 1, 2))(*weights)
    expected = mx.grad(lambda a, b, c: loss(a, b, c, dense=True), argnums=(0, 1, 2))(*weights)
    for left, right in zip(actual, expected, strict=True):
        _close(left, right, dtype)
    q = mx.random.normal((3, 2, 12, 16)).astype(dtype)
    k = mx.random.normal((151, 2, 16)).astype(dtype)
    v = mx.random.normal(k.shape).astype(dtype)
    compiled = mx.compile(cross_attention)
    for shift in (0., .5):
        _close(compiled(q, k + shift, v + shift, offsets), _dense(q, k + shift, v + shift, lengths), dtype)


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_large_logits_are_finite_and_scene_isolation(dtype: mx.Dtype) -> None:
    mx.random.seed(713)
    q = (mx.random.normal((3, 2, 24, 32)) * 40).astype(dtype)
    k = (mx.random.normal((159, 2, 32)) * 40).astype(dtype)
    v = mx.random.normal(k.shape).astype(dtype)
    offsets = mx.array([0, 33, 159, 159], dtype=mx.int32)
    out = cross_attention(q, k, v, offsets)
    _close(out, _dense(q, k, v, (33, 126, 0)), dtype)
    gradients = mx.grad(lambda q, k, v: cross_attention(q, k, v, offsets).sum(), argnums=(0, 1, 2))(q, k, v)
    expected_gradients = mx.grad(lambda q, k, v: _dense(q, k, v, (33, 126, 0)).sum(),
                                 argnums=(0, 1, 2))(q, k, v)
    for grad, expected_grad in zip(gradients, expected_gradients, strict=True):
        assert bool(mx.all(mx.isfinite(grad)))
        _close(grad, expected_grad, dtype)
    changed = cross_attention(q, k.at[33:].add(100), v.at[33:].add(100), offsets)
    np.testing.assert_array_equal(np.asarray(out[0].astype(mx.float32)), np.asarray(changed[0].astype(mx.float32)))


@pytest.mark.parametrize('width', [0, 32])
def test_invalid_shape_fails_before_launch(width: int) -> None:
    with pytest.raises(ValueError, match='requires'):
        cross_attention(mx.zeros((1, 2, 12, width)), mx.zeros((3, 2, width)),
                        mx.zeros((3, 2, width)), mx.array([0., 3.]))


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
@pytest.mark.parametrize('summaries', [12, 24])
def test_native_writeback_qkv_and_projection_gradients(dtype: mx.Dtype, summaries: int) -> None:
    """Compare matrix-gather write-back with per-scene output and gradients."""
    mx.random.seed(915)
    lengths = (3, 0, 129, 1)
    total, heads, width = sum(lengths), 2, 16
    owners = mx.array([s for s, length in enumerate(lengths) for _ in range(length)], dtype=mx.int32)
    entities = mx.random.normal((total, width)).astype(dtype)
    summary = mx.random.normal((len(lengths), summaries, width)).astype(dtype)
    weight = mx.random.normal((total, width))
    parameters = [mx.random.uniform(-width ** -.5, width ** -.5, (width, width))
                  for _ in range(4)]

    def projected(x: mx.array, z: mx.array, wq: mx.array, wk: mx.array, wv: mx.array,
                  wo: mx.array, *, native: bool) -> mx.array:
        q = (x @ wq.astype(dtype).T).reshape(total, heads, 1, -1).swapaxes(0, 1)
        k = (z @ wk.astype(dtype).T).reshape(len(lengths), summaries, heads, -1).transpose(2, 0, 1, 3)
        v = (z @ wv.astype(dtype).T).reshape(len(lengths), summaries, heads, -1).transpose(2, 0, 1, 3)
        if native:
            indices = (mx.arange(heads)[:, None] * len(lengths) + owners).reshape(-1)
            scores = mx.gather_mm(q.reshape(heads * total, 1, -1),
                k.reshape(heads * len(lengths), summaries, -1).swapaxes(-1, -2),
                rhs_indices=indices, sorted_indices=True)
            p = mx.softmax(scores.astype(mx.float32) * (width // heads) ** -.5, axis=-1).astype(dtype)
            output = mx.gather_mm(p, v.reshape(heads * len(lengths), summaries, -1),
                                  rhs_indices=indices, sorted_indices=True)
            result = output.reshape(heads, total, -1).swapaxes(0, 1).reshape(total, width)
        else:
            parts: list[mx.array] = []
            start = 0
            for scene, length in enumerate(lengths):
                if length:
                    scores = q[:, start:start + length, 0] @ k[:, scene].swapaxes(-1, -2)
                    p = mx.softmax(scores.astype(mx.float32) * (width // heads) ** -.5, axis=-1).astype(dtype)
                    part = p @ v[:, scene]
                    parts.append(part.swapaxes(0, 1).reshape(length, width))
                start += length
            result = mx.concatenate(parts)
        return result @ wo.astype(dtype).T

    actual = projected(entities, summary, *parameters, native=True)
    expected = projected(entities, summary, *parameters, native=False)
    _close(actual, expected, dtype)
    def gradient(native: bool) -> list[mx.array]:
        _, grads = mx.vjp(lambda x, z, a, b, c, d: projected(x, z, a, b, c, d, native=native),
                          [entities, summary, *parameters], [weight.astype(dtype)])
        return grads
    for left, right in zip(gradient(True), gradient(False), strict=True):
        _close(left, right, dtype)


def test_repeated_multitile_backward_is_bitwise_deterministic() -> None:
    mx.random.seed(307)
    q = mx.random.normal((3, 2, 24, 32))
    k = mx.random.normal((169, 2, 32))
    v = mx.random.normal(k.shape)
    weight = mx.random.normal(q.shape)
    offsets = mx.array([0, 33, 162, 162], dtype=mx.int32)
    def gradients() -> list[mx.array]:
        _, result = mx.vjp(lambda q, k, v: cross_attention(q, k, v, offsets),
                           [q, k, v], [weight])
        mx.eval(result)
        return result
    expected = gradients()
    for _ in range(3):
        for actual, reference in zip(gradients(), expected, strict=True):
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(reference))


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_noncontiguous_qkv_and_empty_batch(dtype: mx.Dtype) -> None:
    mx.random.seed(317)
    q = mx.random.normal((3, 12, 2, 32)).astype(dtype).swapaxes(1, 2)
    k = mx.random.normal((2, 169, 32)).astype(dtype).swapaxes(0, 1)
    v = mx.random.normal((2, 169, 32)).astype(dtype).swapaxes(0, 1)
    offsets = mx.array([0, 3, 162, 162], dtype=mx.int32)
    weight = mx.random.normal(q.shape).astype(dtype)
    actual, grads = mx.vjp(lambda q, k, v: cross_attention(q, k, v, offsets),
                            [q, k, v], [weight])
    expected, expected_grads = mx.vjp(lambda q, k, v: _dense(q, k, v, (3, 159, 0)),
                                     [q, k, v], [weight])
    for left, right in zip([*actual, *grads], [*expected, *expected_grads], strict=True):
        _close(left, right, dtype)
    q = q[:0]
    actual, grads = mx.vjp(lambda q, k, v: cross_attention(q, k, v, mx.array([0], dtype=mx.int32)),
                            [q, k, v], [mx.zeros_like(q)])
    assert actual[0].shape == q.shape
    for grad in grads:
        np.testing.assert_array_equal(np.asarray(grad.astype(mx.float32)), 0)


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
@pytest.mark.parametrize('width,lengths', [(24, (3, 1, 0)), (40, (17, 2)), (72, (33, 65)),
                                        (24, (33, 65)), (40, (33, 65)), (8, (33, 65)),
                                        (16, (33, 65)), (32, (33, 65)), (48, (33, 65)),
                                        (56, (33, 65)), (64, (33, 65))])
def test_large_logits_all_dispatch_widths(dtype: mx.Dtype, width: int,
                                           lengths: tuple[int, ...]) -> None:
    mx.random.seed(713)
    q = (mx.random.normal((len(lengths), 2, 12, width)) * 40).astype(dtype)
    k = (mx.random.normal((sum(lengths), 2, width)) * 40).astype(dtype)
    v = mx.random.normal(k.shape).astype(dtype)
    offsets = mx.array([0, *np.cumsum(lengths).tolist()], dtype=mx.int32)
    actual, gradients = mx.vjp(lambda q, k, v: cross_attention(q, k, v, offsets),
                               [q, k, v], [mx.ones_like(q)])
    expected, expected_gradients = mx.vjp(lambda q, k, v: _dense(q, k, v, lengths),
                                         [q, k, v], [mx.ones_like(q)])
    for left, right in zip([*actual, *gradients], [*expected, *expected_gradients], strict=True):
        _close(left, right, dtype)


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
@pytest.mark.parametrize('width', [8, 16, 24, 32, 40, 48, 56, 64])
def test_all_matrix_head_widths(dtype: mx.Dtype, width: int) -> None:
    mx.random.seed(923)
    q = mx.random.normal((3, 2, 12, width)).astype(dtype)
    k = mx.random.normal((105, 2, width)).astype(dtype)
    v = mx.random.normal(k.shape).astype(dtype)
    weight = mx.random.normal(q.shape).astype(dtype)
    offsets = mx.array([0, 0, 33, 98], dtype=mx.int32)
    actual, grads = mx.vjp(lambda q, k, v: cross_attention(q, k, v, offsets),
                            [q, k, v], [weight])
    expected, expected_grads = mx.vjp(lambda q, k, v: _dense(q, k, v, (0, 33, 65)),
                                     [q, k, v], [weight])
    for left, right in zip([*actual, *grads], [*expected, *expected_grads], strict=True):
        _close(left, right, dtype)


def test_near_onehot_matrix_gradients_match_independent_fp64_formula() -> None:
    mx.random.seed(713)
    q = mx.random.normal((2, 2, 12, 24)) * 40
    k = mx.random.normal((98, 2, 24)) * 40
    v = mx.random.normal(k.shape)
    offsets = mx.array([0, 33, 98], dtype=mx.int32)
    output, gradients = mx.vjp(lambda q, k, v: cross_attention(q, k, v, offsets),
                               [q, k, v], [mx.ones_like(q)])
    qn, kn, vn = [np.asarray(x).astype(np.float64) for x in (q, k, v)]
    expected_out = np.zeros_like(qn)
    expected_dq = np.zeros_like(qn)
    expected_dk = np.zeros_like(kn)
    expected_dv = np.zeros_like(vn)
    scale = 24 ** -.5
    for scene, (start, end) in enumerate(((0, 33), (33, 98))):
        scores = (qn[scene] @ kn[start:end].transpose(1, 2, 0)) * scale
        probability = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probability /= probability.sum(axis=-1, keepdims=True)
        dp = np.ones_like(qn[scene]) @ vn[start:end].transpose(1, 2, 0)
        delta = (probability * dp).sum(axis=-1, keepdims=True)
        ds = probability * (dp - delta)
        expected_out[scene] = probability @ vn[start:end].swapaxes(0, 1)
        expected_dq[scene] = ds @ kn[start:end].swapaxes(0, 1) * scale
        expected_dk[start:end] = (ds.swapaxes(-1, -2) @ qn[scene] * scale).swapaxes(0, 1)
        expected_dv[start:end] = (probability.swapaxes(-1, -2) @ np.ones_like(qn[scene])).swapaxes(0, 1)
    for actual, expected in zip([output[0], *gradients],
            [expected_out, expected_dq, expected_dk, expected_dv], strict=True):
        np.testing.assert_allclose(np.asarray(actual), expected, atol=3e-6, rtol=3e-5)

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from autospire.mlx_model.history import HistoryEncoder, RecurrentPrefix


@pytest.fixture(params=["cpu", "metal"])
def mlx_device(request: pytest.FixtureRequest) -> mx.Device:
    if request.param == "metal" and not mx.metal.is_available():
        pytest.skip("Metal unavailable")
    return mx.Device(mx.cpu if request.param == "cpu" else mx.gpu)


def _equal(actual: mx.array, expected: mx.array, *, atol: float = 1e-5) -> None:
    np.testing.assert_allclose(
        np.asarray(actual.astype(mx.float32)), np.asarray(expected.astype(mx.float32)),
        atol=atol, rtol=1e-5,
    )


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_history_pooling_ignores_right_padding(dtype: mx.Dtype) -> None:
    mx.random.seed(23)
    model = HistoryEncoder(width=16, heads=4, layers=1, slots=3, input_width=7, feed_forward_width=11)
    first = mx.random.normal((2, 7), key=mx.random.key(23)).astype(dtype)
    second = mx.random.normal((5, 7), key=mx.random.key(25)).astype(dtype)
    padding = mx.random.normal((3, 7), key=mx.random.key(24)).astype(dtype) * 100
    records = mx.stack((mx.concatenate((first, padding)), second))
    pooled = model.encode_padded_steps(records, lengths=(2, 5))
    unpadded = mx.concatenate((model.encode_padded_steps(first[None]), model.encode_padded_steps(second[None])))
    _equal(pooled, unpadded, atol=0.01 if dtype == mx.bfloat16 else 1e-5)


def test_packed_history_discards_padded_readouts() -> None:
    model = HistoryEncoder(width=1, heads=1, layers=1, slots=1)
    layer = model.mingru.layers[0]
    layer.weight = mx.array([[0.0], [1.0]])
    layer.bias = mx.zeros((2,))
    model.readout.weight = mx.array([[3e38]])
    model.readout.bias = mx.array([3e38])
    short = mx.array([[-3.0]])
    long = mx.array([[-3.0], [-3.0]])
    padded_prefix = model.read_prefix_batch(mx.array([[[-3.0], [0.0]]]))
    assert mx.isinf(padded_prefix[0, 1]).item()

    packed_short, packed_long = model.read_packed((short, long))
    assert packed_short.shape == (2, 1, 1)
    assert packed_long.shape == (3, 1, 1)
    contraction = (packed_short[1:] * 1e-37).sum() + (packed_long[1:] * 1e-37).sum()
    expected = mx.stack([model.read(short), model.read(short), model.read(long)])
    _equal(contraction, (expected * 1e-37).sum())


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_mingru_packed_readouts_match_online_ragged_caches(mlx_device: mx.Device, dtype: mx.Dtype) -> None:
    with mx.stream(mlx_device):
        mx.random.seed(12)
        model = HistoryEncoder(width=16, heads=2, layers=2, slots=3, output_width=12)
        tokens = mx.random.normal((41, 16), key=mx.random.key(13)).astype(dtype)
        shorter = mx.random.normal((3, 16), key=mx.random.key(14)).astype(dtype)
        full, blank, small = model.read_packed([tokens, shorter[:0], shorter])
        assert (full.shape, blank.shape, small.shape) == ((42, 3, 12), (1, 3, 12), (4, 3, 12))
        assert mx.array_equal(blank, mx.zeros((1, 3, 12), dtype=dtype)).item()
        assert mx.array_equal(full[:1], blank).item()
        tolerance = 0.01 if dtype == mx.bfloat16 else 1e-5

        initial = model.extend_cache(None, [tokens[0]])
        second, first, different_length = model.extend_recurrent_caches([
            RecurrentPrefix(initial, list(tokens[1:3])),
            RecurrentPrefix(None, list(shorter[:2])),
            RecurrentPrefix(None, list(shorter)),
        ])
        assert (second.count, first.count, different_length.count) == (3, 2, 3)
        _equal(second.latest, full[3], atol=tolerance)
        _equal(first.latest, small[2], atol=tolerance)
        _equal(different_length.latest, small[3], atol=tolerance)
        cache = second
        for index in range(3, 11):
            cache = model.extend_cache(cache, [tokens[index]])
            _equal(cache.latest, full[index + 1], atol=tolerance)

        cache = model.extend_cache(cache, list(tokens[11:35]))
        assert cache.count == 35
        _equal(cache.latest, full[35], atol=tolerance)
        cache = model.extend_cache(cache, list(tokens[35:]))
        assert cache.count == len(tokens)
        _equal(cache.latest, full[-1], atol=tolerance)

        assert len(cache.recurrent) == 2
        assert all(state.shape == (1, 16) and state.dtype == mx.float32 for state in cache.recurrent)
        assert cache.latest.dtype == dtype
        assert cache.bytes == initial.bytes == model.cache_bytes(dtype) == 2 * 16 * 4 + 3 * 12 * dtype.size
        _equal(model.read(tokens), full[-1], atol=tolerance)
        _equal(model.read(shorter), small[-1], atol=tolerance)

        _, initial_states = model.mingru(tokens[:3][None])
        suffix, final_states = model.mingru(tokens[3:][None], initial_states)
        _equal(suffix[:, -1], cache.recurrent[-1].astype(dtype), atol=tolerance)
        for actual, online in zip(final_states, cache.recurrent, strict=True):
            _equal(actual, online, atol=tolerance)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_mingru_packed_vjp_matches_sequential_cached_readout(mlx_device: mx.Device, dtype: mx.Dtype) -> None:
    with mx.stream(mlx_device):
        mx.random.seed(19)
        model = HistoryEncoder(width=8, heads=2, layers=2, slots=2, output_width=12)
        parameters = {"mingru": model.mingru.parameters(), "readout": model.readout.parameters()}
        lengths = (7, 4)
        batch = mx.random.normal((len(lengths), max(lengths), 8), key=mx.random.key(20)).astype(dtype)
        probes = mx.random.normal((len(lengths), max(lengths), 2, 12), key=mx.random.key(21))

        def online(vectors: mx.array, bound: dict[str, object]) -> mx.array:
            model.update(bound)
            result = mx.array(0.0)
            for episode, length in enumerate(lengths):
                cache = None
                for index in range(length):
                    cache = model.extend_cache(cache, [vectors[episode, index]])
                    result += (cache.latest * probes[episode, index]).sum()
            return result

        def packed(vectors: mx.array, bound: dict[str, object]) -> mx.array:
            model.update(bound)
            histories = model.read_packed([vectors[i, :length] for i, length in enumerate(lengths)])
            return sum(
                ((history[1:] * probes[i, :length]).sum() for i, (history, length) in
                 enumerate(zip(histories, lengths, strict=True))),
                start=mx.array(0.0),
            )

        try:
            actual, (vector_grads, parameter_grads) = mx.value_and_grad(packed, argnums=(0, 1))(batch, parameters)
            reference, (expected_vectors, expected_parameters) = mx.value_and_grad(online, argnums=(0, 1))(
                batch, parameters,
            )
        finally:
            model.update(parameters)
        # Batched and stepwise BF16 readouts accumulate gradients in
        # different orders before reaching the FP32 parameter tree.
        tolerance = 0.04 if dtype == mx.bfloat16 else 1e-5
        _equal(actual, reference, atol=tolerance)
        _equal(vector_grads, expected_vectors, atol=tolerance)
        _equal(vector_grads[1, lengths[1]:], mx.zeros_like(vector_grads[1, lengths[1]:]), atol=0)
        expected = dict(tree_flatten(expected_parameters))
        gradients = dict(tree_flatten(parameter_grads))
        assert gradients.keys() == expected.keys() == {
            "mingru.layers.0.weight", "mingru.layers.0.bias",
            "mingru.layers.1.weight", "mingru.layers.1.bias", "readout.weight", "readout.bias",
        }
        for name, gradient in gradients.items():
            assert mx.any(gradient != 0).item()
            _equal(gradient, expected[name], atol=tolerance)

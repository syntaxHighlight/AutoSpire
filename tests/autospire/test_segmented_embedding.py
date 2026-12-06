import mlx.core as mx
import pytest

from autospire.mlx_model import recipe_embedding


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_portable_embedding_keeps_csr_rows_and_rounds_each_weight_gradient(
    dtype: mx.Dtype, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_kernel() -> None:
        raise AssertionError('embedding without Metal attempted to construct a Metal kernel')

    # Exercise the path without Metal on the active device, including CUDA.
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    monkeypatch.setattr(recipe_embedding, "_kernels", unexpected_kernel)
    embed = recipe_embedding.segmented_embedding(dtype)

    @mx.compile
    def forward_and_backward(
        weight: mx.array, indices: mx.array, offsets: mx.array, coefficients: mx.array, cotangent: mx.array,
    ) -> tuple[list[mx.array], list[mx.array]]:
        return mx.vjp(embed, [weight, indices, offsets, coefficients], [cotangent])

    delta = 1 / 512
    weight = mx.array([[1.0 + delta], [1.0], [8.0]], dtype=mx.float32)
    indices = mx.array([0, 0, 0, 1], dtype=mx.uint32)
    offsets = mx.array([0, 0, 2, 2, 4, 4], dtype=mx.uint32)
    coefficients = mx.array([1.0 + delta, -1.0, 0.25, -0.5], dtype=mx.float32)
    cotangent = mx.array([[5.0], [1.0], [-5.0], [1.0], [-5.0]], dtype=dtype)
    (rows,), (dweight, dindices, doffsets, dcoefficients) = forward_and_backward(
        weight, indices, offsets, coefficients, cotangent,
    )

    assert rows.dtype == dtype
    assert dweight.dtype == mx.float32
    if dtype == mx.bfloat16:
        assert rows.tolist() == [[0.0], [delta], [0.0], [-0.25], [0.0]]
        assert dweight.tolist() == [[0.25], [-0.5], [0.0]]
    else:
        assert rows.tolist() == [[0.0], [delta * (1.0 + delta)], [0.0], [-0.25 + delta / 4], [0.0]]
        assert dweight.tolist() == [[0.25 + delta], [-0.5], [0.0]]
    for fixed_column in (dindices, doffsets, dcoefficients):
        assert mx.all(fixed_column == 0).item()


def test_unweighted_and_empty_recipes_use_current_device_with_cached_callable() -> None:
    embed = recipe_embedding.segmented_embedding(mx.bfloat16)
    weight = mx.array([[3.0], [2.0]], dtype=mx.float32)
    indices = mx.array([1, 1], dtype=mx.uint32)
    offsets = mx.array([0, 2, 2], dtype=mx.uint32)
    assert embed(weight, indices, offsets, None).tolist() == [[4.0], [0.0]]

    with mx.stream(mx.cpu):
        assert embed(weight, indices, offsets, None).tolist() == [[4.0], [0.0]]
        empty = indices[:0]
        empty_offsets = mx.zeros_like(offsets)
        outputs, gradients = mx.vjp(
            lambda w: embed(w, empty, empty_offsets, None), [weight], [mx.ones((2, 1), dtype=mx.bfloat16)],
        )
        assert outputs[0].tolist() == [[0.0], [0.0]]
        assert gradients[0].tolist() == [[0.0], [0.0]]

from __future__ import annotations

from itertools import accumulate
from struct import pack

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn, optimizers

from autospire import public_decision_pb as wire
from autospire.mlx_model.recipe_embedding import (
    EntityRecipeEncoder,
    split_packed_rows,
)
from autospire.recipes import DecisionRecipes, RecipeRows
from kernels import mlx_segmented_embedding
from kernels.mlx_segmented_embedding import segmented_embedding

pytestmark = pytest.mark.metal


def _encode(encoder: EntityRecipeEncoder, rows: RecipeRows) -> mx.array:
    return encoder.encode_prepared(encoder.prepare_batch((rows,)))


def _wire_rows(
    offsets: tuple[int, ...], indices: tuple[int, ...] = (), coefficients: tuple[float, ...] | None = None,
    *, offsets_narrow: bool = False, indices_narrow: bool = False, positions: tuple[int, ...] | None = None,
) -> wire.RecipeRows:
    offset_data = pack(f"<{len(offsets)}{'H' if offsets_narrow else 'I'}", *offsets)
    index_data = pack(f"<{len(indices)}{'H' if indices_narrow else 'I'}", *indices)
    return wire.RecipeRows(
        row_count=len(offsets) - 1,
        offsets_u32=b"" if offsets_narrow else offset_data,
        indices_u32=b"" if indices_narrow else index_data,
        coefficients_f32=None if coefficients is None else pack(f"<{len(coefficients)}f", *coefficients),
        offsets_u16=offset_data if offsets_narrow else None,
        indices_u16=index_data if indices_narrow else None,
        coefficient_positions_u32=None if positions is None else pack(f"<{len(positions)}I", *positions),
    )


def _decode_reuse(frame: wire.DecisionRecipes, previous: DecisionRecipes | None = None) -> DecisionRecipes:
    return DecisionRecipes.from_wire(wire.DecisionRecipes.from_binary(frame.to_binary()), revision=frame.revision,
                                     table_size=8, previous=previous)


def _reuse_pair(*, packed: bool = False) -> tuple[DecisionRecipes, wire.DecisionRecipes]:
    base = _decode_reuse(wire.DecisionRecipes(
        revision="base", vocabulary_id="table",
        entities=_wire_rows((0, 1, 3, 3, 4, 5), (0, 1, 2, 3, 4),
                            (0.5, -1.0, 0.0, 2.0) if packed else (1.0, 0.5, -1.0, 0.0, 2.0),
                            offsets_narrow=packed, indices_narrow=packed, positions=(1, 2, 3, 4) if packed else None),
    ))
    patch = wire.DecisionRecipes(
        revision="patch", vocabulary_id="table", base_revision="base",
        entities=_wire_rows((0, 1, 2), (6, 7)), sections=[wire.RecipeSection(collection="rows", count=6)],
        reused_rows=[wire.RecipeReuse(after_start=1, before_start=1, row_count=2),
                     wire.RecipeReuse(after_start=4, before_start=3, row_count=2)],
    )
    return base, patch


def test_weighted_projection_uses_embedding_precision_and_trains_both_weights() -> None:
    encoder = EntityRecipeEncoder(2, 3, mx.bfloat16, embedding_width=2, embedding_precision="float32")
    encoder.embedding.weight = mx.array([[1.001953125, 1.0], [1.0, 1.0]])
    assert encoder.projection is not None
    encoder.projection.weight = mx.array([[1.0, 0.5], [-1.0, 2.0], [2.0, -1.0]])
    rows = RecipeRows(3, np.array([0, 2, 2, 4], dtype=np.uint32), np.array([0, 1, 0, 1], dtype=np.uint32),
                      np.array([1.0, -1.0, 2.0, -0.5], dtype=np.float32))

    values = _encode(encoder, rows)
    assert encoder.width == 3 and values.dtype == encoder.compute_dtype == mx.bfloat16
    assert encoder.embedding.weight.shape == (2, 2)
    assert values.tolist() == [[1 / 512, -1 / 512, 1 / 256], [0.0] * 3, [2.25, 1.5, 1.5078125]]

    def loss(model: EntityRecipeEncoder) -> mx.array:
        return _encode(model, rows)[0].astype(mx.float32).sum()

    _, gradients = nn.value_and_grad(encoder, loss)(encoder)
    assert gradients["embedding"]["weight"].tolist() == [[2.0, 1.5], [-2.0, -1.5]]
    assert gradients["projection"]["weight"].tolist() == [[1 / 512, 0.0]] * 3


def test_embedding_rms_normalizes_projected_rows_and_preserves_empty_rows() -> None:
    encoder = EntityRecipeEncoder(2, 4, mx.float32, embedding_width=2, embedding_precision="bfloat16",
                                  embedding_normalization="rmsnorm")
    encoder.embedding.weight = mx.array([[1.001953125, 2.0], [-1.0, 0.0]])
    assert encoder.projection is not None and encoder.normalization is not None
    encoder.projection.weight = mx.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    encoder.normalization.weight = mx.array([1.0, 0.5, 1.0, 1.0])
    rows = RecipeRows(2, np.array([0, 2, 2], dtype=np.uint32), np.array([0, 1], dtype=np.uint32),
                      np.array([2.0, -1.0], dtype=np.float32))
    all_empty = encoder.prepare_batch(())
    assert encoder.embedding_compute_dtype == mx.bfloat16
    assert encoder.encode_prepared(all_empty).shape == (0, 4)
    assert encoder.encode_prepared(all_empty).dtype == mx.float32

    values = _encode(encoder, rows)
    assert values.dtype == mx.float32
    expected = mx.array([3.0, 2.0, 0.0, 0.0]) / np.sqrt(6.25 + encoder.normalization.eps)
    assert values.tolist() == [expected.astype(mx.bfloat16).tolist(), [0.0] * 4]

    def loss(model: EntityRecipeEncoder) -> mx.array:
        return _encode(model, rows).sum()

    _, gradients = nn.value_and_grad(encoder, loss)(encoder)
    assert all(mx.any(gradients[name]["weight"] != 0).item() for name in ("embedding", "projection", "normalization"))


def test_explicit_embedding_defaults_preserve_weights_and_output() -> None:
    mx.random.seed(83)
    default = EntityRecipeEncoder(3, 4, "bfloat16")
    mx.random.seed(83)
    explicit = EntityRecipeEncoder(3, 4, "bfloat16", embedding_width=4, embedding_precision="bfloat16",
                                   embedding_normalization="none")
    rows = RecipeRows(1, np.array([0, 2], dtype=np.uint32), np.array([0, 2], dtype=np.uint32),
                      np.array([0.5, 1.5], dtype=np.float32))
    assert list(default.parameters()) == list(explicit.parameters()) == ["embedding"]
    assert mx.array_equal(default.embedding.weight, explicit.embedding.weight).item()
    assert mx.array_equal(_encode(default, rows), _encode(explicit, rows)).item()


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
@pytest.mark.parametrize("packed", [False, True])
def test_recipe_encoder_batches_reused_weighted_and_unit_rows(precision: str, packed: bool) -> None:
    base, patch = _reuse_pair(packed=packed)
    patched = _decode_reuse(patch, base)
    encoder = EntityRecipeEncoder(8, 3, precision)
    encoder.embedding.weight = mx.arange(24, dtype=mx.float32).reshape(8, 3) / 8
    batch = encoder.prepare_batch((patched.entities, base.entities))
    assert batch.row_counts == (6, 5)
    assert batch.offsets.tolist() == [0, 1, 3, 3, 4, 5, 6, 7, 9, 9, 10, 11]
    assert batch.coefficients is not None
    assert batch.coefficients.tolist() == [1.0, 0.5, -1.0, 1.0, 0.0, 2.0, 1.0, 0.5, -1.0, 0.0, 2.0]
    weight = encoder.embedding.weight
    both = weight[1] * 0.5 - weight[2]
    zero = mx.zeros(3)
    expected = mx.stack((weight[6], both, zero, weight[7], zero, 2 * weight[4],
                         weight[0], both, zero, zero, 2 * weight[4]))
    actual = encoder.encode_prepared(batch).astype(mx.float32)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test_recipe_encoder_handles_single_narrow_sparse_and_implicit_unit_slices() -> None:
    frame = _wire_rows((0, 2, 4), (0, 1, 2, 3), (0.0,), offsets_narrow=True, indices_narrow=True, positions=(1,))
    raw = RecipeRows.from_wire(frame, 4)
    encoder = EntityRecipeEncoder(4, 2)
    encoder.embedding.weight = mx.arange(8, dtype=mx.float32).reshape(4, 2)
    packed = encoder.prepare_batch((raw,))
    assert packed.indices is raw.indices and packed.indices.dtype == np.uint16
    assert packed.offsets is raw.offsets and packed.offsets.dtype == np.uint16
    assert packed.coefficients is not None and packed.coefficients.tolist() == [1.0, 0.0, 1.0, 1.0]
    assert encoder.encode_prepared(packed).tolist() == [[0.0, 1.0], [10.0, 12.0]]

    prior = _decode_reuse(wire.DecisionRecipes(revision="base", vocabulary_id="table", entities=frame))
    after = _decode_reuse(wire.DecisionRecipes(
        revision="patch", vocabulary_id="table", base_revision="base", entities=_wire_rows((0,)),
        sections=[wire.RecipeSection(collection="rows", count=1)],
        reused_rows=[wire.RecipeReuse(before_start=1, row_count=1)],
    ), prior)
    unit = encoder.prepare_batch((after.entities,))
    assert unit.coefficients is None
    assert unit.offsets.tolist() == [0, 2]
    assert encoder.encode_prepared(unit).tolist() == [[10.0, 12.0]]


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_recipe_encoder_matches_metal_values_gradients_and_update(precision: str) -> None:
    dtype = getattr(mx, precision)
    encoder = EntityRecipeEncoder(5, 3, precision)
    weights = mx.array([[0.1, 0.25, -0.4], [1.1, -0.2, 0.75], [-0.03, 0.4, 1.0],
                        [0.5, 0.1, -0.75], [1.75, 1.05, 0.6]])
    encoder.embedding.weight = weights
    weighted = RecipeRows.from_wire(_wire_rows((0, 3, 3, 4), (1, 4, 1, 0), (0.35, -1.125, 1.0, 0.0)), 5)
    empty = RecipeRows.from_wire(_wire_rows((0, 0)), 5)
    unit = RecipeRows.from_wire(_wire_rows((0, 2, 3), (4, 2, 2)), 5)
    prepared = encoder.prepare_batch((weighted, empty, unit))
    assert prepared.row_counts == (3, 1, 2)
    single = encoder.prepare_batch((empty, weighted))
    assert single.indices is weighted.indices
    assert single.coefficients is weighted.coefficients
    assert mx.default_device() == mx.gpu

    def reference(weight: mx.array) -> mx.array:
        def term(index: int, coefficient: float = 1.0) -> mx.array:
            return weight[index].astype(dtype).astype(mx.float32) * coefficient

        zero = mx.zeros(3, dtype=mx.float32)
        return mx.stack((term(1, 0.35) + term(4, -1.125) + term(1), zero, term(0, 0.0),
                         zero, term(4) + term(2), term(2))).astype(dtype)

    def assert_close(actual: mx.array, expected: mx.array) -> None:
        tolerance = 1e-6 if dtype == mx.float32 else 0.008
        np.testing.assert_allclose(np.asarray(actual.astype(mx.float32)), np.asarray(expected.astype(mx.float32)),
                                   atol=tolerance, rtol=tolerance)

    values = encoder.encode_prepared(prepared)
    assert values.dtype == dtype
    assert_close(values, reference(weights))
    assert_close(encoder.encode_prepared(encoder.prepare_batch((weighted,))), reference(weights)[:3])
    assert_close(encoder.encode_prepared(encoder.prepare_batch((unit,))), reference(weights)[4:])
    assert_close(values[[1, 2, 3]], mx.zeros((3, 3), dtype=dtype))
    probe = (mx.arange(18, dtype=mx.float32).reshape(6, 3) - 6) / 7

    def loss(model: EntityRecipeEncoder) -> mx.array:
        return (model.encode_prepared(prepared).astype(mx.float32) * probe).sum()

    _, gradients = nn.value_and_grad(encoder, loss)(encoder)
    expected_grad = mx.grad(lambda weight: (reference(weight).astype(mx.float32) * probe).sum())(weights)
    assert_close(gradients["embedding"]["weight"], expected_grad)
    optimizer = optimizers.SGD(learning_rate=0.125)
    optimizer.update(encoder, gradients)
    assert_close(encoder.embedding.weight, weights - 0.125 * expected_grad)
    assert_close(encoder.encode_prepared(prepared), reference(weights - 0.125 * expected_grad))


def test_all_empty_recipes_keep_batch_shape_and_zero_gradients() -> None:
    encoder = EntityRecipeEncoder(2, 3, mx.bfloat16)
    empty_rows = RecipeRows.from_wire(_wire_rows((0, 0, 0)), 2)
    batch = encoder.prepare_batch((empty_rows, empty_rows))
    assert encoder.encode_prepared(encoder.prepare_batch(())).shape == (0, 3)
    assert encoder.encode_prepared(batch).dtype == mx.bfloat16

    def loss(model: EntityRecipeEncoder) -> mx.array:
        return model.encode_prepared(batch).astype(mx.float32).sum()

    value, gradients = nn.value_and_grad(encoder, loss)(encoder)
    assert value.item() == 0.0
    np.testing.assert_array_equal(np.asarray(gradients["embedding"]["weight"]), np.zeros((2, 3)))
    np.testing.assert_array_equal(np.asarray(encoder.encode_prepared(batch).astype(mx.float32)), np.zeros((4, 3)))


def test_recipe_encoder_combines_retained_batches_and_preserves_empty_splits() -> None:
    encoder = EntityRecipeEncoder(4, 2)
    encoder.embedding.weight = mx.arange(8, dtype=mx.float32).reshape(4, 2)
    weighted = RecipeRows.from_wire(_wire_rows((0, 2), (2, 0), (2.0, -1.0), offsets_narrow=True), 4)
    unit = RecipeRows.from_wire(_wire_rows((0, 0, 1), (3,), indices_narrow=True), 4)
    empty = encoder.prepare_batch(())
    first = encoder.prepare_batch((weighted,))
    last = encoder.prepare_batch((unit,))

    assert encoder.encode_packed_batches((first,)).tolist() == [[8.0, 9.0]]
    batches = (empty, first, empty, last, empty)
    bounds = tuple(accumulate((batch.row_count for batch in batches), initial=0))
    results = split_packed_rows(encoder.encode_packed_batches(batches), bounds)
    assert [result.shape for result in results] == [(0, 2), (1, 2), (0, 2), (2, 2), (0, 2)]
    assert [result.tolist() for result in results] == [[], [[8.0, 9.0]], [], [[0.0, 0.0], [6.0, 7.0]], []]


def test_packed_row_split_routes_gradients_across_more_than_eight_scenes() -> None:
    lengths = (0, 1, 2, 1, 4, 1, 2, 1, 0, 2, 1, 0)
    bounds = tuple(accumulate(lengths, initial=0))
    values = mx.arange(bounds[-1], dtype=mx.float32)[:, None]

    def loss(rows: mx.array) -> mx.array:
        return sum((part.sum() * i for i, part in enumerate(split_packed_rows(rows, bounds))), mx.array(0.0))

    parts = split_packed_rows(values, bounds)
    assert [len(part) for part in parts] == list(lengths)
    assert mx.array_equal(mx.concatenate(parts), values).item()
    assert mx.grad(loss)(values).squeeze(-1).tolist() == [float(i) for i, length in enumerate(lengths) for _ in range(length)]


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_compiled_segmented_recipe_matches_weight_gradients_with_fixed_coefficients(precision: str) -> None:
    dtype = getattr(mx, precision)
    weights = mx.arange(-64, 68, dtype=mx.float32).reshape(4, 33) / 32
    indices = mx.array([1, 0, 1, 3, 0], dtype=mx.uint16)
    offsets = mx.array([0, 0, 3, 5], dtype=mx.uint32)
    coefficients = mx.array([0.25, 0.0, -0.75, 2.0, -1.0], dtype=mx.float32)
    probe = mx.arange(99, dtype=mx.float32).reshape(3, 33) / 64 - 0.25
    owners = mx.array([1, 1, 1, 2, 2])
    embed = segmented_embedding(dtype)

    def objective(weight: mx.array) -> mx.array:
        output = embed(weight, indices, offsets, coefficients)
        return mx.sum(output.astype(mx.float32) * probe)

    def reference(weight: mx.array) -> mx.array:
        gathered = weight[indices].astype(dtype).astype(mx.float32)
        output = mx.zeros((3, 33), dtype=mx.float32).at[owners].add(gathered * coefficients[:, None])
        return mx.sum(output.astype(dtype).astype(mx.float32) * probe)

    actual, gradient = mx.compile(mx.value_and_grad(objective))(weights)
    expected, expected_gradient = mx.value_and_grad(reference)(weights)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(gradient), np.asarray(expected_gradient), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_portable_embedding_keeps_csr_rows_and_rounds_each_weight_gradient(
    dtype: mx.Dtype, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_kernel() -> None:
        raise AssertionError("embedding without Metal attempted to construct a Metal kernel")

    # Exercise the path without Metal on the active device, including CUDA.
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    monkeypatch.setattr(mlx_segmented_embedding, "_kernels", unexpected_kernel)
    embed = segmented_embedding(dtype)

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
    embed = segmented_embedding(mx.bfloat16)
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

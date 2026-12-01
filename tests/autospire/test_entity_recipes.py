from __future__ import annotations

from struct import pack
from typing import TYPE_CHECKING

import numpy as np
import pytest

from autospire import public_decision_pb as wire
from autospire.recipes import (
    DecisionRecipes,
    RecipeError,
    RecipeRows,
    SegmentedRecipeRows,
)

if TYPE_CHECKING:
    import mlx.core as mx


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


def test_recipe_rows_borrow_read_only_wire_buffers() -> None:
    frame = _wire_rows((0, 3, 3, 4), (65536, 0, 65536, 3), (0.5, 1.0, -2.0, 0.0))
    wire_rows = wire.RecipeRows.from_binary(frame.to_binary())
    rows = RecipeRows.from_wire(wire_rows, 65537)

    assert rows.row_count == 3
    for decoded, buffer in ((rows.offsets, wire_rows.offsets_u32), (rows.indices, wire_rows.indices_u32),
                            (rows.coefficients, wire_rows.coefficients_f32)):
        assert decoded is not None
        assert decoded.base is buffer
        assert not decoded.flags.writeable
    assert rows.offsets.tolist() == [0, 3, 3, 4]
    assert rows.indices.tolist() == [65536, 0, 65536, 3]
    assert rows.coefficients is not None
    assert rows.coefficients.tolist() == [0.5, 1.0, -2.0, 0.0]

    wire_rows.indices_u32 = pack("<I", 9)
    assert rows.indices.tolist() == [65536, 0, 65536, 3]
    implicit = _wire_rows((0,))
    explicit = _wire_rows((0,), (), ())
    assert RecipeRows.from_wire(wire.RecipeRows.from_binary(implicit.to_binary()), 1).coefficients is None
    explicit_coefficients = RecipeRows.from_wire(wire.RecipeRows.from_binary(explicit.to_binary()), 1).coefficients
    assert explicit_coefficients is not None and explicit_coefficients.size == 0


@pytest.mark.parametrize(("offsets", "indices", "coefficients", "error"), [
    (b"\x00" * 12, b"", None, "offset length"),
    (b"\x00" * 16, b"\x00", None, "partial item"),
    (pack("<4I", 1, 1, 2, 2), pack("<2I", 0, 1), None, "offsets must span"),
    (pack("<4I", 0, 3, 1, 2), pack("<2I", 0, 1), None, "nondecreasing"),
    (pack("<4I", 0, 1, 2, 2), pack("<I", 0), None, "offsets must span"),
    (pack("<4I", 0, 1, 1, 1), pack("<I", 2), None, "outside the embedding table"),
    (pack("<4I", 0, 1, 1, 1), pack("<I", 0), b"", "coefficient length"),
    (pack("<4I", 0, 1, 1, 1), pack("<I", 0), pack("<f", float("nan")), "finite"),
    (pack("<4I", 0, 1, 1, 1), pack("<I", 0), pack("<f", float("inf")), "finite"),
])
def test_recipe_rows_reject_invalid_wire_columns(
    offsets: bytes, indices: bytes, coefficients: bytes | None, error: str,
) -> None:
    rows = wire.RecipeRows(row_count=3, offsets_u32=offsets, indices_u32=indices, coefficients_f32=coefficients)
    with pytest.raises(RecipeError, match=error):
        RecipeRows.from_wire(rows, 2)


@pytest.mark.parametrize(("offsets_narrow", "indices_narrow"), [(True, False), (False, True), (True, True)])
def test_packed_recipe_rows_borrow_independent_unsigned_widths_and_sparse_coefficients(
    offsets_narrow: bool, indices_narrow: bool,
) -> None:
    index = 65535 if indices_narrow else 65536
    original = _wire_rows((0, 1, 3), (index, 0, 1), (0.0, -1.5), offsets_narrow=offsets_narrow,
                          indices_narrow=indices_narrow, positions=(0, 2))
    message = wire.RecipeRows.from_binary(original.to_binary())
    rows = RecipeRows.from_wire(message, index + 1)

    assert rows.indices.dtype == (np.uint16 if indices_narrow else np.uint32)
    assert rows.offsets.dtype == (np.uint16 if offsets_narrow else np.uint32)
    assert rows.indices.tolist() == [index, 0, 1]
    assert rows.offsets.tolist() == [0, 1, 3]
    assert rows.coefficients is not None and rows.coefficients.tolist() == [0.0, -1.5]
    assert rows.coefficient_positions is not None and rows.coefficient_positions.tolist() == [0, 2]
    for column, source in (
        (rows.offsets, message.offsets_u16 if offsets_narrow else message.offsets_u32),
        (rows.indices, message.indices_u16 if indices_narrow else message.indices_u32),
        (rows.coefficients, message.coefficients_f32),
        (rows.coefficient_positions, message.coefficient_positions_u32),
    ):
        assert column.base is source and not column.flags.writeable


def test_packed_recipe_rows_reject_conflicting_columns_and_partial_items() -> None:
    row = _wire_rows((0, 1), (0,), offsets_narrow=True, indices_narrow=True)
    row.offsets_u32 = pack("<2I", 0, 1)
    with pytest.raises(RecipeError, match="both 16-bit and 32-bit"):
        RecipeRows.from_wire(row, 1)
    row.offsets_u32 = b""
    row.indices_u32 = pack("<I", 0)
    with pytest.raises(RecipeError, match="both 16-bit and 32-bit"):
        RecipeRows.from_wire(row, 1)
    row.indices_u32 = b""
    row.indices_u16 = b"\x00"
    with pytest.raises(RecipeError, match="indices have a partial item"):
        RecipeRows.from_wire(row, 1)
    row.offsets_u16 = b"\x00"
    with pytest.raises(RecipeError, match="offset length"):
        RecipeRows.from_wire(row, 1)


@pytest.mark.parametrize(("positions", "coefficients", "error"), [
    (b"\x00", (0.0,), "positions have a partial item"),
    (pack("<I", 1), None, "positions require coefficients"),
    (pack("<I", 1), (), "coefficient length"),
    (pack("<I", 3), (0.0,), "within the term count"),
    (pack("<2I", 1, 1), (0.0, -2.0), "strictly increasing"),
    (pack("<2I", 1, 0), (0.0, -2.0), "strictly increasing"),
    (pack("<I", 1), (float("nan"),), "finite"),
    (pack("<I", 1), (1.0,), "nonunit"),
])
def test_packed_recipe_rows_reject_invalid_sparse_coefficients(
    positions: bytes, coefficients: tuple[float, ...] | None, error: str,
) -> None:
    row = _wire_rows((0, 3), (0, 1, 2), coefficients, offsets_narrow=True, indices_narrow=True)
    row.coefficient_positions_u32 = positions
    with pytest.raises(RecipeError, match=error):
        RecipeRows.from_wire(row, 3)


def test_decision_recipes_bind_identity_and_validate_section_counts() -> None:
    message = wire.DecisionRecipes(revision="step", vocabulary_id="table", entities=_wire_rows((0, 0)))

    def decode() -> DecisionRecipes:
        return DecisionRecipes.from_wire(message, revision="step", vocabulary_id="table", table_size=2)

    assert decode().sections == ()
    message.sections = [wire.RecipeSection(collection="first", count=0), wire.RecipeSection(collection="last", count=1)]
    assert decode().sections == (("first", 0), ("last", 1))
    message.sections[1].count = 2
    with pytest.raises(RecipeError, match="section counts"):
        decode()
    message.sections[1].collection = "first"
    with pytest.raises(RecipeError, match="unique nonempty"):
        decode()
    message.sections[1].collection = ""
    with pytest.raises(RecipeError, match="unique nonempty"):
        decode()
    message.sections = []
    message.entities = None
    with pytest.raises(RecipeError, match="entities are missing"):
        decode()
    message.vocabulary_id = "other"
    with pytest.raises(RecipeError, match="vocabulary"):
        decode()
    message.revision = "stale"
    with pytest.raises(RecipeError, match="revision"):
        decode()


def test_decision_recipes_validate_relation_endpoints_and_preserve_position() -> None:
    frame = wire.DecisionRecipes(
        revision="step", vocabulary_id="table", entities=_wire_rows((0, 0, 0)),
        relations=[
            wire.RecipeRelation(source=0, target=1, kind="first", position=0),
            wire.RecipeRelation(source=1, target=0, kind="second"),
        ],
    )
    message = wire.DecisionRecipes.from_binary(frame.to_binary())

    def decode() -> DecisionRecipes:
        return DecisionRecipes.from_wire(message, revision="step", vocabulary_id="table", table_size=2)

    assert [(edge.source, edge.target, edge.kind, edge.position) for edge in decode().relations] == [
        (0, 1, "first", 0), (1, 0, "second", None),
    ]
    message.relations[0].kind = ""
    with pytest.raises(RecipeError, match="kind is missing"):
        decode()
    message.relations[0].kind = "first"
    message.relations[0].source = 2
    with pytest.raises(RecipeError, match="endpoint"):
        decode()
    message.relations[0].source = 0
    message.relations[0].target = 2**32 - 1
    with pytest.raises(RecipeError, match="endpoint"):
        decode()


def _decode_reuse(frame: wire.DecisionRecipes, previous: DecisionRecipes | None = None) -> DecisionRecipes:
    return DecisionRecipes.from_wire(wire.DecisionRecipes.from_binary(frame.to_binary()), revision=frame.revision,
                                     vocabulary_id="table", table_size=8, previous=previous)


def test_topology_reuse_rebases_edges_at_the_original_wire_position() -> None:
    previous = _decode_reuse(wire.DecisionRecipes(
        revision="base", vocabulary_id="table", entities=_wire_rows((0, 0, 0)),
        relations=[wire.RecipeRelation(source=0, target=1, kind="map_child", position=0)],
    ))
    message = wire.DecisionRecipes(
        revision="after", vocabulary_id="table", entities=_wire_rows((0, 0, 0, 0)),
        sections=[wire.RecipeSection(collection="scene", count=3)],
        relations=[wire.RecipeRelation(source=0, target=1, kind="context")],
        base_revision="base",
        reused_topology=wire.RecipeTopologyReuse(after_start=1, before_start=0, relation_count=1, row_delta=1),
    )
    relations = _decode_reuse(message, previous).relations
    assert [(edge.source, edge.target, edge.kind, edge.position) for edge in relations] == [
        (0, 1, "context", None), (1, 2, "map_child", 0),
    ]
    message.reused_topology.row_delta = -1
    with pytest.raises(RecipeError, match="Invalid reused"):
        _decode_reuse(message, previous)
    message.reused_topology.relation_count = 2
    with pytest.raises(RecipeError, match="outside the relation rows"):
        _decode_reuse(message, previous)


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
        relations=[wire.RecipeRelation(source=3, target=5, kind="edge")],
        routes=wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(rows=[5], minimum=1, maximum=1)),
    )
    return base, patch


@pytest.mark.parametrize("packed", [False, True])
def test_reused_rows_borrow_leaf_buffers_across_multiple_decisions(packed: bool) -> None:
    base, patch = _reuse_pair(packed=packed)
    patched = _decode_reuse(patch, base)
    assert isinstance(patched.entities, SegmentedRecipeRows)
    assert patched.entities.row_count == 6
    assert [part.indices.tolist() for part in patched.entities.parts] == [[6], [1, 2], [7], [3, 4]]
    assert patched.relations[0].target == 5
    assert patched.routes is not None and patched.routes.choice is not None
    assert patched.routes.choice.rows == (5,)

    original, = base.entities.parts
    weighted = patched.entities.parts[1]
    assert weighted.offsets.tolist() == [1, 3, 3]
    assert original.coefficients is not None and weighted.coefficients is not None
    for parent, child in ((original.indices, weighted.indices), (original.offsets, weighted.offsets),
                          (original.coefficients, weighted.coefficients)):
        assert np.shares_memory(parent, child)
        assert not child.flags.writeable
    assert patched.entities.parts[0].indices.base is patched.entities.parts[2].indices.base

    third = _decode_reuse(wire.DecisionRecipes(
        revision="third", vocabulary_id="table", base_revision="patch", entities=_wire_rows((0, 1), (5,)),
        sections=[wire.RecipeSection(collection="rows", count=4)],
        reused_rows=[wire.RecipeReuse(after_start=0, before_start=2, row_count=3)],
    ), patched)
    assert isinstance(third.entities, SegmentedRecipeRows)
    assert third.entities.parts[1] is patched.entities.parts[2]
    del base, patched
    assert [part.indices.tolist() for part in third.entities.parts] == [[], [7], [3], [5]]
    assert [part.offsets.tolist() for part in third.entities.parts] == [[3, 3], [1, 2], [3, 4], [0, 1]]
    assert third.entities.parts[2].coefficients is not None
    assert third.entities.parts[2].coefficients.tolist() == [0.0]
    if packed:
        assert original.coefficient_positions is not None and weighted.coefficient_positions is not None
        assert np.shares_memory(original.coefficient_positions, weighted.coefficient_positions)
        assert weighted.coefficient_positions.tolist() == [1, 2]
        assert third.entities.parts[2].coefficient_positions is not None
        assert third.entities.parts[2].coefficient_positions.tolist() == [3]


@pytest.mark.parametrize("base_revision", [None, "", "stale"])
def test_reuse_requires_the_immediately_preceding_revision(base_revision: str | None) -> None:
    base, patch = _reuse_pair()
    if base_revision is None:
        patch.clear_field("base_revision")
    else:
        patch.base_revision = base_revision
    with pytest.raises(RecipeError, match="base revision|previous decision"):
        _decode_reuse(patch, base)


def test_reuse_validates_both_identities_and_requires_logical_sections() -> None:
    _, patch = _reuse_pair()
    with pytest.raises(RecipeError, match="previous decision"):
        _decode_reuse(patch)
    base, _ = _reuse_pair()
    other = DecisionRecipes(base.revision, "different", base.entities, (), ())
    with pytest.raises(RecipeError, match="previous decision"):
        _decode_reuse(patch, other)
    patch.sections = []
    with pytest.raises(RecipeError, match="logical section counts"):
        _decode_reuse(patch, base)
    patch.reused_rows = []
    with pytest.raises(RecipeError, match="supplied together"):
        _decode_reuse(patch, base)


@pytest.mark.parametrize(("ranges", "error"), [
    ([(1, 1, 0), (4, 3, 2)], "reuse range"),
    ([(1, 1, 2), (6, 3, 1)], "reuse range"),
    ([(1, 1, 2), (4, 4, 2)], "reuse range"),
    ([(1, 1, 3), (3, 3, 2)], "reuse range"),
    ([(1, 1, 3), (0, 0, 1)], "reuse range"),
    ([(1, 1, 1), (4, 3, 2)], "supplied row count"),
    ([(0, 1, 2), (2, 3, 1)], "supplied row count"),
])
def test_reuse_rejects_invalid_ranges_and_row_totals(ranges: list[tuple[int, int, int]], error: str) -> None:
    base, patch = _reuse_pair()
    patch.reused_rows = [wire.RecipeReuse(after_start=after, before_start=before, row_count=count)
                         for after, before, count in ranges]
    with pytest.raises(RecipeError, match=error):
        _decode_reuse(patch, base)


@pytest.mark.metal
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
@pytest.mark.parametrize("packed", [False, True])
def test_recipe_encoder_batches_reused_weighted_and_unit_rows(precision: str, packed: bool) -> None:
    import mlx.core as mx

    from autospire.mlx_model.recipe_embedding import EntityRecipeEncoder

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


@pytest.mark.metal
def test_recipe_encoder_handles_single_narrow_sparse_and_implicit_unit_slices() -> None:
    import mlx.core as mx

    from autospire.mlx_model.recipe_embedding import EntityRecipeEncoder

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


@pytest.mark.metal
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_recipe_encoder_matches_metal_values_gradients_and_update(precision: str) -> None:
    import mlx.core as mx
    from mlx import nn, optimizers

    from autospire.mlx_model.recipe_embedding import EntityRecipeEncoder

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
    assert_close(encoder(weighted), reference(weights)[:3])
    assert_close(encoder(unit), reference(weights)[4:])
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


@pytest.mark.metal
def test_all_empty_recipes_keep_batch_shape_and_zero_gradients() -> None:
    import mlx.core as mx
    from mlx import nn

    from autospire.mlx_model.recipe_embedding import EntityRecipeEncoder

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


@pytest.mark.metal
def test_recipe_encoder_combines_retained_batches_and_preserves_empty_splits() -> None:
    import mlx.core as mx

    from autospire.mlx_model.recipe_embedding import EntityRecipeEncoder

    encoder = EntityRecipeEncoder(4, 2)
    encoder.embedding.weight = mx.arange(8, dtype=mx.float32).reshape(4, 2)
    weighted = RecipeRows.from_wire(_wire_rows((0, 2), (2, 0), (2.0, -1.0), offsets_narrow=True), 4)
    unit = RecipeRows.from_wire(_wire_rows((0, 0, 1), (3,), indices_narrow=True), 4)
    empty = encoder.prepare_batch(())
    first = encoder.prepare_batch((weighted,))
    last = encoder.prepare_batch((unit,))

    assert encoder.encode_batches(()) == []
    assert encoder.encode_batches((first,))[0].tolist() == [[8.0, 9.0]]
    results = encoder.encode_batches((empty, first, empty, last, empty))
    assert [result.shape for result in results] == [(0, 2), (1, 2), (0, 2), (2, 2), (0, 2)]
    assert [result.tolist() for result in results] == [[], [[8.0, 9.0]], [], [[0.0, 0.0], [6.0, 7.0]], []]


@pytest.mark.metal
def test_packed_row_split_routes_gradients_across_more_than_eight_scenes() -> None:
    from itertools import accumulate

    import mlx.core as mx

    from autospire.mlx_model.recipe_embedding import split_packed_rows

    lengths = (0, 1, 2, 1, 4, 1, 2, 1, 0, 2, 1, 0)
    bounds = tuple(accumulate(lengths, initial=0))
    values = mx.arange(bounds[-1], dtype=mx.float32)[:, None]

    def loss(rows: mx.array) -> mx.array:
        return sum((part.sum() * i for i, part in enumerate(split_packed_rows(rows, bounds))), mx.array(0.0))

    parts = split_packed_rows(values, bounds)
    assert [len(part) for part in parts] == list(lengths)
    assert mx.array_equal(mx.concatenate(parts), values).item()
    assert mx.grad(loss)(values).squeeze(-1).tolist() == [float(i) for i, length in enumerate(lengths) for _ in range(length)]


@pytest.mark.metal
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_compiled_segmented_recipe_differentiates_each_coefficient(precision: str) -> None:
    import mlx.core as mx

    from autospire.mlx_model.recipe_embedding import segmented_embedding

    dtype = getattr(mx, precision)
    weights = mx.arange(-64, 68, dtype=mx.float32).reshape(4, 33) / 32
    indices = mx.array([1, 0, 1, 3, 0], dtype=mx.uint16)
    offsets = mx.array([0, 0, 3, 5], dtype=mx.uint32)
    coefficients = mx.array([0.25, 0.0, -0.75, 2.0, -1.0], dtype=mx.float32)
    probe = mx.arange(99, dtype=mx.float32).reshape(3, 33) / 64 - 0.25
    owners = mx.array([1, 1, 1, 2, 2])
    embed = segmented_embedding(dtype)

    def objective(weight: mx.array, coefficient: mx.array) -> mx.array:
        output = embed(weight, indices, offsets, coefficient)
        return mx.sum(output.astype(mx.float32) * probe)

    def reference(weight: mx.array, coefficient: mx.array) -> mx.array:
        gathered = weight[indices].astype(dtype).astype(mx.float32)
        output = mx.zeros((3, 33), dtype=mx.float32).at[owners].add(gathered * coefficient[:, None])
        return mx.sum(output.astype(dtype).astype(mx.float32) * probe)

    actual, gradients = mx.compile(mx.value_and_grad(objective, argnums=(0, 1)))(weights, coefficients)
    expected, expected_gradients = mx.value_and_grad(reference, argnums=(0, 1))(weights, coefficients)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-6, atol=1e-6)
    for actual_grad, expected_grad in zip(gradients, expected_gradients, strict=True):
        np.testing.assert_allclose(np.asarray(actual_grad), np.asarray(expected_grad), rtol=1e-6, atol=1e-6)
    assert gradients[1][1].item() != 0.0

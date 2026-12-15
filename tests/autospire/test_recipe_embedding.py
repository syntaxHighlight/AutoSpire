from __future__ import annotations

from itertools import accumulate
from struct import pack

import numpy as np
import pytest
import torch

from autospire import public_decision_pb as wire
from autospire.recipes import DecisionRecipes, RecipeRows
from autospire.torch_model.recipe_embedding import (
    EntityRecipeEncoder,
    split_packed_rows,
)
from kernels.torch_device import default_device


def _encode(encoder: EntityRecipeEncoder, rows: RecipeRows) -> torch.Tensor:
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
    device = default_device()
    encoder = EntityRecipeEncoder(2, 3, torch.bfloat16, embedding_width=2, embedding_precision="float32").to(device)
    assert encoder.projection is not None
    with torch.no_grad():
        encoder.embedding.weight.copy_(torch.tensor([[1.001953125, 1.0], [1.0, 1.0]], device=device))
        encoder.projection.weight.copy_(torch.tensor([[1.0, 0.5], [-1.0, 2.0], [2.0, -1.0]], device=device))
    rows = RecipeRows(3, np.array([0, 2, 2, 4], dtype=np.uint32), np.array([0, 1, 0, 1], dtype=np.uint32),
                      np.array([1.0, -1.0, 2.0, -0.5], dtype=np.float32))

    values = _encode(encoder, rows)
    assert encoder.width == 3 and values.dtype == encoder.compute_dtype == torch.bfloat16
    assert encoder.embedding.weight.shape == (2, 2)
    raw_expected = torch.tensor([[1 / 512, -1 / 512, 1 / 256], [0.0] * 3, [2.25, 1.5, 1.5078125]], device=device)
    expected = encoder.normalization(raw_expected).to(torch.bfloat16)
    torch.testing.assert_close(values, expected)

    encoder.zero_grad()
    _encode(encoder, rows)[0].float().sum().backward()
    assert encoder.embedding.weight.grad is not None and torch.any(encoder.embedding.weight.grad != 0).item()
    assert encoder.projection.weight.grad is not None and torch.any(encoder.projection.weight.grad != 0).item()
    assert encoder.normalization.weight.grad is not None and torch.any(encoder.normalization.weight.grad != 0).item()


def test_embedding_rms_normalizes_projected_rows_and_preserves_empty_rows() -> None:
    device = default_device()
    encoder = EntityRecipeEncoder(
        2, 4, torch.float32, embedding_width=2, embedding_precision="bfloat16",
    ).to(device)
    assert encoder.projection is not None and encoder.normalization is not None
    with torch.no_grad():
        encoder.embedding.weight.copy_(torch.tensor([[1.001953125, 2.0], [-1.0, 0.0]], device=device))
        encoder.projection.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]], device=device))
        encoder.normalization.weight.copy_(torch.tensor([1.0, 0.5, 1.0, 1.0], device=device))
    rows = RecipeRows(2, np.array([0, 2, 2], dtype=np.uint32), np.array([0, 1], dtype=np.uint32),
                      np.array([2.0, -1.0], dtype=np.float32))
    all_empty = encoder.prepare_batch(())
    assert encoder.embedding_compute_dtype == torch.bfloat16
    assert encoder.encode_prepared(all_empty).shape == (0, 4)
    assert encoder.encode_prepared(all_empty).dtype == torch.float32

    values = _encode(encoder, rows)
    assert values.dtype == torch.float32
    expected = torch.tensor([3.0, 2.0, 0.0, 0.0]) / np.sqrt(6.25 + (encoder.normalization.eps or 0.0))
    assert values.detach().cpu().tolist() == [expected.to(torch.bfloat16).float().tolist(), [0.0] * 4]

    encoder.zero_grad()
    _encode(encoder, rows).sum().backward()
    for param in (encoder.embedding.weight, encoder.projection.weight, encoder.normalization.weight):
        assert param.grad is not None and torch.any(param.grad != 0).item()


def test_explicit_embedding_defaults_preserve_weights_and_output() -> None:
    device = default_device()
    torch.manual_seed(83)
    default = EntityRecipeEncoder(3, 4, "bfloat16").to(device)
    torch.manual_seed(83)
    explicit = EntityRecipeEncoder(
        3, 4, "bfloat16", embedding_width=4, embedding_precision="bfloat16",
    ).to(device)
    rows = RecipeRows(1, np.array([0, 2], dtype=np.uint32), np.array([0, 2], dtype=np.uint32),
                      np.array([0.5, 1.5], dtype=np.float32))
    assert [name for name, _ in default.named_parameters()] == [
        name for name, _ in explicit.named_parameters()
    ] == ["embedding.weight", "normalization.weight"]
    assert torch.equal(default.embedding.weight, explicit.embedding.weight)
    assert torch.equal(_encode(default, rows), _encode(explicit, rows))


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
@pytest.mark.parametrize("packed", [False, True])
def test_recipe_encoder_batches_reused_weighted_and_unit_rows(precision: str, packed: bool) -> None:
    device = default_device()
    base, patch = _reuse_pair(packed=packed)
    patched = _decode_reuse(patch, base)
    encoder = EntityRecipeEncoder(8, 3, precision).to(device)
    with torch.no_grad():
        encoder.embedding.weight.copy_(torch.arange(24, dtype=torch.float32, device=device).reshape(8, 3) / 8)
    batch = encoder.prepare_batch((patched.entities, base.entities))
    assert batch.row_counts == (6, 5)
    assert batch.offsets.tolist() == [0, 1, 3, 3, 4, 5, 6, 7, 9, 9, 10, 11]
    assert batch.coefficients is not None
    assert batch.coefficients.tolist() == [1.0, 0.5, -1.0, 1.0, 0.0, 2.0, 1.0, 0.5, -1.0, 0.0, 2.0]
    weight = encoder.embedding.weight
    both = weight[1] * 0.5 - weight[2]
    zero = torch.zeros(3, device=device)
    expected = encoder.normalization(torch.stack((weight[6], both, zero, weight[7], zero, 2 * weight[4],
                            weight[0], both, zero, zero, 2 * weight[4]))).to(encoder.compute_dtype).float()
    actual = encoder.encode_prepared(batch).float()
    torch.testing.assert_close(actual, expected, atol=1e-5 if precision == "float32" else 0.02, rtol=1e-5 if precision == "float32" else 0.02)


def test_recipe_encoder_handles_single_narrow_sparse_and_implicit_unit_slices() -> None:
    device = default_device()
    frame = _wire_rows((0, 2, 4), (0, 1, 2, 3), (0.0,), offsets_narrow=True, indices_narrow=True, positions=(1,))
    raw = RecipeRows.from_wire(frame, 4)
    encoder = EntityRecipeEncoder(4, 2).to(device)
    with torch.no_grad():
        encoder.embedding.weight.copy_(torch.arange(8, dtype=torch.float32, device=device).reshape(4, 2))
    packed = encoder.prepare_batch((raw,))
    assert packed.indices is raw.indices and packed.indices.dtype == np.uint16
    assert packed.offsets is raw.offsets and packed.offsets.dtype == np.uint16
    assert packed.coefficients is not None and packed.coefficients.tolist() == [1.0, 0.0, 1.0, 1.0]
    torch.testing.assert_close(
        encoder.encode_prepared(packed),
        encoder.normalization(torch.tensor([[0.0, 1.0], [10.0, 12.0]], device=device)),
    )

    prior = _decode_reuse(wire.DecisionRecipes(revision="base", vocabulary_id="table", entities=frame))
    after = _decode_reuse(wire.DecisionRecipes(
        revision="patch", vocabulary_id="table", base_revision="base", entities=_wire_rows((0,)),
        sections=[wire.RecipeSection(collection="rows", count=1)],
        reused_rows=[wire.RecipeReuse(before_start=1, row_count=1)],
    ), prior)
    unit = encoder.prepare_batch((after.entities,))
    assert unit.coefficients is None
    assert unit.offsets.tolist() == [0, 2]
    torch.testing.assert_close(
        encoder.encode_prepared(unit),
        encoder.normalization(torch.tensor([[10.0, 12.0]], device=device)),
    )


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_recipe_encoder_matches_reference_values_gradients_and_update(precision: str) -> None:
    device = default_device()
    dtype = getattr(torch, precision)
    encoder = EntityRecipeEncoder(5, 3, precision).to(device)
    weights = torch.tensor(
        [[0.1, 0.25, -0.4], [1.1, -0.2, 0.75], [-0.03, 0.4, 1.0], [0.5, 0.1, -0.75], [1.75, 1.05, 0.6]],
        dtype=torch.float32, device=device,
    )
    with torch.no_grad():
        encoder.embedding.weight.copy_(weights)
    weighted = RecipeRows.from_wire(_wire_rows((0, 3, 3, 4), (1, 4, 1, 0), (0.35, -1.125, 1.0, 0.0)), 5)
    empty = RecipeRows.from_wire(_wire_rows((0, 0)), 5)
    unit = RecipeRows.from_wire(_wire_rows((0, 2, 3), (4, 2, 2)), 5)
    prepared = encoder.prepare_batch((weighted, empty, unit))
    assert prepared.row_counts == (3, 1, 2)
    single = encoder.prepare_batch((empty, weighted))
    assert single.indices is weighted.indices
    assert single.coefficients is weighted.coefficients

    def reference(weight: torch.Tensor) -> torch.Tensor:
        def term(index: int, coefficient: float = 1.0) -> torch.Tensor:
            return weight[index].to(dtype).float() * torch.tensor(coefficient, dtype=dtype, device=device).float()

        zero = torch.zeros(3, dtype=torch.float32, device=device)
        raw = torch.stack((
            term(1, 0.35) + term(4, -1.125) + term(1), zero, term(0, 0.0),
            zero, term(4) + term(2), term(2),
        ))
        return encoder.normalization(raw).to(dtype)

    def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
        tolerance = 1e-6 if dtype == torch.float32 else 0.008
        np.testing.assert_allclose(
            actual.detach().float().cpu().numpy(),
            expected.detach().float().cpu().numpy(),
            atol=tolerance, rtol=tolerance,
        )

    values = encoder.encode_prepared(prepared)
    assert values.dtype == dtype
    assert_close(values, reference(weights))
    assert_close(encoder.encode_prepared(encoder.prepare_batch((weighted,))), reference(weights)[:3])
    assert_close(encoder.encode_prepared(encoder.prepare_batch((unit,))), reference(weights)[4:])
    assert_close(values[[1, 2, 3]], torch.zeros((3, 3), dtype=dtype, device=device))
    probe = (torch.arange(18, dtype=torch.float32, device=device).reshape(6, 3) - 6) / 7

    encoder.zero_grad()
    (encoder.encode_prepared(prepared).float() * probe).sum().backward()
    assert encoder.embedding.weight.grad is not None

    ref_weights = weights.detach().clone().requires_grad_(True)
    (expected_grad,) = torch.autograd.grad((reference(ref_weights).float() * probe).sum(), (ref_weights,))
    assert_close(encoder.embedding.weight.grad, expected_grad)
    optimizer = torch.optim.SGD([encoder.embedding.weight], lr=0.125)
    optimizer.step()
    assert_close(encoder.embedding.weight, weights - 0.125 * expected_grad)
    assert_close(encoder.encode_prepared(prepared), reference(weights - 0.125 * expected_grad))


def test_all_empty_recipes_keep_batch_shape_and_zero_gradients() -> None:
    device = default_device()
    encoder = EntityRecipeEncoder(2, 3, torch.bfloat16).to(device)
    empty_rows = RecipeRows.from_wire(_wire_rows((0, 0, 0)), 2)
    batch = encoder.prepare_batch((empty_rows, empty_rows))
    assert encoder.encode_prepared(encoder.prepare_batch(())).shape == (0, 3)
    encoded = encoder.encode_prepared(batch)
    assert encoded.dtype == torch.bfloat16
    assert encoded.float().sum().item() == 0.0
    np.testing.assert_array_equal(encoded.detach().float().cpu().numpy(), np.zeros((4, 3), dtype=np.float32))
    # Empty recipes carry no terms and produce zero (unused) gradient on embedding weights.
    (grad,) = torch.autograd.grad(
        encoded.float().sum() + encoder.embedding.weight.sum() * 0.0,
        (encoder.embedding.weight,),
    )
    np.testing.assert_array_equal(grad.detach().cpu().numpy(), np.zeros((2, 3), dtype=np.float32))


def test_recipe_encoder_combines_retained_batches_and_preserves_empty_splits() -> None:
    device = default_device()
    encoder = EntityRecipeEncoder(4, 2).to(device)
    with torch.no_grad():
        encoder.embedding.weight.copy_(torch.arange(8, dtype=torch.float32, device=device).reshape(4, 2))
    weighted = RecipeRows.from_wire(_wire_rows((0, 2), (2, 0), (2.0, -1.0), offsets_narrow=True), 4)
    unit = RecipeRows.from_wire(_wire_rows((0, 0, 1), (3,), indices_narrow=True), 4)
    empty = encoder.prepare_batch(())
    first = encoder.prepare_batch((weighted,))
    last = encoder.prepare_batch((unit,))

    torch.testing.assert_close(
        encoder.encode_packed_batches((first,)),
        encoder.normalization(torch.tensor([[8.0, 9.0]], device=device)),
    )
    batches = (empty, first, empty, last, empty)
    bounds = tuple(accumulate((batch.row_count for batch in batches), initial=0))
    results = split_packed_rows(encoder.encode_packed_batches(batches), bounds)
    assert [result.shape for result in results] == [(0, 2), (1, 2), (0, 2), (2, 2), (0, 2)]
    torch.testing.assert_close(results[1], encoder.normalization(torch.tensor([[8.0, 9.0]], device=device)))
    torch.testing.assert_close(results[3], encoder.normalization(torch.tensor([[0.0, 0.0], [6.0, 7.0]], device=device)))


def test_packed_row_split_routes_gradients_across_more_than_eight_scenes() -> None:
    device = default_device()
    lengths = (0, 1, 2, 1, 4, 1, 2, 1, 0, 2, 1, 0)
    bounds = tuple(accumulate(lengths, initial=0))
    values = torch.arange(bounds[-1], dtype=torch.float32, device=device)[:, None].requires_grad_(True)

    parts = split_packed_rows(values, bounds)
    assert [len(part) for part in parts] == list(lengths)
    assert torch.equal(torch.cat(parts, dim=0), values)
    loss = sum((part.sum() * i for i, part in enumerate(parts)), torch.zeros((), dtype=torch.float32, device=device))
    (grad,) = torch.autograd.grad(loss, (values,))
    assert grad.squeeze(-1).detach().cpu().tolist() == [float(i) for i, length in enumerate(lengths) for _ in range(length)]


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_weighted_csr_embedding_matches_reference_gradients_with_narrow_indices(precision: str) -> None:
    device = default_device()
    dtype = getattr(torch, precision)
    weights = torch.arange(-64, 68, dtype=torch.float32, device=device).reshape(4, 33) / 32
    encoder = EntityRecipeEncoder(4, 33, precision).to(device)
    with torch.no_grad():
        encoder.embedding.weight.copy_(weights)
    rows = RecipeRows(
        3,
        np.array([0, 0, 3, 5], dtype=np.uint32),
        np.array([1, 0, 1, 3, 0], dtype=np.uint16),
        np.array([0.25, 0.0, -0.75, 2.0, -1.0], dtype=np.float32),
    )
    prepared = encoder.prepare_batch((rows,))
    probe = torch.arange(99, dtype=torch.float32, device=device).reshape(3, 33) / 64 - 0.25
    indices = torch.tensor([1, 0, 1, 3, 0], dtype=torch.long, device=device)
    coefficients = torch.tensor([0.25, 0.0, -0.75, 2.0, -1.0], dtype=dtype, device=device)
    owners = torch.tensor([1, 1, 1, 2, 2], dtype=torch.long, device=device)

    encoder.zero_grad()
    actual = torch.sum(encoder.encode_prepared(prepared).float() * probe)
    actual.backward()
    assert encoder.embedding.weight.grad is not None
    gradient = encoder.embedding.weight.grad

    ref_weights = weights.detach().clone().requires_grad_(True)
    gathered = ref_weights[indices].to(dtype).float()
    output = torch.zeros((3, 33), dtype=torch.float32, device=device)
    output = output.index_add(0, owners, gathered * coefficients.float()[:, None])
    expected = torch.sum(encoder.normalization(output).to(dtype).float() * probe)
    (expected_gradient,) = torch.autograd.grad(expected, (ref_weights,))

    tol = 1e-6 if dtype == torch.float32 else 0.008
    np.testing.assert_allclose(actual.detach().cpu().numpy(), expected.detach().cpu().numpy(), rtol=tol, atol=tol)
    np.testing.assert_allclose(gradient.detach().cpu().numpy(), expected_gradient.detach().cpu().numpy(), rtol=tol, atol=tol)

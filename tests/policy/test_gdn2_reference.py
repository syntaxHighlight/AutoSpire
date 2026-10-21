"""Independent examples and differentiation checks for the GDN-2 operator."""

from collections.abc import Sequence

import pytest
import torch

from policy.gdn2_reference import gdn2_recurrent_reference

type OperatorInputs = tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]


def _as_inputs(values: Sequence[torch.Tensor]) -> OperatorInputs:
    assert len(values) == 7
    return values[0], values[1], values[2], values[3], values[4], values[5], values[6]


def test_recurrent_separates_erase_and_write_and_reads_updated_state() -> None:
    q = torch.tensor([[[[1.0, 2.0]]]])
    k = torch.tensor([[[[0.5, 1.0]]]])
    v = torch.tensor([[[[2.0, -1.0, 4.0]]]])
    decay = torch.tensor([[[[0.5, 0.25]]]]).log()
    erase = torch.tensor([[[[0.2, 0.8]]]])
    write = torch.tensor([[[[0.25, 0.5, 1.0]]]])
    initial = torch.tensor([[[[2.0, 4.0, 6.0], [8.0, 12.0, 16.0]]]])
    output, state = gdn2_recurrent_reference(q, k, v, decay, erase, write, initial, scale=1.0)
    torch.testing.assert_close(state, torch.tensor([[[[0.4, 0.45, 3.25], [0.8, -0.1, 4.5]]]]))
    torch.testing.assert_close(output, torch.tensor([[[[2.0, 0.25, 12.25]]]]))
    torch.testing.assert_close(initial, torch.tensor([[[[2.0, 4.0, 6.0], [8.0, 12.0, 16.0]]]]))


def _inputs(
    time: int, key_dimension: int = 3, value_dimension: int = 5,
    dtype: torch.dtype = torch.float64,
    batch: int = 2, heads: int = 2,
) -> OperatorInputs:
    torch.manual_seed(17)
    shape = (batch, time, heads, key_dimension)
    value_shape = (batch, time, heads, value_dimension)
    accumulator = torch.float64 if dtype == torch.float64 else torch.float32
    values = (
        torch.randn(shape, dtype=dtype),
        torch.nn.functional.normalize(torch.randn(shape, dtype=dtype), dim=-1),
        torch.randn(value_shape, dtype=dtype),
        -torch.rand(shape, dtype=accumulator),
        torch.rand(shape, dtype=accumulator),
        torch.rand(value_shape, dtype=accumulator),
        torch.randn((batch, heads, key_dimension, value_dimension), dtype=accumulator),
    )
    for value in values:
        value.requires_grad_()
    return values


def test_chunked_matches_independent_recursion_and_all_gradients() -> None:
    from policy.gdn2_reference import gdn2_chunked_reference

    inputs = _inputs(9)
    padding = torch.tensor([[False, True, False, False, True, False, False, True, False],
                            [True, True, True, True, True, True, True, True, True]])
    expected = gdn2_recurrent_reference(*inputs, padding=padding)
    expected_loss = expected[0].square().sum() + expected[1].square().sum()
    expected_gradients = torch.autograd.grad(expected_loss, inputs)
    actual = gdn2_chunked_reference(*inputs, padding=padding, chunk_size=4)
    actual_loss = actual[0].square().sum() + actual[1].square().sum()
    gradients = torch.autograd.grad(actual_loss, inputs)
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-10, atol=1e-10)
    for left, right in zip(gradients, expected_gradients, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-9, atol=1e-9)


def test_references_pass_double_precision_gradcheck() -> None:
    from policy.gdn2_reference import gdn2_chunked_reference

    inputs = _inputs(2, 2, 3)
    assert torch.autograd.gradcheck(gdn2_recurrent_reference, inputs, fast_mode=True)
    assert torch.autograd.gradcheck(gdn2_chunked_reference, inputs, fast_mode=True)


def test_empty_sequence_retains_zero_gradient_connections() -> None:
    from policy.gdn2_reference import gdn2_chunked_reference

    for operator in (gdn2_recurrent_reference, gdn2_chunked_reference):
        inputs = _inputs(0)
        output, final = operator(*inputs)
        assert output.shape == inputs[2].shape
        torch.testing.assert_close(final, inputs[-1], rtol=0, atol=0)
        gradients = torch.autograd.grad(output.sum() + final.sum(), inputs)
        for gradient in gradients[:-1]:
            assert gradient.numel() == 0
        torch.testing.assert_close(gradients[-1], torch.ones_like(inputs[-1]))


def test_strong_decay_and_gate_boundaries_remain_finite() -> None:
    from policy.gdn2_reference import gdn2_chunked_reference

    inputs = list(_inputs(33))
    inputs[3] = torch.full_like(inputs[3], -1000.0, requires_grad=True)
    inputs[4] = torch.ones_like(inputs[4], requires_grad=True)
    inputs[5] = torch.zeros_like(inputs[5], requires_grad=True)
    expected = gdn2_recurrent_reference(*_as_inputs(inputs))
    actual = gdn2_chunked_reference(*_as_inputs(inputs), chunk_size=8)
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-10, atol=1e-10)
        assert torch.isfinite(left).all()
    gradients = torch.autograd.grad(actual[0].sum() + actual[1].sum(), inputs)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_segmented_calls_keep_initial_state_gradients_connected() -> None:
    from policy.gdn2_reference import gdn2_chunked_reference

    inputs = _inputs(11)
    padding = torch.zeros((2, 11), dtype=torch.bool)
    padding[0, 4] = True
    full = gdn2_recurrent_reference(*inputs, padding=padding)
    first, boundary = gdn2_chunked_reference(
        *_as_inputs([value[:, :5] for value in inputs[:-1]] + [inputs[-1]]),
        padding=padding[:, :5], chunk_size=4,
    )
    second, final = gdn2_chunked_reference(
        *_as_inputs([value[:, 5:] for value in inputs[:-1]] + [boundary]),
        padding=padding[:, 5:], chunk_size=4,
    )
    output = torch.cat((first, second), dim=1)
    torch.testing.assert_close(output, full[0])
    torch.testing.assert_close(final, full[1])
    actual_gradient = torch.autograd.grad(output.square().sum() + final.square().sum(), inputs)
    expected_gradient = torch.autograd.grad(full[0].square().sum() + full[1].square().sum(), inputs)
    for left, right in zip(actual_gradient, expected_gradient, strict=True):
        torch.testing.assert_close(left, right)


def test_final_state_alone_trains_all_nonquery_inputs() -> None:
    from policy.gdn2_reference import gdn2_chunked_reference

    inputs = _inputs(5)
    _, final = gdn2_chunked_reference(*inputs, chunk_size=2)
    gradients = torch.autograd.grad(final.square().sum(), inputs)
    assert torch.count_nonzero(gradients[0]) == 0
    assert all(torch.isfinite(gradient).all() and gradient.abs().sum() > 0
               for gradient in gradients[1:])


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(('time', 'key_dimension', 'value_dimension'), [
    (1, 32, 64), (31, 64, 32), (32, 96, 96), (33, 128, 96), (65, 7, 11),
])
def test_production_dtypes_and_representative_shapes(
    dtype: torch.dtype, time: int, key_dimension: int, value_dimension: int,
) -> None:
    from policy.gdn2_reference import gdn2_chunked_reference

    inputs = _inputs(time, key_dimension, value_dimension, dtype)
    expected = gdn2_recurrent_reference(*inputs)
    actual = gdn2_chunked_reference(*inputs)
    rtol, atol = (2e-2, 3e-3) if dtype == torch.bfloat16 else (1e-4, 1e-5)
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, rtol=rtol, atol=atol)
    assert actual[0].dtype == dtype
    assert actual[1].dtype == torch.float32
    actual_gradients = torch.autograd.grad(
        actual[0].float().square().mean() + actual[1].square().mean(), inputs,
    )
    expected_gradients = torch.autograd.grad(
        expected[0].float().square().mean() + expected[1].square().mean(), inputs,
    )
    for left, right in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(left, right, rtol=rtol, atol=atol)


def test_noncontiguous_inputs_and_near_zero_decay() -> None:
    from policy.gdn2_reference import gdn2_chunked_reference

    inputs = list(_inputs(13, dtype=torch.float32))
    inputs[3] = torch.full_like(inputs[3], -1e-8, requires_grad=True)
    inputs = [value.transpose(-1, -2).contiguous().transpose(-1, -2) for value in inputs]
    assert not inputs[0].is_contiguous()
    expected = gdn2_recurrent_reference(*_as_inputs(inputs))
    actual = gdn2_chunked_reference(*_as_inputs(inputs), chunk_size=5)
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('heads', [1, 4, 8])
def test_long_sequences_with_independent_heads(heads: int) -> None:
    from policy.gdn2_reference import gdn2_chunked_reference

    inputs = _inputs(1024, 7, 11, torch.float32, batch=1, heads=heads)
    expected = gdn2_recurrent_reference(*inputs)
    actual = gdn2_chunked_reference(*inputs)
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('channel_decay', [True, False])
def test_shared_scalar_erase_and_write_reduce_to_kda_and_gdn(channel_decay: bool) -> None:
    from policy.gdn2_reference import gdn2_chunked_reference

    query = torch.tensor([[[[1.0, 1.0]], [[1.0, 2.0]]]])
    key = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]])
    value = torch.tensor([[[[2.0]], [[4.0]]]])
    gates = torch.full_like(query, 0.5)
    write = torch.full_like(value, 0.5)
    alpha = torch.tensor([[[[0.5, 0.25]], [[0.25, 0.5]]]]) if channel_decay else gates
    initial = torch.tensor([[[[2.0], [4.0]]]])
    expected_output = [2.5, 4.875] if channel_decay else [3.5, 5.75]
    expected_state = [0.375, 2.25] if channel_decay else [0.75, 2.5]
    for operator in (gdn2_recurrent_reference, gdn2_chunked_reference):
        output, final = operator(query, key, value, alpha.log(), gates, write, initial, scale=1)
        torch.testing.assert_close(output.flatten(), torch.tensor(expected_output))
        torch.testing.assert_close(final.flatten(), torch.tensor(expected_state))


def test_default_scale_uses_actual_key_dimension_and_default_state_is_zero() -> None:
    from policy.gdn2_reference import gdn2_chunked_reference

    query = torch.ones((1, 1, 1, 4))
    key = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]]])
    value = torch.tensor([[[[2.0]]]])
    for operator in (gdn2_recurrent_reference, gdn2_chunked_reference):
        output, final = operator(query, key, value, torch.zeros_like(query),
                                 torch.zeros_like(query), torch.ones_like(value))
        torch.testing.assert_close(output, torch.ones_like(output))
        torch.testing.assert_close(final.flatten(), torch.tensor([2.0, 0.0, 0.0, 0.0]))


@pytest.mark.parametrize('invalid', ['key_shape', 'dtype', 'gate_dtype', 'state', 'padding', 'scale'])
def test_invalid_metadata_fails_at_operator_boundary(invalid: str) -> None:
    from policy.gdn2_reference import gdn2_chunked_reference

    inputs = list(_inputs(3, dtype=torch.float32))
    padding: torch.Tensor | None = None
    scale: float | None = None
    if invalid == 'key_shape':
        inputs[1] = inputs[1][..., :2]
    elif invalid == 'dtype':
        inputs[0] = inputs[0].half()
    elif invalid == 'gate_dtype':
        inputs[4] = inputs[4].bfloat16()
    elif invalid == 'state':
        inputs[-1] = inputs[-1][..., :2]
    elif invalid == 'padding':
        padding = torch.zeros((2, 3))
    elif invalid == 'scale':
        scale = float('inf')
    for operator in (gdn2_recurrent_reference, gdn2_chunked_reference):
        with pytest.raises(ValueError):
            operator(*_as_inputs(inputs), padding=padding, scale=scale)

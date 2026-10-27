"""Packed trajectories preserve dense query positions and independent histories."""

import pytest
import torch
from torch import Tensor

from policy.gdn2 import gdn2_packed
from policy.packed_trace import PackedTraceLayout, pack_trace, pack_trace_rows
from policy.tensor_batching import _pad_rows


def _gradient(tensor: Tensor) -> Tensor:
    gradient = tensor.grad
    assert gradient is not None
    return gradient


def _packed(values: list[Tensor], layout: PackedTraceLayout) -> tuple[Tensor, Tensor]:
    q, k, v, decay, erase, write, initial = values
    return gdn2_packed(q, k, v, decay, erase, write, layout, initial)


def test_pack_restores_queries_with_internal_gaps_and_empty_sequence() -> None:
    inputs = torch.arange(30.0).reshape(3, 5, 2).requires_grad_()
    padding = torch.tensor([[False, True, False, False, True], [True] * 5,
                            [False, False, False, False, False]])
    packed, layout = pack_trace(inputs, padding, chunk_size=2, token_capacity=12,
                                 sequence_capacity=4, chunk_capacity=8)
    assert packed.shape == (1, 12, 2)
    assert layout.cu_seqlens.tolist() == [0, 3, 3, 8, 8]
    assert layout.descriptors.tolist() == [
        [0, 0, 2], [0, 2, 1], [2, 3, 2], [2, 5, 2], [2, 7, 1],
        [-1, 0, 0], [-1, 0, 0], [-1, 0, 0],
    ]
    restored = layout.restore(packed)
    torch.testing.assert_close(restored, inputs.masked_fill(padding[..., None], 0))
    torch.autograd.backward(restored.sum())
    torch.testing.assert_close(inputs.grad, (~padding)[..., None].expand_as(inputs).float())


def test_pack_rejects_capacity_that_would_truncate_a_trajectory() -> None:
    with pytest.raises(ValueError, match='token capacity'):
        pack_trace(torch.zeros(2, 3, 4), torch.zeros(2, 3, dtype=torch.bool),
                   chunk_size=2, token_capacity=5)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('lengths', [(0, 0), (0, 3, 0, 5), (4, 4), (9, 5), (11, 5)])
@pytest.mark.parametrize('explicit_capacity', [False, True])
def test_direct_rows_match_dense_packing_layout_outputs_and_gradients(
    dtype: torch.dtype, lengths: tuple[int, ...], explicit_capacity: bool,
) -> None:
    torch.manual_seed(819)
    # Transposing makes the input rows noncontiguous without changing their
    # public [time,dimension] shape, including empty trajectories.
    rows = [torch.randn(3, length, dtype=dtype).T.requires_grad_() for length in lengths]
    expected_rows = [row.detach().clone().requires_grad_() for row in rows]
    dense = _pad_rows(expected_rows)
    padding = torch.arange(max(lengths))[None] >= torch.tensor(lengths)[:, None]
    token_capacity = 24 if explicit_capacity else None
    sequence_capacity = 4 if explicit_capacity else None
    chunk_capacity = 8 if explicit_capacity else None
    expected, expected_layout = pack_trace(
        dense, padding, chunk_size=4, lengths=lengths, token_capacity=token_capacity,
        sequence_capacity=sequence_capacity, chunk_capacity=chunk_capacity)
    actual, layout = pack_trace_rows(
        rows, chunk_size=4, token_capacity=token_capacity, sequence_capacity=sequence_capacity,
        chunk_capacity=chunk_capacity)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for name in ('cu_seqlens', 'descriptors', 'valid_tokens', 'valid_sequences',
                 'restore_indices', 'padding'):
        torch.testing.assert_close(getattr(layout, name), getattr(expected_layout, name),
                                   atol=0, rtol=0)
    coefficient = torch.randn_like(actual)
    restore_coefficient = torch.randn_like(dense)
    for packed, mapping in ((actual, layout), (expected, expected_layout)):
        # Repeated restores must accumulate gradients rather than overwrite
        # them, while a loss on the whole physical bucket cannot train padding.
        restored = mapping.restore(packed)
        loss = (packed * coefficient).float().sum()
        loss = loss + (restored * restore_coefficient).float().sum()
        loss = loss + (mapping.restore(packed) * restore_coefficient).float().sum()
        torch.autograd.backward(loss)
    for row, expected_row in zip(rows, expected_rows, strict=True):
        torch.testing.assert_close(row.grad, expected_row.grad, atol=0, rtol=0)


def test_direct_rows_within_bucket_keep_physical_shapes() -> None:
    layouts = [pack_trace_rows([torch.zeros(length, 3) for length in lengths], chunk_size=4)[1]
               for lengths in ((9, 5), (11, 5))]
    assert [layout.token_capacity for layout in layouts] == [16, 16]
    assert [layout.sequence_capacity for layout in layouts] == [2, 2]
    assert [layout.chunk_capacity for layout in layouts] == [6, 6]


def test_direct_rows_match_first_row_dtype_and_restore_input_gradient_dtypes() -> None:
    rows = [torch.randn(2, 3, dtype=torch.bfloat16, requires_grad=True),
            torch.randn(3, 3, requires_grad=True)]
    packed, _ = pack_trace_rows(rows, chunk_size=2)
    assert packed.dtype == torch.bfloat16
    torch.autograd.backward(packed.sum())
    for row in rows:
        torch.testing.assert_close(row.grad, torch.ones_like(row), atol=0, rtol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_direct_rows_preserve_independent_states_and_gradients(dtype: torch.dtype) -> None:
    torch.manual_seed(820)
    rows = [torch.randn(length, 3, dtype=dtype).requires_grad_() for length in (3, 0, 5)]
    expected_rows = [row.detach().clone().requires_grad_() for row in rows]
    packed, layout = pack_trace_rows(rows, chunk_size=2, sequence_capacity=4)
    dense = _pad_rows(expected_rows)
    padding = torch.arange(5)[None] >= torch.tensor([3, 0, 5])[:, None]
    expected, expected_layout = pack_trace(dense, padding, chunk_size=2, sequence_capacity=4)
    initial = torch.randn(4, 1, 3, 3, requires_grad=True)
    expected_initial = initial.detach().clone().requires_grad_()
    results = []
    for inputs, mapping, state in ((packed, layout, initial),
                                   (expected, expected_layout, expected_initial)):
        q = inputs[:, :, None] * 0.1
        output, final = gdn2_packed(q, q, q, -torch.ones_like(q, dtype=torch.float32) * 0.1,
                                    q.float().sigmoid(), q.float().sigmoid(), mapping, state)
        torch.testing.assert_close(final[1], state[1], atol=0, rtol=0)
        assert torch.count_nonzero(final[3]) == 0
        torch.autograd.backward(output[:, 3:].float().square().sum() + final[2].square().sum())
        results.append((output, final))
    for actual, reference in zip(results[0], results[1], strict=True):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    for row, expected_row in zip(rows, expected_rows, strict=True):
        torch.testing.assert_close(row.grad, expected_row.grad, atol=0, rtol=0)
    torch.testing.assert_close(initial.grad, expected_initial.grad, atol=0, rtol=0)
    assert torch.count_nonzero(_gradient(rows[0])) == 0
    assert torch.count_nonzero(_gradient(initial)[[0, 1, 3]]) == 0


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_packed_gather_matches_dense_queries_and_accumulates_repeated_gradients(
    dtype: torch.dtype,
) -> None:
    rows = [torch.randn(3, 4, dtype=dtype, requires_grad=True),
            torch.randn(1, 4, dtype=dtype, requires_grad=True),
            torch.empty(0, 4, dtype=dtype, requires_grad=True)]
    packed, layout = pack_trace_rows(rows, chunk_size=2)
    batch = torch.tensor([0, 0, 1, 1, 2])
    positions = torch.tensor([2, 2, 0, 2, 0])
    queries = layout.gather(packed, batch, positions)
    torch.testing.assert_close(queries, layout.restore(packed)[batch, positions], atol=0, rtol=0)
    torch.autograd.backward(queries.float().sum())
    expected = torch.zeros_like(rows[0])
    expected[2] = 2
    torch.testing.assert_close(rows[0].grad, expected, atol=0, rtol=0)
    torch.testing.assert_close(rows[1].grad, torch.ones_like(rows[1]), atol=0, rtol=0)
    torch.testing.assert_close(rows[2].grad, torch.zeros_like(rows[2]), atol=0, rtol=0)


@pytest.mark.parametrize(('capacities', 'message'), [
    ((5, 2, 4), 'token capacity'),
    ((6, 1, 4), 'sequence/chunk capacity'),
    ((6, 2, 3), 'sequence/chunk capacity'),
    ((0, 2, 4), 'positive integers'),
    ((6, True, 4), 'positive integers'),
])
def test_direct_rows_reject_truncating_and_invalid_capacities(
    capacities: tuple[int, int, int], message: str,
) -> None:
    token, sequence, chunk = capacities
    with pytest.raises(ValueError, match=message):
        pack_trace_rows([torch.zeros(3, 4), torch.zeros(3, 4)], chunk_size=2,
                        token_capacity=token, sequence_capacity=sequence, chunk_capacity=chunk)


def test_direct_rows_validate_batch_shape_and_chunk_size() -> None:
    with pytest.raises(ValueError, match='at least one sequence'):
        pack_trace_rows([], chunk_size=2)
    with pytest.raises(ValueError, match='matching dimension'):
        pack_trace_rows([torch.zeros(2, 3), torch.zeros(2, 4)], chunk_size=2)
    with pytest.raises(ValueError, match='matching dimension'):
        pack_trace_rows([torch.zeros(2, 3, 1)], chunk_size=2)
    with pytest.raises(ValueError, match='positive integer'):
        pack_trace_rows([torch.zeros(2, 3)], chunk_size=True)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('loss_kind', ['output', 'state', 'joint'])
@pytest.mark.parametrize('device', ['cpu', 'mps'])
@pytest.mark.parametrize('key_dimension', [3, 129])
def test_segmented_operator_matches_independent_recurrences_and_gradients(
    dtype: torch.dtype, loss_kind: str, device: str, key_dimension: int,
) -> None:
    from policy.gdn2_reference import gdn2_recurrent_reference

    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    torch.manual_seed(814)
    lengths = (3, 0, 7)
    padding = torch.arange(7)[None] >= torch.tensor(lengths)[:, None]
    _, layout = pack_trace(torch.zeros(3, 7, 1, device=device), padding.to(device), chunk_size=4,
                            token_capacity=12, sequence_capacity=4, lengths=lengths)
    values = [torch.randn(1, 12, 2, d, dtype=dtype) * 0.1
              for d in (key_dimension, key_dimension, 5)]
    values += [-torch.rand(1, 12, 2, key_dimension) * 0.1,
               torch.rand(1, 12, 2, key_dimension), torch.rand(1, 12, 2, 5),
               torch.randn(4, 2, key_dimension, 5) * 0.1]
    actual_inputs = [v.detach().to(device).requires_grad_() for v in values]
    expected_inputs = [v.detach().requires_grad_() for v in values]
    output, state = _packed(actual_inputs, layout)
    pieces, states = [], []
    start = 0
    for i, length in enumerate(lengths):
        q, k, v, decay, erase, write = (x[:, start:start + length] for x in expected_inputs[:6])
        y, final = gdn2_recurrent_reference(q, k, v, decay, erase, write,
                                            expected_inputs[6][i:i + 1])
        pieces.append(y)
        states.append(final)
        start += length
    expected_output = torch.cat((*pieces, torch.zeros_like(output[:, start:], device='cpu')), dim=1)
    expected_state = torch.cat((*states, expected_inputs[6][3:] * 0), dim=0)
    tolerance = 3e-3 if dtype == torch.bfloat16 else 2e-6
    torch.testing.assert_close(output.cpu(), expected_output, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(state.cpu(), expected_state, atol=tolerance, rtol=tolerance)
    for y, final in ((output, state), (expected_output, expected_state)):
        loss = y.float().square().sum() if loss_kind == 'output' else final.square().sum()
        if loss_kind == 'joint':
            loss = loss + y.float().square().sum()
        torch.autograd.backward(loss)
    for actual, expected in zip(actual_inputs, expected_inputs, strict=True):
        assert actual.grad is not None and expected.grad is not None
        torch.testing.assert_close(actual.grad.cpu(), expected.grad, atol=tolerance, rtol=tolerance)
    assert torch.count_nonzero(_gradient(actual_inputs[6])[3:]) == 0
    assert torch.count_nonzero(_gradient(actual_inputs[0])[:, start:]) == 0


@pytest.mark.parametrize('checkpoint', [False, True])
@pytest.mark.parametrize('device', ['cpu', 'mps'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_packed_backbone_matches_dense_outputs_and_all_parameter_gradients(
    checkpoint: bool, device: str, dtype: torch.dtype,
) -> None:
    from policy.gdn2_trace import GDN2TraceBackbone

    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    torch.manual_seed(816)
    model = GDN2TraceBackbone(dimension=8, heads=2, layers=2, loops=2, max_tokens=16,
                              key_dimension=3, value_dimension=5, chunk_size=4).to(device).train()
    model.activation_checkpointing = checkpoint
    inputs = torch.randn(3, 7, 8, device=device, requires_grad=True)
    padding = torch.tensor([[False, True, False, False, True, True, True], [True] * 7,
                            [False] * 7], device=device)
    coefficient = torch.randn_like(inputs)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        expected = model(inputs, padding)
        torch.autograd.backward((expected * coefficient).sum())
    expected_grads = {name: _gradient(p).clone() for name, p in model.named_parameters()}
    expected_input_grad = _gradient(inputs).clone()
    model.zero_grad(set_to_none=True)
    inputs.grad = None
    packed, layout = pack_trace(inputs, padding, chunk_size=4, lengths=(3, 0, 7))
    with torch.autocast(device, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        actual = layout.restore(model.forward_packed(packed, layout))
        torch.autograd.backward((actual * coefficient).sum())
    tolerance = 3e-2 if dtype == torch.bfloat16 else 2e-5
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(inputs.grad, expected_input_grad, atol=tolerance, rtol=tolerance)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter.grad, expected_grads[name],
                                   atol=tolerance, rtol=tolerance, msg=name)


@pytest.mark.parametrize('device', ['cpu', 'mps'])
def test_segments_do_not_influence_other_outputs_states_or_gradients(device: str) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    torch.manual_seed(818)
    _, layout = pack_trace(torch.zeros(3, 9, 1, device=device),
                            (torch.arange(9)[None] >= torch.tensor([5, 3, 9])[:, None]).to(device),
                            chunk_size=4, lengths=(5, 3, 9), sequence_capacity=4)
    values = [torch.randn(1, layout.token_capacity, 2, d, device=device) * 0.1
              for d in (3, 3, 5)]
    values += [-torch.rand_like(values[0]), torch.rand_like(values[0]),
               torch.rand_like(values[2]), torch.randn(4, 2, 3, 5, device=device) * 0.1]
    values = [x.requires_grad_() for x in values]
    first, state = _packed(values, layout)
    torch.autograd.backward(first[:, 5:8].sum() + state[1].sum())
    for x in values[:6]:
        assert x.grad is not None
        assert torch.count_nonzero(x.grad[:, :5]) == 0
        assert torch.count_nonzero(x.grad[:, 8:]) == 0
    assert torch.count_nonzero(_gradient(values[6])[[0, 2, 3]]) == 0
    changed = [x.detach().clone() for x in values]
    changed[2][:, :5] += 1
    changed[6][0] += 1
    second, second_state = _packed(changed, layout)
    torch.testing.assert_close(first[:, 5:], second[:, 5:], atol=0, rtol=0)
    torch.testing.assert_close(state[1:], second_state[1:], atol=0, rtol=0)


@pytest.mark.parametrize('device', ['cpu', 'mps'])
@pytest.mark.parametrize('lengths', [(0, 0), (1,), (9, 5), (11, 5)])
def test_empty_and_single_segments_preserve_state_identity_and_zero_capacity_tail(
    device: str, lengths: tuple[int, ...],
) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    time = max(lengths)
    padding = (torch.arange(time)[None] >= torch.tensor(lengths)[:, None]).to(device)
    _, layout = pack_trace(torch.zeros(len(lengths), time, 1, device=device), padding,
                            chunk_size=4, lengths=lengths, token_capacity=24,
                            sequence_capacity=3, chunk_capacity=6)
    q = torch.zeros(1, 24, 1, 3, device=device, requires_grad=True)
    v = torch.zeros(1, 24, 1, 5, device=device, requires_grad=True)
    initial = torch.randn(3, 1, 3, 5, device=device, requires_grad=True)
    output, final = gdn2_packed(q, q, v, q, q, v, layout, initial)
    torch.testing.assert_close(output, torch.zeros_like(output), atol=0, rtol=0)
    torch.testing.assert_close(final[:len(lengths)], initial[:len(lengths)], atol=0, rtol=0)
    assert torch.count_nonzero(final[len(lengths):]) == 0
    torch.autograd.backward(output.sum() + final.sum())
    expected = torch.zeros_like(initial)
    expected[:len(lengths)] = 1
    torch.testing.assert_close(initial.grad, expected, atol=0, rtol=0)


def test_fake_packed_outputs_expose_only_capacity_shaped_workspaces() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    from policy.gdn2 import _packed_metal_forward

    with FakeTensorMode():
        q = torch.empty(1, 24, 2, 3, dtype=torch.bfloat16)
        v = torch.empty(1, 24, 2, 5, dtype=torch.bfloat16)
        initial = torch.empty(3, 2, 3, 5)
        result = _packed_metal_forward(q, q, v, q.float(), q.float(), v.float(), initial,
                                       torch.empty(6, 3, dtype=torch.int32),
                                       torch.empty(3, dtype=torch.bool), 0.5, 4)
        assert tuple(x.shape for x in result) == (
            v.shape, initial.shape, (2, 6, 16, 16), (2, 6, 16, 16),
            (2, 6, 16, 16), (2, 6, 16, 16), (2, 6, 16, 16),
        )


def test_same_capacities_reuse_kernels_when_runtime_segment_lengths_change() -> None:
    if not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    from policy import gdn2_packed_tilelang as native
    from policy import gdn2_tilelang as dense

    factories = (native._state_scan, native._reverse_scan, native._layout_library,
                 dense._prefix, dense._scores, dense._inverse, dense._matmul,
                 dense._transforms, dense._key_transforms, dense._gradient)
    misses = []
    for lengths in ((9, 5), (11, 5)):
        padding = (torch.arange(11)[None] >= torch.tensor(lengths)[:, None]).to('mps')
        _, layout = pack_trace(torch.zeros(2, 11, 1, device='mps'), padding,
                                chunk_size=4, lengths=lengths, token_capacity=24,
                                sequence_capacity=3, chunk_capacity=6)
        q = torch.zeros(1, 24, 1, 3, device='mps', requires_grad=True)
        v = torch.zeros(1, 24, 1, 5, device='mps', requires_grad=True)
        output, state = gdn2_packed(q, q, v, q, q, v, layout)
        torch.autograd.backward(output.sum() + state.sum())
        misses.append(tuple(factory.cache_info().misses for factory in factories))
    assert misses[0] == misses[1]

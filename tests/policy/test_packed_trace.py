"""Packed trajectories preserve dense query positions and independent histories."""

import pytest
import torch
from torch import Tensor

from policy.gdn2 import gdn2_packed
from policy.packed_trace import PackedTraceLayout, pack_trace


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
            (2, 6, 16, 16), (2, 6, 16, 16), (2, 6, 2, 16, 16),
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

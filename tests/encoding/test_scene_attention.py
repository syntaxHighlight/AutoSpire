"""Scene attention padding, analytic VJP and optional native Metal execution."""

from collections.abc import Callable

import pytest
import torch
from torch import Tensor
from torch._functorch import config as aot_config
from torch.utils.checkpoint import checkpoint

from encoding.compilation import compile_training_function
from encoding.scene_attention import scene_attention


def _reference(q: Tensor, k: Tensor, v: Tensor, valid: Tensor) -> Tensor:
    scores = q.float() @ k.float().transpose(-1, -2) / q.shape[-1] ** 0.5
    scores = scores.masked_fill(~valid[:, None, None, :], float('-inf'))
    probabilities = torch.softmax(scores, -1).nan_to_num()
    result = probabilities @ v.float()
    return result.to(q.dtype).masked_fill(~valid[:, None, :, None], 0)


def _inputs(device: str, length: int, width: int, dtype: torch.dtype
            ) -> tuple[tuple[Tensor, Tensor, Tensor], Tensor]:
    torch.manual_seed(125)
    values = [torch.randn(3, 2, length, width, device=device, dtype=dtype,
                          requires_grad=True) for _ in range(3)]
    valid = torch.ones(3, length, device=device, dtype=torch.bool)
    valid[0, length // 2:] = False
    valid[1] = False
    return (values[0], values[1], values[2]), valid


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('length', [0, 1, 35])
def test_sdpa_matches_explicit_attention_and_masks_queries(dtype: torch.dtype, length: int) -> None:
    values, valid = _inputs('cpu', length, 8, dtype)
    observed = scene_attention(*values, valid)
    expected = _reference(*values, valid)
    tolerance = 0.008 if dtype == torch.bfloat16 else 2e-6
    torch.testing.assert_close(observed, expected, rtol=tolerance, atol=tolerance)
    assert observed.dtype == dtype
    assert torch.isfinite(observed).all()
    assert torch.count_nonzero(observed[1]) == 0
    if length:
        dy = torch.randn_like(observed)
        actual = torch.autograd.grad(observed, values, dy)
        target = torch.autograd.grad(expected, values, dy)
        for gradient, reference in zip(actual, target, strict=True):
            torch.testing.assert_close(gradient, reference, rtol=tolerance * 3,
                                       atol=tolerance * 3)
            assert torch.count_nonzero(gradient[1]) == 0


def test_sdpa_checkpoint_and_fullgraph_capture() -> None:
    values, valid = _inputs('cpu', 17, 8, torch.float32)

    def run(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        return scene_attention(q, k, v, valid)

    compiled: Callable[[Tensor, Tensor, Tensor], Tensor] = torch.compile(
        run, backend='aot_eager', fullgraph=True, dynamic=True)
    expected = run(*values)
    actual = checkpoint(compiled, *values, use_reentrant=False)
    torch.testing.assert_close(actual, expected)
    dy = torch.randn_like(actual)
    for gradient, reference in zip(torch.autograd.grad(actual, values, dy),
                                    torch.autograd.grad(expected, values, dy), strict=True):
        torch.testing.assert_close(gradient, reference)


def test_explicit_tilelang_backend_rejects_cpu() -> None:
    values, valid = _inputs('cpu', 5, 8, torch.float32)
    with pytest.raises(ValueError, match='requires MPS'):
        scene_attention(*values, valid, backend='tilelang')


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires native MPS')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(('length', 'width'), [(1, 8), (35, 32), (65, 17), (17, 64)])
def test_tilelang_metal_forward_and_vjp_match_reference(
    dtype: torch.dtype, length: int, width: int,
) -> None:
    pytest.importorskip('tilelang')
    values, valid = _inputs('mps', length, width, dtype)
    actual = scene_attention(*values, valid, backend='tilelang')
    expected = _reference(*values, valid)
    tolerance = 0.012 if dtype == torch.bfloat16 else 3e-5
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    assert torch.isfinite(actual).all()
    assert torch.count_nonzero(actual[1]) == 0
    dy = torch.randn_like(actual)
    actual_gradients = torch.autograd.grad(actual, values, dy)
    expected_gradients = torch.autograd.grad(expected, values, dy)
    for gradient, reference in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(gradient, reference, rtol=tolerance, atol=tolerance)
        assert torch.count_nonzero(gradient[1]) == 0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires native MPS')
def test_tilelang_metal_compilation_checkpoint_and_retained_backward() -> None:
    pytest.importorskip('tilelang')
    _, valid = _inputs('mps', 33, 32, torch.bfloat16)
    packed = torch.randn(3, 33, 3 * 2 * 32, device='mps', dtype=torch.bfloat16,
                         requires_grad=True)
    parts = [part.reshape(3, 33, 2, 32).transpose(1, 2) for part in packed.chunk(3, -1)]
    values = (parts[0], parts[1], parts[2])

    def run(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        return scene_attention(q, k, v, valid, backend='tilelang')

    compiled = compile_training_function(run, device=values[0].device, retain_graph=True)
    actual = checkpoint(compiled, *values, use_reentrant=False)
    expected = run(*values)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    dy = torch.randn_like(actual)
    with aot_config.patch(donated_buffer=False):
        first = torch.autograd.grad(actual, (packed,), dy, retain_graph=True)
    second = torch.autograd.grad(actual, (packed,), dy)
    for gradient, reference in zip(first, second, strict=True):
        torch.testing.assert_close(gradient, reference, rtol=0, atol=0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires native MPS')
def test_tilelang_extreme_negative_finite_scores_keep_unit_probability() -> None:
    pytest.importorskip('tilelang')
    q = torch.full((1, 1, 1, 8), 1.0e16, device='mps', requires_grad=True)
    k = torch.full_like(q, -1.0e16, requires_grad=True)
    v = torch.full_like(q, 3.0, requires_grad=True)
    output = scene_attention(q, k, v, backend='tilelang')
    torch.testing.assert_close(output, v, rtol=0, atol=0)
    dq, dk, dv = torch.autograd.grad(output.sum(), (q, k, v))
    torch.testing.assert_close(dq, torch.zeros_like(q), rtol=0, atol=0)
    torch.testing.assert_close(dk, torch.zeros_like(k), rtol=0, atol=0)
    torch.testing.assert_close(dv, torch.ones_like(v), rtol=0, atol=0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires native MPS')
def test_tilelang_extreme_negative_tied_scores_keep_normalized_vjp() -> None:
    pytest.importorskip('tilelang')
    q = torch.full((1, 1, 2, 8), 1.0e16, device='mps', requires_grad=True)
    k = torch.full_like(q, -1.0e16, requires_grad=True)
    v = (torch.tensor([2.0, 4.0], device='mps').reshape(1, 1, 2, 1)
         .expand_as(q).contiguous().requires_grad_())
    output = scene_attention(q, k, v, backend='tilelang')
    torch.testing.assert_close(output, torch.full_like(output, 3.0), rtol=0, atol=0)
    dv, = torch.autograd.grad(output.sum(), (v,))
    torch.testing.assert_close(dv, torch.ones_like(v), rtol=0, atol=0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires native MPS')
@pytest.mark.parametrize('layout', ['packed_qkv', 'token_major', 'other_strides'])
def test_tilelang_strided_operands_preserve_values_and_leaf_gradients(layout: str) -> None:
    pytest.importorskip('tilelang')
    torch.manual_seed(671)
    batch, heads, length, width = 2, 2, 32, 32
    packed = torch.randn(batch, length, 3 * heads * width, device='mps',
                         dtype=torch.bfloat16, requires_grad=True)
    parts = packed.chunk(3, -1)
    values = tuple(part.reshape(batch, length, heads, width).transpose(1, 2)
                   for part in parts)
    if layout == 'token_major':
        values = tuple(value.transpose(1, 2).contiguous().transpose(1, 2) for value in values)
    elif layout == 'other_strides':
        values = tuple(value.transpose(2, 3) for value in values)
    valid = torch.ones(batch, length, device='mps', dtype=torch.bool)
    valid[0, 19:] = False
    q, k, v = values
    actual = scene_attention(q, k, v, valid, backend='tilelang')
    expected = scene_attention(q, k, v, valid, backend='sdpa')
    torch.testing.assert_close(actual, expected, rtol=0.012, atol=0.012)
    dy = torch.randn_like(actual)
    gradient, = torch.autograd.grad(actual, (packed,), dy)
    reference, = torch.autograd.grad(expected, (packed,), dy)
    torch.testing.assert_close(gradient, reference, rtol=0.015, atol=0.015)

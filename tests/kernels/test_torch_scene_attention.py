"""Scene attention kernel checks with a per-scene FP32 reference."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from itertools import accumulate, pairwise
from math import prod

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from kernels import torch_scene_attention
from kernels.torch_scene_attention import (
    PackedSceneAttention,
    packed_scene_readout_attention,
    packed_scene_readout_uses_padding,
)

_GPU_MARKS = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
_GPU_DEVICE = torch.device("cuda")


def test_training_scene_spans_keep_whole_scenes_and_merge_short_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    spans = partial(
        torch_scene_attention.training_scene_spans, width=256, head_width=32, dtype=torch.bfloat16, device=_GPU_DEVICE,
    )
    starts = (0, 18000, 28671, 28673, 40000, 60000, 62000)
    assert spans(starts) == ((0, 18000, 28671, 28673), (0, 11327, 31327, 33327))
    assert spans((0, 40000, 40001)) == ((0, 40000), (0, 1))
    assert spans(starts, dtype=torch.float32) == (starts,)
    assert spans(starts, device=torch.device("cpu")) == (starts,)


def _pattern(
    shape: tuple[int, ...], stride: int, *, device: torch.device, dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    raw = ((((torch.arange(prod(shape), dtype=torch.float32, device=device) * stride + 17) % 97) - 48) / 64).reshape(shape)
    return raw.to(dtype)


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, atol: float) -> None:
    np.testing.assert_allclose(
        actual.detach().float().cpu().numpy(),
        expected.detach().float().cpu().numpy(),
        rtol=0, atol=atol,
    )


def _vjp3(
    fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cotangent: torch.Tensor,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    ql = q.detach().clone().requires_grad_(True)
    kl = k.detach().clone().requires_grad_(True)
    vl = v.detach().clone().requires_grad_(True)
    out = fn(ql, kl, vl)
    if not out.requires_grad:
        return out, (torch.zeros_like(ql), torch.zeros_like(kl), torch.zeros_like(vl))
    raw_grads = torch.autograd.grad(out, (ql, kl, vl), grad_outputs=cotangent, allow_unused=True)
    grads = (
        torch.zeros_like(ql) if raw_grads[0] is None else raw_grads[0],
        torch.zeros_like(kl) if raw_grads[1] is None else raw_grads[1],
        torch.zeros_like(vl) if raw_grads[2] is None else raw_grads[2],
    )
    return out, grads


def _packed_vjp(
    fn: Callable[[torch.Tensor], torch.Tensor],
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cotangent: torch.Tensor,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    qkv = torch.stack((q, k, v), dim=1).requires_grad_()
    out = fn(qkv)
    dqkv, = torch.autograd.grad(out, qkv, grad_outputs=cotangent)
    return out, dqkv.unbind(1)


def _reference_self_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, starts: tuple[int, ...],
) -> torch.Tensor:
    outputs: list[torch.Tensor] = []
    for start, end in pairwise(starts):
        if start == end:
            continue
        rows = slice(start, end)
        queries, keys, values = (item[rows].float().transpose(0, 1) for item in (q, k, v))
        scores = (queries @ keys.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
        result = (F.softmax(scores, dim=-1) @ values).transpose(0, 1)
        outputs.append(result.to(q.dtype))
    tail = torch.zeros((len(q) - starts[-1], *q.shape[1:]), dtype=q.dtype, device=q.device)
    return torch.cat([*outputs, tail], dim=0)


@pytest.mark.parametrize("device", [
    torch.device("cpu"),
    pytest.param(torch.device("cuda"), marks=_GPU_MARKS),
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_scene_self_attention_matches_independent_scenes_and_vjp(
    device: torch.device, dtype: torch.dtype,
) -> None:
    capacity, heads, width = 73, 2, 32
    shape = (capacity, heads, width)
    q, k, v, cotangent = (_pattern(shape, step, device=device, dtype=dtype) for step in (7, 41, 83, 23))
    tolerance = 2e-6 if dtype == torch.float32 else 0.004
    for starts in ((0, 33, 33, 38, 38), (0, 0, 5, 40, 73), (0, 0, 0, 0, 0)):
        layout = PackedSceneAttention.for_layout(starts, head_width=width, dtype=dtype, device=device)
        output, gradients = _packed_vjp(layout.bind(), q, k, v, cotangent)
        expected, expected_gradients = _vjp3(
            partial(_reference_self_attention, starts=starts), q, k, v, cotangent,
        )
        for actual, target in zip((output, *gradients), (expected, *expected_gradients), strict=True):
            assert actual.dtype == dtype
            _assert_close(actual, target, atol=tolerance)
            assert torch.all(actual[starts[-1]:] == 0).item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("head_width", [12, 32, 64])
def test_cuda_triton_scene_self_attention_matches_reference_and_vjp(
    dtype: torch.dtype, head_width: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")

    device = torch.device("cuda")
    if PackedSceneAttention.uses_triton(head_width=head_width, dtype=dtype, device=device):
        def reject_sdpa(*args: object, **kwargs: object) -> torch.Tensor:
            pytest.fail("CUDA varlen self-attention must not fall back to padded SDPA")

        monkeypatch.setattr(torch_scene_attention.F, "scaled_dot_product_attention", reject_sdpa)
    lengths = (6, 129, 0, 4, 128, 0, 72, 5, 0)
    starts = tuple(accumulate(lengths, initial=0))
    shape = (starts[-1] + 13, 4, head_width)
    q, k, v, seed = (_pattern(shape, step, device=device, dtype=dtype) for step in (7, 41, 83, 23))
    layout = PackedSceneAttention.for_layout(starts, head_width=head_width, dtype=dtype, device=device)
    output, gradients = _packed_vjp(layout.bind(), q, k, v, seed)
    expected, expected_gradients = _vjp3(partial(_reference_self_attention, starts=starts), q, k, v, seed)
    tolerance = 2e-5 if dtype == torch.float32 else 0.008
    for actual, target in zip((output, *gradients), (expected, *expected_gradients), strict=True):
        assert actual.dtype == dtype
        _assert_close(actual, target, atol=tolerance)
        assert torch.all(actual[starts[-1]:] == 0).item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_self_attention_saves_projection_and_writes_packed_vjp(dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    device = torch.device("cuda")
    starts = (0, 1, 68, 68, 77)
    packed = _pattern((80, 3 * 2 * 32), 13, device=device, dtype=dtype).requires_grad_()
    qkv = packed.view(80, 3, 2, 32)
    seed = _pattern((80, 2, 64), 19, device=device, dtype=dtype)[..., :32]
    layout = PackedSceneAttention.for_layout(starts, head_width=32, dtype=dtype, device=device)
    output = layout.bind()(qkv)
    gradient, = torch.autograd.grad(output, packed, grad_outputs=seed)
    assert gradient.is_contiguous()
    gradients = gradient.view_as(qkv).unbind(1)
    q, k, v = qkv.unbind(1)
    expected, expected_gradients = _vjp3(partial(_reference_self_attention, starts=starts), q, k, v, seed)
    for actual, target in zip((output, *gradients), (expected, *expected_gradients), strict=True):
        _assert_close(actual, target, atol=2e-5 if dtype == torch.float32 else 0.008)


def test_cuda_readout_padding_depends_on_triton_availability(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda")
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    assert not packed_scene_readout_uses_padding(device=device)
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "0")
    assert packed_scene_readout_uses_padding(device=device)


@pytest.mark.parametrize("device", [
    torch.device("cpu"),
    pytest.param(_GPU_DEVICE, marks=_GPU_MARKS),
])
@pytest.mark.parametrize("dtype,width", [(torch.float32, 12), (torch.float32, 64), (torch.bfloat16, 32)])
@pytest.mark.parametrize("lengths,selections", [
    ((3, 9, 193), ((1,), (3,), (192,))),
    ((3, 75, 5, 33, 130), ((1,), tuple(range(57)), (), tuple(range(17)), tuple(range(65)))),
    ((3, 9, 193), ((0, 1), (3, 5), (10, 192))),
    ((3, 9, 193), ((0, 1), (3,), (10, 192))),
    ((7, 7, 7), ((0, 6), (2,), (1, 3, 6))),
    ((7, 16, 35), ((0, 6), (15,), (1, 9, 31))),
    ((193, 8, 59, 21, 32), ((1, 3), (2,), (1, 9), (17, 3, 17, 1, 2), (3, 4, 31))),
])
def test_packed_scene_readout_matches_dense_rows_and_vjp(
    device: torch.device, dtype: torch.dtype, width: int,
    lengths: tuple[int, ...], selections: tuple[tuple[int, ...], ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key_starts = tuple(accumulate(lengths, initial=0))
    query_starts = tuple(accumulate(map(len, selections), initial=0))
    uses_direct_kernel = device.type == "cuda" and torch.cuda.is_available()
    if uses_direct_kernel:
        monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
        assert not packed_scene_readout_uses_padding(device=device)
        if dtype in (torch.bfloat16, torch.float16) and width % 8 == 0:
            def reject_padded_attention(*args: object, **kwargs: object) -> torch.Tensor:
                pytest.fail("Direct GPU readout kernel must attend directly to packed K/V without padded SDPA")

            monkeypatch.setattr(torch_scene_attention.F, "scaled_dot_product_attention", reject_padded_attention)
    else:
        assert packed_scene_readout_uses_padding(device=device)

    selected = torch.tensor(
        [start + row for start, rows in zip(key_starts[:-1], selections, strict=True) for row in rows],
        dtype=torch.long, device=device,
    )
    shape = (key_starts[-1] + 5, 2, width)
    q, k, v = (_pattern(shape, step, device=device, dtype=dtype) for step in (7, 41, 83))
    seed = _pattern((query_starts[-1], *shape[1:]), 23, device=device, dtype=dtype)
    attend = packed_scene_readout_attention(key_starts, query_starts, device=device)

    def readout(queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        return attend(queries[selected], keys, values)

    def reference(queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        results = []
        for (start, stop), rows in zip(pairwise(key_starts), selections, strict=True):
            a, b, c = (x[start:stop].float().transpose(0, 1) for x in (queries, keys, values))
            probabilities = F.softmax((a @ b.transpose(-2, -1)) * (width ** -0.5), dim=-1)
            row_idx = torch.tensor(rows, dtype=torch.long, device=device)
            results.append((probabilities @ c).transpose(0, 1)[row_idx])
        return torch.cat(results, dim=0).to(dtype)

    output, gradients = _vjp3(readout, q, k, v, seed)
    expected, expected_gradients = _vjp3(reference, q, k, v, seed)
    tolerance = 2e-6 if dtype == torch.float32 else 0.004
    for actual, target in zip((output, *gradients), (expected, *expected_gradients), strict=True):
        assert actual.dtype == dtype
        _assert_close(actual, target, atol=tolerance)
    assert all(torch.all(x[key_starts[-1]:] == 0).item() for x in gradients)


def test_varlen_self_and_cross_attention_match_reference_with_padding() -> None:
    from kernels.torch_scene_attention import varlen_cross_attention, varlen_self_attention

    starts = (0, 5, 5, 13, 16)
    cu = torch.tensor(starts, dtype=torch.int32)
    qkv = _pattern((20, 3, 2, 16), 7, device=torch.device("cpu"), dtype=torch.float32)
    out = varlen_self_attention(qkv, cu, 8)
    expected = _reference_self_attention(*qkv.unbind(1), starts=starts)
    torch.testing.assert_close(out, expected)
    assert torch.all(out[starts[-1]:] == 0).item()

    q_starts = (0, 2, 2, 4, 5)
    cu_q = torch.tensor(q_starts, dtype=torch.int32)
    q = _pattern((7, 2, 16), 11, device=torch.device("cpu"), dtype=torch.float32)
    k, v = qkv[:, 1], qkv[:, 2]
    cross = varlen_cross_attention(q, k, v, cu_q, cu, 2, 8)
    assert cross.shape == q.shape
    assert torch.all(cross[q_starts[-1]:] == 0).item()
    assert varlen_self_attention(qkv[:0], cu[:1], 0).shape == (0, 2, 16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_triton_kernels_handle_offsets_above_int32_max(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure 64-bit pointer arithmetic prevents int32 wraparound on large critic batches (>1.86M rows)."""
    device = torch.device("cuda")
    if torch.cuda.get_device_properties(device).total_memory < 16 * (1024**3):
        pytest.skip("Requires >=16 GiB VRAM for >2^31 element-offset regression test")
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    from kernels._triton_cuda import triton_linear_swiglu

    # 1_900_000 * (3 * 6 * 64 = 1152) = 2_188_800_000 > INT32_MAX (2_147_483_647)
    rows = 1_900_000
    starts = tuple(range(0, rows + 1, 100))
    qkv = torch.randn((rows, 3, 6, 64), dtype=torch.bfloat16, device=device) * 0.1
    attend = PackedSceneAttention.for_layout(starts, head_width=64, dtype=torch.bfloat16, device=device).bind()
    out = attend(qkv)
    q_last, k_last, v_last = (t[-100:].transpose(0, 1).unsqueeze(0) for t in qkv.unbind(1))
    ref_last = F.scaled_dot_product_attention(q_last, k_last, v_last)[0].transpose(0, 1)
    assert torch.isfinite(out).all().item()
    _assert_close(out[-100:], ref_last, atol=0.01)
    del qkv, out, attend

    # 2_200_000 * 1024 = 2_252_800_000 > INT32_MAX
    rows_ffn = 2_200_000
    x = torch.randn((rows_ffn, 384), dtype=torch.bfloat16, device=device) * 0.1
    w = torch.randn((2048, 384), dtype=torch.bfloat16, device=device) * 0.1
    b = torch.zeros(2048, dtype=torch.bfloat16, device=device)
    y = triton_linear_swiglu(x, w, b)
    ref_y = F.silu(F.linear(x[-64:], w[:1024], b[:1024])) * F.linear(x[-64:], w[1024:], b[1024:])
    assert torch.isfinite(y).all().item()
    _assert_close(y[-64:], ref_y, atol=0.02)

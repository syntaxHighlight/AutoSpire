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
    _bucketed_self_attention,
    _readout_buckets,
    packed_scene_readout_attention,
    packed_scene_readout_uses_padding,
)

_MPS_ONLY = (
    pytest.mark.metal,
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal/MPS required"),
)

_GPU_MARKS = (
    _MPS_ONLY
    if torch.backends.mps.is_available()
    else pytest.mark.skipif(not torch.cuda.is_available(), reason="MPS or CUDA GPU required")
)
_GPU_DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cuda")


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


@pytest.mark.parametrize("device,width,expected_layouts", [
    *(pytest.param(torch.device("mps"), width, 1, marks=_MPS_ONLY) for width in range(8, 65, 8)),
    (torch.device("cpu"), 32, 3),
    pytest.param(torch.device("mps"), 12, 3, marks=_MPS_ONLY),
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_scene_self_attention_matches_independent_scenes_and_vjp(
    device: torch.device, width: int, expected_layouts: int, dtype: torch.dtype,
) -> None:
    capacity, heads = 73, 2
    shape = (capacity, heads, width)
    seen_layouts: set[PackedSceneAttention] = set()
    q, k, v, cotangent = (_pattern(shape, step, device=device, dtype=dtype) for step in (7, 41, 83, 23))
    tolerance = 2e-6 if dtype == torch.float32 else 0.004
    for starts in ((0, 33, 33, 38, 38), (0, 0, 5, 40, 73), (0, 0, 0, 0, 0)):
        layout = PackedSceneAttention.for_layout(starts, head_width=width, dtype=dtype, device=device)
        seen_layouts.add(layout)
        offsets = torch.tensor(starts, dtype=torch.int32, device=device)
        output, gradients = _vjp3(layout.bind(offsets), q, k, v, cotangent)
        expected, expected_gradients = _vjp3(
            partial(_reference_self_attention, starts=starts), q, k, v, cotangent,
        )
        for actual, target in zip((output, *gradients), (expected, *expected_gradients), strict=True):
            assert actual.dtype == dtype
            _assert_close(actual, target, atol=tolerance)
            assert torch.all(actual[starts[-1]:] == 0).item()
    assert len(seen_layouts) == expected_layouts


@pytest.mark.parametrize("device", [
    torch.device("cpu"),
    pytest.param(torch.device("cuda"), marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")),
])
def test_cuda_scene_self_attention_batches_variable_lengths_and_preserves_vjp(
    device: torch.device, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rectangles: list[tuple[int, int]] = []
    sdpa = F.scaled_dot_product_attention

    def record_rectangle(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
        attn_mask: torch.Tensor | None = None, scale: float | None = None,
    ) -> torch.Tensor:
        rectangles.append((q.shape[0], q.shape[-2]))
        return sdpa(q, k, v, attn_mask=attn_mask, scale=scale)

    monkeypatch.setattr(torch_scene_attention.F, "scaled_dot_product_attention", record_rectangle)
    lengths = (6, 129, 0, 4, 128, 0, 72, 5, 0)
    starts = tuple(accumulate(lengths, initial=0))
    shape = (starts[-1] + 13, 2, 32)
    q, k, v, seed = (_pattern(shape, step, device=device, dtype=torch.bfloat16) for step in (7, 41, 83, 23))
    attend = _bucketed_self_attention(starts, device=device)

    output, gradients = _vjp3(attend, q, k, v, seed)
    expected, expected_gradients = _vjp3(partial(_reference_self_attention, starts=starts), q, k, v, seed)
    for actual, target in zip((output, *gradients), (expected, *expected_gradients), strict=True):
        assert actual.dtype == torch.bfloat16
        _assert_close(actual, target, atol=0.004)
        assert torch.all(actual[starts[-1]:] == 0).item()
    assert sorted(rectangles) == [(1, 4), (1, 129), (2, 6), (2, 128)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("head_width", [12, 32, 64])
def test_cuda_triton_scene_self_attention_matches_reference_and_vjp(
    dtype: torch.dtype, head_width: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_sdpa(*args: object, **kwargs: object) -> torch.Tensor:
        pytest.fail("CUDA Triton varlen self-attention must not fall back to padded SDPA")

    monkeypatch.setattr(torch_scene_attention.F, "scaled_dot_product_attention", reject_sdpa)
    device = torch.device("cuda")
    lengths = (6, 129, 0, 4, 128, 0, 72, 5, 0)
    starts = tuple(accumulate(lengths, initial=0))
    shape = (starts[-1] + 13, 4, head_width)
    q, k, v, seed = (_pattern(shape, step, device=device, dtype=dtype) for step in (7, 41, 83, 23))
    layout = PackedSceneAttention.for_layout(starts, head_width=head_width, dtype=dtype, device=device)
    assert layout._use_triton
    attend = layout.bind(torch.tensor(starts, dtype=torch.int32, device=device))
    output, gradients = _vjp3(attend, q, k, v, seed)
    expected, expected_gradients = _vjp3(partial(_reference_self_attention, starts=starts), q, k, v, seed)
    tolerance = 2e-5 if dtype == torch.float32 else 0.008
    for actual, target in zip((output, *gradients), (expected, *expected_gradients), strict=True):
        assert actual.dtype == dtype
        _assert_close(actual, target, atol=tolerance)
        assert torch.all(actual[starts[-1]:] == 0).item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_self_attention_preserves_chunk_views_and_vjp(dtype: torch.dtype) -> None:
    device = torch.device("cuda")
    starts = (0, 1, 68, 68, 77)
    packed = _pattern((80, 3 * 2 * 32), 13, device=device, dtype=dtype).requires_grad_()
    q, k, v = (chunk.view(80, 2, 32) for chunk in packed.chunk(3, dim=-1))
    seed = _pattern((80, 2, 64), 19, device=device, dtype=dtype)[..., :32]
    layout = PackedSceneAttention.for_layout(starts, head_width=32, dtype=dtype, device=device)
    attend = layout.bind(torch.tensor(starts, dtype=torch.int32, device=device))
    saved: set[int] = set()

    def record(tensor: torch.Tensor) -> torch.Tensor:
        saved.add(tensor.data_ptr())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        output = attend(q, k, v)
    assert {q.data_ptr(), k.data_ptr(), v.data_ptr()} <= saved
    gradients = torch.autograd.grad(output, (q, k, v), grad_outputs=seed)
    expected, expected_gradients = _vjp3(partial(_reference_self_attention, starts=starts), q, k, v, seed)
    for actual, target in zip((output, *gradients), (expected, *expected_gradients), strict=True):
        _assert_close(actual, target, atol=2e-5 if dtype == torch.float32 else 0.008)


def test_cuda_readout_padding_depends_on_triton_availability(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    assert not packed_scene_readout_uses_padding(57, device=device)
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "0")
    assert packed_scene_readout_uses_padding(57, device=device)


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
    max_queries = max(map(len, selections))
    uses_direct_kernel = (
        (device.type == "mps" and torch.backends.mps.is_available() and max_queries <= 4)
        or (device.type == "cuda" and torch.cuda.is_available())
    )
    if uses_direct_kernel:
        assert not packed_scene_readout_uses_padding(max_queries, device=device)

        def reject_padded_attention(*args: object, **kwargs: object) -> torch.Tensor:
            pytest.fail("Direct GPU readout kernel must attend directly to packed K/V without padded SDPA")

        monkeypatch.setattr(torch_scene_attention.F, "scaled_dot_product_attention", reject_padded_attention)
    else:
        assert packed_scene_readout_uses_padding(max_queries, device=device)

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


@pytest.mark.parametrize("device_type,keys,queries,expected_buckets", [
    ("mps", (193, 8, 59, 21, 32), (2, 1, 2, 4, 3), ((0,), (1, 2, 3, 4))),
    ("cpu", (193, 8, 59, 21, 32), (2, 1, 2, 4, 3), None),
    ("mps", (193, 8, 59, 21, 32), (3, 3, 3, 3, 3), None),
    ("mps", (63, 62), (2, 3), None),
    ("mps", (40, 200, 50, 40), (3, 2, 3, 4), ((0, 2, 3), (1,))),
    ("mps", (80, 80, 80, 80), (2, 6, 2, 2), ((0, 2, 3), (1,))),
])
def test_readout_bucket_heuristic_selects_only_useful_ragged_gpu_splits(
    device_type: str, keys: tuple[int, ...], queries: tuple[int, ...],
    expected_buckets: tuple[tuple[int, ...], tuple[int, ...]] | None,
) -> None:
    key_starts = tuple(accumulate(keys, initial=0))
    query_starts = tuple(accumulate(queries, initial=0))
    assert _readout_buckets(
        key_starts, query_starts, max(queries), device=torch.device(device_type),
    ) == expected_buckets


@pytest.mark.parametrize("device,keys,queries,rectangles", [
    pytest.param(torch.device("mps"), (193, 8, 59, 21, 32), (2, 1, 2, 5, 3), ((2, 2, 193), (3, 5, 32)), marks=_MPS_ONLY),
    (torch.device("cpu"), (193, 8, 59, 21, 32), (2, 1, 2, 5, 3), ((5, 5, 193),)),
    pytest.param(torch.device("mps"), (193, 8, 59, 21, 32), (5, 5, 5, 5, 5), ((5, 5, 193),), marks=_MPS_ONLY),
    pytest.param(torch.device("mps"), (63, 62), (2, 5), ((2, 5, 63),), marks=_MPS_ONLY),
    pytest.param(torch.device("mps"), (40, 200, 50, 40), (3, 2, 3, 5), ((3, 5, 50), (1, 2, 200)), marks=_MPS_ONLY),
    pytest.param(torch.device("mps"), (80, 80, 80, 80), (2, 6, 2, 2), ((3, 2, 80), (1, 6, 80)), marks=_MPS_ONLY),
])
def test_packed_readout_buckets_only_useful_ragged_gpu_layouts(
    device: torch.device, keys: tuple[int, ...], queries: tuple[int, ...],
    rectangles: tuple[tuple[int, int, int], ...], monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[tuple[int, int, int]] = []

    def echo_queries(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: object) -> torch.Tensor:
        observed.append((q.shape[0], q.shape[-2], k.shape[-2]))
        return q

    monkeypatch.setattr(torch_scene_attention.F, "scaled_dot_product_attention", echo_queries)
    key_starts = tuple(accumulate(keys, initial=0))
    query_starts = tuple(accumulate(queries, initial=0))
    q = torch.arange(query_starts[-1], dtype=torch.float32, device=device).reshape(-1, 1, 1)
    kv = torch.zeros((key_starts[-1] + 5, 1, 1), dtype=torch.float32, device=device)
    attend = packed_scene_readout_attention(key_starts, query_starts, device=device)
    assert torch.equal(attend(q, kv, kv), q)
    assert tuple(observed) == rectangles


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("rows,columns", [(32, 64), (64, 32), (64, 64)])
def test_cuda_varlen_fused_delta_handles_partial_tiles_and_strided_cotangents(rows: int, columns: int) -> None:
    from kernels._triton_cuda import AttentionTile, prepare_tiled_attention

    starts = (0, 13, 13, 109, 110, 208)
    device = torch.device("cuda")
    q, k, v, seed = (
        _pattern((213, 3, 64), step, device=device, dtype=torch.bfloat16)[..., :32] for step in (7, 41, 83, 23)
    )
    fn = prepare_tiled_attention(starts, starts, device=device, tile=AttentionTile(rows, columns, 2, 2))()
    output, gradients = _vjp3(fn, q, k, v, seed)
    expected, expected_gradients = _vjp3(partial(_reference_self_attention, starts=starts), q, k, v, seed)
    for actual, target in zip((output, *gradients), (expected, *expected_gradients), strict=True):
        _assert_close(actual, target, atol=0.008)
        assert torch.all(actual[starts[-1]:] == 0).item()

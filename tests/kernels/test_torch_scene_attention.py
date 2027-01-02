"""Scene attention kernel checks with a per-scene FP32 reference."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from itertools import accumulate, pairwise
from math import prod
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from kernels import torch_scene_attention
from kernels.torch_scene_attention import (
    PackedSceneAttention,
    prepare_readout_attention,
)

_GPU_MARKS = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
_CUDA = _GPU_MARKS
_GPU_DEVICE = torch.device("cuda")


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


def test_packed_scene_attention_uses_triton_only_for_cuda_low_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    assert PackedSceneAttention.uses_triton(head_width=64, dtype=torch.bfloat16, device=_GPU_DEVICE)
    assert PackedSceneAttention.uses_triton(head_width=64, dtype=torch.float16, device=_GPU_DEVICE)
    assert not PackedSceneAttention.uses_triton(head_width=64, dtype=torch.float32, device=_GPU_DEVICE)
    assert not PackedSceneAttention.uses_triton(head_width=64, dtype=torch.bfloat16, device=torch.device("cpu"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_width", [12, 32, 64, 128])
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
    tolerance = 0.008 if dtype == torch.bfloat16 else 0.002
    for actual, target in zip((output, *gradients), (expected, *expected_gradients), strict=True):
        assert actual.dtype == dtype
        _assert_close(actual, target, atol=tolerance)
        assert torch.all(actual[starts[-1]:] == 0).item()


@_CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_single_tile_self_vjp_matches_separate_query_and_key_tiles(dtype: torch.dtype) -> None:
    from kernels._triton_attention import prepare_tiled_attention, prepare_tiled_self_attention

    torch.manual_seed(741)
    starts = tuple(accumulate((0, 1, 31, 32, 0, 33, 64, 65, 0, 11), initial=0))
    active = starts[-1]
    packed = torch.randn((active + 7, 3, 6, 64), device="cuda", dtype=dtype)
    packed[active:] = torch.nan
    packed.requires_grad_()
    attend = prepare_tiled_self_attention(starts, device=packed.device)()
    reference = prepare_tiled_attention(starts, starts, device=packed.device)()
    output = attend(packed)
    separate = reference(*packed.unbind(1))
    dy = torch.randn((len(packed), 6, 128), device="cuda", dtype=dtype)[..., ::2]
    (actual,) = torch.autograd.grad(output, packed, dy)
    (expected,) = torch.autograd.grad(separate, packed, dy)
    assert torch.equal(output, separate)
    assert torch.equal(actual, expected)
    assert torch.count_nonzero(actual[active:]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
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
        _assert_close(actual, target, atol=0.008 if dtype == torch.bfloat16 else 0.002)


@pytest.mark.parametrize("device", [
    torch.device("cpu"),
    pytest.param(_GPU_DEVICE, marks=_GPU_MARKS),
])
@pytest.mark.parametrize("dtype,width", [
    (torch.float32, 12),
    (torch.float32, 64),
    (torch.bfloat16, 32),
    (torch.bfloat16, 64),
])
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
        if dtype in (torch.bfloat16, torch.float16) and width % 8 == 0:
            def reject_padded_attention(*args: object, **kwargs: object) -> torch.Tensor:
                pytest.fail("Direct GPU readout kernel must attend directly to packed K/V without padded SDPA")

            monkeypatch.setattr(torch_scene_attention.F, "scaled_dot_product_attention", reject_padded_attention)

    selected = torch.tensor(
        [start + row for start, rows in zip(key_starts[:-1], selections, strict=True) for row in rows],
        dtype=torch.long, device=device,
    )
    shape = (key_starts[-1] + 5, 2, width)
    q, k, v = (_pattern(shape, step, device=device, dtype=dtype) for step in (7, 41, 83))
    seed = _pattern((query_starts[-1], *shape[1:]), 23, device=device, dtype=dtype)
    attend = prepare_readout_attention(key_starts, query_starts, device=device)()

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


def test_varlen_self_attention_matches_reference_with_padding() -> None:
    from kernels.torch_scene_attention import varlen_self_attention

    starts = (0, 5, 5, 13, 16)
    cu = torch.tensor(starts, dtype=torch.int32)
    qkv = _pattern((20, 3, 2, 16), 7, device=torch.device("cpu"), dtype=torch.float32)
    out = varlen_self_attention(qkv, cu, 8)
    expected = _reference_self_attention(*qkv.unbind(1), starts=starts)
    torch.testing.assert_close(out, expected)
    assert torch.all(out[starts[-1]:] == 0).item()
    assert varlen_self_attention(qkv[:0], cu[:1], 0).shape == (0, 2, 16)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_packed_scene_attention_qk_norm_contract_and_nan_tail_safety(dtype: torch.dtype) -> None:
    torch.manual_seed(20261230)
    starts = (0, 7, 7, 19)
    active = starts[-1]
    capacity, heads, width = active + 5, 3, 16
    device = torch.device("cpu")
    attend = PackedSceneAttention.for_layout(starts, head_width=width, dtype=dtype, device=device).bind()
    assert not hasattr(attend, "supports_qk_norm")

    q_norm = torch.nn.RMSNorm(width, eps=1e-5)
    k_norm = torch.nn.RMSNorm(width, eps=1e-5)
    with torch.no_grad():
        q_norm.weight.normal_(1.0, 0.2)
        k_norm.weight.normal_(1.0, 0.2)

    qkv_base = torch.randn((capacity, 3, heads, width), dtype=dtype)
    with pytest.raises(ValueError, match="q_norm and k_norm"):
        attend(qkv_base, q_norm, None)
    with pytest.raises(ValueError, match="q_norm and k_norm"):
        attend(qkv_base, None, k_norm)

    # Reference without padded tail NaNs.
    qkv_ref = qkv_base[:active].clone().requires_grad_()
    qn_ref = torch.nn.RMSNorm(width, eps=1e-5)
    kn_ref = torch.nn.RMSNorm(width, eps=1e-5)
    with torch.no_grad():
        qn_ref.weight.copy_(q_norm.weight)
        kn_ref.weight.copy_(k_norm.weight)
    q_r = F.rms_norm(qkv_ref[:, 0].float(), (width,), qn_ref.weight.float(), 1e-5).to(dtype)
    k_r = F.rms_norm(qkv_ref[:, 1].float(), (width,), kn_ref.weight.float(), 1e-5).to(dtype)
    out_ref = _reference_self_attention(q_r, k_r, qkv_ref[:, 2], starts=starts)

    # Padded tail with NaN must not contaminate output or weight gradients.
    qkv_nan = qkv_base.clone()
    qkv_nan[active:] = float("nan")
    qkv_nan.requires_grad_()
    out_act = attend(qkv_nan, q_norm, k_norm)
    atol, rtol = (2e-6, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    assert torch.isfinite(out_act).all().item()
    assert torch.all(out_act[active:] == 0).item()
    torch.testing.assert_close(out_act[:active], out_ref, atol=atol, rtol=rtol)

    cotangent = torch.randn_like(out_act)
    g_ref = torch.autograd.grad(out_ref, (qkv_ref, qn_ref.weight, kn_ref.weight), cotangent[:active])
    g_act = torch.autograd.grad(out_act, (qkv_nan, q_norm.weight, k_norm.weight), cotangent)
    assert torch.isfinite(g_act[0]).all().item()
    assert torch.all(g_act[0][active:] == 0).item()
    torch.testing.assert_close(g_act[0][:active], g_ref[0], atol=atol, rtol=rtol)
    for ga, gr in zip(g_act[1:], g_ref[1:], strict=True):
        assert torch.isfinite(ga).all().item()
        torch.testing.assert_close(ga, gr, atol=1e-4 if dtype == torch.float32 else 2e-2, rtol=1e-4 if dtype == torch.float32 else 2e-2)

    # Default inplace=False in inference mode must not mutate caller qkv.
    with torch.inference_mode():
        qkv_ro = qkv_base.clone()
        qkv_snap = qkv_ro.clone()
        out_inf = attend(qkv_ro, q_norm, k_norm)
        assert torch.equal(qkv_ro, qkv_snap)
        torch.testing.assert_close(out_inf[:active], out_ref, atol=atol, rtol=rtol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_triton_kernels_handle_offsets_above_int32_max(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure 64-bit pointer arithmetic prevents int32 wraparound on large critic batches (>1.86M rows)."""
    device = torch.device("cuda")
    if torch.cuda.get_device_properties(device).total_memory < 16 * (1024**3):
        pytest.skip("Requires >=16 GiB VRAM for >2^31 element-offset regression test")
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")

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


def _assert_tile_table_covers_every_token_once(
    starts: tuple[int, ...], scene_ids: torch.Tensor, tile_starts: torch.Tensor, block: int,
) -> None:
    covered: list[int] = []
    for scene, t_start in zip(scene_ids.tolist(), tile_starts.tolist(), strict=True):
        s_begin, s_end = starts[scene], starts[scene + 1]
        assert s_begin <= t_start < s_end
        assert (t_start - s_begin) % block == 0
        covered.extend(range(t_start, min(t_start + block, s_end)))
    assert covered == list(range(starts[-1]))


def test_prepared_scene_attention_keeps_tile_tables_consistent_on_fallback(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    triton_attn = import_triton_module("kernels._triton_attention")
    monkeypatch.setattr(
        triton_attn, "pack_indices_to_device",
        lambda arrays, _dev, dtype=torch.int32: tuple(torch.as_tensor(a, dtype=dtype) for a in arrays),
    )

    recorded_self: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Any]] = []
    monkeypatch.setattr(
        triton_attn._TritonSceneAttentionFn, "apply",
        staticmethod(lambda qkv, _off, qs, qst, ks, kst, _act, tile: (
            recorded_self.append((qs, qst, ks, kst, tile)) or torch.zeros_like(qkv[:, 0])
        )),
    )

    starts = tuple(accumulate((6, 129, 0, 4, 128, 0, 72, 5, 0), initial=0))
    attend_self = triton_attn.prepare_tiled_self_attention(starts, device=_GPU_DEVICE)()
    attend_self(torch.zeros((starts[-1], 3, 6, 64), dtype=torch.bfloat16, requires_grad=True))
    attend_self(torch.zeros((starts[-1], 3, 6, 64), dtype=torch.float16, requires_grad=True))
    attend_self(torch.zeros((starts[-1], 3, 4, 128), dtype=torch.bfloat16, requires_grad=True))

    assert [item[4] for item in recorded_self] == [triton_attn.AttentionTile(32, 32, 4, 3)] * 3
    for qs, qst, ks, kst, tile in recorded_self:
        _assert_tile_table_covers_every_token_once(starts, qs, qst, tile.rows)
        _assert_tile_table_covers_every_token_once(starts, ks, kst, tile.columns)

    recorded_readout: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Any]] = []
    monkeypatch.setattr(
        triton_attn._TritonTiledReadoutFn, "apply",
        staticmethod(lambda q, _k, _v, _qo, _ko, qs, qst, ks, kst, _aq, _ak, tile: (
            recorded_readout.append((qs, qst, ks, kst, tile)) or torch.zeros_like(q)
        )),
    )

    q_starts = tuple(accumulate((1, 1, 0, 1, 17, 0, 3, 1, 0), initial=0))
    attend_readout = triton_attn.prepare_tiled_attention(q_starts, starts, device=_GPU_DEVICE)()
    q_bf16 = torch.zeros((q_starts[-1], 6, 64), dtype=torch.bfloat16, requires_grad=True)
    kv_bf16 = torch.zeros((starts[-1], 6, 64), dtype=torch.bfloat16)
    attend_readout(q_bf16, kv_bf16, kv_bf16)
    attend_readout(q_bf16.half(), kv_bf16.half(), kv_bf16.half())

    assert [item[4] for item in recorded_readout] == [triton_attn.AttentionTile(32, 32, 4, 3)] * 2
    for qs, qst, ks, kst, tile in recorded_readout:
        _assert_tile_table_covers_every_token_once(q_starts, qs, qst, tile.rows)
        _assert_tile_table_covers_every_token_once(starts, ks, kst, tile.columns)

    # _tiled_forward fails fast on FP32 inputs (Triton kernels are narrowed to BF16/FP16).
    q_fp32 = torch.zeros((4, 2, 32), dtype=torch.float32)
    offs = torch.tensor([0, 4], dtype=torch.int32)
    z = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(ValueError, match="requires bfloat16 or float16"):
        triton_attn._tiled_forward(
            q_fp32, q_fp32, q_fp32, offs, offs, z, z, triton_attn._LEARNER_TILE, tile_count=1, padded=False,
        )


def test_triton_attention_skips_lse_allocation_and_store_on_no_grad(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    triton_attn = import_triton_module("kernels._triton_attention")
    learner = import_triton_module("kernels._triton_learner")
    monkeypatch.setattr(
        triton_attn, "pack_indices_to_device",
        lambda arrays, _dev, dtype=torch.int32: tuple(torch.as_tensor(a, dtype=dtype) for a in arrays),
    )

    # 1. Verify _tiled_forward directly: store_lse=False skips LSE allocation and passes STORE_LSE=False.
    kernel_calls: list[dict[str, Any]] = []

    class _FakeKernel:
        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
            def _launch(*args: Any, **kwargs: Any) -> None:
                kernel_calls.append({"grid": grid, "args": args, "kwargs": kwargs})
            return _launch

    monkeypatch.setattr(triton_attn, "_triton_scene_attn_fwd", _FakeKernel())

    q = torch.zeros((10, 4, 64), dtype=torch.bfloat16)
    k = torch.zeros((10, 4, 64), dtype=torch.bfloat16)
    v = torch.zeros((10, 4, 64), dtype=torch.bfloat16)
    offs = torch.tensor([0, 4, 10], dtype=torch.int32)
    q_scene = torch.tensor([0, 1], dtype=torch.int32)
    q_start = torch.tensor([0, 4], dtype=torch.int32)

    out_no_lse, lse_none = triton_attn._tiled_forward(
        q, k, v, offs, offs, q_scene, q_start, triton_attn._LEARNER_TILE,
        tile_count=2, padded=False, store_lse=False,
    )
    assert lse_none is None
    assert len(kernel_calls) == 1
    assert kernel_calls[-1]["kwargs"]["STORE_LSE"] is False
    # Dummy LSE pointer aliases `out` with (0, 0) strides.
    assert kernel_calls[-1]["args"][3] is out_no_lse
    assert kernel_calls[-1]["args"][4] is out_no_lse
    assert kernel_calls[-1]["args"][21:23] == (0, 0)

    out_with_lse, lse_tensor = triton_attn._tiled_forward(
        q, k, v, offs, offs, q_scene, q_start, triton_attn._LEARNER_TILE,
        tile_count=2, padded=False, store_lse=True,
    )
    assert lse_tensor is not None
    assert lse_tensor.shape == (10, 4)
    assert lse_tensor.dtype == torch.float32
    assert kernel_calls[-1]["kwargs"]["STORE_LSE"] is True
    assert kernel_calls[-1]["args"][3] is out_with_lse
    assert kernel_calls[-1]["args"][4] is lse_tensor
    assert kernel_calls[-1]["args"][21:23] == lse_tensor.stride()

    # 1b. Verify _q1_readout_forward directly: store_lse=False skips LSE allocation and aliases out.
    q1_kernel_calls: list[dict[str, Any]] = []

    class _FakeQ1Kernel:
        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
            def _launch(*args: Any, **kwargs: Any) -> None:
                q1_kernel_calls.append({"grid": grid, "args": args, "kwargs": kwargs})
            return _launch

    monkeypatch.setattr(triton_attn, "_triton_q1_readout_fwd", _FakeQ1Kernel())
    q1 = torch.zeros((2, 4, 64), dtype=torch.bfloat16)
    q1_offs = torch.tensor([0, 1, 2], dtype=torch.int32)

    q1_out_no_lse, q1_lse_none = triton_attn._q1_readout_forward(
        q1, k, v, q1_offs, offs, num_scenes=2, padded=False, store_lse=False,
    )
    assert q1_lse_none is None
    assert len(q1_kernel_calls) == 1
    assert q1_kernel_calls[-1]["grid"] == (2, 4)
    assert q1_kernel_calls[-1]["kwargs"]["STORE_LSE"] is False
    assert q1_kernel_calls[-1]["args"][3] is q1_out_no_lse
    assert q1_kernel_calls[-1]["args"][4] is q1_out_no_lse
    assert q1_kernel_calls[-1]["args"][19:21] == (0, 0)

    q1_out_with_lse, q1_lse_tensor = triton_attn._q1_readout_forward(
        q1, k, v, q1_offs, offs, num_scenes=2, padded=False, store_lse=True,
    )
    assert q1_lse_tensor is not None
    assert q1_lse_tensor.shape == (2, 4) and q1_lse_tensor.dtype == torch.float32
    assert q1_kernel_calls[-1]["kwargs"]["STORE_LSE"] is True
    assert q1_kernel_calls[-1]["args"][3] is q1_out_with_lse
    assert q1_kernel_calls[-1]["args"][4] is q1_lse_tensor
    assert q1_kernel_calls[-1]["args"][19:21] == q1_lse_tensor.stride()

    with pytest.raises(ValueError, match="requires bfloat16 or float16"):
        triton_attn._q1_readout_forward(
            q1.float(), k.float(), v.float(), q1_offs, offs, num_scenes=2, padded=False, store_lse=False,
        )

    # 2. Verify store_lse propagation across prepare_tiled_self_attention, QK-norm,
    #    prepare_tiled_attention (both tiled readout and Q=1 readout), and direct Function.apply().
    recorded_store_lse: list[bool] = []
    recorded_q1_store_lse: list[bool] = []
    orig_tiled_forward = triton_attn._tiled_forward
    orig_q1_forward = triton_attn._q1_readout_forward

    def _spy_tiled_forward(*args: Any, store_lse: bool = True, **kwargs: Any) -> Any:
        recorded_store_lse.append(store_lse)
        return orig_tiled_forward(*args, store_lse=store_lse, **kwargs)

    def _spy_q1_forward(*args: Any, store_lse: bool = True, **kwargs: Any) -> Any:
        recorded_q1_store_lse.append(store_lse)
        return orig_q1_forward(*args, store_lse=store_lse, **kwargs)

    monkeypatch.setattr(triton_attn, "_tiled_forward", _spy_tiled_forward)
    monkeypatch.setattr(triton_attn, "_q1_readout_forward", _spy_q1_forward)
    monkeypatch.setattr(
        learner, "qk_rms_norm_split_fwd",
        lambda qkv, *_args, **_kwargs: torch.zeros((qkv.shape[0], 2, qkv.shape[2], qkv.shape[3]), dtype=qkv.dtype),
    )
    monkeypatch.setattr(learner, "qk_rms_norm", lambda qkv, *_args, **_kwargs: qkv)

    monkeypatch.delenv("AUTOSPIRE_Q1_READOUT_KERNEL", raising=False)
    starts = (0, 4, 10)
    q_starts_q1 = (0, 1, 2)
    q_starts_tiled = (0, 2, 4)
    attend_self = triton_attn.prepare_tiled_self_attention(starts, device=_GPU_DEVICE)()
    attend_q1 = triton_attn.prepare_tiled_attention(q_starts_q1, starts, device=_GPU_DEVICE)()
    attend_readout = triton_attn.prepare_tiled_attention(q_starts_tiled, starts, device=_GPU_DEVICE)()
    q_norm = torch.nn.RMSNorm(64, eps=1e-5)
    k_norm = torch.nn.RMSNorm(64, eps=1e-5)

    qkv_nograd = torch.zeros((10, 3, 4, 64), dtype=torch.bfloat16)
    qkv_grad = torch.zeros((10, 3, 4, 64), dtype=torch.bfloat16, requires_grad=True)
    q_q1_nograd = torch.zeros((2, 4, 64), dtype=torch.bfloat16)
    q_q1_grad = torch.zeros((2, 4, 64), dtype=torch.bfloat16, requires_grad=True)
    q_ro_nograd = torch.zeros((4, 4, 64), dtype=torch.bfloat16)
    q_ro_grad = torch.zeros((4, 4, 64), dtype=torch.bfloat16, requires_grad=True)
    kv_ro_nograd = torch.zeros((10, 4, 64), dtype=torch.bfloat16)

    # Grad enabled, inputs do not require grad -> store_lse=False.
    recorded_store_lse.clear()
    recorded_q1_store_lse.clear()
    attend_self(qkv_nograd)
    attend_readout(q_ro_nograd, kv_ro_nograd, kv_ro_nograd)
    attend_q1(q_q1_nograd, kv_ro_nograd, kv_ro_nograd)
    assert recorded_store_lse == [False, False]
    assert recorded_q1_store_lse == [False]

    # torch.no_grad() even when inputs require grad -> store_lse=False for all paths.
    recorded_store_lse.clear()
    recorded_q1_store_lse.clear()
    with torch.no_grad():
        attend_self(qkv_grad)
        attend_self(qkv_grad, q_norm, k_norm)
        attend_self(qkv_grad, q_norm, k_norm, inplace=True)
        attend_readout(q_ro_grad, kv_ro_nograd, kv_ro_nograd)
        attend_q1(q_q1_grad, kv_ro_nograd, kv_ro_nograd)
    assert recorded_store_lse == [False, False, False, False]
    assert recorded_q1_store_lse == [False]

    # torch.inference_mode() -> store_lse=False for all paths.
    recorded_store_lse.clear()
    recorded_q1_store_lse.clear()
    with torch.inference_mode():
        attend_self(qkv_nograd)
        attend_self(qkv_nograd, q_norm, k_norm)
        attend_readout(q_ro_nograd, kv_ro_nograd, kv_ro_nograd)
        attend_q1(q_q1_nograd, kv_ro_nograd, kv_ro_nograd)
    assert recorded_store_lse == [False, False, False]
    assert recorded_q1_store_lse == [False]

    # Grad enabled with requires_grad=True -> store_lse=True for all paths.
    recorded_store_lse.clear()
    recorded_q1_store_lse.clear()
    out_s = attend_self(qkv_grad)
    out_qkn = attend_self(qkv_grad, q_norm, k_norm)
    out_ro = attend_readout(q_ro_grad, kv_ro_nograd, kv_ro_nograd)
    out_q1 = attend_q1(q_q1_grad, kv_ro_nograd, kv_ro_nograd)
    assert out_s.requires_grad and out_qkn.requires_grad and out_ro.requires_grad and out_q1.requires_grad
    assert recorded_store_lse == [True, True, True]
    assert recorded_q1_store_lse == [True]

    # Direct Function.apply() with no grad-requiring inputs -> store_lse=False.
    recorded_store_lse.clear()
    triton_attn._TritonSceneAttentionFn.apply(
        qkv_nograd, offs, q_scene, q_start, q_scene, q_start, 10, triton_attn._LEARNER_TILE,
    )
    triton_attn._TritonSceneAttentionQKNormFn.apply(
        qkv_nograd, q_norm.weight.detach(), k_norm.weight.detach(), 1e-5, 1e-5,
        offs, q_scene, q_start, q_scene, q_start, 10, triton_attn._LEARNER_TILE,
    )
    triton_attn._TritonTiledReadoutFn.apply(
        q_ro_nograd, kv_ro_nograd, kv_ro_nograd,
        torch.tensor(q_starts_tiled, dtype=torch.int32), offs,
        q_scene, torch.tensor([0, 2], dtype=torch.int32), q_scene, q_start,
        4, 10, triton_attn._SHORT_QUERY_TILE,
    )
    assert recorded_store_lse == [False, False, False]


def test_triton_readout_selects_short_query_tile_for_short_queries(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    triton_attn = import_triton_module("kernels._triton_attention")
    monkeypatch.setattr(
        triton_attn, "pack_indices_to_device",
        lambda arrays, _dev, dtype=torch.int32: tuple(torch.as_tensor(a, dtype=dtype) for a in arrays),
    )

    recorded: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Any]] = []
    recorded_q1: list[tuple[int, int]] = []
    monkeypatch.setattr(
        triton_attn._TritonTiledReadoutFn, "apply",
        staticmethod(lambda q, _k, _v, _qo, _ko, qs, qst, ks, kst, _aq, _ak, tile: (
            recorded.append((qs, qst, ks, kst, tile)) or torch.zeros_like(q)
        )),
    )
    monkeypatch.setattr(
        triton_attn._TritonQ1ReadoutFn, "apply",
        staticmethod(lambda q, _k, _v, _qo, _ko, num_scenes, q_active: (
            recorded_q1.append((num_scenes, q_active)) or torch.zeros_like(q)
        )),
    )

    key_starts = tuple(accumulate((5, 70, 0, 130, 64), initial=0))
    kv = torch.zeros((key_starts[-1], 4, 64), dtype=torch.bfloat16)

    # Default AUTOSPIRE_Q1_READOUT_KERNEL=1 routes max_q == 1 to the dedicated Q=1 readout kernel.
    monkeypatch.delenv("AUTOSPIRE_Q1_READOUT_KERNEL", raising=False)
    q1_starts = (0, 1, 2, 2, 3, 4)
    attend_q1 = triton_attn.prepare_tiled_attention(q1_starts, key_starts, device=_GPU_DEVICE)()
    attend_q1(torch.zeros((q1_starts[-1], 4, 64), dtype=torch.bfloat16, requires_grad=True), kv, kv)
    assert recorded_q1 == [(5, 4)] and not recorded

    # Disabling AUTOSPIRE_Q1_READOUT_KERNEL routes max_q == 1 back to tiled _SHORT_QUERY_TILE.
    monkeypatch.setenv("AUTOSPIRE_Q1_READOUT_KERNEL", "0")
    recorded_q1.clear()
    cases = [
        # Critic readout with Q1 kernel disabled: q_len = 1 per scene -> _SHORT_QUERY_TILE
        ((0, 1, 2, 2, 3, 4), triton_attn._SHORT_QUERY_TILE),
        # Short queries: q_len = 4 per scene -> _SHORT_QUERY_TILE
        ((0, 4, 8, 8, 12, 16), triton_attn._SHORT_QUERY_TILE),
        # Boundary max_q = 16 -> _SHORT_QUERY_TILE
        ((0, 0, 16, 16, 20, 21), triton_attn._SHORT_QUERY_TILE),
        # Above threshold max_q = 17 -> _LEARNER_TILE
        ((0, 1, 18, 18, 20, 21), triton_attn._LEARNER_TILE),
        # All-empty queries max_q = 0 -> _LEARNER_TILE
        ((0, 0, 0, 0, 0, 0), triton_attn._LEARNER_TILE),
    ]
    for q_starts, expected_tile in cases:
        recorded.clear()
        attend = triton_attn.prepare_tiled_attention(q_starts, key_starts, device=_GPU_DEVICE)()
        q = torch.zeros((q_starts[-1], 4, 64), dtype=torch.bfloat16, requires_grad=True)
        attend(q, kv, kv)
        assert len(recorded) == 1
        qs, qst, ks, kst, tile = recorded[0]
        assert tile == expected_tile
        _assert_tile_table_covers_every_token_once(q_starts, qs, qst, tile.rows)
        _assert_tile_table_covers_every_token_once(key_starts, ks, kst, tile.columns)
    assert not recorded_q1

    # Explicit tile overrides automatic selection (including Q=1 fast path when enabled).
    monkeypatch.setenv("AUTOSPIRE_Q1_READOUT_KERNEL", "1")
    recorded.clear()
    custom_tile = triton_attn.AttentionTile(rows=32, columns=32, warps=4, stages=2)
    attend_custom = triton_attn.prepare_tiled_attention(
        (0, 1, 2, 2, 3, 4), key_starts, device=_GPU_DEVICE, tile=custom_tile,
    )()
    attend_custom(torch.zeros((4, 4, 64), dtype=torch.bfloat16, requires_grad=True), kv, kv)
    assert recorded[0][4] == custom_tile
    assert not recorded_q1


def test_prepare_readout_attention_cpu_boundaries_and_cuda_dispatch(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. CPU boundary behavior: empty key scene, empty query scene, trailing padded rows, and all-empty queries.
    key_starts = (0, 4, 4, 9)
    query_starts = (0, 2, 3, 3)  # scene 0: 2q/4k, scene 1: 1q/0k (empty key -> zeros), scene 2: 0q/5k
    heads, width = 2, 16
    q = _pattern((query_starts[-1] + 2, heads, width), 11, device=torch.device("cpu"), dtype=torch.float32)
    k = _pattern((key_starts[-1] + 3, heads, width), 23, device=torch.device("cpu"), dtype=torch.float32)
    v = _pattern((key_starts[-1] + 3, heads, width), 37, device=torch.device("cpu"), dtype=torch.float32)
    cotangent = _pattern(q.shape, 41, device=torch.device("cpu"), dtype=torch.float32)

    prepared = prepare_readout_attention(key_starts, query_starts, device=torch.device("cpu"))
    out1, grads1 = _vjp3(prepared(), q, k, v, cotangent)
    out2 = prepared()(q, k, v)
    torch.testing.assert_close(out1, out2, rtol=0, atol=0)
    # Scene 1 (row 2) had empty keys -> exact zero output; padded rows [3:] -> exact zero output & zero grad.
    assert torch.count_nonzero(out1[2]) == 0
    assert torch.count_nonzero(out1[3:]) == 0
    assert torch.count_nonzero(grads1[0][2:]) == 0
    assert torch.count_nonzero(grads1[1][4:]) == 0
    assert torch.count_nonzero(grads1[2][4:]) == 0

    # All-empty queries with padded query buffer return exact zero tensor with matching shape.
    empty_attend = prepare_readout_attention((0, 3, 6), (0, 0, 0), device=torch.device("cpu"))()
    q_pad_only = torch.randn((4, heads, width), dtype=torch.float32)
    out_empty = empty_attend(q_pad_only, k[:6], v[:6])
    assert out_empty.shape == q_pad_only.shape and torch.count_nonzero(out_empty) == 0

    # 2. CUDA dispatch contract: BF16/FP16 route to Triton, FP32 falls back to _segmented_sdpa,
    #    and AUTOSPIRE_CUDA_TRITON_KERNELS=0 skips prepare_tiled_attention altogether.
    triton_attn = import_triton_module("kernels._triton_attention")
    prepare_calls: list[tuple[tuple[int, ...], tuple[int, ...], torch.device]] = []
    triton_calls: list[torch.dtype] = []

    def _fake_prepare(q_st: tuple[int, ...], k_st: tuple[int, ...], *, device: torch.device) -> Any:
        prepare_calls.append((q_st, k_st, device))

        def _bind() -> Any:
            def _attend(qq: torch.Tensor, _kk: torch.Tensor, _vv: torch.Tensor) -> torch.Tensor:
                triton_calls.append(qq.dtype)
                return torch.full_like(qq, 9.0)
            return _attend

        return _bind

    monkeypatch.setattr(triton_attn, "prepare_tiled_attention", _fake_prepare)
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")

    ks = (0, 3, 7)
    qs = (0, 1, 2)
    bind_cuda = prepare_readout_attention(ks, qs, device=_GPU_DEVICE)
    assert prepare_calls == [(qs, ks, _GPU_DEVICE)]
    attend_cuda = bind_cuda()

    q_bf16 = torch.randn((2, 2, 16), dtype=torch.bfloat16)
    kv_bf16 = torch.randn((7, 2, 16), dtype=torch.bfloat16)
    assert torch.all(attend_cuda(q_bf16, kv_bf16, kv_bf16) == 9.0)
    assert torch.all(attend_cuda(q_bf16.half(), kv_bf16.half(), kv_bf16.half()) == 9.0)
    assert triton_calls == [torch.bfloat16, torch.float16]

    # FP32 on CUDA must bypass Triton and match _segmented_sdpa directly.
    q_f32 = q_bf16.float()
    kv_f32 = kv_bf16.float()
    out_f32 = attend_cuda(q_f32, kv_f32, kv_f32)
    expected_f32 = torch_scene_attention._segmented_sdpa(q_f32, kv_f32, kv_f32, qs, ks)
    torch.testing.assert_close(out_f32, expected_f32, rtol=0, atol=0)
    assert triton_calls == [torch.bfloat16, torch.float16]

    # AUTOSPIRE_CUDA_TRITON_KERNELS=0 must not invoke prepare_tiled_attention.
    prepare_calls.clear()
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "0")
    attend_disabled = prepare_readout_attention(ks, qs, device=_GPU_DEVICE)()
    assert not prepare_calls
    out_disabled = attend_disabled(q_bf16, kv_bf16, kv_bf16)
    expected_bf16 = torch_scene_attention._segmented_sdpa(q_bf16, kv_bf16, kv_bf16, qs, ks)
    torch.testing.assert_close(out_disabled, expected_bf16, rtol=0, atol=0)


@_CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_width", [32, 64, 128])
def test_cuda_triton_no_grad_store_lse_false_matches_store_lse_true(
    dtype: torch.dtype, head_width: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kernels._triton_attention import prepare_tiled_attention, prepare_tiled_self_attention

    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    device = torch.device("cuda")
    starts = tuple(accumulate((5, 67, 0, 19, 129), initial=0))
    active = starts[-1]
    padded_rows = active + 7
    heads = 4

    qkv_base = _pattern((padded_rows, 3, heads, head_width), 11, device=device, dtype=dtype)
    attend_self = prepare_tiled_self_attention(starts, device=device)()

    # 1. Self-attention (no QK-norm)
    out_grad = attend_self(qkv_base.clone().requires_grad_()).detach()
    with torch.no_grad():
        out_nograd = attend_self(qkv_base.clone().requires_grad_())
    out_reqfalse = attend_self(qkv_base.clone())
    assert torch.equal(out_nograd, out_grad)
    assert torch.equal(out_reqfalse, out_grad)

    # 2. Self-attention with QK-norm (inplace=False and inplace=True)
    q_norm = torch.nn.RMSNorm(head_width, eps=1e-5, device=device)
    k_norm = torch.nn.RMSNorm(head_width, eps=1e-5, device=device)
    with torch.no_grad():
        q_norm.weight.copy_(_pattern((head_width,), 13, device=device, dtype=torch.float32) + 1.0)
        k_norm.weight.copy_(_pattern((head_width,), 17, device=device, dtype=torch.float32) + 1.0)
    out_qkn_grad = attend_self(qkv_base.clone().requires_grad_(), q_norm, k_norm).detach()
    with torch.no_grad():
        out_qkn_nograd = attend_self(qkv_base.clone(), q_norm, k_norm)
        out_qkn_inplace = attend_self(qkv_base.clone(), q_norm, k_norm, inplace=True)
    assert torch.equal(out_qkn_nograd, out_qkn_grad)
    assert torch.equal(out_qkn_inplace, out_qkn_grad)

    # 3. Readout attention (short-query q_len=1, q_len=4, and regular q_len=20)
    k_base = _pattern((padded_rows, heads, head_width), 29, device=device, dtype=dtype)
    v_base = _pattern((padded_rows, heads, head_width), 37, device=device, dtype=dtype)
    for q_lens in ((1, 1, 0, 1, 1), (4, 4, 0, 4, 4), (3, 20, 0, 7, 18)):
        q_starts = tuple(accumulate(q_lens, initial=0))
        q_base = _pattern((q_starts[-1] + 3, heads, head_width), 19, device=device, dtype=dtype)
        attend_ro = prepare_tiled_attention(q_starts, starts, device=device)()
        ro_grad = attend_ro(q_base.clone().requires_grad_(), k_base.clone(), v_base.clone()).detach()
        with torch.no_grad():
            ro_nograd = attend_ro(q_base.clone().requires_grad_(), k_base.clone(), v_base.clone())
        ro_reqfalse = attend_ro(q_base.clone(), k_base.clone(), v_base.clone())
        assert torch.equal(ro_nograd, ro_grad)
        assert torch.equal(ro_reqfalse, ro_grad)


@_CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_width", [32, 64, 128])
@pytest.mark.parametrize("q_len", [1, 4])
def test_cuda_triton_short_query_readout_fwd_and_bwd_matches_reference(
    dtype: torch.dtype, head_width: int, q_len: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kernels._triton_attention import prepare_tiled_attention

    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    device = torch.device("cuda")
    key_lengths = (1, 15, 64, 0, 73, 131, 5)
    key_starts = tuple(accumulate(key_lengths, initial=0))
    query_lengths = tuple(0 if k_len == 0 else q_len for k_len in key_lengths)
    query_starts = tuple(accumulate(query_lengths, initial=0))

    heads = 4
    q = _pattern((query_starts[-1] + 5, heads, head_width), 7, device=device, dtype=dtype)
    k = _pattern((key_starts[-1] + 7, heads, head_width), 41, device=device, dtype=dtype)
    v = _pattern((key_starts[-1] + 7, heads, head_width), 83, device=device, dtype=dtype)
    cotangent = _pattern(q.shape, 23, device=device, dtype=dtype)

    attend = prepare_tiled_attention(query_starts, key_starts, device=device)()

    def reference(queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        outputs: list[torch.Tensor] = []
        scale = head_width ** -0.5
        for (qs, qe), (ks, ke) in zip(pairwise(query_starts), pairwise(key_starts), strict=True):
            if qs == qe:
                continue
            if ks == ke:
                outputs.append(torch.zeros_like(queries[qs:qe]))
                continue
            qi = queries[qs:qe].float().transpose(0, 1)
            ki = keys[ks:ke].float().transpose(0, 1)
            vi = values[ks:ke].float().transpose(0, 1)
            probs = F.softmax((qi @ ki.transpose(-2, -1)) * scale, dim=-1)
            outputs.append((probs @ vi).transpose(0, 1).to(dtype))
        tail = torch.zeros((queries.shape[0] - query_starts[-1], heads, head_width), dtype=dtype, device=device)
        return torch.cat([*outputs, tail], dim=0)

    output, grads = _vjp3(attend, q, k, v, cotangent)
    expected, expected_grads = _vjp3(reference, q, k, v, cotangent)

    tolerance = 0.008 if dtype == torch.bfloat16 else 0.002
    for actual, target in zip((output, *grads), (expected, *expected_grads), strict=True):
        assert actual.dtype == dtype
        _assert_close(actual, target, atol=tolerance)
    assert torch.all(output[query_starts[-1]:] == 0).item()
    assert torch.all(grads[0][query_starts[-1]:] == 0).item()
    assert torch.all(grads[1][key_starts[-1]:] == 0).item()
    assert torch.all(grads[2][key_starts[-1]:] == 0).item()


@_CUDA
def test_static_scene_attention_rebuilds_tiles_on_each_graph_replay() -> None:
    from kernels._triton_attention import _bind_static_self_attention, prepare_tiled_self_attention
    from kernels.torch_device import cuda_graph_capture

    device = _GPU_DEVICE
    layouts = (
        (0, 0, 31, 63, 96, 161),
        (0, 128, 128, 161, 161, 161),
        (0, 1, 2, 3, 4, 192),
        (0, 0, 0, 0, 0, 0),
    )
    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
        offsets = torch.tensor(layouts[0], device=device, dtype=torch.int32)
        qkv = _pattern((192, 3, 4, 64), 19, device=device)
        _bind_static_self_attention(offsets, len(qkv))(qkv)
        graph = torch.cuda.CUDAGraph()
        with cuda_graph_capture(), torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            actual = _bind_static_self_attention(offsets, len(qkv))(qkv)
        for starts in layouts:
            offsets.copy_(torch.tensor(starts, device=device, dtype=torch.int32))
            qkv.copy_(_pattern(tuple(qkv.shape), 29, device=device))
            qkv[starts[-1]:].fill_(float("nan"))
            graph.replay()
            expected = prepare_tiled_self_attention(starts, device=device)()(qkv)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert torch.count_nonzero(actual[starts[-1]:]) == 0

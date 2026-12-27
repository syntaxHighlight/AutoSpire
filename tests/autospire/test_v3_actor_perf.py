"""Unit tests for Wave 1 Slice B: Actor Triton kernels, SceneEncoder masked scatter,
grouped single-pass static Scene ActionHead, and ActorGraph D2H / bucket ordering.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Callable, Iterator
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from autospire.config import CharacterExpertsConfig, SceneExpertsConfig
from autospire.recipes import RecipeRelation
from autospire.representation.scene_layout import SceneEncoding
from autospire.representation.scene_schema import OPERATIONS, ROLES, SCENE_KINDS
from autospire.torch_model.action_head import (
    ActionHead,
    FrozenSceneActionHeads,
    _score_static_scene_heads_grouped,
    score_static_scene_heads,
)
from autospire.torch_model.actor_graph import ActorGraphs, StaticRoot, _Captured
from autospire.torch_model.sampling_policy import SamplingPolicy
from autospire.torch_model.scene_encoder import PreparedScene, SceneEncoder
from autospire.torch_model.static_buckets import ACTOR_GRAPH_BUCKETS
from autospire.torch_model.visible_round import VisibleRound

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture
def load_triton_module(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], Any]]:
    triton_missing = importlib.util.find_spec("triton") is None
    before = {name for name in sys.modules if name.startswith("kernels._triton_")}

    def _load(module_name: str) -> Any:
        if triton_missing and "triton" not in sys.modules:
            triton_stub: Any = ModuleType("triton")
            tl_stub: Any = ModuleType("triton.language")
            triton_stub.jit = lambda fn: fn
            triton_stub.next_power_of_2 = lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length()
            triton_stub.cdiv = lambda a, b: (a + b - 1) // b

            class _Constexpr:
                def __init__(self, value: Any = None) -> None:
                    self.value = value

            tl_stub.constexpr = _Constexpr
            triton_stub.language = tl_stub
            monkeypatch.setitem(sys.modules, "triton", triton_stub)
            monkeypatch.setitem(sys.modules, "triton.language", tl_stub)
        return importlib.import_module(module_name)

    yield _load
    if triton_missing:
        for name in list(sys.modules):
            if name.startswith("kernels._triton_") and name not in before:
                sys.modules.pop(name, None)


# ---------------------------------------------------------------------------
# 1. Triton grouped linear by-row & deduplication contracts
# ---------------------------------------------------------------------------


def test_grouped_linear_by_row_cpu_contracts(
    load_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    triton_cuda = load_triton_module("kernels._triton_cuda")
    launches: list[tuple[tuple[int, int], tuple[Any, ...], dict[str, Any]]] = []

    class _FakeKernel:
        def __getitem__(self, grid: tuple[int, int]) -> Callable[..., None]:
            def _launch(*args: Any, **kwargs: Any) -> None:
                launches.append((grid, args, kwargs))

            return _launch

    monkeypatch.setattr(triton_cuda, "_triton_grouped_linear_by_row_fwd", _FakeKernel())

    x0 = torch.empty((0, 64), dtype=torch.bfloat16)
    w_t = torch.empty((4, 64, 128), dtype=torch.bfloat16)
    r0 = torch.empty((0,), dtype=torch.int32)
    assert triton_cuda.triton_grouped_linear_by_row(x0, w_t, r0).shape == (0, 128)
    assert triton_cuda.triton_grouped_linear_swiglu_by_row(x0, w_t, r0).shape == (0, 64)
    assert not launches

    with pytest.raises(ValueError, match="bfloat16"):
        triton_cuda.triton_grouped_linear_swiglu_by_row(x0.float(), w_t.float(), r0)
    with pytest.raises(ValueError, match="even"):
        triton_cuda.triton_grouped_linear_swiglu_by_row(
            x0, torch.empty((4, 64, 127), dtype=torch.bfloat16), r0,
        )
    with pytest.raises(ValueError, match="at least 4 experts"):
        triton_cuda.triton_grouped_linear_by_row(x0, torch.empty((2, 64, 128), dtype=torch.bfloat16), r0, num_experts=4)

    x = torch.zeros((19, 64), dtype=torch.bfloat16)
    row_exp = (torch.arange(38, dtype=torch.int32) % 4)[::2]
    assert not row_exp.is_contiguous()
    out_lin = triton_cuda.triton_grouped_linear_by_row(x, w_t, row_exp, num_experts=4)
    out_swi = triton_cuda.triton_grouped_linear_swiglu_by_row(x, w_t, row_exp, num_experts=4)
    assert out_lin.shape == (19, 128)
    assert out_swi.shape == (19, 64)
    assert len(launches) == 2
    assert launches[0][1][2].is_contiguous()
    assert launches[0][2]["NUM_EXPERTS"] == 4 and launches[0][2]["SWIGLU"] is False
    assert launches[1][1][2].is_contiguous()
    assert launches[1][2]["NUM_EXPERTS"] == 4 and launches[1][2]["SWIGLU"] is True


@_CUDA
@torch.inference_mode()
def test_cuda_grouped_linear_deduplicates_repeated_experts_and_by_row_matches_ref() -> None:
    from kernels._triton_cuda import (
        swiglu,
        triton_grouped_linear,
        triton_grouped_linear_by_row,
        triton_grouped_linear_swiglu,
        triton_grouped_linear_swiglu_by_row,
    )

    torch.manual_seed(101)
    rows, k, d = 131, 64, 96
    x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16) * 0.25
    w = torch.randn((4, 2 * d, k), device="cuda", dtype=torch.bfloat16) * 0.1

    # Repeated experts within a single 64-row tile (A-B-A-C-B pattern).
    bounds = (0, 10, 22, 35, 48, 60, 90, rows)
    experts_order = (0, 2, 0, 1, 2, 3, 0)
    groups = torch.empty(rows, device="cuda", dtype=torch.int32)
    row_exp = torch.empty(rows, device="cuda", dtype=torch.int32)
    ref_lin = torch.empty((rows, 2 * d), device="cuda", dtype=torch.bfloat16)
    for g, exp in enumerate(experts_order):
        sl = slice(bounds[g], bounds[g + 1])
        groups[sl] = g
        row_exp[sl] = exp
        ref_lin[sl] = (x[sl].float() @ w[exp].float().T).to(torch.bfloat16)
    ref_swi = swiglu(ref_lin)
    exp_t = torch.tensor(experts_order, device="cuda", dtype=torch.int32)

    torch.testing.assert_close(triton_grouped_linear(x, w.mT, groups, exp_t), ref_lin, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(triton_grouped_linear_swiglu(x, w.mT, groups, exp_t), ref_swi, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        triton_grouped_linear_by_row(x, w.mT, row_exp, num_experts=4), ref_lin, atol=2e-2, rtol=2e-2,
    )
    torch.testing.assert_close(
        triton_grouped_linear_swiglu_by_row(x, w.mT, row_exp, num_experts=4), ref_swi, atol=2e-2, rtol=2e-2,
    )


# ---------------------------------------------------------------------------
# 2. _triton_actor masked scatter & grouped norm contracts
# ---------------------------------------------------------------------------


def test_triton_actor_new_helpers_cpu_contracts(
    load_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    actor = load_triton_module("kernels._triton_actor")
    launches: list[tuple[str, Any, tuple[Any, ...], dict[str, Any]]] = []

    def _make_stub(name: str) -> Any:
        class _Stub:
            def __getitem__(self, grid: Any) -> Callable[..., None]:
                def _launch(*args: Any, **kwargs: Any) -> None:
                    launches.append((name, grid, args, kwargs))

                return _launch

        return _Stub()

    monkeypatch.setattr(actor, "_weighted_scatter_add_fwd", _make_stub("wsa"))
    monkeypatch.setattr(actor, "_owner_scatter_add_inplace", _make_stub("owner"))
    monkeypatch.setattr(actor, "_grouped_rms_norm_fwd", _make_stub("grms"))
    monkeypatch.setattr(actor, "_grouped_qk_rms_norm_fwd", _make_stub("gqk"))

    with torch.no_grad():
        # 0-row fast paths skip kernel launches
        out_empty = actor.weighted_scatter_add(
            torch.empty((0, 32), dtype=torch.bfloat16),
            torch.empty((0,), dtype=torch.int32),
            torch.empty((0,), dtype=torch.float32),
            5,
        )
        assert out_empty.shape == (5, 32) and out_empty.dtype == torch.float32
        assert not launches

        out = torch.zeros((4, 32), dtype=torch.float32)
        actor.owner_scatter_add_inplace(
            out,
            torch.empty((0,), dtype=torch.int32),
            torch.empty((0,), dtype=torch.int32),
            torch.empty((0,), dtype=torch.int32),
            torch.empty((0,), dtype=torch.float32),
            torch.arange(128),
            torch.zeros((128, 32)),
            torch.zeros((32,)),
            torch.zeros((8, 32)),
            torch.zeros((8, 32)),
            torch.zeros((32,)),
            skip_row=3,
        )
        assert not launches

        # Non-empty launches pass skip_row and contiguous tensors
        actor.owner_scatter_add_inplace(
            out,
            torch.tensor([0, 3], dtype=torch.int32),
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([0.5, 0.0], dtype=torch.float32),
            torch.arange(128),
            torch.zeros((128, 32)),
            torch.zeros((32,)),
            torch.zeros((8, 32)),
            torch.zeros((8, 32)),
            torch.zeros((32,)),
            skip_row=3,
        )
        assert launches[-1][0] == "owner"
        assert launches[-1][2][11] == 3  # skip_row

        y = actor.grouped_rms_norm_fwd(
            torch.zeros((5, 32), dtype=torch.float32),
            torch.ones((4, 32), dtype=torch.float32),
            torch.tensor([0, 1, 2, 3, 0], dtype=torch.int32),
            1e-5,
            out_dtype=torch.bfloat16,
        )
        assert y.shape == (5, 32) and y.dtype == torch.bfloat16
        assert launches[-1][0] == "grms"

        qkv = torch.zeros((5, 3, 4, 16), dtype=torch.bfloat16)
        out_qkv = actor.grouped_qk_rms_norm_fwd(
            qkv,
            torch.ones((4, 16), dtype=torch.float32),
            torch.ones((4, 16), dtype=torch.float32),
            torch.tensor([0, 1, 2, 3, 0], dtype=torch.int32),
            1e-5,
            1e-5,
            inplace=True,
        )
        assert out_qkv.data_ptr() == qkv.data_ptr()
        assert launches[-1][0] == "gqk"
        assert launches[-1][2][12] is False  # COPY_V=False for inplace


@_CUDA
def test_cuda_weighted_scatter_add_autograd_and_zero_skip() -> None:
    from kernels._triton_actor import weighted_scatter_add

    torch.manual_seed(202)
    src = torch.randn((40, 67), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dst = torch.randint(0, 6, (40,), device="cuda", dtype=torch.int32)
    weights = torch.rand((40,), device="cuda", dtype=torch.float32)
    weights[::2] = 0.0
    dst[::2] = 5  # sink row
    weights = weights.detach().requires_grad_(True)

    actual = weighted_scatter_add(src, dst, weights, 6)
    ref = torch.zeros((6, 67), device="cuda", dtype=torch.float32)
    ref = ref.index_add(0, dst.long(), src.float() * weights[:, None])
    torch.testing.assert_close(actual, ref, atol=1e-4, rtol=1e-4)

    grad = torch.randn_like(actual)
    dsrc_a, dw_a = torch.autograd.grad(actual, (src, weights), grad)
    dsrc_r, dw_r = torch.autograd.grad(ref, (src, weights), grad)
    torch.testing.assert_close(dsrc_a, dsrc_r, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(dw_a, dw_r, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. Grouped Static Scene ActionHead: FrozenSceneActionHeads & equivalence
# ---------------------------------------------------------------------------


def test_frozen_scene_action_heads_inplace_refresh_and_policy_lifecycle() -> None:
    torch.manual_seed(303)
    policy = SamplingPolicy(
        table_size=32,
        width=32,
        operations=OPERATIONS,
        roles=ROLES,
        compute_dtype=torch.bfloat16,
        heads=2,
        scene_action_heads=True,
        logit_softcap=30.0,
    )
    assert policy.scene_action_heads is not None
    assert policy._frozen_scene_action_heads is None

    # Publish directly via helper (works on CPU too) and verify shapes/dtypes.
    policy._publish_frozen_scene_action_heads()
    frozen = policy._frozen_scene_action_heads
    assert frozen is not None and frozen.active
    assert frozen.scorer_in_w.shape == (4, 64, 64) and frozen.scorer_in_w.dtype == torch.bfloat16
    assert frozen.qkv_w.shape == (4, 96, 32) and frozen.qkv_w.dtype == torch.bfloat16
    assert frozen.out_w.shape == (4, 32, 32) and frozen.out_w.dtype == torch.bfloat16
    assert frozen.ffn_in_w.shape == (4, 64, 32) and frozen.ffn_in_w.dtype == torch.bfloat16
    assert frozen.ffn_out_w.shape == (4, 32, 32) and frozen.ffn_out_w.dtype == torch.bfloat16
    assert frozen.action_norm_w.shape == (4, 32) and frozen.action_norm_w.dtype == torch.float32
    assert frozen.q_norm_w.shape == (4, 16) and frozen.q_norm_w.dtype == torch.float32
    assert frozen.scorer_out_w.shape == (4, 32) and frozen.scorer_out_w.dtype == torch.float32
    assert frozen.scorer_out_b.shape == (4,) and frozen.scorer_out_b.dtype == torch.float32

    ptrs_before = (
        frozen.scorer_in_w.data_ptr(),
        frozen.qkv_w.data_ptr(),
        frozen.out_w.data_ptr(),
        frozen.ffn_in_w.data_ptr(),
        frozen.ffn_out_w.data_ptr(),
        frozen.action_norm_w.data_ptr(),
        frozen.norm_w.data_ptr(),
        frozen.ffn_norm_w.data_ptr(),
        frozen.q_norm_w.data_ptr(),
        frozen.k_norm_w.data_ptr(),
        frozen.scorer_out_w.data_ptr(),
        frozen.scorer_out_b.data_ptr(),
    )

    # Mutate weights, deactivate (release=False), re-publish: pointers MUST stay identical.
    with torch.no_grad():
        for idx, name in enumerate(SCENE_KINDS):
            policy.scene_action_heads[name].scorer_out.bias.fill_(float(idx + 2))
            policy.scene_action_heads[name].cross_attn.out.weight.fill_(0.25 * (idx + 1))

    policy.clear_compute_weights("all", release=False)
    assert policy._frozen_scene_action_heads is frozen
    assert not frozen.active

    policy._publish_frozen_scene_action_heads()
    assert policy._frozen_scene_action_heads is frozen
    assert frozen.active
    ptrs_after = (
        frozen.scorer_in_w.data_ptr(),
        frozen.qkv_w.data_ptr(),
        frozen.out_w.data_ptr(),
        frozen.ffn_in_w.data_ptr(),
        frozen.ffn_out_w.data_ptr(),
        frozen.action_norm_w.data_ptr(),
        frozen.norm_w.data_ptr(),
        frozen.ffn_norm_w.data_ptr(),
        frozen.q_norm_w.data_ptr(),
        frozen.k_norm_w.data_ptr(),
        frozen.scorer_out_w.data_ptr(),
        frozen.scorer_out_b.data_ptr(),
    )
    assert ptrs_after == ptrs_before
    torch.testing.assert_close(frozen.scorer_out_b, torch.tensor([2.0, 3.0, 4.0, 5.0]))
    torch.testing.assert_close(
        frozen.out_w[:, 0, 0].float(), torch.tensor([0.25, 0.5, 0.75, 1.0]),
    )

    # release=True drops storage
    policy.clear_compute_weights("all", release=True)
    assert policy._frozen_scene_action_heads is None


@pytest.mark.parametrize("softcap", [None, 25.0])
def test_grouped_static_scene_action_head_equivalence_cpu_emulated(
    load_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch, softcap: float | None,
) -> None:
    """Verify _score_static_scene_heads_grouped matches 4-head stack using exact CPU kernel emulators."""
    torch.manual_seed(404)
    width, n_heads = 32, 2
    heads = {name: ActionHead(width, n_heads, logit_softcap=softcap) for name in SCENE_KINDS}
    with torch.no_grad():
        for h in heads.values():
            h.cross_attn.out.weight.normal_(0.0, 0.1)
            h.cross_attn.ffn_out.weight.normal_(0.0, 0.1)
            h.action_norm.weight.uniform_(0.5, 1.5)
            h.cross_attn.norm.weight.uniform_(0.5, 1.5)
            h.cross_attn.ffn_norm.weight.uniform_(0.5, 1.5)
            h.cross_attn.q_norm.weight.uniform_(0.5, 1.5)
            h.cross_attn.k_norm.weight.uniform_(0.5, 1.5)
            h.scorer_out.bias.normal_(0.0, 0.2)

    # 4 decisions of different scene kinds (plus padding actions)
    starts = torch.tensor([0, 3, 8, 10, 15], dtype=torch.int32)
    scene_per_dec = [0, 2, 1, 3]
    action_scene_kinds = torch.tensor(
        [k for i, k in enumerate(scene_per_dec) for _ in range(int(starts[i + 1] - starts[i]))],
        dtype=torch.int32,
    )
    inputs = torch.randn((15, 2 * width), dtype=torch.float32)

    # Reference 4-head evaluation in FP32 (and BF16 weight parity check via frozen_heads in float32)
    frozen_f32 = FrozenSceneActionHeads.from_heads(heads, compute_dtype=torch.bfloat16)

    # Emulate Triton kernels on CPU with exact BF16/FP32 math
    triton_actor = load_triton_module("kernels._triton_actor")
    triton_cuda = load_triton_module("kernels._triton_cuda")

    def _emu_grouped_rms(x: torch.Tensor, w: torch.Tensor, row_exp: torch.Tensor, eps: float, *, out_dtype=None):
        xf = x.float()
        rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
        out = xf * rms * w.index_select(0, row_exp.long())
        return out.to(x.dtype if out_dtype is None else out_dtype)

    def _emu_grouped_qk(qkv, qw, kw, row_exp, q_eps, k_eps, *, inplace=False):
        q, k, v = qkv.unbind(1)
        idx = row_exp.long()
        qf, kf = q.float(), k.float()
        qn = (qf * torch.rsqrt((qf * qf).mean(-1, keepdim=True) + q_eps) * qw[idx][:, None, :]).to(qkv.dtype)
        kn = (kf * torch.rsqrt((kf * kf).mean(-1, keepdim=True) + k_eps) * kw[idx][:, None, :]).to(qkv.dtype)
        res = torch.stack((qn, kn, v), dim=1)
        if inplace:
            qkv.copy_(res)
            return qkv
        return res

    def _emu_grouped_lin(x, w_t, row_exp, *, num_experts=4):
        out = x.new_empty((x.shape[0], w_t.shape[2]))
        for e in range(num_experts):
            mask = row_exp == e
            if mask.any():
                out[mask] = (x[mask].float() @ w_t[e].float()).to(x.dtype)
        return out

    def _emu_grouped_swiglu(x, w_t, row_exp, *, num_experts=4):
        proj = _emu_grouped_lin(x, w_t, row_exp, num_experts=num_experts)
        g, u = proj.chunk(2, dim=-1)
        return (F.silu(g.float()).to(torch.bfloat16) * u)

    def _emu_varlen_attn(qkv, cu_starts, max_choices):
        out = torch.empty((qkv.shape[0], qkv.shape[2], qkv.shape[3]), dtype=qkv.dtype)
        for i in range(len(cu_starts) - 1):
            s0, s1 = int(cu_starts[i]), int(cu_starts[i + 1])
            seg = qkv[s0:s1]  # [L, 3, H, D]
            q, k, v = (t.transpose(0, 1).unsqueeze(0).float() for t in seg.unbind(1))
            att = F.scaled_dot_product_attention(q, k, v).squeeze(0).transpose(0, 1)
            out[s0:s1] = att.to(qkv.dtype)
        return out

    monkeypatch.setattr(triton_actor, "grouped_rms_norm_fwd", _emu_grouped_rms)
    monkeypatch.setattr(triton_actor, "grouped_qk_rms_norm_fwd", _emu_grouped_qk)
    monkeypatch.setattr(triton_cuda, "triton_grouped_linear_by_row", _emu_grouped_lin)
    monkeypatch.setattr(triton_cuda, "triton_grouped_linear_swiglu_by_row", _emu_grouped_swiglu)
    monkeypatch.setattr("autospire.torch_model.action_head.varlen_self_attention", _emu_varlen_attn)

    with torch.no_grad():
        actual = _score_static_scene_heads_grouped(
            frozen_f32, inputs, starts, action_scene_kinds, max_choices=8,
        )
        # Reference on CPU (runs FP32, so allow BF16 quantization tolerance)
        ref = score_static_scene_heads(
            heads, inputs, starts, action_scene_kinds,
            max_choices=8, compute_dtype=torch.bfloat16, frozen_heads=None,
        )
    torch.testing.assert_close(actual, ref, atol=2e-2, rtol=2e-2)

    # Also verify CPU fallback on score_static_scene_heads when frozen_heads is passed directly
    with torch.no_grad():
        fallback = score_static_scene_heads(
            heads, inputs, starts, action_scene_kinds,
            max_choices=8, compute_dtype=torch.bfloat16, frozen_heads=frozen_f32,
        )
    torch.testing.assert_close(fallback, ref)


@_CUDA
@pytest.mark.parametrize("softcap", [None, 25.0])
@torch.inference_mode()
def test_cuda_grouped_static_scene_action_head_matches_reference(softcap: float | None) -> None:
    torch.manual_seed(405)
    width, n_heads = 64, 4
    heads = {name: ActionHead(width, n_heads, logit_softcap=softcap).cuda() for name in SCENE_KINDS}
    for h in heads.values():
        h.cross_attn.out.weight.normal_(0.0, 0.1)
        h.cross_attn.ffn_out.weight.normal_(0.0, 0.1)
        h.action_norm.weight.uniform_(0.5, 1.5)
        h.cross_attn.norm.weight.uniform_(0.5, 1.5)
        h.cross_attn.ffn_norm.weight.uniform_(0.5, 1.5)
        h.cross_attn.q_norm.weight.uniform_(0.5, 1.5)
        h.cross_attn.k_norm.weight.uniform_(0.5, 1.5)
        h.scorer_out.bias.normal_(0.0, 0.2)

    frozen = FrozenSceneActionHeads.from_heads(heads, compute_dtype=torch.bfloat16)
    starts = torch.tensor([0, 7, 19, 25, 40, 52], device="cuda", dtype=torch.int32)
    scene_per_dec = [0, 3, 1, 2, 0]
    kinds = torch.tensor(
        [k for i, k in enumerate(scene_per_dec) for _ in range(int(starts[i + 1] - starts[i]))],
        device="cuda", dtype=torch.int32,
    )
    inputs = torch.randn((52, 2 * width), device="cuda", dtype=torch.float32)

    actual = score_static_scene_heads(
        heads, inputs, starts, kinds, max_choices=16, compute_dtype=torch.bfloat16, frozen_heads=frozen,
    )
    ref = score_static_scene_heads(
        heads, inputs, starts, kinds, max_choices=16, compute_dtype=torch.bfloat16, frozen_heads=None,
    )
    torch.testing.assert_close(actual, ref, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# 4. SceneEncoder static_pad_sentinel & no-grad in-place equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", [
    torch.device("cpu"),
    pytest.param(torch.device("cuda"), marks=_CUDA),
])
def test_scene_encoder_static_pad_sentinel_and_nograd_immutability(device: torch.device) -> None:
    torch.manual_seed(505)
    width = 32
    encoder = SceneEncoder(width, heads=2).to(device)
    with torch.no_grad():
        encoder.fold_kind_scale.weight.normal_(0.0, 0.2)
        encoder.fold_kind_bias.weight.normal_(0.0, 0.2)
        encoder.owner_rel_scale.weight.normal_(0.0, 0.2)
        encoder.owner_rel_bias.weight.normal_(0.0, 0.2)
        encoder.owner_pos_weight.normal_(0.0, 0.2)

    # Real rows: 0..4; sentinel padding row: 5 (total_rows = 6).
    real_layout = SceneEncoding(
        row_count=5,
        input_rows=None,
        output_rows=None,
        _folds=(RecipeRelation(0, 3, "intent", 0), RecipeRelation(1, 4, "parameter", 2)),
        _owner_tags=((0, 0, 12, -1), (1, 1, 13, 0), (2, 0, 18, 1)),
    )
    # Padded layout mimicking static_pack.rs: extra row 5 is dummy sentinel with padding owner tags pointing to row 5.
    padded_layout = SceneEncoding(
        row_count=6,
        input_rows=None,
        output_rows=None,
        _folds=(RecipeRelation(0, 3, "intent", 0), RecipeRelation(1, 4, "parameter", 2)),
        _owner_tags=(
            (0, 0, 12, -1), (1, 1, 13, 0), (2, 0, 18, 1),
            (5, 0, 0, 0), (5, 0, 0, 0), (5, 0, 0, 0),
        ),
    )

    real_entities = torch.randn((5, width), device=device, dtype=torch.float32)
    padded_entities = torch.cat((real_entities, torch.zeros((1, width), device=device)), dim=0)
    padded_snapshot = padded_entities.clone()

    prep_real = encoder.prepare([real_layout])
    prep_padded = encoder.prepare([padded_layout])

    # 1. With grad enabled on real layout (reference)
    ref_out, _, _ = encoder.encode_scene_prepared(prep_real, real_entities)

    # 2. Under no_grad with static_pad_sentinel=True:
    #    - Real rows 0..4 MUST match ref_out!
    #    - Sentinel row 5 MUST stay untouched (zero -> RMSNorm(0) = 0)!
    #    - Caller's FP32 padded_entities MUST NOT be mutated!
    with torch.no_grad():
        sent_out, _, _ = encoder.encode_scene_prepared(
            prep_padded, padded_entities, static_pad_sentinel=True,
        )
    torch.testing.assert_close(sent_out[:5], ref_out, atol=1e-5, rtol=1e-5)
    assert torch.all(sent_out[5] == 0.0).item()
    assert torch.equal(padded_entities, padded_snapshot)

    # 3. Under static_pad_sentinel=False (dynamic Learner path), row 5 IS a real row and MUST be updated!
    dyn_out, _, _ = encoder.encode_scene_prepared(
        prep_padded, padded_entities, static_pad_sentinel=False,
    )
    torch.testing.assert_close(dyn_out[:5], ref_out, atol=1e-5, rtol=1e-5)
    assert not torch.all(dyn_out[5] == 0.0).item()


# ---------------------------------------------------------------------------
# 5. ActorGraphs.prepare_native_batch: scene_span + n_items & (char, scene) sort
# ---------------------------------------------------------------------------


def test_prepare_native_batch_span_precheck_and_char_scene_sort(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(606)
    policy = SamplingPolicy(
        table_size=32,
        width=32,
        operations=OPERATIONS,
        roles=ROLES,
        compute_dtype=torch.bfloat16,
        heads=2,
        character_experts=CharacterExpertsConfig(
            layers="A", characters=("ironclad", "silent"), shared_width=16, expert_width=16,
        ),
        scene_experts=SceneExpertsConfig(
            layers="A", scenes=SCENE_KINDS, expert_width=16,
        ),
        scene_action_heads=True,
    )
    policy.publish_compute_weights("all")
    graphs = ActorGraphs(policy, host_slots=2)

    monkeypatch.setattr("autospire.torch_model.actor_graph.cuda_graph_enabled", lambda: True)
    monkeypatch.setattr("autospire.torch_model.actor_graph._cuda_grouped_mm_enabled", lambda: True)

    # Avoid pinned CUDA memory allocation on CPU-only machines
    class _CpuHost:
        def __init__(self, layout: tuple[tuple[int, torch.dtype], ...], batch: int) -> None:
            words = sum(n for n, _ in layout)
            self.inputs = torch.empty(words, dtype=torch.int32)
            self.results = torch.empty((2, batch), dtype=torch.float32)
            self.done = SimpleNamespace(record=lambda: None, synchronize=lambda: None)
            raw = self.inputs.numpy()
            views: list[np.ndarray] = []
            offset = 0
            for length, dtype in layout:
                part = raw[offset:offset + length]
                views.append(part.view(np.float32) if dtype == torch.float32 else part)
                offset += length
            self.views = tuple(views)
            self.busy = False

    monkeypatch.setattr("autospire.torch_model.actor_graph._Host.allocate", _CpuHost)

    first_bucket = ACTOR_GRAPH_BUCKETS[0]
    second_bucket = ACTOR_GRAPH_BUCKETS[1]
    assert first_bucket.batch >= 4 and second_bucket.backbone_cap > first_bucket.backbone_cap

    # 4 items: scene_span == first_bucket.backbone_cap - 1 so WITHOUT "+ n_items" it would
    # falsely attempt first_bucket; WITH "+ n_items" it skips first_bucket cleanly!
    # Also test (char, scene) sort order: items are [(silent, 2), (ironclad, 3), (ironclad, 0), (silent, 0)].
    # Expected sorted order by (char_id, scene_kind):
    #   pos 0: item 2 -> (ironclad=0, scene=0), len 5  -> [0, 5)
    #   pos 1: item 1 -> (ironclad=0, scene=3), len 6  -> [5, 11)
    #   pos 2: item 3 -> (silent=1,   scene=0), len 4  -> [11, 15)
    #   pos 3: item 0 -> (silent=1,   scene=2), len 7  -> [15, 22)
    attempted_buckets: list[int] = []
    sorted_lens = [5, 6, 4, 7]

    class _FakeBatchObj:
        slots = [0, 1, 2, 3]
        total_terms = 10
        total_rows = 10
        scene_span = first_bucket.backbone_cap - 1
        characters = ["silent", "ironclad", "ironclad", "silent"]
        scene_kinds = [2, 3, 0, 0]

        def pack_static_into(self, batch: int, *_args: Any) -> bool:
            views = _args[-2]
            backbone_end = _args[-1]
            attempted_buckets.append(batch)
            # Fill cu_seq (views[7]) with the sorted segment bounds
            cu = views[7]
            cu[0] = 0
            cur = 0
            for idx, ln in enumerate(sorted_lens):
                cur += ln
                cu[idx + 1] = cur
            cu[len(sorted_lens) + 1:] = cur
            # Fill action starts (views[backbone_end + 2])
            act_starts = views[backbone_end + 2]
            act_starts[:5] = [0, 2, 5, 7, 10]
            act_starts[5:] = 10
            return True

    plan = graphs.prepare_native_batch(_FakeBatchObj())
    assert plan is not None
    # First bucket was skipped by pre-check because scene_span + n_items > first_bucket.backbone_cap!
    assert attempted_buckets == [second_bucket.batch]
    assert plan.spec == second_bucket

    # Verify scene expert routing (views[10], views[11]) reflects (char, scene) sort order!
    scene_groups = plan.host.views[10]
    scene_experts = plan.host.views[11]
    assert list(scene_experts[:4]) == [0, 3, 0, 2]
    assert np.all(scene_groups[0:5] == 0)
    assert np.all(scene_groups[5:11] == 1)
    assert np.all(scene_groups[11:15] == 2)
    assert np.all(scene_groups[15:22] == 3)
    graphs.release(plan)


# ---------------------------------------------------------------------------
# 6. ActorGraphs._replay_plan D2H & done.record() BEFORE on_visible(visible)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("read_logps", [True, False])
def test_replay_plan_copies_results_and_records_done_before_on_visible(read_logps: bool) -> None:
    policy = SamplingPolicy(
        table_size=16,
        width=8,
        operations=OPERATIONS,
        roles=ROLES,
        compute_dtype=torch.float32,
        heads=1,
    )
    graphs = ActorGraphs(policy, host_slots=2)
    bucket = ACTOR_GRAPH_BUCKETS[0]

    events: list[str] = []

    class _TrackedTensor:
        def __init__(self, data: torch.Tensor, name: str) -> None:
            self.data = data
            self._name = name

        def copy_(self, src: Any, non_blocking: bool = False) -> _TrackedTensor:
            events.append(f"copy:{self._name}")
            src_t = src.data if isinstance(src, _TrackedTensor) else src
            self.data.copy_(src_t)
            return self

        def __getitem__(self, item: Any) -> _TrackedTensor:
            return _TrackedTensor(self.data[item], f"{self._name}[{item}]")

    class _TrackedEvent:
        def record(self) -> None:
            events.append("done.record")

    class _TrackedGraph:
        def replay(self) -> None:
            events.append("graph.replay")

    draws = torch.tensor([[1.0, 2.0, 0.0, 0.0], [-0.5, -0.25, 0.0, 0.0]], dtype=torch.float32)
    visible_out = torch.arange(48, dtype=torch.float32).reshape(6, 8)
    entry = _Captured(
        graph=cast(Any, _TrackedGraph()),
        inputs=cast(Any, _TrackedTensor(torch.zeros(4, dtype=torch.int32), "entry.inputs")),
        outputs=(draws, visible_out),
    )
    key = graphs._graph_key(bucket)
    policy.scene._cuda_graphs.put(key, entry)

    host = SimpleNamespace(
        inputs=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
        results=_TrackedTensor(torch.zeros((2, 4), dtype=torch.float32), "host.results"),
        done=_TrackedEvent(),
        views=(),
        busy=True,
    )
    plan = StaticRoot(
        spec=bucket,
        scene=PreparedScene((0, 4), None, [], None, [], None, None),
        host=cast(Any, host),
        layout=(),
        backbone_end=7,
    )

    vr = VisibleRound(torch.device("cpu"), width=8, capacity=16, dtype=torch.float32)
    vr.begin()

    def _on_visible(vis: torch.Tensor) -> None:
        events.append("on_visible")
        vr.append_keys([10, 20], [2, 1], vis)

    result = graphs._replay_plan(plan, _on_visible, read_logps=read_logps)
    assert result is entry

    expected_copy = "copy:host.results" if read_logps else "copy:host.results[0]"
    assert events == ["copy:entry.inputs", "graph.replay", expected_copy, "done.record", "on_visible"]

    # Verify both results and VisibleRound received the exact data.
    torch.testing.assert_close(host.results.data[0], draws[0])
    if read_logps:
        torch.testing.assert_close(host.results.data[1], draws[1])
    else:
        assert torch.all(host.results.data[1] == 0.0).item()
    assert vr.used == 5  # (1+2) + (1+1)
    torch.testing.assert_close(vr.rows[:5], visible_out[:5])

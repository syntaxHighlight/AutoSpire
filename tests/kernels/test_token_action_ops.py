"""Behavioral, CPU-stub contract, and CUDA parity tests for V8 token & action kernels."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from autospire.config import CriticConfig
from autospire.torch_model.critic import CriticHead, CriticOutput
from autospire.torch_model.token_encoder import StructuredTokenEncoder
from autospire.training.rloo_credit import _critic_value_report
from autospire.training.rloo_math import RLOOOptions, TrainingBatchLosses
from autospire.training.rloo_update import (
    POLICY_REPORT_WIDTH,
    PolicyReportHost,
    ProximalBatch,
    _batch_report,
    _Reports,
)
from kernels import dispatch as kernel_dispatch
from kernels import token_action_ops
from kernels.token_action_ops import (
    KWayActionSamples,
    _action_refs_bwd_ctx_fake,
    _action_refs_bwd_ctx_op,
    _action_refs_gather_fake,
    _action_refs_gather_op,
    fused_action_refs,
    fused_owner_tag_tail,
    fused_owner_tag_tail_enabled,
    resolve_token_bag_bwd_stripes,
    sample_dense_actions,
    sample_dense_actions_kway,
    structured_token_bag,
    token_bag_prefix_break_enabled,
)

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


# ---------------------------------------------------------------------------
# Environment switches & dispatch gates
# ---------------------------------------------------------------------------


def test_token_bag_prefix_break_and_stripe_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTOSPIRE_TOKEN_BAG_PREFIX_BREAK", raising=False)
    monkeypatch.delenv("AUTOSPIRE_TOKEN_BAG_BWD_STRIPES", raising=False)
    assert token_bag_prefix_break_enabled() is True
    assert resolve_token_bag_bwd_stripes(0, 4096, 256) == 1
    assert resolve_token_bag_bwd_stripes(1024, 4096, 256) == 1
    assert resolve_token_bag_bwd_stripes(4095, 4096, 256) == 1
    assert resolve_token_bag_bwd_stripes(4096, 4096, 256) == 12
    assert resolve_token_bag_bwd_stripes(320_000, 4096, 256) == 12
    assert resolve_token_bag_bwd_stripes(320_000, 0, 256) == 1
    assert resolve_token_bag_bwd_stripes(320_000, 65536, 256) == 1

    monkeypatch.setenv("AUTOSPIRE_TOKEN_BAG_PREFIX_BREAK", "0")
    assert token_bag_prefix_break_enabled() is False
    monkeypatch.setenv("AUTOSPIRE_TOKEN_BAG_PREFIX_BREAK", "1")
    assert token_bag_prefix_break_enabled() is True

    monkeypatch.setenv("AUTOSPIRE_TOKEN_BAG_BWD_STRIPES", "16")
    assert resolve_token_bag_bwd_stripes(128, 4096, 256) == 16
    monkeypatch.setenv("AUTOSPIRE_TOKEN_BAG_BWD_STRIPES", "0")
    assert resolve_token_bag_bwd_stripes(320_000, 4096, 256) == 1
    monkeypatch.setenv("AUTOSPIRE_TOKEN_BAG_BWD_STRIPES", "-4")
    assert resolve_token_bag_bwd_stripes(320_000, 4096, 256) == 1


def test_fused_owner_tag_tail_and_action_refs_env_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    cpu = torch.device("cpu")
    cuda = torch.device("cuda:0")
    monkeypatch.delenv("AUTOSPIRE_CUDA_TRITON_KERNELS", raising=False)
    monkeypatch.delenv("AUTOSPIRE_FUSED_OWNER_TAG_TAIL", raising=False)
    monkeypatch.delenv("AUTOSPIRE_FUSED_ACTION_REFS", raising=False)

    assert fused_owner_tag_tail_enabled(cpu) is False
    assert kernel_dispatch.fused_action_refs_enabled(cpu) is False
    assert fused_owner_tag_tail_enabled(cuda) is True
    assert kernel_dispatch.fused_action_refs_enabled(cuda) is True

    monkeypatch.setenv("AUTOSPIRE_FUSED_OWNER_TAG_TAIL", "0")
    assert fused_owner_tag_tail_enabled(cuda) is False
    assert kernel_dispatch.fused_action_refs_enabled(cuda) is True

    monkeypatch.setenv("AUTOSPIRE_FUSED_OWNER_TAG_TAIL", "1")
    monkeypatch.setenv("AUTOSPIRE_FUSED_ACTION_REFS", "0")
    assert fused_owner_tag_tail_enabled(cuda) is True
    assert kernel_dispatch.fused_action_refs_enabled(cuda) is False

    monkeypatch.setenv("AUTOSPIRE_FUSED_ACTION_REFS", "1")
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "0")
    assert fused_owner_tag_tail_enabled(cuda) is False
    assert kernel_dispatch.fused_action_refs_enabled(cuda) is False


def test_fused_dispatch_gates_route_owner_tag_tail_and_action_refs(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    triton_v8 = import_triton_module("kernels._triton_v8")
    tail_calls: list[int] = []
    monkeypatch.setattr(
        triton_v8,
        "triton_owner_tag_tail",
        lambda x, *_args: (tail_calls.append(x.shape[0]) or torch.full_like(x, 7.0)),
    )
    monkeypatch.setattr(token_action_ops, "fused_owner_tag_tail_enabled", lambda _dev: True)

    n, d = 4, 16
    x = torch.zeros((n, d))
    tags = torch.full((n, 4), -1, dtype=torch.int32)
    slots = torch.full((n, 4), -1, dtype=torch.int32)
    pos = torch.zeros((n, 4))
    sk = torch.full((n,), -1, dtype=torch.int32)
    perm = torch.arange(8, dtype=torch.long)
    te = torch.zeros((8, d))
    tw = torch.ones(d)
    rs = torch.zeros((4, d))
    rb = torch.zeros((4, d))
    pw = torch.zeros(d)
    nw = torch.ones(d)
    se = torch.zeros((4, d))

    out_triton = fused_owner_tag_tail(x, tags, slots, pos, sk, perm, te, tw, rs, rb, pw, nw, se, 1e-5, torch.float32)
    assert tail_calls == [n]
    assert torch.all(out_triton == 7.0)

    monkeypatch.setattr(token_action_ops, "fused_owner_tag_tail_enabled", lambda _dev: False)
    out_eager = fused_owner_tag_tail(x, tags, slots, pos, sk, perm, te, tw, rs, rb, pw, nw, se, 1e-5, torch.float32)
    assert tail_calls == [n]
    assert torch.count_nonzero(out_eager) == 0

    # fused_action_refs dispatches to custom op only when slots == 3 AND gate enabled.
    op_calls: list[tuple[int, int, int]] = []
    monkeypatch.setattr(
        token_action_ops,
        "_action_refs_gather_op",
        lambda ctx, refs, _role: (
            op_calls.append(tuple(refs.shape))  # type: ignore[arg-type]
            or torch.full((refs.shape[0], refs.shape[1], ctx.shape[1]), 3.0)
        ),
    )
    ctx = torch.randn((8, d))
    role3 = torch.randn((3, d))
    refs3 = torch.full((2, 4, 3), -1, dtype=torch.int32)

    monkeypatch.setattr(token_action_ops, "fused_action_refs_enabled", lambda _dev: True)
    y_op = fused_action_refs(ctx, refs3, role3)
    assert op_calls == [(2, 4, 3)]
    assert torch.all(y_op == 3.0)

    # Non-3 slots bypass custom op even when gate is True.
    role2 = torch.randn((2, d))
    refs2 = torch.tensor([[[0, 1]]], dtype=torch.int32)
    y_slots2 = fused_action_refs(ctx, refs2, role2)
    assert op_calls == [(2, 4, 3)]
    torch.testing.assert_close(y_slots2[0, 0], ctx[0] + role2[0] + ctx[1] + role2[1])

    # Gate False bypasses custom op even for 3 slots.
    monkeypatch.setattr(token_action_ops, "fused_action_refs_enabled", lambda _dev: False)
    y_disabled = fused_action_refs(ctx, refs3, role3)
    assert op_calls == [(2, 4, 3)]
    assert torch.count_nonzero(y_disabled) == 0


# ---------------------------------------------------------------------------
# _triton_v8.py CPU stub contracts: grid, kwargs, zero rows, contiguity, bounds
# ---------------------------------------------------------------------------


def test_triton_structured_token_bag_cpu_stub_grid_stripes_zero_rows_and_prefix_break(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    triton_v8 = import_triton_module("kernels._triton_v8")
    fwd_calls: list[dict[str, Any]] = []
    bwd_calls: list[dict[str, Any]] = []

    class _SimBagFwd:
        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
            def _launch(
                cat_ids: torch.Tensor,
                num_ids: torch.Tensor,
                num_vals: torch.Tensor,
                weight: torch.Tensor,
                out_disc: torch.Tensor,
                out_num: torch.Tensor,
                **kwargs: Any,
            ) -> None:
                assert cat_ids.is_contiguous() and num_ids.is_contiguous()
                assert num_vals.is_contiguous() and weight.is_contiguous()
                fwd_calls.append({"grid": grid, "kwargs": kwargs})
                with torch.no_grad():
                    w_f = weight.float()
                    disc = (w_f[cat_ids.clamp_min(0).long()] * (cat_ids > 0).float().unsqueeze(-1)).sum(dim=1)
                    num = (w_f[num_ids.clamp_min(0).long()] * ((num_ids > 0).float() * num_vals.float()).unsqueeze(-1)).sum(dim=1)
                    out_disc.copy_(disc.to(out_disc.dtype))
                    out_num.copy_(num.to(out_num.dtype))

            return _launch

    class _SimBagBwd:
        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
            def _launch(
                cat_ids: torch.Tensor,
                num_ids: torch.Tensor,
                num_vals: torch.Tensor,
                gd: torch.Tensor,
                gn: torch.Tensor,
                dw_buf: torch.Tensor,
                vocab_size: int,
                **kwargs: Any,
            ) -> None:
                assert gd.is_contiguous() and gn.is_contiguous()
                bwd_calls.append({
                    "grid": grid,
                    "dw_shape": tuple(dw_buf.shape),
                    "vocab_size": vocab_size,
                    "kwargs": kwargs,
                })
                stripes = int(kwargs["STRIPES"])
                with torch.no_grad():
                    for r in range(cat_ids.shape[0]):
                        target = dw_buf[r % stripes] if stripes > 1 else dw_buf
                        for k in range(cat_ids.shape[1]):
                            idx = int(cat_ids[r, k].item())
                            if idx > 0:
                                target[idx] += gd[r].float()
                            elif kwargs["PREFIX_BREAK"]:
                                break
                        for k in range(num_ids.shape[1]):
                            idx = int(num_ids[r, k].item())
                            if idx > 0:
                                target[idx] += gn[r].float() * float(num_vals[r, k].item())
                            elif kwargs["PREFIX_BREAK"]:
                                break

            return _launch

    monkeypatch.setattr(triton_v8, "_v8_structured_bag_fwd", _SimBagFwd())
    monkeypatch.setattr(triton_v8, "_v8_structured_bag_bwd", _SimBagBwd())

    # Zero rows skip both forward and backward kernel launches cleanly.
    w0 = torch.randn((12, 64), dtype=torch.bfloat16, requires_grad=True)
    d0, n0 = triton_v8.triton_structured_token_bag(
        torch.empty((0, 8), dtype=torch.int32),
        torch.empty((0, 6), dtype=torch.int32),
        torch.empty((0, 6), dtype=torch.float32),
        w0,
        torch.bfloat16,
    )
    assert d0.shape == (0, 64) and n0.shape == (0, 64) and d0.dtype == torch.bfloat16
    (gw0,) = torch.autograd.grad((d0, n0), (w0,), (torch.empty_like(d0), torch.empty_like(n0)))
    assert gw0.dtype == torch.bfloat16 and torch.count_nonzero(gw0) == 0
    assert not fwd_calls and not bwd_calls

    # No-grad path checks num_warps scaling (width < 256 -> 1, == 256 -> 2, > 256 -> 4) & PREFIX_BREAK.
    monkeypatch.setenv("AUTOSPIRE_TOKEN_BAG_PREFIX_BREAK", "0")
    for width, expected_warps, expected_block in ((48, 1, 64), (256, 2, 256), (300, 4, 512)):
        fwd_calls.clear()
        w_ng = torch.randn((10, width), dtype=torch.float32)
        # Deliberately pass non-contiguous sliced tensors to test .contiguous() handling.
        cat = torch.zeros((6, 8), dtype=torch.int32)[::2]
        cat[0, 0] = 3
        num = torch.zeros((6, 4), dtype=torch.int32)[::2]
        val = torch.zeros((6, 4), dtype=torch.float32)[::2]
        with torch.no_grad():
            disc, num_out = triton_v8.triton_structured_token_bag(cat, num, val, w_ng, torch.bfloat16)
        assert disc.shape == (3, width) and num_out.shape == (3, width) and disc.dtype == torch.bfloat16
        assert fwd_calls == [{
            "grid": (3,),
            "kwargs": {
                "K_CAT": 8,
                "K_NUM": 4,
                "D": width,
                "BLOCK": expected_block,
                "PREFIX_BREAK": False,
                "num_warps": expected_warps,
            },
        }]

    # Grad-enabled path with STRIPES=4 and STRIPES=1, plus single-output differentiation (grad_num=None).
    monkeypatch.setenv("AUTOSPIRE_TOKEN_BAG_PREFIX_BREAK", "1")
    for stripes_env, expected_dw_shape in (("4", (4, 16, 24)), ("1", (16, 24))):
        monkeypatch.setenv("AUTOSPIRE_TOKEN_BAG_BWD_STRIPES", stripes_env)
        fwd_calls.clear()
        bwd_calls.clear()
        torch.manual_seed(101)
        w = torch.randn((16, 24), dtype=torch.float32, requires_grad=True)
        cat = torch.tensor([[1, 4, 0, 0], [2, 4, 5, 0], [0, 0, 0, 0]], dtype=torch.int32)
        num = torch.tensor([[6, 7, 0], [0, 0, 0], [6, 0, 0]], dtype=torch.int32)
        val = torch.tensor([[0.5, -1.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=torch.float32)

        disc, num_out = triton_v8.triton_structured_token_bag(cat, num, val, w, torch.float32)
        gd = torch.randn_like(disc)
        gn = torch.randn_like(num_out)
        (gw,) = torch.autograd.grad((disc, num_out), (w,), (gd, gn))

        w_ref = w.detach().clone().requires_grad_(True)
        d_ref, n_ref = structured_token_bag(cat, num, val, w_ref, out_dtype=torch.float32)
        (gw_ref,) = torch.autograd.grad((d_ref, n_ref), (w_ref,), (gd, gn))
        torch.testing.assert_close(gw, gw_ref, atol=1e-5, rtol=1e-5)
        assert bwd_calls[-1]["grid"] == (3,)
        assert bwd_calls[-1]["dw_shape"] == expected_dw_shape
        assert bwd_calls[-1]["kwargs"]["STRIPES"] == int(stripes_env)
        assert bwd_calls[-1]["kwargs"]["PREFIX_BREAK"] is True

        # Only differentiate disc -> grad_num is None in backward; must not crash.
        disc2, _ = triton_v8.triton_structured_token_bag(cat, num, val, w, torch.float32)
        (gw_disc_only,) = torch.autograd.grad(disc2, (w,), (gd,))
        assert torch.count_nonzero(gw_disc_only[6]) == 0
        assert torch.count_nonzero(gw_disc_only[4]) > 0


def test_triton_sample_dense_actions_cpu_stub_grid_and_block_clamping(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    triton_v8 = import_triton_module("kernels._triton_v8")
    calls: list[dict[str, Any]] = []

    class _RecordSample:
        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
            def _launch(
                logp: torch.Tensor,
                uniforms: torch.Tensor,
                ordinals: torch.Tensor,
                selected: torch.Tensor,
                k_max: int,
                *,
                BLOCK: int,
            ) -> None:
                assert logp.dtype == torch.float32 and logp.is_contiguous()
                assert uniforms.dtype == torch.float32 and uniforms.is_contiguous()
                assert ordinals.dtype == torch.int64 and selected.dtype == torch.float32
                calls.append({"grid": grid, "k_max": k_max, "BLOCK": BLOCK})
                ordinals.fill_(0)
                selected.copy_(logp[:, 0])

            return _launch

    monkeypatch.setattr(triton_v8, "_v8_sample_dense_actions", _RecordSample())

    for k_max, expected_block in ((4, 32), (32, 32), (64, 64), (96, 128), (256, 128)):
        calls.clear()
        lp = torch.zeros((6, k_max), dtype=torch.bfloat16)[::2]  # non-contiguous BF16
        u = torch.zeros((6,), dtype=torch.bfloat16)[::2]
        ordinals, selected = triton_v8.triton_sample_dense_actions(lp, u)
        assert ordinals.shape == (3,) and ordinals.dtype == torch.int64
        assert selected.shape == (3,) and selected.dtype == torch.float32
        assert calls == [{"grid": (3,), "k_max": k_max, "BLOCK": expected_block}]


def test_triton_owner_tag_tail_cpu_stub_zero_rows_ctas_bounds_and_parity(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    triton_v8 = import_triton_module("kernels._triton_v8")
    fwd_calls: list[dict[str, Any]] = []
    bwd_calls: list[dict[str, Any]] = []

    class _SimTailFwd:
        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
            def _launch(
                x: torch.Tensor,
                owner_tags: torch.Tensor,
                owner_slots: torch.Tensor,
                owner_pos: torch.Tensor,
                summary_sk: torch.Tensor,
                perm: torch.Tensor,
                tag_emb: torch.Tensor,
                tag_w: torch.Tensor,
                rel_scale: torch.Tensor,
                rel_bias: torch.Tensor,
                pos_w: torch.Tensor,
                norm_w: torch.Tensor,
                scene_emb: torch.Tensor,
                out: torch.Tensor,
                rstd: torch.Tensor,
                eps: float,
                num_tags: int,
                num_slots: int,
                num_scenes: int,
                **kwargs: Any,
            ) -> None:
                fwd_calls.append({
                    "grid": grid,
                    "rstd_aliases_out": rstd is out,
                    "dims": (num_tags, num_slots, num_scenes),
                    "kwargs": kwargs,
                })
                with torch.no_grad():
                    valid = owner_tags >= 0
                    safe_t = owner_tags.clamp(0, num_tags - 1).long()
                    t_idx = perm[safe_t]
                    safe_s = owner_slots.clamp(0, num_slots - 1).long()
                    tv = tag_emb[t_idx].float() * tag_w.float()
                    rs = rel_scale[safe_s].float()
                    rb = rel_bias[safe_s].float()
                    y = x.float() + ((tv * (1.0 + rs) + rb + owner_pos.float().unsqueeze(-1) * pos_w.float()) * valid.float().unsqueeze(-1)).sum(dim=1)
                    r = torch.rsqrt(y.square().mean(dim=-1) + eps)
                    enc = (y * r.unsqueeze(-1) * norm_w.float()).to(out.dtype)
                    is_sum = summary_sk >= 0
                    safe_sc = summary_sk.clamp(0, num_scenes - 1).long()
                    out.copy_(torch.where(is_sum.unsqueeze(-1), scene_emb[safe_sc].to(out.dtype), enc))
                    if kwargs["STORE_RSTD"]:
                        rstd.copy_(torch.where(is_sum, torch.zeros_like(r), r))

            return _launch

    class _SimTailBwd:
        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
            def _launch(
                grad_out: torch.Tensor,
                x: torch.Tensor,
                rstd: torch.Tensor,
                owner_tags: torch.Tensor,
                owner_slots: torch.Tensor,
                owner_pos: torch.Tensor,
                summary_sk: torch.Tensor,
                perm: torch.Tensor,
                tag_emb: torch.Tensor,
                tag_w: torch.Tensor,
                rel_scale: torch.Tensor,
                rel_bias: torch.Tensor,
                pos_w: torch.Tensor,
                norm_w: torch.Tensor,
                grad_x: torch.Tensor,
                buf_te: torch.Tensor,
                buf_rs: torch.Tensor,
                buf_rb: torch.Tensor,
                buf_se: torch.Tensor,
                buf_nw: torch.Tensor,
                buf_tw: torch.Tensor,
                buf_pw: torch.Tensor,
                rows: int,
                num_ctas: int,
                num_tags: int,
                num_slots: int,
                num_scenes: int,
                **kwargs: Any,
            ) -> None:
                bwd_calls.append({"grid": grid, "rows": rows, "num_ctas": num_ctas, "kwargs": kwargs})
                with torch.no_grad():
                    buf_nw.zero_()
                    buf_tw.zero_()
                    buf_pw.zero_()
                    for r in range(rows):
                        cta = r % num_ctas
                        g = grad_out[r].float()
                        sk = int(summary_sk[r].item())
                        if sk >= 0:
                            buf_se[cta, min(sk, num_scenes - 1)] += g
                            grad_x[r].zero_()
                        else:
                            y = x[r].float().clone()
                            for s in range(owner_tags.shape[1]):
                                tag = int(owner_tags[r, s].item())
                                if tag >= 0:
                                    t_idx = int(perm[min(tag, num_tags - 1)].item())
                                    s_idx = min(max(int(owner_slots[r, s].item()), 0), num_slots - 1)
                                    pos = float(owner_pos[r, s].item())
                                    tv = tag_emb[t_idx].float() * tag_w.float()
                                    y += tv * (1.0 + rel_scale[s_idx].float()) + rel_bias[s_idx].float() + pos * pos_w.float()
                            rv = float(rstd[r].item())
                            y_hat = y * rv
                            buf_nw[cta] += g * y_hat
                            gw = g * norm_w.float()
                            dot = (gw * y_hat).mean()
                            dy = rv * (gw - y_hat * dot)
                            grad_x[r].copy_(dy.to(grad_x.dtype))
                            for s in range(owner_tags.shape[1]):
                                tag = int(owner_tags[r, s].item())
                                if tag >= 0:
                                    t_idx = int(perm[min(tag, num_tags - 1)].item())
                                    s_idx = min(max(int(owner_slots[r, s].item()), 0), num_slots - 1)
                                    pos = float(owner_pos[r, s].item())
                                    e_t = tag_emb[t_idx].float()
                                    d_tv = dy * (1.0 + rel_scale[s_idx].float())
                                    buf_te[cta, t_idx] += d_tv * tag_w.float()
                                    buf_tw[cta] += d_tv * e_t
                                    buf_rs[cta, s_idx] += dy * (e_t * tag_w.float())
                                    buf_rb[cta, s_idx] += dy
                                    buf_pw[cta] += dy * pos

            return _launch

    monkeypatch.setattr(triton_v8, "_v8_owner_tag_tail_fwd", _SimTailFwd())
    monkeypatch.setattr(triton_v8, "_v8_owner_tag_tail_bwd", _SimTailBwd())

    d, n_tags, n_slots, n_scenes = 24, 10, 6, 4
    perm = torch.randperm(n_tags, dtype=torch.long)

    def _make_params(req_grad: bool) -> tuple[torch.Tensor, ...]:
        torch.manual_seed(202)
        return tuple(
            (torch.randn(shape, dtype=torch.float32) * 0.2).requires_grad_(req_grad)
            for shape in ((n_tags, d), (d,), (n_slots, d), (n_slots, d), (d,), (d,), (n_scenes, d))
        )

    # 1. Zero rows skip both fwd and bwd kernels and return exact zero gradients.
    p0 = _make_params(True)
    x0 = torch.empty((0, d), dtype=torch.float32, requires_grad=True)
    y0 = triton_v8.triton_owner_tag_tail(
        x0,
        torch.empty((0, 4), dtype=torch.int32),
        torch.empty((0, 4), dtype=torch.int32),
        torch.empty((0, 4), dtype=torch.float32),
        torch.empty((0,), dtype=torch.int32),
        perm, *p0, 1e-5, torch.bfloat16,
    )
    assert y0.shape == (0, d) and y0.dtype == torch.bfloat16
    g0 = torch.autograd.grad(y0, (x0, *p0), torch.empty_like(y0))
    assert all(torch.count_nonzero(g) == 0 for g in g0)
    assert not fwd_calls and not bwd_calls

    # 2. No-grad path passes STORE_RSTD=False and aliases Rstd to out.
    p_ng = _make_params(False)
    x_ng = torch.randn((5, d))
    tags_ng = torch.full((5, 4), -1, dtype=torch.int32)
    slots_ng = torch.full((5, 4), -1, dtype=torch.int32)
    pos_ng = torch.zeros((5, 4))
    sk_ng = torch.full((5,), -1, dtype=torch.int32)
    with torch.no_grad():
        out_ng = triton_v8.triton_owner_tag_tail(x_ng, tags_ng, slots_ng, pos_ng, sk_ng, perm, *p_ng, 1e-5, torch.bfloat16)
    assert out_ng.dtype == torch.bfloat16
    assert len(fwd_calls) == 1
    assert fwd_calls[0]["grid"] == (5,)
    assert fwd_calls[0]["rstd_aliases_out"] is True
    assert fwd_calls[0]["kwargs"]["STORE_RSTD"] is False
    assert fwd_calls[0]["kwargs"]["BLOCK_D"] == 32
    assert fwd_calls[0]["kwargs"]["num_warps"] == 1

    # 3. Grad-enabled path with out-of-bounds tag/slot/scene indices (clamped) & CTA cap (rows=140 -> 128 CTAs).
    fwd_calls.clear()
    bwd_calls.clear()
    rows = 140
    p_f = _make_params(True)
    p_r = tuple(t.detach().clone().requires_grad_(True) for t in p_f)
    torch.manual_seed(303)
    x_base = torch.randn((rows, d))
    x_f = x_base.clone().requires_grad_(True)
    x_r = x_base.clone().requires_grad_(True)

    tags = torch.full((rows, 4), -1, dtype=torch.int32)
    slots = torch.full((rows, 4), -1, dtype=torch.int32)
    pos = torch.rand((rows, 4))
    tags[:, 0] = torch.randint(0, n_tags, (rows,), dtype=torch.int32)
    slots[:, 0] = torch.randint(0, n_slots, (rows,), dtype=torch.int32)
    # Out-of-bounds positive tag, negative/overflow slot, and overflow summary scene index.
    tags[1, 1] = n_tags + 5
    slots[1, 1] = n_slots + 3
    tags[2, 1] = 2
    slots[2, 1] = -3
    sk = torch.full((rows,), -1, dtype=torch.int32)
    sk[0] = 0
    sk[5] = n_scenes + 4

    y_f = triton_v8.triton_owner_tag_tail(x_f, tags, slots, pos, sk, perm, *p_f, 1e-5, torch.float32)
    y_r = fused_owner_tag_tail(x_r, tags, slots, pos, sk, perm, *p_r, 1e-5, torch.float32)
    torch.testing.assert_close(y_f, y_r, atol=1e-5, rtol=1e-5)
    assert fwd_calls[0]["rstd_aliases_out"] is False
    assert fwd_calls[0]["kwargs"]["STORE_RSTD"] is True

    go = torch.randn_like(y_f)
    gf = torch.autograd.grad(y_f, (x_f, *p_f), go)
    gr = torch.autograd.grad(y_r, (x_r, *p_r), go)
    assert bwd_calls == [{
        "grid": (128,),
        "rows": rows,
        "num_ctas": 128,
        "kwargs": {"K_TAG": 4, "D": d, "BLOCK_D": 32, "num_warps": 2},
    }]
    for a, b in zip(gf, gr, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_triton_action_refs_cpu_stub_zero_size_and_grid_contracts(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    triton_v8 = import_triton_module("kernels._triton_v8")
    fwd_calls: list[dict[str, Any]] = []
    bwd_calls: list[dict[str, Any]] = []

    class _RecordFwd:
        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
            def _launch(
                ctx: torch.Tensor, refs: torch.Tensor, role: torch.Tensor, out: torch.Tensor, **kwargs: Any,
            ) -> None:
                assert ctx.is_contiguous() and refs.is_contiguous() and role.is_contiguous()
                fwd_calls.append({"grid": grid, "kwargs": kwargs})
                out.zero_()

            return _launch

    class _RecordBwd:
        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
            def _launch(
                grad_out: torch.Tensor, refs: torch.Tensor, grad_ctx: torch.Tensor, **kwargs: Any,
            ) -> None:
                assert grad_out.is_contiguous() and refs.is_contiguous()
                bwd_calls.append({"grid": grid, "grad_ctx_shape": tuple(grad_ctx.shape), "kwargs": kwargs})

            return _launch

    monkeypatch.setattr(triton_v8, "_v8_action_refs_fwd", _RecordFwd())
    monkeypatch.setattr(triton_v8, "_v8_action_refs_bwd_ctx", _RecordBwd())

    # Zero batch / zero k_max / zero num_tokens skip kernel launches.
    assert triton_v8.triton_action_refs_fwd(
        torch.zeros((4, 32)), torch.empty((0, 5, 3), dtype=torch.int32), torch.zeros((3, 32)),
    ).shape == (0, 5, 32)
    assert triton_v8.triton_action_refs_fwd(
        torch.zeros((4, 32)), torch.empty((2, 0, 3), dtype=torch.int32), torch.zeros((3, 32)),
    ).shape == (2, 0, 32)
    assert triton_v8.triton_action_refs_bwd_ctx(
        torch.empty((0, 5, 32)), torch.empty((0, 5, 3), dtype=torch.int32), 4,
    ).shape == (4, 32)
    assert triton_v8.triton_action_refs_bwd_ctx(
        torch.zeros((2, 5, 32)), torch.full((2, 5, 3), -1, dtype=torch.int32), 0,
    ).shape == (0, 32)
    assert not fwd_calls and not bwd_calls

    # Non-zero launch checks grid=(B*K,) and num_warps (2 for D<256, 4 for D>=256).
    for width, expected_block, expected_warps in ((48, 64, 2), (256, 256, 4)):
        fwd_calls.clear()
        bwd_calls.clear()
        ctx = torch.randn((10, width))
        refs = torch.full((3, 5, 3), -1, dtype=torch.int32)
        role = torch.randn((3, width))
        out = triton_v8.triton_action_refs_fwd(ctx, refs, role)
        assert out.shape == (3, 5, width) and out.dtype == torch.float32
        g_ctx = triton_v8.triton_action_refs_bwd_ctx(out, refs, 10)
        assert g_ctx.shape == (10, width) and g_ctx.dtype == torch.float32
        assert fwd_calls == [{"grid": (15,), "kwargs": {"D": width, "BLOCK_D": expected_block, "num_warps": expected_warps}}]
        assert bwd_calls == [{
            "grid": (15,),
            "grad_ctx_shape": (10, width),
            "kwargs": {"D": width, "BLOCK_D": expected_block, "num_warps": expected_warps},
        }]


def test_action_refs_custom_op_fake_and_all_masked_autograd_contracts() -> None:
    # Fake tensor implementations match real custom_op shapes and FP32 output dtype.
    ctx_bf16 = torch.randn((6, 16), dtype=torch.bfloat16, requires_grad=True)
    role_bf16 = torch.randn((3, 16), dtype=torch.bfloat16, requires_grad=True)
    refs_all_neg = torch.full((2, 3, 3), -1, dtype=torch.int32)
    fake_fwd = _action_refs_gather_fake(ctx_bf16, refs_all_neg, role_bf16)
    assert fake_fwd.shape == (2, 3, 16) and fake_fwd.dtype == torch.float32
    fake_bwd = _action_refs_bwd_ctx_fake(fake_fwd, refs_all_neg, 6)
    assert fake_bwd.shape == (6, 16) and fake_bwd.dtype == torch.float32

    # Direct custom op autograd preserves input dtypes (BF16) and handles all-(-1) refs cleanly.
    y_neg = _action_refs_gather_op(ctx_bf16, refs_all_neg, role_bf16)
    assert y_neg.dtype == torch.float32 and torch.count_nonzero(y_neg) == 0
    g_ctx_neg, g_role_neg = torch.autograd.grad(y_neg, (ctx_bf16, role_bf16), torch.ones_like(y_neg))
    assert g_ctx_neg.dtype == torch.bfloat16 and torch.count_nonzero(g_ctx_neg) == 0
    assert g_role_neg.dtype == torch.bfloat16 and torch.count_nonzero(g_role_neg) == 0
    assert _action_refs_bwd_ctx_op(torch.ones((2, 3, 16)), refs_all_neg, 6).count_nonzero() == 0


# ---------------------------------------------------------------------------
# Numerical equivalence tests (CPU + CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_structured_token_bag_forward_and_backward_matches_exact_fp32_sum(
    device: str, dtype: torch.dtype,
) -> None:
    torch.manual_seed(801)
    vocab, width, rows = 24, 32, 5
    weight = torch.randn((vocab, width), device=device, dtype=torch.float32, requires_grad=True)
    ref_weight = weight.detach().clone().requires_grad_()

    cat_ids = torch.zeros((rows, 32), device=device, dtype=torch.int32)
    cat_ids[0, :3] = torch.tensor([1, 5, 9], device=device, dtype=torch.int32)
    cat_ids[1, :2] = torch.tensor([2, 2], device=device, dtype=torch.int32)
    # Row 2 is completely empty (all 0 padding).
    cat_ids[3, :1] = torch.tensor([7], device=device, dtype=torch.int32)
    cat_ids[4, :4] = torch.tensor([3, 4, 5, 6], device=device, dtype=torch.int32)

    num_ids = torch.zeros((rows, 32), device=device, dtype=torch.int32)
    num_vals = torch.zeros((rows, 32), device=device, dtype=torch.float32)
    num_ids[0, :2] = torch.tensor([11, 12], device=device, dtype=torch.int32)
    num_vals[0, :2] = torch.tensor([0.5, -1.25], device=device, dtype=torch.float32)
    num_ids[3, :2] = torch.tensor([11, 15], device=device, dtype=torch.int32)
    num_vals[3, :2] = torch.tensor([2.0, 0.25], device=device, dtype=torch.float32)

    disc, num = structured_token_bag(cat_ids, num_ids, num_vals, weight, out_dtype=dtype)
    assert disc.dtype == dtype and num.dtype == dtype
    assert torch.count_nonzero(disc[2]) == 0
    assert torch.count_nonzero(num[2]) == 0

    # Reference exact FP32 sum.
    ref_disc = (ref_weight[cat_ids.long()] * (cat_ids > 0).float().unsqueeze(-1)).sum(dim=1)
    ref_num = (ref_weight[num_ids.long()] * ((num_ids > 0).float() * num_vals).unsqueeze(-1)).sum(dim=1)
    torch.testing.assert_close(disc.float(), ref_disc.to(dtype).float(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(num.float(), ref_num.to(dtype).float(), atol=1e-4, rtol=1e-4)

    grad_d = torch.randn((rows, width), device=device, dtype=torch.float32)
    grad_n = torch.randn((rows, width), device=device, dtype=torch.float32)
    (disc.float() * grad_d + num.float() * grad_n).sum().backward()
    (ref_disc.to(dtype).float() * grad_d + ref_num.to(dtype).float() * grad_n).sum().backward()
    assert weight.grad is not None and ref_weight.grad is not None
    # Padding row 0 must receive strictly zero gradient.
    assert torch.count_nonzero(weight.grad[0]) == 0
    torch.testing.assert_close(weight.grad, ref_weight.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("k_max", [4, 32, 64])
def test_sample_dense_actions_greedy_ties_fp64_cdf_and_padding_mask(device: str, k_max: int) -> None:
    log_probs = torch.full((5, k_max), -float("inf"), device=device, dtype=torch.float32)
    # Row 0: tie between index 1 and 3 -> greedy picks lowest index (1).
    log_probs[0, :4] = torch.tensor([-2.0, -0.5, -2.0, -0.5], device=device).log_softmax(-1)
    # Row 1 & 2: 2 equal options (0.5, 0.5) -> u=0.25 picks 0, u=0.75 (encoded as -0.25) picks 1.
    log_probs[1, :2] = math.log(0.5)
    log_probs[2, :2] = math.log(0.5)
    # Row 3: tiny tail mass at index 2 (exp(-12)) reached by u very close to 1.0 (encoded as -1e-7).
    log_probs[3, :3] = torch.tensor([0.0, -1.0, -12.0], device=device).log_softmax(-1)
    # Row 4: all -inf (no valid actions) -> ordinal must be -1.

    uniforms = torch.tensor([-1.0, 0.25, -0.25, -1e-7, 0.5], device=device, dtype=torch.float32)
    ordinals, selected = sample_dense_actions(log_probs, uniforms)
    assert ordinals.tolist() == [1, 0, 1, 2, -1]
    expected_sel = log_probs[torch.arange(4, device=device), ordinals[:4]]
    torch.testing.assert_close(selected[:4], expected_sel, atol=0, rtol=0)
    assert selected[4].item() == -float("inf")

    # Empty batch and zero-column shapes return empty tensors cleanly.
    ord_b0, sel_b0 = sample_dense_actions(
        torch.empty((0, k_max), device=device, dtype=torch.float32),
        torch.empty((0,), device=device, dtype=torch.float32),
    )
    assert ord_b0.shape == (0,) and sel_b0.shape == (0,)
    ord_k0, sel_k0 = sample_dense_actions(
        torch.empty((3, 0), device=device, dtype=torch.float32),
        torch.zeros((3,), device=device, dtype=torch.float32),
    )
    assert ord_k0.shape == (3,) and sel_k0.shape == (3,)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_owner_tag_tail_matches_reference_and_grads(device: str, dtype: torch.dtype) -> None:
    torch.manual_seed(17)
    n, d = 48, 32
    enc = StructuredTokenEncoder(64, d, compute_dtype=dtype).to(device)
    with torch.no_grad():
        enc.owner_rel_scale.weight.normal_(0.0, 0.1)
        enc.owner_rel_bias.weight.normal_(0.0, 0.1)
        enc.owner_pos_weight.normal_(0.0, 0.1)
    enc.shuffle_owner_tag_perm(torch.Generator(device=device).manual_seed(3))

    x0 = torch.randn((n, d), device=device, dtype=torch.float32)
    owner_tags = torch.full((n, 4), -1, device=device, dtype=torch.int32)
    owner_slots = torch.full((n, 4), -1, device=device, dtype=torch.int32)
    owner_pos = torch.zeros((n, 4), device=device, dtype=torch.float32)
    owner_tags[:, 0] = torch.randint(0, 12, (n,), device=device, dtype=torch.int32)
    owner_slots[:, 0] = torch.randint(0, enc.owner_rel_scale.num_embeddings, (n,), device=device, dtype=torch.int32)
    owner_pos[:, 0] = torch.rand((n,), device=device)
    owner_tags[::3, 1] = torch.randint(0, 12, (n // 3,), device=device, dtype=torch.int32)
    owner_slots[::3, 1] = torch.randint(0, enc.owner_rel_scale.num_embeddings, (n // 3,), device=device, dtype=torch.int32)
    owner_pos[::3, 1] = torch.rand((n // 3,), device=device)
    summary_sk = torch.full((n,), -1, device=device, dtype=torch.int32)
    summary_sk[::8] = torch.randint(0, enc.scene_summary_embed.num_embeddings, (n // 8,), device=device, dtype=torch.int32)
    go = torch.randn((n, d), device=device, dtype=dtype)

    x1 = x0.clone().requires_grad_(True)
    y1 = enc._owner_tag_tail(x1, owner_tags, owner_slots, owner_pos, summary_sk)
    y1.backward(go)
    grads_ref = [x1.grad] + [p.grad.clone() for p in enc.parameters() if p.grad is not None]

    enc.zero_grad(set_to_none=True)
    x2 = x0.clone().requires_grad_(True)
    assert enc.output_norm.weight is not None
    eps = float(1e-5 if enc.output_norm.eps is None else enc.output_norm.eps)
    y2 = fused_owner_tag_tail(
        x2, owner_tags, owner_slots, owner_pos, summary_sk,
        enc.owner_tag_perm, enc.owner_tag_embedding.weight, enc.owner_tag_weight,
        enc.owner_rel_scale.weight, enc.owner_rel_bias.weight, enc.owner_pos_weight,
        enc.output_norm.weight, enc.scene_summary_embed.weight, eps, dtype,
    )
    y2.backward(go)
    grads_fused = [x2.grad] + [p.grad.clone() for p in enc.parameters() if p.grad is not None]

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert y2.dtype == dtype
    torch.testing.assert_close(y1.float(), y2.float(), atol=tol, rtol=tol)
    assert len(grads_ref) == len(grads_fused)
    for g1, g2 in zip(grads_ref, grads_fused, strict=True):
        assert g1 is not None and g2 is not None
        torch.testing.assert_close(g1.float(), g2.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_action_refs_matches_reference_and_grads(device: str, dtype: torch.dtype) -> None:
    torch.manual_seed(29)
    b, k, t, d = 12, 8, 64, 32
    ctx0 = torch.randn((t, d), device=device, dtype=dtype)
    role0 = torch.randn((3, d), device=device, dtype=dtype)
    refs = torch.randint(0, t, (b, k, 3), device=device, dtype=torch.int32)
    refs = torch.where(torch.rand((b, k, 3), device=device) < 0.35, refs, torch.tensor(-1, device=device, dtype=torch.int32))
    go = torch.randn((b, k, d), device=device, dtype=torch.float32)

    c1, r1 = ctx0.clone().requires_grad_(True), role0.clone().requires_grad_(True)
    y1 = fused_action_refs(c1, refs, r1)
    y1.backward(go)

    c2, r2 = ctx0.clone().requires_grad_(True), role0.clone().requires_grad_(True)
    y2 = torch.zeros((b, k, d), device=device, dtype=torch.float32)
    for s in range(3):
        sr = refs[..., s]
        sv = (sr >= 0).float().unsqueeze(-1)
        y2 = y2 + (F.embedding(sr.clamp_min(0).long(), c2).float() + r2[s].float()) * sv
    y2.backward(go)

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert y1.dtype == torch.float32
    torch.testing.assert_close(y1, y2, atol=tol, rtol=tol)
    assert c1.grad is not None and c2.grad is not None
    assert r1.grad is not None and r2.grad is not None
    assert c1.grad.dtype == dtype and r1.grad.dtype == dtype
    torch.testing.assert_close(c1.grad.float(), c2.grad.float(), atol=tol, rtol=tol)
    torch.testing.assert_close(r1.grad.float(), r2.grad.float(), atol=tol, rtol=tol)


# ---------------------------------------------------------------------------
# Migrated loss-core parity tests (from retired test_phase2_ops.py)
# ---------------------------------------------------------------------------


def test_policy_batch_report_off_policy_gradients_and_char_dead_stats() -> None:
    torch.manual_seed(99)
    n, k_max = 16, 6
    logits = torch.randn((n, k_max), dtype=torch.float32, requires_grad=True)
    all_logps = torch.log_softmax(logits, dim=-1)
    chosen = torch.randint(0, k_max, (n,))
    current = all_logps.gather(1, chosen[:, None]).squeeze(1)
    ent = -(all_logps.exp() * all_logps).sum(dim=-1)
    tail_barrier = (logits.square().mean(dim=-1)) * 0.1

    host = np.zeros((7, n), dtype=np.float32)
    host[0] = np.array([1 if i % 2 == 0 else 0 for i in range(n)], dtype=np.float32)
    host[1] = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    host[2] = 0.25
    host[3] = 0.01
    host[4] = current.detach().numpy() - 0.05
    host[5] = np.where(host[0] > 0.5, 0.0, 0.02)
    host[6] = np.array([-1 if i == 0 else (i % 6) for i in range(n)], dtype=np.float32)

    prepared = PolicyReportHost(num_choices=n, active_count=n, has_policy_signal=True, metadata=host)
    losses = TrainingBatchLosses(
        log_probs=current,
        entropies=ent,
        choice_counts=torch.full((n,), k_max, dtype=torch.int32),
        tail_barrier=tail_barrier,
        raw_max_gap=torch.ones((n,), dtype=torch.float32) * 0.5,
        softcap_sat=torch.ones((n,), dtype=torch.float32) * 0.1,
        dead_option=torch.ones((n,), dtype=torch.float32) * 0.25,
        strat_multi_mask=torch.ones((n,), dtype=torch.float32),
        all_log_probs=all_logps,
    )
    prox = ProximalBatch(
        selected_logps=current.detach() - 0.02,
        all_logps=torch.log_softmax(logits.detach() + 0.05, dim=-1),
    )
    options = RLOOOptions(
        policy_update_enabled=True,
        combat_entropy_weight=0.01,
        tail_barrier_weight=0.02,
        ppo_clip_eps=0.2,
        proximal_weight_clip=2.0,
    )
    reports = _Reports()
    total, row, errors = _batch_report(
        losses,
        options,
        reports=reports,
        debug_validation=True,
        audit_behavior=False,
        off_policy=True,
        at_proximal=False,
        prepared=prepared,
        uploaded=None,
        proximal_batch=prox,
    )
    assert errors is None
    assert row.shape == (1, POLICY_REPORT_WIDTH)
    assert reports.policy_objective_decisions == n
    char_dead_cnt = row[0, -6:]
    char_dead_sum = row[0, -12:-6]
    assert torch.allclose(char_dead_sum, char_dead_cnt * 0.25, atol=1e-6)
    assert float(char_dead_cnt.sum().item()) == 8.0

    total.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert float(logits.grad.abs().sum().item()) > 0.0


def test_critic_value_report_matches_hl_gauss_reference_and_grads() -> None:
    torch.manual_seed(7)
    n, bins = 12, 32
    cfg = CriticConfig(layers=1, readout_layers=0, hl_gauss_bins=bins, value_min=-0.5, value_max=7.5)
    critic = CriticHead(16, 4, heads=2, feed_forward_width=32, config=cfg)

    v_logits = torch.randn((n, bins), dtype=torch.float32, requires_grad=True)
    m_logits = torch.randn((n, bins), dtype=torch.float32, requires_grad=True)
    w_logit = torch.randn((n,), dtype=torch.float32, requires_grad=True)
    h_logit = torch.randn((n,), dtype=torch.float32, requires_grad=True)
    meta = torch.stack((
        torch.linspace(-1.0, 8.0, n),
        torch.linspace(0.0, 6.0, n),
        torch.tensor([float(i % 2) for i in range(n)]),
        torch.linspace(0.1, 1.0, n),
        torch.tensor([1.0 if i < 7 else 0.0 for i in range(n)]),
    ))

    out = CriticOutput(v_logits, m_logits, w_logit, h_logit)
    loss, stats = _critic_value_report(critic, out, cfg, meta, float(n))
    loss.backward()

    v_ref = v_logits.detach().clone().requires_grad_(True)
    m_ref = m_logits.detach().clone().requires_grad_(True)
    w_ref = w_logit.detach().clone().requires_grad_(True)
    h_ref = h_logit.detach().clone().requires_grad_(True)
    combat = meta[4]
    between = 1.0 - combat
    ref_step = (
        cfg.value_loss_weight * critic.hl_gauss_loss(v_ref, meta[0])
        + cfg.macro_value_loss_weight * critic.hl_gauss_loss(m_ref, meta[1]) * between
        + cfg.win_aux_weight * F.binary_cross_entropy_with_logits(w_ref, meta[2], reduction="none")
        + cfg.hp_aux_weight * F.smooth_l1_loss(h_ref.sigmoid(), meta[3], reduction="none") * combat
    )
    ref_loss = ref_step.sum() / float(n)
    ref_loss.backward()

    assert torch.allclose(loss.detach(), ref_loss.detach(), atol=1e-6)
    assert stats.shape == (1, 14)
    assert v_logits.grad is not None and v_ref.grad is not None
    assert m_logits.grad is not None and m_ref.grad is not None
    assert w_logit.grad is not None and w_ref.grad is not None
    assert h_logit.grad is not None and h_ref.grad is not None
    assert torch.allclose(v_logits.grad, v_ref.grad, atol=1e-6)
    assert torch.allclose(m_logits.grad, m_ref.grad, atol=1e-6)
    assert torch.allclose(w_logit.grad, w_ref.grad, atol=1e-6)
    assert torch.allclose(h_logit.grad, h_ref.grad, atol=1e-6)


# ---------------------------------------------------------------------------
# K-way without-replacement sampling (CPU stub contract + CPU/CUDA parity)
# ---------------------------------------------------------------------------


def _ref_sample_kway_fp64(
    log_probs: np.ndarray,
    uniforms: np.ndarray,
    *,
    min_action_prob: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bsz, k_max = log_probs.shape
    m_branches = uniforms.shape[1]
    ords = np.full((bsz, m_branches), -1, dtype=np.int64)
    lps = np.zeros((bsz, m_branches), dtype=np.float32)
    top1 = np.zeros((bsz,), dtype=np.float32)
    ent = np.zeros((bsz,), dtype=np.float32)
    elig = np.zeros((bsz,), dtype=np.int32)

    for b in range(bsz):
        row = log_probs[b].astype(np.float32)
        valid = [c for c in range(k_max) if math.isfinite(float(row[c])) and float(row[c]) <= 0.0]
        masses = [float(np.exp(np.float32(row[c]))) for c in valid]
        total0 = sum(masses)
        if total0 > 0.0:
            top1[b] = np.float32(max(masses) / total0)
            ent[b] = np.float32(max(0.0, -sum(p * float(row[c]) for c, p in zip(valid, masses, strict=True))))
        if min_action_prob <= 0.0:
            elig[b] = len(valid)
        elif total0 > 0.0:
            thresh = float(min_action_prob) * total0
            elig[b] = sum(1 for p in masses if p >= thresh)

        avail = list(valid)
        for m in range(m_branches):
            if not avail:
                break
            u = float(np.float32(uniforms[b, m]))
            rem_masses = [float(np.exp(np.float32(row[c]))) for c in avail]
            rem_total = sum(rem_masses)
            if u < -0.5 or rem_total <= 0.0:
                best_c = avail[0]
                best_v = float(row[best_c])
                for c in avail[1:]:
                    v = float(row[c])
                    if v > best_v:
                        best_v = v
                        best_c = c
                chosen = best_c
            else:
                u64 = u + 1.0 if u < 0.0 else u
                threshold = u64 * rem_total
                running = 0.0
                chosen = avail[-1]
                for c, p in zip(avail, rem_masses, strict=True):
                    running += p
                    if running > threshold:
                        chosen = c
                        break
            ords[b, m] = chosen
            lps[b, m] = row[chosen]
            avail.remove(chosen)
    return ords, lps, top1, ent, elig


def test_triton_sample_dense_actions_kway_cpu_stub_contracts(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    triton_v8 = import_triton_module("kernels._triton_v8")
    calls: list[dict[str, Any]] = []

    class _RecordKWay:
        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
            def _launch(
                logp: torch.Tensor,
                uniforms: torch.Tensor,
                ordinals: torch.Tensor,
                base_logps: torch.Tensor,
                top1_prob: torch.Tensor,
                entropy: torch.Tensor,
                eligible_count: torch.Tensor,
                k_max: int,
                min_action_prob: float,
                *,
                MAX_BRANCHES: int,
                BLOCK: int,
            ) -> None:
                assert logp.dtype == torch.float32 and logp.is_contiguous()
                assert uniforms.dtype == torch.float32 and uniforms.is_contiguous()
                assert ordinals.dtype == torch.int64 and ordinals.shape == uniforms.shape
                assert base_logps.dtype == torch.float32 and base_logps.shape == uniforms.shape
                assert top1_prob.dtype == torch.float32 and top1_prob.shape == (logp.shape[0],)
                assert entropy.dtype == torch.float32 and entropy.shape == (logp.shape[0],)
                assert eligible_count.dtype == torch.int32 and eligible_count.shape == (logp.shape[0],)
                calls.append({
                    "grid": grid,
                    "k_max": k_max,
                    "min_action_prob": min_action_prob,
                    "MAX_BRANCHES": MAX_BRANCHES,
                    "BLOCK": BLOCK,
                })
                ordinals.fill_(0)
                base_logps.zero_()
                top1_prob.fill_(1.0)
                entropy.zero_()
                eligible_count.fill_(1)

            return _launch

    monkeypatch.setattr(triton_v8, "_v8_sample_dense_actions_kway", _RecordKWay())

    # Zero batch and zero k_max skip kernel launches cleanly.
    o0, lp0, t0, e0, c0 = triton_v8.triton_sample_dense_actions_kway(
        torch.empty((0, 8), dtype=torch.float32),
        torch.empty((0, 3), dtype=torch.float32),
        min_action_prob=0.05,
    )
    assert o0.shape == (0, 3) and lp0.shape == (0, 3) and t0.shape == (0,) and e0.shape == (0,) and c0.shape == (0,)
    ok0, lpk0, tk0, ek0, ck0 = triton_v8.triton_sample_dense_actions_kway(
        torch.empty((2, 0), dtype=torch.float32),
        torch.zeros((2, 2), dtype=torch.float32),
    )
    assert ok0.tolist() == [[-1, -1], [-1, -1]]
    assert lpk0.tolist() == [[0.0, 0.0], [0.0, 0.0]]
    assert tk0.tolist() == [0.0, 0.0] and ek0.tolist() == [0.0, 0.0] and ck0.tolist() == [0, 0]
    assert not calls

    # Grid, BLOCK clamping, MAX_BRANCHES constexpr, and non-contiguous BF16 handling.
    for k_max, expected_block in ((4, 32), (32, 32), (64, 64), (96, 128), (256, 128)):
        for m_branches in (1, 2, 3, 4):
            calls.clear()
            lp = torch.zeros((6, k_max), dtype=torch.bfloat16)[::2]
            u = torch.zeros((6, m_branches), dtype=torch.bfloat16)[::2]
            res = triton_v8.triton_sample_dense_actions_kway(lp, u, min_action_prob=0.125)
            assert len(res) == 5
            assert calls == [{
                "grid": (3,),
                "k_max": k_max,
                "min_action_prob": 0.125,
                "MAX_BRANCHES": m_branches,
                "BLOCK": expected_block,
            }]

    with pytest.raises(ValueError, match="1..4"):
        triton_v8.triton_sample_dense_actions_kway(
            torch.zeros((2, 4), dtype=torch.float32),
            torch.zeros((2, 5), dtype=torch.float32),
        )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("max_branches", [1, 2, 3, 4])
@pytest.mark.parametrize("k_max", [4, 32, 64])
def test_sample_dense_actions_kway_boundaries_and_parity(
    device: str, max_branches: int, k_max: int,
) -> None:
    log_probs = torch.full((7, k_max), -float("inf"), device=device, dtype=torch.float32)
    # Row 0: 4 actions with ties -> greedy picks descending log_probs, ties broken by lowest index.
    log_probs[0, :4] = torch.tensor([-2.0, -0.5, -2.0, -0.5], device=device).log_softmax(-1)
    # Row 1: 4 distinct actions (A >= M) with stochastic draws.
    log_probs[1, :4] = torch.tensor([0.2, -0.4, -1.1, -2.5], device=device).log_softmax(-1)
    # Row 2: single legal action at index 2 (A = 1 < M for M > 1).
    log_probs[2, 2] = 0.0
    # Row 3: 2 legal actions (A = 2 < M for M > 2).
    log_probs[3, :2] = torch.tensor([0.8, -0.3], device=device).log_softmax(-1)
    # Row 4: all -inf (A = 0).
    # Row 5: sharp distribution with tiny tail + FP32-underflow valid action (-120.0).
    log_probs[5, :3] = torch.tensor([0.0, -12.0, -13.0], device=device).log_softmax(-1)
    log_probs[5, 3] = -120.0
    # Row 6: non-contiguous indices (valid actions at 0, 2, k_max - 1).
    r6_vals = torch.tensor([-0.1, -0.7, -1.4], device=device).log_softmax(-1)
    log_probs[6, 0] = r6_vals[0]
    log_probs[6, 2] = r6_vals[1]
    log_probs[6, k_max - 1] = r6_vals[2]

    raw_u = np.array(
        [
            [-1.0, -1.0, -1.0, -1.0],
            [0.15, -0.20, 0.45, -0.05],
            [0.3, 0.4, 0.2, 0.1],
            [-0.1, 0.25, 0.5, -0.4],
            [0.2, 0.3, 0.4, 0.5],
            [-1e-7, 0.1, 0.4, -0.3],
            [0.49, -0.49, 0.0, -0.1],
        ],
        dtype=np.float32,
    )[:, :max_branches]
    uniforms = torch.from_numpy(np.ascontiguousarray(raw_u)).to(device)

    for min_p in (0.0, 0.15):
        out = sample_dense_actions_kway(log_probs, uniforms, min_action_prob=min_p)
        assert isinstance(out, KWayActionSamples)
        ords, base_lps, top1, ent, elig = out
        assert ords.shape == (7, max_branches) and ords.dtype == torch.int64
        assert base_lps.shape == (7, max_branches) and base_lps.dtype == torch.float32
        assert top1.shape == (7,) and ent.shape == (7,) and elig.shape == (7,)

        ref_o, ref_lp, ref_t1, ref_ent, ref_el = _ref_sample_kway_fp64(
            log_probs.cpu().numpy(), raw_u, min_action_prob=min_p,
        )
        assert ords.cpu().tolist() == ref_o.tolist()
        torch.testing.assert_close(base_lps.cpu(), torch.from_numpy(ref_lp), atol=0.0, rtol=0.0)
        torch.testing.assert_close(top1.cpu(), torch.from_numpy(ref_t1), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ent.cpu(), torch.from_numpy(ref_ent), atol=1e-6, rtol=1e-6)
        assert elig.cpu().tolist() == ref_el.tolist()

        # Distinctness of drawn actions & exact marginal base_logp check (never conditional!).
        lp_cpu = log_probs.cpu()
        for b in range(7):
            valid_drawn = [o for o in ords[b].cpu().tolist() if o >= 0]
            assert len(valid_drawn) == len(set(valid_drawn))
            for m in range(max_branches):
                o = int(ords[b, m].item())
                if o == -1:
                    assert float(base_lps[b, m].item()) == 0.0
                else:
                    assert float(base_lps[b, m].item()) == float(lp_cpu[b, o].item())

        # Column 0 must match single-way sample_dense_actions on all valid rows.
        single_o, single_lp = sample_dense_actions(log_probs, uniforms[:, 0])
        for b in (0, 1, 2, 3, 5, 6):
            assert int(ords[b, 0].item()) == int(single_o[b].item())
            assert float(base_lps[b, 0].item()) == float(single_lp[b].item())

    # Empty batch and zero-column shapes.
    empty_b = sample_dense_actions_kway(
        torch.empty((0, k_max), device=device, dtype=torch.float32),
        torch.empty((0, max_branches), device=device, dtype=torch.float32),
    )
    assert empty_b.ordinals.shape == (0, max_branches)
    assert empty_b.eligible_count.shape == (0,)
    empty_k = sample_dense_actions_kway(
        torch.empty((3, 0), device=device, dtype=torch.float32),
        torch.zeros((3, max_branches), device=device, dtype=torch.float32),
    )
    assert empty_k.ordinals.tolist() == [[-1] * max_branches] * 3
    assert empty_k.base_logps.tolist() == [[0.0] * max_branches] * 3
    assert empty_k.eligible_count.tolist() == [0, 0, 0]


def test_sample_dense_actions_kway_matches_exact_wor_subset_probabilities() -> None:
    from collections import Counter

    from autospire.training.ytree_rloo import wor_subset_probability

    probs = np.array([0.45, 0.30, 0.15, 0.10], dtype=np.float64)
    lp_row = torch.tensor(np.log(probs), dtype=torch.float32)
    n_trials = 40_000
    rng = np.random.default_rng(20270102)

    for k in (2, 3):
        u_raw = rng.random((n_trials, k), dtype=np.float64)
        u_enc = np.where((u_raw > 0.5) & (u_raw < 1.0), u_raw - 1.0, u_raw).astype(np.float32)
        out = sample_dense_actions_kway(lp_row.unsqueeze(0).expand(n_trials, -1), torch.from_numpy(u_enc))
        ords = out.ordinals.numpy()
        counts: Counter[tuple[int, ...]] = Counter()
        for row in ords:
            assert len(set(row.tolist())) == k
            counts[tuple(sorted(int(x) for x in row))] += 1
        for subset, cnt in counts.items():
            emp = cnt / n_trials
            exact = wor_subset_probability([probs[i] for i in subset], 1.0)
            assert abs(emp - exact) < 0.012, f"subset={subset} emp={emp:.4f} exact={exact:.4f}"

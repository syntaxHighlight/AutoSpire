"""Tests for ActionHead K/G bucketing equivalence and decoupled Actor static buckets."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from autospire.representation.packing import build_action_bucket_plan
from autospire.representation.scene_schema import (
    OPERATIONS,
    SCENE_KINDS,
    V8_ACTION_MAX_GROUPS,
    V8_ACTION_REF_SLOTS,
    V8_ACTION_SCALAR_DIM,
)
from autospire.torch_model.action_head import ActionHead
from autospire.torch_model.static_buckets import ACTOR_GRAPH_BUCKETS


def test_actor_graph_buckets_labels_unique_and_decoupled() -> None:
    labels = [b.label for b in ACTOR_GRAPH_BUCKETS]
    assert len(labels) == len(set(labels))

    def _pick(n_items: int, span: int, max_actions: int) -> tuple[int, int, int]:
        for b in ACTOR_GRAPH_BUCKETS:
            if n_items <= b.batch and span <= b.backbone_cap and max_actions <= b.action_k_cap:
                return (b.batch, b.backbone_cap, b.action_k_cap)
        raise AssertionError("No bucket matched")

    # High-span batch with <=32 actions must NOT be forced into k=64.
    assert _pick(250, 13_500, 20) == (256, 14_336, 24)
    assert _pick(250, 15_000, 28) == (256, 16_384, 32)
    # Hot mid-span batch gets tighter 10240 backbone cap and k=16.
    assert _pick(250, 9_800, 15) == (256, 10_240, 16)
    # Overflow K>32 at mid-span stays in 12288 instead of 16384.
    assert _pick(200, 10_000, 40) == (256, 12_288, 64)


def test_build_action_bucket_plan_partitions_and_respects_killswitch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(7)
    bsz, k_max = 200, 40
    groups = np.full((bsz, k_max), -1, dtype=np.int32)
    # 120 small-K decisions (K<=8, G<=3), 60 mid-K (9..16, G<=4), 20 high-K (25..40, G<=10)
    for i in range(120):
        k = int(rng.integers(1, 9))
        groups[i, :k] = rng.integers(0, 3, size=k, dtype=np.int32)
    for i in range(120, 180):
        k = int(rng.integers(9, 17))
        groups[i, :k] = rng.integers(0, 4, size=k, dtype=np.int32)
    for i in range(180, 200):
        k = int(rng.integers(26, 41))
        groups[i, :k] = rng.integers(0, 10, size=k, dtype=np.int32)

    monkeypatch.delenv("AUTOSPIRE_ACTION_HEAD_BUCKETS", raising=False)
    plan = build_action_bucket_plan(groups)
    assert plan is not None
    assert plan.order is not None and plan.inv_order is not None
    assert len(plan.slices) >= 2
    assert np.array_equal(plan.inv_order[plan.order], np.arange(bsz, dtype=np.int32))
    # First bucket must tighten both K and G.
    start0, stop0, k_cap0, g_cap0 = plan.slices[0]
    assert stop0 - start0 == 120
    assert k_cap0 == 8
    assert g_cap0 == 4

    monkeypatch.setenv("AUTOSPIRE_ACTION_HEAD_BUCKETS", "0")
    assert build_action_bucket_plan(groups) is None


def test_score_dense_bucketed_matches_unbucketed_fwd_and_bwd() -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(123)
    width, heads = 32, 4
    num_tokens = 256
    bsz, k_max = 160, 36

    groups_np = np.full((bsz, k_max), -1, dtype=np.int32)
    ops_np = np.full((bsz, k_max), -1, dtype=np.int32)
    refs_np = np.full((bsz, k_max, V8_ACTION_REF_SLOTS), -1, dtype=np.int32)
    scalars_np = np.zeros((bsz, k_max, V8_ACTION_SCALAR_DIM), dtype=np.float32)
    scenes_np = rng.integers(0, len(SCENE_KINDS), size=bsz, dtype=np.int32)
    summaries_np = rng.integers(0, num_tokens, size=bsz, dtype=np.int32)

    for i in range(bsz):
        if i < 90:
            k = int(rng.integers(1, 9))
            g_hi = 3
        elif i < 140:
            k = int(rng.integers(9, 17))
            g_hi = 6
        else:
            k = int(rng.integers(25, 37))
            g_hi = V8_ACTION_MAX_GROUPS
        groups_np[i, :k] = rng.integers(0, g_hi, size=k, dtype=np.int32)
        ops_np[i, :k] = rng.integers(0, len(OPERATIONS), size=k, dtype=np.int32)
        for s in range(V8_ACTION_REF_SLOTS):
            present = rng.random(k) < 0.6
            refs_np[i, :k, s] = np.where(present, rng.integers(0, num_tokens, size=k), -1).astype(np.int32)
        scalars_np[i, :k] = rng.normal(0.0, 0.5, size=(k, V8_ACTION_SCALAR_DIM)).astype(np.float32)

    plan = build_action_bucket_plan(groups_np)
    assert plan is not None and len(plan.slices) >= 2

    head_ref = ActionHead(
        width,
        heads,
        logit_softcap=14.0,
        scene_logit_softcaps={"combat": 14.0, "card_select": 8.0, "map": 10.0, "meta": 10.0},
        group_logit_softcap=10.0,
    )
    # Break zero-init on output projections so cross-attn / group-attn grads are non-trivial.
    with torch.no_grad():
        for name, param in head_ref.named_parameters():
            if name.endswith(("out_proj.weight", "ffn_out.weight", "group_pool_w")):
                param.normal_(0.0, 0.1)

    head_bkt = ActionHead(
        width,
        heads,
        logit_softcap=14.0,
        scene_logit_softcaps={"combat": 14.0, "card_select": 8.0, "map": 10.0, "meta": 10.0},
        group_logit_softcap=10.0,
    )
    head_bkt.load_state_dict(head_ref.state_dict())

    ctx_base = torch.randn((num_tokens, width), dtype=torch.float32)
    ctx_ref = ctx_base.clone().requires_grad_(True)
    ctx_bkt = ctx_base.clone().requires_grad_(True)

    ops_t = torch.from_numpy(ops_np)
    groups_t = torch.from_numpy(groups_np)
    refs_t = torch.from_numpy(refs_np)
    scalars_t = torch.from_numpy(scalars_np)
    scenes_t = torch.from_numpy(scenes_np)
    summaries_t = torch.from_numpy(summaries_np)

    out_ref = head_ref.score_dense(
        ctx_ref,
        action_ops=ops_t,
        action_groups=groups_t,
        action_refs=refs_t,
        action_scalars=scalars_t,
        decision_scene_kinds=scenes_t,
        summary_indices=summaries_t,
        compute_dtype=torch.float32,
        compute_entropy=True,
        compute_tail_barrier=True,
    )
    out_bkt = head_bkt.score_dense_bucketed(
        ctx_bkt,
        action_ops=ops_t,
        action_groups=groups_t,
        action_refs=refs_t,
        action_scalars=scalars_t,
        decision_scene_kinds=scenes_t,
        summary_indices=summaries_t,
        compute_dtype=torch.float32,
        bucket_plan=plan,
        bucket_order=torch.from_numpy(plan.order) if plan.order is not None else None,
        bucket_inv_order=torch.from_numpy(plan.inv_order) if plan.inv_order is not None else None,
        compute_entropy=True,
        compute_tail_barrier=True,
    )

    valid = groups_t >= 0
    assert torch.equal(out_bkt.choice_counts, out_ref.choice_counts)
    assert torch.all(torch.isneginf(out_bkt.log_probs[~valid]))
    assert torch.allclose(out_bkt.log_probs[valid], out_ref.log_probs[valid], atol=1e-5, rtol=1e-5)
    assert out_ref.entropies is not None and out_bkt.entropies is not None
    assert torch.allclose(out_bkt.entropies, out_ref.entropies, atol=1e-5, rtol=1e-5)
    assert out_ref.tail_barrier is not None and out_bkt.tail_barrier is not None
    assert torch.allclose(out_bkt.tail_barrier, out_ref.tail_barrier, atol=1e-5, rtol=1e-5)
    assert out_ref.raw_max_gap is not None and out_bkt.raw_max_gap is not None
    assert torch.allclose(out_bkt.raw_max_gap, out_ref.raw_max_gap, atol=1e-5, rtol=1e-5)
    assert out_ref.softcap_sat is not None and out_bkt.softcap_sat is not None
    assert torch.allclose(out_bkt.softcap_sat, out_ref.softcap_sat, atol=1e-5, rtol=1e-5)
    assert out_ref.dead_option is not None and out_bkt.dead_option is not None
    assert torch.allclose(out_bkt.dead_option, out_ref.dead_option, atol=1e-5, rtol=1e-5)
    assert out_ref.strat_multi_mask is not None and out_bkt.strat_multi_mask is not None
    assert torch.equal(out_bkt.strat_multi_mask, out_ref.strat_multi_mask)

    weights = torch.randn((bsz, k_max), dtype=torch.float32) * valid.float()
    loss_ref = (
        torch.where(valid, out_ref.log_probs, 0.0) * weights
    ).sum() + out_ref.entropies.sum() * 0.2 + out_ref.tail_barrier.sum() * 0.5
    loss_bkt = (
        torch.where(valid, out_bkt.log_probs, 0.0) * weights
    ).sum() + out_bkt.entropies.sum() * 0.2 + out_bkt.tail_barrier.sum() * 0.5
    loss_ref.backward()
    loss_bkt.backward()

    assert ctx_ref.grad is not None and ctx_bkt.grad is not None
    assert torch.allclose(ctx_bkt.grad, ctx_ref.grad, atol=1e-4, rtol=1e-4)
    for (name, p_ref), (_, p_bkt) in zip(head_ref.named_parameters(), head_bkt.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_bkt.grad is None, f"Unexpected grad on {name}"
        else:
            assert p_bkt.grad is not None, f"Missing grad on {name}"
            assert torch.allclose(p_bkt.grad, p_ref.grad, atol=1e-4, rtol=1e-4), f"Grad mismatch on {name}"


def test_column_transfer_and_native_slab_preserve_int32_columns() -> None:
    from autospire.engine.packing import pack as pack_slab
    from kernels.torch_device import ColumnTransfer

    i64_col = np.asarray([0, 3, 7], dtype=np.int64)
    i32_col = np.asarray([-1, 0, 42, -1, 1024], dtype=np.int32)
    f32_col = np.asarray([1.5, -2.25, 0.0], dtype=np.float32)

    # 1. Pure-NumPy ColumnTransfer (slab=None) buffer layout
    ct = ColumnTransfer((i64_col,), (f32_col,), int32s=(i32_col,))
    assert ct.size == 8 * 3 + 4 * 5 + 4 * 3
    assert np.array_equal(ct._buffer[: ct.offset].view(np.int64), i64_col)
    assert np.array_equal(ct._buffer[ct.offset : ct.i32_offset].view(np.int32), i32_col)
    assert np.array_equal(ct._buffer[ct.i32_offset :].view(np.float32), f32_col)

    # 2. Rust spire_pack_slab host slab round-trip + bind()
    slab = pack_slab(torch.device("cpu"), (i64_col,), (f32_col,), int32s=(i32_col,))
    assert slab is not None
    assert slab.transfer.size == 8 * 3 + 4 * 5 + 4 * 3
    bound_slab = slab.transfer.bind(torch.device("cpu"))
    assert bound_slab[i64_col].dtype == torch.int64
    assert bound_slab[i32_col].dtype == torch.int32
    assert bound_slab[f32_col].dtype == torch.float32
    assert torch.equal(bound_slab[i64_col], torch.from_numpy(i64_col))
    assert torch.equal(bound_slab[i32_col], torch.from_numpy(i32_col))
    assert torch.equal(bound_slab[f32_col], torch.from_numpy(f32_col))

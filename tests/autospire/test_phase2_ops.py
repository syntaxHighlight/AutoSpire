"""Phase 2 operator optimization parity tests (fused owner_tag_tail, fused action_refs, A9 loss cores)."""

from __future__ import annotations

import numpy as np
import torch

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
from kernels.token_action_ops import fused_action_refs, fused_owner_tag_tail


def test_fused_owner_tag_tail_cpu_matches_reference_and_grads() -> None:
    torch.manual_seed(17)
    n, d = 48, 32
    enc = StructuredTokenEncoder(64, d, compute_dtype=torch.float32)
    with torch.no_grad():
        enc.owner_rel_scale.weight.normal_(0.0, 0.1)
        enc.owner_rel_bias.weight.normal_(0.0, 0.1)
        enc.owner_pos_weight.normal_(0.0, 0.1)
    enc.shuffle_owner_tag_perm(torch.Generator().manual_seed(3))

    x0 = torch.randn((n, d), dtype=torch.float32)
    owner_tags = torch.full((n, 4), -1, dtype=torch.int32)
    owner_slots = torch.full((n, 4), -1, dtype=torch.int32)
    owner_pos = torch.zeros((n, 4), dtype=torch.float32)
    owner_tags[:, 0] = torch.randint(0, 12, (n,), dtype=torch.int32)
    owner_slots[:, 0] = torch.randint(0, enc.owner_rel_scale.num_embeddings, (n,), dtype=torch.int32)
    owner_pos[:, 0] = torch.rand((n,))
    owner_tags[::3, 1] = torch.randint(0, 12, (n // 3,), dtype=torch.int32)
    owner_slots[::3, 1] = torch.randint(0, enc.owner_rel_scale.num_embeddings, (n // 3,), dtype=torch.int32)
    owner_pos[::3, 1] = torch.rand((n // 3,))
    summary_sk = torch.full((n,), -1, dtype=torch.int32)
    summary_sk[::8] = torch.randint(0, enc.scene_summary_embed.num_embeddings, (n // 8,), dtype=torch.int32)
    go = torch.randn((n, d), dtype=torch.float32)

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
        enc.output_norm.weight, enc.scene_summary_embed.weight, eps, torch.float32,
    )
    y2.backward(go)
    grads_fused = [x2.grad] + [p.grad.clone() for p in enc.parameters() if p.grad is not None]

    assert torch.allclose(y1, y2, atol=1e-6)
    assert len(grads_ref) == len(grads_fused)
    for g1, g2 in zip(grads_ref, grads_fused, strict=True):
        assert g1 is not None and g2 is not None
        assert torch.allclose(g1, g2, atol=1e-5)


def test_fused_action_refs_cpu_matches_reference_and_grads() -> None:
    torch.manual_seed(29)
    b, k, t, d = 12, 8, 64, 32
    ctx0 = torch.randn((t, d), dtype=torch.float32)
    role0 = torch.randn((3, d), dtype=torch.float32)
    refs = torch.randint(0, t, (b, k, 3), dtype=torch.int32)
    refs = torch.where(torch.rand((b, k, 3)) < 0.35, refs, torch.tensor(-1, dtype=torch.int32))
    go = torch.randn((b, k, d), dtype=torch.float32)

    c1, r1 = ctx0.clone().requires_grad_(True), role0.clone().requires_grad_(True)
    y1 = fused_action_refs(c1, refs, r1)
    y1.backward(go)

    c2, r2 = ctx0.clone().requires_grad_(True), role0.clone().requires_grad_(True)
    y2 = torch.zeros((b, k, d), dtype=torch.float32)
    for s in range(3):
        sr = refs[..., s]
        sv = (sr >= 0).float().unsqueeze(-1)
        y2 = y2 + (torch.nn.functional.embedding(sr.clamp_min(0).long(), c2) + r2[s]) * sv
    y2.backward(go)

    assert torch.allclose(y1, y2, atol=1e-6)
    assert c1.grad is not None and c2.grad is not None
    assert r1.grad is not None and r2.grad is not None
    assert torch.allclose(c1.grad, c2.grad, atol=1e-5)
    assert torch.allclose(r1.grad, r2.grad, atol=1e-5)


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
        + cfg.win_aux_weight * torch.nn.functional.binary_cross_entropy_with_logits(w_ref, meta[2], reduction="none")
        + cfg.hp_aux_weight * torch.nn.functional.smooth_l1_loss(h_ref.sigmoid(), meta[3], reduction="none") * combat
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

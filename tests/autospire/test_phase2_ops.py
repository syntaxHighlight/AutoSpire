"""Phase 2 operator optimization parity tests (A10 proximal sparse readout, A9 loss cores, A7 critic values-only)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from autospire.config import CharacterExpertsConfig, CriticConfig
from autospire.representation.packing import PackedV8Batch, build_action_bucket_plan
from autospire.representation.scene_schema import (
    OPERATIONS,
    SCENE_KINDS,
    V8_ACTION_REF_SLOTS,
    V8_ACTION_SCALAR_DIM,
    V8_CAT_SLOTS,
    V8_NUM_SLOTS,
    V8_TAG_SLOTS,
)
from autospire.torch_model.critic import CriticHead, CriticOutput
from autospire.torch_model.sampling_policy import SamplingPolicy, _build_proximal_readout_plan
from autospire.training.rloo_credit import _critic_value_report
from autospire.training.rloo_math import RLOOOptions, TrainingBatchLosses
from autospire.training.rloo_update import (
    POLICY_REPORT_WIDTH,
    PolicyReportHost,
    ProximalBatch,
    _batch_report,
    _Reports,
)


def _make_synthetic_v8_batch(
    *,
    num_scenes: int = 12,
    tokens_per_scene: int = 24,
    policy_mask: list[bool] | None = None,
    character_names: tuple[str, ...] = (),
    seed: int = 11,
) -> PackedV8Batch:
    rng = np.random.default_rng(seed)
    if policy_mask is None:
        policy_mask = [i % 4 != 0 for i in range(num_scenes)]
    total_tokens = num_scenes * tokens_per_scene
    token_starts = tuple(i * tokens_per_scene for i in range(num_scenes + 1))
    output_spans = tuple((token_starts[i] + 1, token_starts[i + 1]) for i in range(num_scenes))

    cat_ids = np.zeros((total_tokens, V8_CAT_SLOTS), dtype=np.int32)
    num_ids = np.zeros((total_tokens, V8_NUM_SLOTS), dtype=np.int32)
    num_vals = np.zeros((total_tokens, V8_NUM_SLOTS), dtype=np.float32)
    owner_tags = np.full((total_tokens, V8_TAG_SLOTS), -1, dtype=np.int32)
    owner_slots = np.full((total_tokens, V8_TAG_SLOTS), -1, dtype=np.int32)
    owner_pos = np.zeros((total_tokens, V8_TAG_SLOTS), dtype=np.float32)
    summary_scene_kinds = np.full((total_tokens,), -1, dtype=np.int32)

    for s in range(num_scenes):
        start = token_starts[s]
        summary_scene_kinds[start] = int(rng.integers(0, len(SCENE_KINDS)))
        for t in range(start, token_starts[s + 1]):
            n_cat = int(rng.integers(1, 5))
            cat_ids[t, :n_cat] = rng.integers(1, 64, size=n_cat, dtype=np.int32)
            n_num = int(rng.integers(0, 3))
            if n_num:
                num_ids[t, :n_num] = rng.integers(1, 64, size=n_num, dtype=np.int32)
                num_vals[t, :n_num] = rng.normal(0.0, 1.0, size=n_num).astype(np.float32)

    char_slices: list[tuple[str, int, int]] = []
    if character_names:
        per_char = num_scenes // len(character_names)
        cursor = 0
        for idx, name in enumerate(character_names):
            scenes_here = num_scenes - cursor if idx == len(character_names) - 1 else per_char
            char_slices.append((name, token_starts[cursor], token_starts[cursor + scenes_here]))
            cursor += scenes_here

    policy_scenes = [i for i, flag in enumerate(policy_mask) if flag]
    policy_count = len(policy_scenes)
    k_max = 10
    action_ops = np.full((policy_count, k_max), -1, dtype=np.int32)
    action_groups = np.full((policy_count, k_max), -1, dtype=np.int32)
    action_refs = np.full((policy_count, k_max, V8_ACTION_REF_SLOTS), -1, dtype=np.int32)
    action_scalars = np.zeros((policy_count, k_max, V8_ACTION_SCALAR_DIM), dtype=np.float32)
    decision_scene_kinds = np.zeros((policy_count,), dtype=np.int32)
    summary_indices = np.zeros((policy_count,), dtype=np.int32)
    chosen_ordinals = np.zeros((policy_count,), dtype=np.int64)

    for pi, s in enumerate(policy_scenes):
        start = token_starts[s]
        summary_indices[pi] = start
        decision_scene_kinds[pi] = summary_scene_kinds[start]
        k = int(rng.integers(2, 7))
        action_ops[pi, :k] = rng.integers(0, len(OPERATIONS), size=k, dtype=np.int32)
        action_groups[pi, :k] = rng.integers(0, 4, size=k, dtype=np.int32)
        # Only reference tokens 1..6 within the scene so ~70% of scene tokens stay unreferenced.
        for a in range(k):
            action_refs[pi, a, 0] = start + int(rng.integers(1, 5))
            if a % 2 == 0:
                action_refs[pi, a, 1] = start + int(rng.integers(3, 7))
        action_scalars[pi, :k] = rng.normal(0.0, 0.5, size=(k, V8_ACTION_SCALAR_DIM)).astype(np.float32)
        chosen_ordinals[pi] = int(rng.integers(0, k))

    return PackedV8Batch(
        total_tokens=total_tokens,
        cat_ids=cat_ids,
        num_ids=num_ids,
        num_vals=num_vals,
        owner_tags=owner_tags,
        owner_slots=owner_slots,
        owner_pos=owner_pos,
        summary_scene_kinds=summary_scene_kinds,
        token_starts=token_starts,
        output_spans=output_spans,
        character_slices=tuple(char_slices),
        policy_count=policy_count,
        k_max=k_max,
        action_ops=action_ops,
        action_groups=action_groups,
        action_refs=action_refs,
        action_scalars=action_scalars,
        decision_scene_kinds=decision_scene_kinds,
        summary_indices=summary_indices,
        chosen_ordinals=chosen_ordinals,
        action_buckets=build_action_bucket_plan(action_groups),
    )


@pytest.mark.parametrize("use_moe", [False, True])
def test_proximal_sparse_readout_matches_full_backbone(
    monkeypatch: pytest.MonkeyPatch,
    use_moe: bool,
) -> None:
    torch.manual_seed(17)
    chars = ("Ironclad", "Silent", "Defect")
    char_cfg = (
        CharacterExpertsConfig(layers="ABCD", shared_width=48, expert_width=24, characters=chars)
        if use_moe
        else None
    )
    policy = SamplingPolicy(
        table_size=80,
        width=32,
        heads=4,
        schedule="ABCD",
        character_experts=char_cfg,
    )
    # Break zero-init on output projections so every layer and expert contributes non-trivially.
    with torch.no_grad():
        for _name, param in policy.named_parameters():
            if param.ndim >= 2 and param.abs().max().item() == 0.0:
                param.normal_(0.0, 0.05)

    # Drop ALL policy decisions from the middle character ("Silent") to test empty readout slices + empty query scenes.
    policy_mask = [True, False, True, True, False, False, False, False, True, True, False, True]
    packed = _make_synthetic_v8_batch(
        num_scenes=12,
        tokens_per_scene=24,
        policy_mask=policy_mask,
        character_names=chars if use_moe else (),
        seed=23,
    )
    plan = _build_proximal_readout_plan(packed, has_character_experts=use_moe)
    assert plan is not None
    assert plan.rows.size < packed.token_starts[-1] // 2
    if use_moe:
        assert [name for name, _, _ in plan.readout_character_slices] == ["Ironclad", "Defect"]
        assert plan.readout_character_slices[-1][2] == plan.rows.size

    monkeypatch.setenv("AUTOSPIRE_PROXIMAL_SPARSE_READOUT", "0")
    sel_full, all_full = policy.proximal_batch_log_probs(packed)

    monkeypatch.setenv("AUTOSPIRE_PROXIMAL_SPARSE_READOUT", "1")
    sel_sparse, all_sparse = policy.proximal_batch_log_probs(packed)

    assert all_full is not None and all_sparse is not None
    assert torch.allclose(sel_sparse, sel_full, atol=1e-5, rtol=1e-4)
    finite = torch.isfinite(all_full)
    assert torch.equal(finite, torch.isfinite(all_sparse))
    assert torch.allclose(all_sparse[finite], all_full[finite], atol=1e-5, rtol=1e-4)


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
    # Between-combat steps with valid char_idx (not index 0, which is combat anyway) accumulate dead_option = 0.25.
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

    # Compare against direct CriticHead.hl_gauss_loss reference.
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

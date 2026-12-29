"""Tests for V5 shared-prefix counterfactual forking, Rao-Blackwellized credit, and Critic ranking."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from math import log, sqrt
from pathlib import Path

import numpy as np
import pytest
import torch

from autospire.config import ForkingConfig, RLOOOptions, TrainingConfig, read_config
from autospire.representation.critic_inputs import CriticInputs
from autospire.rollouts.forking import ForkMetadata
from autospire.torch_model.action_head import sample_counterfactual_alternatives
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.curriculum_metrics import collect_observations
from autospire.training.rloo_credit import _build_critic_report_host, _RoundCredit
from autospire.training.rloo_math import RLOOError, Rollout, prepare_episodes
from autospire.training.rloo_plan import Block

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class _Step:
    has_choice: bool
    tag: str = ""
    decision: object = None


def test_forking_config_validation_and_preset() -> None:
    cfg = ForkingConfig.from_json({})
    assert cfg.enabled is True
    assert cfg.group_rate == 1.0
    assert cfg.min_floor == 1
    assert cfg.suffix_causal_beta == pytest.approx(0.35)
    assert cfg.critic_rank_weight == pytest.approx(0.05)
    assert ForkingConfig.from_json(cfg.to_json()) == cfg

    for bad in (
        {"groupRate": 0.0},
        {"groupRate": 1.1},
        {"minRound": -1},
        {"minAscension": -1},
        {"minWinRate": -0.1},
        {"maxWinRate": 1.1},
        {"minWinRate": 0.8, "maxWinRate": 0.5},
        {"minFloor": -1},
        {"minEntropy": -0.1},
        {"suffixCausalBeta": 1.2},
        {"criticRankWeight": -0.05},
        {"sceneWeights": {"unknown_scene": 0.5}},
        {"sceneWeights": {"meta": 1.5}},
        {"unknownKey": 1},
    ):
        with pytest.raises(ValueError):
            ForkingConfig.from_json(bad)

    main_preset = TrainingConfig.from_json(read_config(ROOT / "configs/training/rloo-192x2-g4-v5.yaml"))
    assert main_preset.groups_per_round == 192 and main_preset.group_size == 2
    assert main_preset.forking is not None and main_preset.forking.enabled is True
    assert main_preset.forking.group_rate == pytest.approx(0.5)
    assert main_preset.forking.min_win_rate == pytest.approx(0.15)
    assert main_preset.forking.max_win_rate == pytest.approx(0.78)

    preset = TrainingConfig.from_json(read_config(ROOT / "configs/training/rloo-160x2-fork-v5.yaml"))
    assert preset.groups_per_round == 160 and preset.group_size == 2
    assert preset.forking is not None and preset.forking.enabled is True
    assert preset.rloo_options.fork_suffix_causal_beta == pytest.approx(0.35)
    assert preset.rloo_options.critic_fork_rank_weight == pytest.approx(0.05)


def test_ex_ante_fork_controller_auto_gates_by_round_ascension_and_curriculum_win_rate() -> None:
    from autospire.engine import EffectiveStart, RunTarget
    from autospire.rollouts.forking import ExAnteForkController
    from autospire.rollouts.qualification import GroupPlan
    from autospire.training.curriculum import CurriculumState
    from autospire.training.curriculum_metrics import CriticMoments, CurriculumObservation

    main_cfg = TrainingConfig.from_json(read_config(ROOT / "configs/training/rloo-192x2-g4-v5.yaml"))
    course = CurriculumState.initial(main_cfg)

    def _obs(char: str, asc: int, wins: int, verified: int) -> CurriculumObservation:
        return CurriculumObservation(
            target=RunTarget(char, asc),
            wins=wins,
            verified=verified,
            critic=CriticMoments(runs=verified, wins=wins),
        )

    # Ironclad A0: 5/10 (~0.50) -> in [0.15, 0.78] (eligible)
    # Silent A0: 10/10 (~0.92) -> above maxWinRate (skipped)
    # Defect A0: 0/10 (~0.08) -> below minWinRate (skipped)
    # Regent A0: 2/4 (< 8 obs) -> waiting for minimum observations (skipped)
    # Ironclad preview A1: 4/8 (~0.50) -> in [0.15, 0.78] (eligible)
    course = course.observe([
        *[_obs("Ironclad", 0, 1, 2) for _ in range(5)],
        *[_obs("Silent", 0, 2, 2) for _ in range(5)],
        *[_obs("Defect", 0, 0, 2) for _ in range(5)],
        *[_obs("Regent", 0, 1, 2) for _ in range(2)],
        *[_obs("Ironclad", 1, 1, 2) for _ in range(4)],
    ])
    assert course.recent_win_rate("Ironclad", 0) == (pytest.approx(6 / 12), 10)
    assert course.recent_win_rate("Ironclad", 1) == (pytest.approx(5 / 10), 8)

    plans = [
        GroupPlan.create(EffectiveStart(seed="S1", character="Ironclad", ascension=0), policy_id="p:1", group_size=2, policy_seed=1),
        GroupPlan.create(EffectiveStart(seed="S2", character="Silent", ascension=0), policy_id="p:1", group_size=2, policy_seed=2),
        GroupPlan.create(EffectiveStart(seed="S3", character="Defect", ascension=0), policy_id="p:1", group_size=2, policy_seed=3),
        GroupPlan.create(EffectiveStart(seed="S4", character="Regent", ascension=0), policy_id="p:1", group_size=2, policy_seed=4),
        GroupPlan.create(EffectiveStart(seed="S5", character="Ironclad", ascension=1), policy_id="p:1", group_size=2, policy_seed=5),
    ]
    cfg = ForkingConfig(
        enabled=True, group_rate=1.0, min_round=5, min_ascension=0, min_win_rate=0.15, max_win_rate=0.78,
    )
    # Before min_round -> 0 eligible.
    ctrl_early = ExAnteForkController(
        cfg, plans, training_seed=7, round_index=4, win_rate_lookup=course.recent_win_rate,
    )
    assert ctrl_early.eligible_count == 0

    # At min_round -> only Ironclad A0 and Ironclad preview A1 pass win-rate & obs gates.
    ctrl = ExAnteForkController(
        cfg, plans, training_seed=7, round_index=5, win_rate_lookup=course.recent_win_rate,
    )
    assert ctrl.eligible_count == 2
    assert plans[0].slots[0].run_id in ctrl._eligible
    assert plans[4].slots[0].run_id in ctrl._eligible

    # Raising min_ascension=1 filters out Ironclad A0 and leaves only A1.
    cfg_a1 = ForkingConfig(
        enabled=True, group_rate=1.0, min_round=5, min_ascension=1, min_win_rate=0.15, max_win_rate=0.78,
    )
    ctrl_a1 = ExAnteForkController(
        cfg_a1, plans, training_seed=7, round_index=5, win_rate_lookup=course.recent_win_rate,
    )
    assert ctrl_a1.eligible_count == 1
    assert plans[4].slots[0].run_id in ctrl_a1._eligible

    # P1-08-A: Missing win_rate_lookup when win-rate gates are set must not silently bypass gating.
    ctrl_no_lookup = ExAnteForkController(cfg, plans, training_seed=7, round_index=5, win_rate_lookup=None)
    assert ctrl_no_lookup.eligible_count == 0
    bad_fields = read_config(ROOT / "configs/training/rloo-192x2-g4-v5.yaml")
    bad_fields.update(curriculum=None, evaluation=None)
    with pytest.raises(ValueError, match="requires curriculum"):
        TrainingConfig.from_json(bad_fields)

    # P1-08-B: Preview level uses recent 8-group sliding window (not cumulative cycle preview CriticMoments).
    course2 = CurriculumState.initial(main_cfg)
    # First 8 groups at preview A1 win 1/2 each, next 8 groups lose 0/2 -> recent 8 groups = 0/16 -> (1)/(18) = 5.56% < 15%.
    course2 = course2.observe([
        *[_obs("Ironclad", 1, 1, 2) for _ in range(8)],
        *[_obs("Ironclad", 1, 0, 2) for _ in range(8)],
    ])
    restored = CurriculumState.from_json(main_cfg, course2.to_json())
    rate_p, ver_p = restored.recent_win_rate("Ironclad", 1) or (1.0, 0)
    assert ver_p == 16
    assert rate_p == pytest.approx(1.0 / 18.0)
    assert ExAnteForkController(cfg, [plans[4]], training_seed=7, round_index=5, win_rate_lookup=restored.recent_win_rate).eligible_count == 0


def test_batch2_s3_round0_sync_dashboard_nested_forking_and_bootstrap_validation(tmp_path: Path) -> None:
    from autospire.training.bootstrap import BootstrapConfig
    from autospire.training.checkpoint import MANIFEST_NAME, CheckpointMetadata
    from autospire.training.checkpoint_store import S3CheckpointStore
    from autospire.training.run_metrics import RunCache

    # P1-06: S3CheckpointStore skips blank Round 0, but syncs Round 0 with evaluation receipts/openings.
    class _MemBackend:
        def __init__(self) -> None:
            self.uploads: list[str] = []

        def target(self, key: str) -> str:
            return f"s3://test/{key}"

        def list_files(self, _prefix: str) -> list[str]:
            return []

        def list_prefixes(self, _prefix: str) -> list[str]:
            return []

        def upload_file(self, _local: Path, key: str) -> None:
            self.uploads.append(key)

        def upload_files(self, pairs: list[tuple[Path, str]]) -> None:
            self.uploads.extend(key for _, key in pairs)

        def upload_json(self, _payload: object, key: str) -> None:
            self.uploads.append(key)

        def delete_file(self, _key: str) -> None:
            pass

    ckpt_dir = tmp_path / "round-0"
    ckpt_dir.mkdir()
    for fname in (MANIFEST_NAME, "weights.safetensors", "optimizer.pt"):
        (ckpt_dir / fname).write_bytes(b"{}")
    backend = _MemBackend()
    store = S3CheckpointStore(backend, "exp-r0", training=None, sync_training=False)  # type: ignore[arg-type]

    blank = CheckpointMetadata(
        directory=ckpt_dir, completed_rounds=0, model_configuration={}, vocabulary={},
        optimizer_configuration={}, optimizer_updates=0, online_policy_id="s:0",
        evaluated_openings=(), evaluation_receipts={},
    )
    assert store.sync(blank) is False
    assert backend.uploads == []

    placed = CheckpointMetadata(
        directory=ckpt_dir, completed_rounds=0, model_configuration={}, vocabulary={},
        optimizer_configuration={}, optimizer_updates=0, online_policy_id="s:0",
        evaluated_openings=(("Ironclad", 0),), evaluation_receipts={"0:Ironclad:0": {"win_rate": 0.9}},
    )
    assert store.sync(placed) is True
    assert any(k.endswith(f"/round-0/{MANIFEST_NAME}") for k in backend.uploads)

    # P2-04: Dashboard RunCache preserves nested forking config (including sceneWeights) & tracks adjustments.
    cache = RunCache("exp-fork", tmp_path)
    fork_json = ForkingConfig(enabled=True, group_rate=0.5, min_win_rate=0.15, max_win_rate=0.78).to_json()
    cache._ingest_started({"type": "rloo_started", "completed_rounds": 0, "rounds": 100, "forking": fork_json})
    assert "forking" in cache.config
    assert cache.config["forking"]["sceneWeights"]["meta"] == pytest.approx(0.14)
    cache._ingest_started({"type": "rloo_started", "completed_rounds": 10, "rounds": 100, "forking": {"enabled": False}})
    assert len(cache.adjustments) == 2
    assert any(c["key"] == "forking" for c in cache.adjustments[-1]["changes"])

    # P2-07: BootstrapConfig strictly validates critic_max_grad_norm and train_critic.
    for bad_norm in (-0.5, 0.0, float("inf"), float("nan"), True):
        with pytest.raises(ValueError, match="critic_max_grad_norm"):
            BootstrapConfig(critic_max_grad_norm=bad_norm)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="train_critic"):
        BootstrapConfig(train_critic=1)  # type: ignore[arg-type]


def test_sample_counterfactual_alternatives_is_distinct_unmasked_and_exact_entropy() -> None:
    # Batch of 3 decisions: 1-action forced, 3-action skewed, 4-action uniform.
    p1 = torch.tensor([1.0])
    p2 = torch.tensor([0.6, 0.3, 0.1])
    p3 = torch.tensor([0.25, 0.25, 0.25, 0.25])
    log_probs = torch.cat((p1.log(), p2.log(), p3.log()))
    starts = torch.tensor([0, 1, 4, 8], dtype=torch.long)
    primary = torch.tensor([0, 0, 2], dtype=torch.int32)
    draws = torch.tensor([0.2, 0.3, 0.6], dtype=torch.float32)

    for use_explicit_u in (True, False):
        alt_u = torch.tensor([0.5, 0.8, 0.1], dtype=torch.float32) if use_explicit_u else None
        alt_ord, alt_lp, ent = sample_counterfactual_alternatives(
            log_probs, starts, primary, draws, max_choices=4, alt_uniforms=alt_u,
        )
        assert alt_ord[0].item() == -1 and alt_lp[0].item() == 0.0
        assert alt_ord[1].item() in (1, 2) and alt_ord[1].item() != primary[1].item()
        assert alt_lp[1].item() == pytest.approx(float(p2[alt_ord[1].item()].log()))
        assert alt_ord[2].item() in (0, 1, 3) and alt_ord[2].item() != primary[2].item()
        assert alt_lp[2].item() == pytest.approx(log(0.25))
        assert ent[0].item() == pytest.approx(0.0, abs=1e-6)
        assert ent[1].item() == pytest.approx(float(-(p2 * p2.log()).sum()), abs=1e-5)
        assert ent[2].item() == pytest.approx(log(4.0), abs=1e-5)

    # Verify conditional residual U_alt = (U - F_{a0-1}) / p(a0) reproduces exact pi(a1 | a1 != a0).
    n = 12_000
    probs = torch.tensor([0.55, 0.30, 0.15], dtype=torch.float32)
    lp_single = probs.log()
    lp_rep = lp_single.repeat(n)
    starts_rep = torch.arange(0, 3 * n + 1, 3, dtype=torch.long)
    u = torch.linspace(1e-4, 1.0 - 1e-4, n, dtype=torch.float32)
    cdf = probs.cumsum(0)
    prim = (cdf[None, :] <= u[:, None]).sum(dim=-1).clamp_max(2).to(torch.int32)
    alt_ord, _, _ = sample_counterfactual_alternatives(lp_rep, starts_rep, prim, u, max_choices=3)
    mask0 = prim == 0
    # Given a0 == 0 (p0=0.55), P(a1 == 1 | a0 == 0) = 0.30 / 0.45 = 2/3, P(a1 == 2 | a0 == 0) = 1/3.
    freq_1 = float((alt_ord[mask0] == 1).float().mean().item())
    freq_2 = float((alt_ord[mask0] == 2).float().mean().item())
    assert freq_1 == pytest.approx(2.0 / 3.0, abs=0.01)
    assert freq_2 == pytest.approx(1.0 / 3.0, abs=0.01)

    # Verify -inf masked action slots do not produce NaN entropy or get sampled.
    lp_masked = torch.tensor([log(0.7), float("-inf"), log(0.3)], dtype=torch.float32)
    alt_ord_m, alt_lp_m, ent_m = sample_counterfactual_alternatives(
        lp_masked,
        torch.tensor([0, 3], dtype=torch.long),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0.2], dtype=torch.float32),
        max_choices=3,
    )
    assert alt_ord_m.item() == 2
    assert alt_lp_m.item() == pytest.approx(log(0.3))
    assert torch.isfinite(ent_m).all()
    assert ent_m.item() == pytest.approx(-(0.7 * log(0.7) + 0.3 * log(0.3)), abs=1e-5)


def test_prepare_episodes_rejects_invalid_unmatched_or_duplicate_forks() -> None:
    ci = lambda n: tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(n))  # noqa: E731
    cc = lambda n: tuple(CriticCreditStep(False) for _ in range(n))  # noqa: E731
    parent = Rollout((_Step(True, "p0"), _Step(True, "p1")), 1.0, (log(0.5), log(0.5)), ci(2), cc(2), run_id="A")
    peer = Rollout((_Step(True, "b0"),), 0.0, (-0.5,), ci(1), cc(1), run_id="B")

    unmatched = Rollout(
        (_Step(True, "c0"),), 0.0, (-0.5,), ci(1), cc(1), run_id="A-FORK-1",
        fork=ForkMetadata(parent_run_id="MISSING", fork_step=0, fork_p0=0.5),
    )
    with pytest.raises(RLOOError, match="unmatched"):
        prepare_episodes(((parent, peer, unmatched),), RLOOOptions(), debug_validation=True)

    bad_p0 = Rollout(
        (_Step(True, "c0"),), 0.0, (-0.5,), ci(1), cc(1), run_id="A-FORK-1",
        fork=ForkMetadata(parent_run_id="A", fork_step=0, fork_p0=1.0),
    )
    with pytest.raises(RLOOError, match="fork_p0"):
        prepare_episodes(((parent, peer, bad_p0),), RLOOOptions(), debug_validation=True)

    c1 = Rollout(
        (_Step(True, "c1"),), 0.0, (-0.5,), ci(1), cc(1), run_id="A-FORK-1",
        fork=ForkMetadata(parent_run_id="A", fork_step=0, fork_p0=0.5),
    )
    c2 = Rollout(
        (_Step(True, "c2"),), 0.0, (-0.5,), ci(1), cc(1), run_id="A-FORK-2",
        fork=ForkMetadata(parent_run_id="A", fork_step=1, fork_p0=0.5),
    )
    with pytest.raises(RLOOError, match="Invalid or unmatched"):
        prepare_episodes(((parent, peer, c1, c2),), RLOOOptions(), debug_validation=True)


def test_rao_blackwellized_counterfactual_gradient_estimator_is_unbiased() -> None:
    logits = torch.tensor([0.8, -0.3, 0.2, -0.9], dtype=torch.float64, requires_grad=True)
    q_vals = torch.tensor([0.72, 0.41, 0.58, 0.25], dtype=torch.float64)
    probs = torch.softmax(logits, dim=0)
    v_exact = float((probs * q_vals).sum().item())
    exact_grad, = torch.autograd.grad((probs * q_vals).sum(), logits)

    # Exact expectation over (a0 ~ pi, a1 ~ pi(. | a != a0)).
    p = probs.detach()
    logp = torch.log_softmax(logits, dim=0)
    exp_v_rb = 0.0
    exp_grad_a0 = torch.zeros_like(logits)
    exp_grad_a1 = torch.zeros_like(logits)
    for a0 in range(4):
        p0 = float(p[a0].item())
        g0, = torch.autograd.grad(logp[a0], logits, retain_graph=True)
        for a1 in range(4):
            if a1 == a0:
                continue
            p1 = float(p[a1].item())
            joint = p0 * p1 / (1.0 - p0)
            g1, = torch.autograd.grad(logp[a1], logits, retain_graph=True)
            exp_v_rb += joint * (p0 * float(q_vals[a0]) + (1.0 - p0) * float(q_vals[a1]))
            exp_grad_a0 += joint * (1.0 - p0) * float(q_vals[a0] - q_vals[a1]) * g0
            exp_grad_a1 += joint * (1.0 - p0) * float(q_vals[a1] - q_vals[a0]) * g1

    assert exp_v_rb == pytest.approx(v_exact, abs=1e-12)
    torch.testing.assert_close(exp_grad_a0, exact_grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(exp_grad_a1, exact_grad, atol=1e-12, rtol=1e-12)


def test_rloo_prepare_and_credit_assigns_four_segments_and_zero_child_step0_critic_weight() -> None:
    def _ci(n: int) -> tuple[CriticInputs, ...]:
        return tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(n))

    # Parent A (3 between-combat steps, Y_A=1), Peer B (2 steps, Y_B=0),
    # Child A' forked at t*=1 with p0=0.6 (2 steps: t* and t*+1, Y_A'=0).
    p0_log = log(0.6)
    parent = Rollout(
        (_Step(True, "p0"), _Step(True, "p1"), _Step(True, "p2")),
        1.0,
        (-0.5, p0_log, -0.5),
        critic_inputs=_ci(3),
        critic_credit=(CriticCreditStep(False), CriticCreditStep(False), CriticCreditStep(False)),
        character="Ironclad",
        ascension=0,
        run_id="A",
    )
    peer = Rollout(
        (_Step(True, "b0"), _Step(True, "b1")),
        0.0,
        (-0.5, -0.5),
        critic_inputs=_ci(2),
        critic_credit=(CriticCreditStep(False), CriticCreditStep(False)),
        character="Ironclad",
        ascension=0,
        run_id="B",
    )
    child = Rollout(
        (_Step(True, "c0"), _Step(True, "c1")),
        0.0,
        (log(0.4), -0.5),
        critic_inputs=_ci(2),
        critic_credit=(CriticCreditStep(False), CriticCreditStep(False)),
        character="Ironclad",
        ascension=0,
        run_id="A-FORK-1",
        fork=ForkMetadata(parent_run_id="A", fork_step=1, fork_p0=0.6),
    )

    options = RLOOOptions(between_causal_beta=0.20, fork_suffix_causal_beta=0.35)
    episodes, tied, decisions = prepare_episodes(((parent, peer, child),), options, debug_validation=True)
    assert tied == 0 and decisions == 7
    ep_a, ep_b, ep_c = episodes
    assert ep_a.critic is not None and ep_b.critic is not None and ep_c.critic is not None
    # Explicit Y-tree sampling distribution contract.
    assert ep_a.policy_grad_weights is not None and ep_a.visitation_weights is not None
    assert ep_a.policy_grad_weights.tolist() == pytest.approx([1.0, 0.5, 0.6])
    assert ep_a.visitation_weights.tolist() == pytest.approx([1.0, 0.6, 0.6])
    assert ep_c.policy_grad_weights is not None and ep_c.visitation_weights is not None
    assert ep_c.policy_grad_weights.tolist() == pytest.approx([0.5, 0.4])
    assert ep_c.visitation_weights.tolist() == pytest.approx([0.4, 0.4])

    # Rao-Blackwellized V_rb = 0.6 * 1 + 0.4 * 0 = 0.6.
    assert ep_a.critic.step_targets is not None
    assert ep_a.critic.step_targets.tolist() == pytest.approx([0.6, 0.6, 1.0])
    assert ep_b.critic.mean_other_y == pytest.approx(0.6)
    # Child step 0 is identical to parent[t*]; Critic training & eval weights must be 0.
    assert ep_c.critic.step_weights is not None
    assert ep_c.critic.step_weights.tolist() == pytest.approx([0.0, 0.4 / sqrt(3)])
    assert ep_c.critic.weight_sum == pytest.approx(0.4 / sqrt(3))

    report = _build_critic_report_host((
        Block(ep_a, (0, 1, 2)),
        Block(ep_c, (0, 1)),
    ))
    assert report.metadata[0].tolist() == pytest.approx([0.6, 0.6, 1.0, 0.0, 0.0])
    assert report.metadata[2].tolist() == pytest.approx([
        1.0 / sqrt(3), 1.0 / sqrt(3), 0.6 / sqrt(3), 0.0, 0.4 / sqrt(3),
    ])
    assert report.metadata[3].tolist() == pytest.approx([1.0, 1.0, 1.0, 0.0, 0.0])
    assert report.metadata[4].tolist() == pytest.approx([1.0, 1.0, 0.6, 0.0, 0.4])

    v_a = np.array([0.4, 0.5, 0.75], dtype=np.float64)
    v_b = np.array([0.4, 0.3], dtype=np.float64)
    v_c = np.array([0.5, 0.25], dtype=np.float64)
    probs = np.concatenate((v_a, v_b, v_c))

    credit = _RoundCredit()
    blocks = tuple(Block(ep, tuple(range(len(ep.steps)))) for ep in episodes)
    credit.add(blocks, probs, options)

    # Prefix t=0: V_rb - V(0) - beta * (Y_B - V(0)) = 0.6 - 0.4 - 0.2 * (0.0 - 0.4) = 0.28.
    assert credit.advantages[0][0] == pytest.approx(0.6 - 0.4 - 0.20 * (0.0 - 0.4))
    # Fork point t*=1 on parent and step 0 on child: +-(1 - p0) * (Y_A - Y_A') = +-0.4.
    assert credit.advantages[0][1] == pytest.approx(0.4)
    assert credit.advantages[2][0] == pytest.approx(-0.4)
    # Suffixes: local control variate centered at V(s_{t*}) = 0.5.
    assert credit.advantages[0][2] == pytest.approx(1.0 - 0.75 - 0.35 * (0.0 - 0.5))
    assert credit.advantages[2][1] == pytest.approx(0.0 - 0.25 - 0.35 * (1.0 - 0.5))

    # Diagnostics & ranking pair: parent_next (0.75) > child_next (0.25) matches Y_A=1 > Y_A'=0.
    assert credit.fork_count == 1 and credit.fork_diverged_count == 1
    assert credit.fork_divergence_rate == pytest.approx(1.0)
    assert credit.fork_rank_accuracy == pytest.approx(1.0)
    assert len(credit.fork_rank_pairs) == 1
    assert credit.fork_rank_pairs[0].parent_won == 1.0

    # Tie in post-fork Critic predictions scores 0.5 symmetrically.
    probs_tie = np.concatenate((
        np.array([0.4, 0.5, 0.55], dtype=np.float64),
        v_b,
        np.array([0.5, 0.55], dtype=np.float64),
    ))
    credit_tie = _RoundCredit()
    credit_tie.add(blocks, probs_tie, options)
    assert credit_tie.fork_rank_accuracy == pytest.approx(0.5)

    # Curriculum observations exclude forked child while preserving alignment.
    obs, = collect_observations(((parent, peer, child),), probs)  # type: ignore[arg-type]
    assert obs.verified == 2 and obs.wins == 1 and obs.critic.runs == 2


def test_full_ytree_enumeration_proves_unbiased_suffix_gradient_kl_and_critic_ev() -> None:
    """End-to-end mathematical regression covering Astra P0-01, P1-01, P1-02, P1-09, P2-01, P2-02."""
    from math import exp as mexp

    from autospire.engine import EffectiveStart
    from autospire.rollouts.forking import ExAnteForkController
    from autospire.rollouts.qualification import GroupPlan
    from autospire.training.rloo_credit import _critic_value_report, unpack_critic_report_stats
    from autospire.training.rloo_math import TrainingBatchLosses, compute_policy_scales
    from autospire.training.rloo_update import _batch_report, _build_policy_report_host, _Reports

    # 1. P0-01: Binary fork (0.9, 0.1), each branch has a downstream binary decision with
    #    P(Y_A=1)=sigmoid(theta), P(Y_B=1)=sigmoid(-theta). At theta=0, true suffix gradient
    #    d/dtheta [0.9 * sigmoid(theta) + 0.1 * sigmoid(-theta)] = 0.9*0.25 - 0.1*0.25 = 0.20.
    pi_fork = (0.9, 0.1)
    options = RLOOOptions(
        between_causal_beta=0.0,
        fork_suffix_causal_beta=0.35,
        combat_entropy_weight=0.0,
        between_combat_entropy_weight=0.0,
    )
    ci2 = tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(2))
    cc2 = (CriticCreditStep(False), CriticCreditStep(False))

    expected_suffix_grad = 0.0
    for a0 in (0, 1):
        a1 = 1 - a0
        p0 = pi_fork[a0]
        p1 = pi_fork[a1]
        for y0 in (0.0, 1.0):
            for y1 in (0.0, 1.0):
                joint_prob = p0 * 0.5 * 0.5  # theta=0 -> P(Y=1)=0.5 on both branches
                # Parent took a0 -> suffix action wins iff y0==1 (or loses); peer B has same outcome y0.
                parent = Rollout(
                    (_Step(True, "f"), _Step(True, "s0")),
                    y0, (log(p0), log(0.5)), ci2, cc2, run_id="A",
                )
                peer = Rollout(
                    (_Step(True, "f"), _Step(True, "sb")),
                    y0, (log(p0), log(0.5)), ci2, cc2, run_id="B",
                )
                child = Rollout(
                    (_Step(True, "f"), _Step(True, "s1")),
                    y1, (log(p1), log(0.5)), ci2, cc2, run_id="A-FORK-0",
                    fork=ForkMetadata(parent_run_id="A", fork_step=0, fork_p0=p0),
                )
                episodes, _, _ = prepare_episodes(((parent, peer, child),), options, debug_validation=True)
                blocks = tuple(Block(ep, (0, 1)) for ep in episodes)
                credit = _RoundCredit()
                credit.add(blocks, np.full(6, 0.5, dtype=np.float64), options)
                # Use raw unnormalized advantages (no finite-sample RMS distortion) to verify exact gradient.
                scales = compute_policy_scales(episodes, options)
                host = _build_policy_report_host(
                    blocks, advantages_by_episode=credit.advantages, policy_scales=scales, include_behavior=True,
                )
                theta = torch.zeros((), dtype=torch.float32, requires_grad=True)
                # Branch 0 suffix logp = log sigmoid(+theta) if y==1 else log sigmoid(-theta);
                # Branch 1 suffix logp = log sigmoid(-theta) if y==1 else log sigmoid(+theta).
                lp_s0 = torch.nn.functional.logsigmoid(theta if (a0 == 0) == (y0 == 1.0) else -theta)
                lp_s1 = torch.nn.functional.logsigmoid(theta if (a1 == 0) == (y1 == 1.0) else -theta)
                zero_lp = torch.tensor(0.0, dtype=torch.float32)
                logps = torch.stack((zero_lp, lp_s0, zero_lp, zero_lp, zero_lp, lp_s1))
                losses = TrainingBatchLosses(logps, torch.zeros_like(logps))
                total, _, _ = _batch_report(
                    losses, options, reports=_Reports(), debug_validation=True,
                    audit_behavior=False, off_policy=False, prepared=host, uploaded=None,
                )
                # Scale back by total on-policy weight denominator (4.0 decisions) to get total tree gradient.
                grad_theta, = torch.autograd.grad(-total * 4.0, theta)
                expected_suffix_grad += joint_prob * float(grad_theta.item())
    assert expected_suffix_grad == pytest.approx(0.20, abs=1e-5)

    # 2. P1-01: Weighted PPO KL on (0.9, 0.1) -> (0.85, 0.15) equals exact true KL 0.010896 (< 0.02).
    ci1 = (CriticInputs("0", None, None, None, None, None),)
    cc1 = (CriticCreditStep(False),)
    p_kl = Rollout((_Step(True, "f"),), 1.0, (log(0.9),), ci1, cc1, run_id="A")
    b_kl = Rollout((_Step(True, "f"),), 0.0, (log(0.9),), ci1, cc1, run_id="B")
    c_kl = Rollout(
        (_Step(True, "f"),), 0.0, (log(0.1),), ci1, cc1, run_id="A-FORK-0",
        fork=ForkMetadata(parent_run_id="A", fork_step=0, fork_p0=0.9),
    )
    eps_kl, _, _ = prepare_episodes(((p_kl, b_kl, c_kl),), options, debug_validation=True)
    # Evaluate KL on the forked pair (parent + child) only.
    fork_pair_blocks = (Block(eps_kl[0], (0,)), Block(eps_kl[2], (0,)))
    adv_kl = {0: np.array([1.0], dtype=np.float32), 2: np.array([-1.0], dtype=np.float32)}
    host_kl = _build_policy_report_host(
        fork_pair_blocks,
        advantages_by_episode=adv_kl,
        policy_scales=compute_policy_scales(eps_kl, options),
        include_behavior=True,
    )
    new_lps = torch.tensor([log(0.85), log(0.15)], dtype=torch.float32)
    _, row_kl, _ = _batch_report(
        TrainingBatchLosses(new_lps, torch.zeros_like(new_lps)),
        options, reports=_Reports(), debug_validation=True,
        audit_behavior=False, off_policy=True, prepared=host_kl, uploaded=None,
    )
    approx_kl = float(row_kl[0, 8].item() / row_kl[0, 10].item())
    # Schulman k3 estimator: exp(log r) - 1 - log r with r = pi_new / pi_old -> E_{old}[r - 1 - log r] = KL(old||new).
    true_kl = 0.9 * (0.85 / 0.9 - 1.0 - log(0.85 / 0.9)) + 0.1 * (0.15 / 0.1 - 1.0 - log(0.15 / 0.1))
    assert approx_kl == pytest.approx(true_kl, abs=1e-5)
    assert approx_kl < 0.02

    # 3. P1-02: State-level Ex-ante trigger on pi=(0.5, 0.49995, 0.00005), only action 2 wins -> E[V_hat] == 0.00005.
    probs_tri = torch.tensor([0.5, 0.49995, 0.00005], dtype=torch.float64)
    lp_tri = probs_tri.log().to(torch.float32)
    starts_tri = torch.tensor([0, 3], dtype=torch.long)
    exp_v_hat = 0.0
    for a0 in range(3):
        p0 = float(probs_tri[a0].item())
        alt_o, _, _ = sample_counterfactual_alternatives(
            lp_tri, starts_tri, torch.tensor([a0], dtype=torch.int32),
            torch.tensor([0.25], dtype=torch.float32), max_choices=3,
        )
        assert alt_o.item() >= 0 and alt_o.item() != a0
        y_a0 = 1.0 if a0 == 2 else 0.0
        # Exact conditional expectation of Y_a1 given a1 != a0.
        exp_y_a1 = (0.00005 / (1.0 - p0)) if a0 != 2 else 0.0
        exp_v_hat += p0 * (p0 * y_a0 + (1.0 - p0) * exp_y_a1)
    assert exp_v_hat == pytest.approx(0.00005, abs=1e-12)

    # 4. P1-09: Constant 0.5 Critic predictor gets EV == 0.0 and Brier == 0.25 despite soft V_rb & zero-weight A'[0].
    crit_host = _build_critic_report_host((Block(eps_kl[0], (0,)), Block(eps_kl[1], (0,)), Block(eps_kl[2], (0,))))
    zero_logits = torch.zeros(3, dtype=torch.float32)
    _, c_stats = _critic_value_report(zero_logits, torch.from_numpy(crit_host.metadata), 2.0)
    overall, _, _ = unpack_critic_report_stats(c_stats[0].tolist())
    assert overall.count == 2  # A'[0] excluded!
    assert overall.brier_score == pytest.approx(0.25)
    assert overall.explained_variance == pytest.approx(0.0, abs=1e-6)

    # 5. P2-01 & P2-02: Deterministic fork eligibility independent of random UUIDs, and FP64 tail precision.
    fork_cfg = ForkingConfig(enabled=True, group_rate=0.5)
    elig_results = []
    for _ in range(16):
        plan = GroupPlan.create(EffectiveStart(seed="DET-SEED", character="Ironclad", ascension=0), policy_id="p:1", group_size=2, policy_seed=42)
        ctrl = ExAnteForkController(fork_cfg, [plan], training_seed=999)
        elig_results.append(ctrl.eligible_count)
    assert len(set(elig_results)) == 1

    # Tail mass 5e-7 must be reachable with signed uniform near 1.0 (no 1-1e-6 clamp).
    lp_tail = torch.tensor([log(0.5), log(0.4999995), log(0.0000005)], dtype=torch.float32)
    alt_tail, _, _ = sample_counterfactual_alternatives(
        lp_tail, torch.tensor([0, 3], dtype=torch.long),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0.5 - 1e-7], dtype=torch.float32),
        max_choices=3,
    )
    assert alt_tail.item() == 2
    assert mexp(float(lp_tail[2].item())) > 0.0


def test_native_end_to_end_forked_online_training_passes_behavior_audit_and_rank_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.config import ModelConfig
    from autospire.engine.native import default_extension_path
    from autospire.training.dashboard import RunStore
    from autospire.training.online import train_configured_online

    if not default_extension_path(ROOT / "vendor/spire-sim").is_file():
        pytest.skip("compiled Rust simulator not present")
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")

    fields = read_config(ROOT / "configs/training/rloo-160x2-fork-v5.yaml")
    fields.update(
        rounds=1,
        criticWarmupRounds=0,
        trainingSeed=20261229,
        groupsPerRound=2,
        groupSize=2,
        rolloutConcurrency=4,
        rolloutBatchSize=4,
        rolloutCharacters=["Ironclad"],
        rolloutAscensions={"Ironclad": 0},
        curriculum=None,
        evaluation=None,
        forking={
            "enabled": True,
            "groupRate": 1.0,
            "sceneWeights": {"meta": 1.0, "card_select": 1.0, "map": 1.0, "combat_entry": 1.0},
            "minEntropy": 0.0,
            "minFloor": 0,
            "suffixCausalBeta": 0.35,
            "criticRankWeight": 0.10,
        },
    )
    config = TrainingConfig.from_json(fields)
    model = ModelConfig.from_json({
        "width": 16, "heads": 2, "sceneLayers": "A", "precision": "float32", "critic": {"layers": 1},
    })
    experiment = tmp_path / "forked-online"
    events: list[object] = []
    asyncio.run(train_configured_online(model, config, experiment, emit=events.append, debug_validation=True))

    commits = [e for e in events if isinstance(e, dict) and e.get("type") == "rloo_round_committed"]
    assert len(commits) == 1
    summary = commits[0]["summary"]
    assert isinstance(summary, dict)
    assert summary["did_update"] is True
    assert summary["fork_rate"] is not None and summary["fork_rate"] > 0.0
    assert summary["max_behavior_log_probability_error"] <= config.rloo_options.behavior_log_probability_tolerance

    series = RunStore(experiment).get_series([experiment.name])[experiment.name]
    assert series["round_metrics"]["signal/fork_rate"] == [pytest.approx(summary["fork_rate"])]


def test_train_rloo_executes_critic_fork_rank_loss_on_divergent_pair() -> None:
    from autospire.config import ModelConfig, OptimizerConfig
    from autospire.recipes import RecipeAction
    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training._support import memory_active
    from autospire.training.optimizing import make_optimizer
    from autospire.training.rloo import train_rloo
    from tests.autospire.conftest import native_decision, native_step

    torch.manual_seed(17)
    cfg = ModelConfig.from_json({
        "width": 16, "heads": 2, "sceneLayers": "A", "precision": "float32", "critic": {"layers": 1},
    })
    model = recipe_policy(16, cfg, critic_move_count=8, device=torch.device("cpu"))
    optimizer = make_optimizer(model, OptimizerConfig(learning_rate=1e-3))

    def _mk_step(idx: int, cmd: int) -> object:
        d = native_decision(
            f"d-{idx}", [[idx % 8]], sections=(("hand", 1),), in_combat=0,
            actions=(RecipeAction("leave_room", 0, ()), RecipeAction("end_turn", 1, ())),
        )
        return native_step(d, native_decision(f"after-{idx}", [[(idx + 1) % 8]]), command_ordinal=cmd)

    steps_a = (_mk_step(0, 0), _mk_step(1, 0), _mk_step(2, 0))
    steps_b = (_mk_step(0, 1), _mk_step(3, 0))
    steps_c = (_mk_step(1, 1), _mk_step(4, 0))
    with torch.no_grad():
        lp_a = tuple(model.training_batch_losses([(steps_a, (0, 1, 2), (True, True, True))]).log_probs.tolist())  # type: ignore[arg-type]
        lp_b = tuple(model.training_batch_losses([(steps_b, (0, 1), (True, True))]).log_probs.tolist())  # type: ignore[arg-type]
        lp_c = tuple(model.training_batch_losses([(steps_c, (0, 1), (True, True))]).log_probs.tolist())  # type: ignore[arg-type]
    ci = lambda n: tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(n))  # noqa: E731
    cc = lambda n: tuple(CriticCreditStep(False) for _ in range(n))  # noqa: E731

    p0_a = float(torch.tensor(lp_a[1]).exp().item())
    group = (
        Rollout(steps_a, 1.0, lp_a, ci(3), cc(3), character="Ironclad", ascension=0, run_id="A"),  # type: ignore[arg-type]
        Rollout(steps_b, 0.0, lp_b, ci(2), cc(2), character="Ironclad", ascension=0, run_id="B"),  # type: ignore[arg-type]
        Rollout(
            steps_c, 0.0, lp_c, ci(2), cc(2), character="Ironclad", ascension=0, run_id="A-FORK-1",
            fork=ForkMetadata(parent_run_id="A", fork_step=1, fork_p0=p0_a),
        ),  # type: ignore[arg-type]
    )
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    metrics = train_rloo(
        model, optimizer, (group,),
        options=RLOOOptions(
            policy_update_enabled=False,
            update_minibatches=1,
            fork_suffix_causal_beta=0.35,
            critic_fork_rank_weight=0.25,
        ),
        training_memory_budget_bytes=memory_active() + (256 << 20),
        debug_validation=True,
    )
    assert metrics.did_update is True
    assert metrics.fork_rate == pytest.approx(1.0)
    assert metrics.fork_divergence_rate == pytest.approx(1.0)
    assert metrics.critic_fork_rank_accuracy in (0.0, 1.0)
    # Policy update disabled: Critic updated cleanly via BCE + fork rank loss, Actor untouched.
    assert any(not torch.equal(p, before[k]) for k, p in model.named_parameters() if k.startswith("critic."))
    for k, p in model.named_parameters():
        if not k.startswith("critic."):
            assert torch.equal(p, before[k]), k

    # Multi-minibatch + curriculum collection + rank loss across 2 groups verifies
    # per-minibatch pair filtering, chunked backward, and curriculum observation alignment.
    group2 = (
        Rollout(steps_a, 0.0, lp_a, ci(3), cc(3), character="Ironclad", ascension=0, run_id="A2"),  # type: ignore[arg-type]
        Rollout(steps_b, 1.0, lp_b, ci(2), cc(2), character="Ironclad", ascension=0, run_id="B2"),  # type: ignore[arg-type]
        Rollout(
            steps_c, 1.0, lp_c, ci(2), cc(2), character="Ironclad", ascension=0, run_id="A2-FORK-1",
            fork=ForkMetadata(parent_run_id="A2", fork_step=1, fork_p0=p0_a),
        ),  # type: ignore[arg-type]
    )
    metrics_mb = train_rloo(
        model, optimizer, (group, group2),
        options=RLOOOptions(
            update_minibatches=2,
            fork_suffix_causal_beta=0.35,
            critic_fork_rank_weight=0.25,
        ),
        training_memory_budget_bytes=memory_active() + (256 << 20),
        collect_curriculum=True,
        debug_validation=True,
    )
    assert metrics_mb.did_update is True
    assert metrics_mb.fork_rate == pytest.approx(1.0)
    assert metrics_mb.fork_divergence_rate == pytest.approx(1.0)
    assert len(metrics_mb.curriculum_observations) == 2
    assert sum(o.verified for o in metrics_mb.curriculum_observations) == 4
    assert sum(o.wins for o in metrics_mb.curriculum_observations) == 2
    assert all(o.verified == 2 for o in metrics_mb.curriculum_observations)


def test_ranking_loss_gradient_sensitivity_chunking_and_kl_rejection() -> None:
    """P2-13: Verifies ranking actually alters Critic parameters, chunks match unchunked grads, and KL stops it."""
    from copy import deepcopy

    from autospire.config import ModelConfig, OptimizerConfig
    from autospire.recipes import RecipeAction
    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training._support import memory_active
    from autospire.training.optimizing import make_optimizer
    from autospire.training.rloo import _accumulate_fork_rank_loss, train_rloo
    from autospire.training.rloo_credit import ForkRankPair
    from tests.autospire.conftest import native_decision, native_step

    torch.manual_seed(29)
    cfg = ModelConfig.from_json({
        "width": 16, "heads": 2, "sceneLayers": "A", "precision": "float32", "critic": {"layers": 1},
    })
    base_model = recipe_policy(16, cfg, critic_move_count=8, device=torch.device("cpu"))
    base_state = deepcopy(base_model.state_dict())

    def _mk_step(idx: int, cmd: int) -> object:
        d = native_decision(
            f"rk-{idx}", [[idx % 8]], sections=(("hand", 1),), in_combat=0,
            actions=(RecipeAction("leave_room", 0, ()), RecipeAction("end_turn", 1, ())),
        )
        return native_step(d, native_decision(f"rk-after-{idx}", [[(idx + 1) % 8]]), command_ordinal=cmd)

    steps_a = (_mk_step(0, 0), _mk_step(1, 0), _mk_step(2, 0))
    steps_b = (_mk_step(0, 1), _mk_step(3, 0))
    steps_c = (_mk_step(1, 1), _mk_step(4, 0))
    with torch.no_grad():
        lp_a = tuple(base_model.training_batch_losses([(steps_a, (0, 1, 2), (True, True, True))]).log_probs.tolist())  # type: ignore[arg-type]
        lp_b = tuple(base_model.training_batch_losses([(steps_b, (0, 1), (True, True))]).log_probs.tolist())  # type: ignore[arg-type]
        lp_c = tuple(base_model.training_batch_losses([(steps_c, (0, 1), (True, True))]).log_probs.tolist())  # type: ignore[arg-type]
    ci = lambda n: tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(n))  # noqa: E731
    cc = lambda n: tuple(CriticCreditStep(False) for _ in range(n))  # noqa: E731
    p0_a = float(torch.tensor(lp_a[1]).exp().item())
    group = (
        Rollout(steps_a, 1.0, lp_a, ci(3), cc(3), character="Ironclad", ascension=0, run_id="A"),  # type: ignore[arg-type]
        Rollout(steps_b, 0.0, lp_b, ci(2), cc(2), character="Ironclad", ascension=0, run_id="B"),  # type: ignore[arg-type]
        Rollout(
            steps_c, 0.0, lp_c, ci(2), cc(2), character="Ironclad", ascension=0, run_id="A-FORK-1",
            fork=ForkMetadata(parent_run_id="A", fork_step=1, fork_p0=p0_a),
        ),  # type: ignore[arg-type]
    )

    # 1. Identical init with weight=0 vs weight=0.5 MUST produce strictly different Critic weights.
    m0 = recipe_policy(16, cfg, critic_move_count=8, device=torch.device("cpu"))
    m0.load_state_dict(deepcopy(base_state))
    opt0 = make_optimizer(m0, OptimizerConfig(learning_rate=1e-3))
    train_rloo(
        m0, opt0, (group,),
        options=RLOOOptions(policy_update_enabled=False, update_minibatches=1, critic_fork_rank_weight=0.0),
        training_memory_budget_bytes=memory_active() + (256 << 20),
    )
    m1 = recipe_policy(16, cfg, critic_move_count=8, device=torch.device("cpu"))
    m1.load_state_dict(deepcopy(base_state))
    opt1 = make_optimizer(m1, OptimizerConfig(learning_rate=1e-3))
    train_rloo(
        m1, opt1, (group,),
        options=RLOOOptions(policy_update_enabled=False, update_minibatches=1, critic_fork_rank_weight=0.5),
        training_memory_budget_bytes=memory_active() + (256 << 20),
    )
    critic_deltas = [
        (p1 - p0).abs().max().item()
        for (k, p1), (_, p0) in zip(m1.named_parameters(), m0.named_parameters(), strict=True)
        if k.startswith("critic.")
    ]
    assert max(critic_deltas) > 1e-5

    # 2. Multi-chunk (>= 10 pairs > 8) exact gradient equivalence vs unchunked reference.
    pairs = [
        ForkRankPair(
            parent_episode_index=i,
            parent_step=_mk_step(i, 0),  # type: ignore[arg-type]
            parent_critic=CriticInputs(f"p-{i}", None, None, None, None, None),
            child_step=_mk_step(i + 10, 1),  # type: ignore[arg-type]
            child_critic=CriticInputs(f"c-{i}", None, None, None, None, None),
            parent_won=1.0 if i % 2 == 0 else 0.0,
        )
        for i in range(10)
    ]
    m_chunk = recipe_policy(16, cfg, critic_move_count=8, device=torch.device("cpu"))
    m_chunk.load_state_dict(deepcopy(base_state))
    m_chunk.zero_grad(set_to_none=True)
    _accumulate_fork_rank_loss(m_chunk, pairs, weight=0.25, device=torch.device("cpu"), chunk_pairs=4)

    m_full = recipe_policy(16, cfg, critic_move_count=8, device=torch.device("cpu"))
    m_full.load_state_dict(deepcopy(base_state))
    m_full.zero_grad(set_to_none=True)
    _accumulate_fork_rank_loss(m_full, pairs, weight=0.25, device=torch.device("cpu"), chunk_pairs=16)

    checked_grads = 0
    for (k, pc), (_, pf) in zip(m_chunk.named_parameters(), m_full.named_parameters(), strict=True):
        if k.startswith("critic."):
            assert (pc.grad is None) == (pf.grad is None), k
            if pc.grad is not None and pf.grad is not None:
                torch.testing.assert_close(pc.grad, pf.grad, atol=1e-5, rtol=1e-5)
                checked_grads += 1
    assert checked_grads > 0

    # 3. KL early-stop rejects the minibatch and commits NEITHER Actor NOR Critic/ranking gradients.
    m_kl = recipe_policy(16, cfg, critic_move_count=8, device=torch.device("cpu"))
    m_kl.load_state_dict(deepcopy(base_state))
    opt_kl = make_optimizer(m_kl, OptimizerConfig(learning_rate=1e-3))
    stale_group = (
        Rollout(steps_a, 1.0, tuple(v - 1.5 for v in lp_a), ci(3), cc(3), character="Ironclad", ascension=0, run_id="A"),  # type: ignore[arg-type]
        Rollout(steps_b, 0.0, tuple(v - 1.5 for v in lp_b), ci(2), cc(2), character="Ironclad", ascension=0, run_id="B"),  # type: ignore[arg-type]
        Rollout(
            steps_c, 0.0, tuple(v - 1.5 for v in lp_c), ci(2), cc(2), character="Ironclad", ascension=0, run_id="A-FORK-1",
            fork=ForkMetadata(parent_run_id="A", fork_step=1, fork_p0=float(torch.tensor(lp_a[1] - 1.5).exp().item())),
        ),  # type: ignore[arg-type]
    )
    metrics_kl = train_rloo(
        m_kl, opt_kl, (stale_group,),
        options=RLOOOptions(update_minibatches=1, target_kl=1e-4, critic_fork_rank_weight=0.5),
        training_memory_budget_bytes=memory_active() + (256 << 20),
        off_policy=True,
    )
    assert metrics_kl.kl_early_stop is True
    assert metrics_kl.did_update is False
    for k, p in m_kl.named_parameters():
        torch.testing.assert_close(p, base_state[k])


def test_actor_graph_include_alternatives_key_isolation_and_lazy_alt_buffer() -> None:
    """P2-14: Graph keys isolate normal vs alternative graphs and lazily populate alt_results."""
    from types import SimpleNamespace
    from typing import Any, cast

    from autospire.representation.scene_schema import OPERATIONS, ROLES
    from autospire.torch_model.actor_graph import (
        ACTOR_GRAPH_BUCKETS,
        ActorGraphs,
        StaticRoot,
        _Captured,
    )
    from autospire.torch_model.sampling_policy import SamplingPolicy
    from autospire.torch_model.scene_encoder import PreparedScene

    policy = SamplingPolicy(
        table_size=16, width=8, operations=OPERATIONS, roles=ROLES, compute_dtype=torch.float32, heads=1,
    )
    graphs = ActorGraphs(policy, host_slots=2)
    bucket = ACTOR_GRAPH_BUCKETS[0]
    k_plain = graphs._graph_key(bucket, include_alternatives=False)
    k_alt = graphs._graph_key(bucket, include_alternatives=True)
    assert k_plain != k_alt

    class _NoopEvent:
        def record(self) -> None:
            pass

        def synchronize(self) -> None:
            pass

    class _NoopGraph:
        def replay(self) -> None:
            pass

    plain_draws = torch.tensor([[1.0, 2.0, 0.0, 0.0], [-0.5, -0.25, 0.0, 0.0]], dtype=torch.float32)
    alt_draws = torch.tensor([
        [1.0, 2.0, 0.0, 0.0],
        [-0.5, -0.25, 0.0, 0.0],
        [0.0, 3.0, 0.0, 0.0],
        [-0.8, -0.9, 0.0, 0.0],
        [0.65, 0.40, 0.0, 0.0],
    ], dtype=torch.float32)
    visible_out = torch.zeros((6, 8), dtype=torch.float32)
    policy.scene._cuda_graphs.put(
        k_plain,
        _Captured(cast(Any, _NoopGraph()), torch.zeros(4, dtype=torch.int32), (plain_draws, visible_out)),
    )
    policy.scene._cuda_graphs.put(
        k_alt,
        _Captured(cast(Any, _NoopGraph()), torch.zeros(4, dtype=torch.int32), (alt_draws, visible_out)),
    )

    alt_buf = torch.zeros((5, 4), dtype=torch.float32)
    host = SimpleNamespace(
        inputs=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
        results=torch.zeros((2, 4), dtype=torch.float32),
        alt_results=None,
        done=_NoopEvent(),
        views=(),
        busy=True,
    )

    def _ensure_alt() -> torch.Tensor:
        if host.alt_results is None:
            host.alt_results = alt_buf
        return host.alt_results

    host.ensure_alt_results = _ensure_alt
    plan = StaticRoot(
        spec=bucket, scene=PreparedScene((0, 4), None, [], None, [], None, None),
        host=cast(Any, host), layout=(), backbone_end=7,
    )

    # Normal -> Fork -> Normal transition keeps buffers strictly isolated.
    f1 = graphs.launch_native(plan, 2, read_logps=True, include_alternatives=False)
    assert f1 is not None and host.alt_results is None
    ords1, lps1 = graphs.finish_native(f1)
    assert ords1 == [1, 2] and lps1 == pytest.approx([-0.5, -0.25])

    host.busy = True
    f2 = graphs.launch_native(plan, 2, read_logps=True, include_alternatives=True)
    assert f2 is not None and host.alt_results is alt_buf
    ords2, lps2, alt_ords, alt_lps, ents = graphs.finish_native_alternatives(f2)
    assert ords2 == [1, 2] and alt_ords == [0, 3]
    assert alt_lps == pytest.approx([-0.8, -0.9]) and ents == pytest.approx([0.65, 0.40])

    host.busy = True
    f3 = graphs.launch_native(plan, 2, read_logps=True, include_alternatives=False)
    assert f3 is not None
    ords3, lps3 = graphs.finish_native(f3)
    assert ords3 == [1, 2] and lps3 == pytest.approx([-0.5, -0.25])

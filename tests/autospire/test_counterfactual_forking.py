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
    parent = Rollout((_Step(True, "p0"), _Step(True, "p1")), 1.0, (-0.5, -0.5), ci(2), cc(2), run_id="A")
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
    parent = Rollout(
        (_Step(True, "p0"), _Step(True, "p1"), _Step(True, "p2")),
        1.0,
        (-0.5, -0.5, -0.5),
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
        (-0.9, -0.5),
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

    # Rao-Blackwellized V_rb = 0.6 * 1 + 0.4 * 0 = 0.6.
    assert ep_a.critic.step_targets is not None
    assert ep_a.critic.step_targets.tolist() == pytest.approx([0.6, 0.6, 1.0])
    assert ep_b.critic.mean_other_y == pytest.approx(0.6)
    # Child step 0 is identical to parent[t*]; Critic weight must be 0 to avoid double-counting.
    assert ep_c.critic.step_weights is not None
    assert ep_c.critic.step_weights.tolist() == pytest.approx([0.0, 1.0 / sqrt(3)])
    assert ep_c.critic.weight_sum == pytest.approx(1.0 / sqrt(3))

    report = _build_critic_report_host((
        Block(ep_a, (0, 1, 2)),
        Block(ep_c, (0, 1)),
    ))
    assert report.metadata[0].tolist() == pytest.approx([0.6, 0.6, 1.0, 0.0, 0.0])
    assert report.metadata[2].tolist() == pytest.approx([
        1.0 / sqrt(3), 1.0 / sqrt(3), 1.0 / sqrt(3), 0.0, 1.0 / sqrt(3),
    ])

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

    group = (
        Rollout(steps_a, 1.0, lp_a, ci(3), cc(3), character="Ironclad", ascension=0, run_id="A"),  # type: ignore[arg-type]
        Rollout(steps_b, 0.0, lp_b, ci(2), cc(2), character="Ironclad", ascension=0, run_id="B"),  # type: ignore[arg-type]
        Rollout(
            steps_c, 0.0, lp_c, ci(2), cc(2), character="Ironclad", ascension=0, run_id="A-FORK-1",
            fork=ForkMetadata(parent_run_id="A", fork_step=1, fork_p0=0.55),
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
            fork=ForkMetadata(parent_run_id="A2", fork_step=1, fork_p0=0.45),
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

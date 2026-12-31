"""Behavioral verification tests for V7 dual-timescale RL, action head, and plateau escape."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from autospire.config import (
    CriticConfig,
    ExplorationConfig,
    ModelConfig,
    OptimizerConfig,
    PlateauConfig,
    RewardConfig,
    TrainingConfig,
)
from autospire.json_types import JSONObject
from autospire.recipes import RecipeAction
from autospire.representation.critic_inputs import CriticInputs
from autospire.torch_model.action_head import (
    ActionHead,
    _centered_segment_softcap,
    _compute_tail_barrier_and_diagnostics,
)
from autospire.torch_model.recipe_runtime import recipe_policy
from autospire.training.critic_credit import (
    CriticCreditStep,
    continuous_gae_numpy,
    dual_timescale_gae_numpy,
    extract_credit_step_arrays,
    step_milestone_rewards_numpy,
)
from autospire.training.curriculum import CurriculumState
from autospire.training.ema import EMAWeights
from autospire.training.optimizing import make_optimizer
from autospire.training.rloo_math import CurriculumObservation
from tests.autospire._support_fields import base_training_fields as _base_training_fields


def test_dual_timescale_smdp_gae_preserves_early_strategic_credit() -> None:
    # Simulate a 400-step winning run: 40 strategic decisions interleaved with 360 combat steps.
    steps: list[CriticCreditStep] = []
    for i in range(400):
        is_combat = (i % 10) != 0
        steps.append(CriticCreditStep(in_combat=is_combat, battle=i // 10, floor_delta=0, floors_so_far=i // 10))
    arrays = extract_credit_step_arrays(steps)
    rewards = np.zeros(400, dtype=np.float64)
    rewards[-1] = 4.0
    zeros = np.zeros(400, dtype=np.float64)

    single_adv, _ = continuous_gae_numpy(rewards, zeros, gamma=1.0, gae_lambda=0.99, monte_carlo_mix=0.0)
    dual_adv, micro_ret, macro_ret = dual_timescale_gae_numpy(
        rewards,
        zeros,
        zeros,
        arrays.in_combat,
        gamma=1.0,
        combat_lambda=0.99,
        macro_lambda=0.97,
        combat_mc_mix=0.0,
        strategic_mc_mix=0.15,
    )

    # Single-scale GAE decays Floor-1 strategic credit by 0.99^399 ≈ 0.018.
    # Dual-timescale SMDP GAE contracts only over the ~40 strategic decisions + 0.15 MC mix (>15x larger).
    assert single_adv[0] < 0.08
    assert dual_adv[0] > 15.0 * single_adv[0]
    assert macro_ret[0] == pytest.approx(4.0 * (0.97**39), rel=1e-6)
    assert dual_adv[0] == pytest.approx(0.85 * macro_ret[0] + 0.15 * 4.0, rel=1e-6)
    # Combat steps still strictly follow micro-scale continuous GAE.
    combat_mask = arrays.in_combat
    np.testing.assert_allclose(dual_adv[combat_mask], single_adv[combat_mask], atol=1e-10)
    np.testing.assert_allclose(micro_ret, single_adv, atol=1e-10)


def test_conservative_pbrs_has_exact_zero_telescoping_sum() -> None:
    steps = (
        CriticCreditStep(False, battle=0, floor_delta=0, floors_so_far=0),
        CriticCreditStep(True, battle=1, floor_delta=1, act1_boss_delta=1, floors_so_far=17),
        CriticCreditStep(False, battle=1, floor_delta=1, floors_so_far=18),
        CriticCreditStep(True, battle=2, floor_delta=1, act2_boss_delta=1, floors_so_far=34),
        CriticCreditStep(True, battle=3, floor_delta=1, floors_so_far=50),
    )
    arrays = extract_credit_step_arrays(steps)
    pure = RewardConfig(progress_scale=0.0, pbrs_scale=0.0)
    pbrs = RewardConfig(progress_scale=0.0, pbrs_scale=0.5)

    for victory in (False, True):
        r_pure = step_milestone_rewards_numpy(arrays, victory=victory, ascension=0, config=pure)
        r_pbrs = step_milestone_rewards_numpy(arrays, victory=victory, ascension=0, config=pbrs)
        # Intermediate rewards differ (dense signal), but total undiscounted return is strictly invariant!
        assert not np.allclose(r_pure, r_pbrs)
        assert float(r_pbrs.sum()) == pytest.approx(float(r_pure.sum()), abs=1e-12)


def test_centered_softcap_is_shift_invariant_and_tail_barrier_revives_buried_options() -> None:
    owners = torch.tensor([0, 0, 0, 1, 1], dtype=torch.long)
    scores = torch.tensor([2.0, -1.0, 0.5, 4.0, -4.0], dtype=torch.float32)
    c1, _ = _centered_segment_softcap(scores, owners, 2, 12.0)
    c2, _ = _centered_segment_softcap(scores + 100.0, owners, 2, 12.0)
    torch.testing.assert_close(c1, c2, atol=1e-5, rtol=1e-5)

    # Test L_tail: buried strategic option (p << 0.02/3) gets positive barrier & leaf gradient,
    # while group-level prior projection (group_scorer_out_w) receives strictly zero gradient.
    torch.manual_seed(7)
    head = ActionHead(
        8, 2,
        logit_softcap=24.0,
        scene_logit_softcaps={"combat": 24.0, "card_select": 12.0, "map": 12.0, "meta": 12.0},
        group_logit_softcap=16.0,
    )
    # 1 strategic card_select decision with 2 groups: group 0 has 3 options, group 1 has 1 (skip).
    actions = torch.zeros(4, 8)
    actions[0, 0] = 3.0
    actions[1, 1] = 3.0
    actions[2, 1] = 3.0
    with torch.no_grad():
        for m in (head.cross_attn, head.cross_attn2):
            for p in m.parameters():
                p.zero_()
        head.scene_film.weight.zero_()
        head.scorer_in.weight.zero_()
        head.scorer_in.weight[0, 0] = 1.0
        head.scorer_in.weight[8, 0] = 5.0
        head.scorer_out_w.zero_()
        head.scorer_out_w[1, 0] = 0.35  # card_select row: raw_gap ~13, buries options 1 & 2 (p < 1e-4) within softcap=12

    groups = torch.tensor([0, 0, 0, 1], dtype=torch.long)
    owners_dec = torch.zeros(4, dtype=torch.long)
    strat_kinds = torch.ones(4, dtype=torch.long)  # card_select (strategic)
    _, raw_leaf, centered_leaf, cond_logp, leaf_caps = head.score_with_details(
        actions,
        torch.ones_like(actions),
        strat_kinds,
        root_starts=(0, 4),
        action_groups=groups,
        group_starts=(0, 2),
        compute_dtype=torch.float32,
    )
    tail_barrier, raw_max_gap, _, dead_option, has_strat_multi = _compute_tail_barrier_and_diagnostics(
        raw_leaf, centered_leaf, cond_logp, groups, 2, strat_kinds, owners_dec, 1, leaf_caps, 0.02,
    )
    assert tail_barrier.item() > 0.0
    assert dead_option.item() > 0.0
    assert raw_max_gap.item() > 10.0
    assert has_strat_multi.item() == 1.0

    leaf_grad, group_grad = torch.autograd.grad(
        tail_barrier.sum(), (head.scorer_out_w, head.group_scorer_out_w), allow_unused=True,
    )
    assert leaf_grad is not None and leaf_grad.abs().sum().item() > 0.0
    assert group_grad is None or group_grad.abs().sum().item() == 0.0

    # Combat scene (scene_kind == 0) never incurs strategic L_tail barrier.
    combat_kinds = torch.zeros(4, dtype=torch.long)
    _, c_raw, c_centered, c_cond, c_caps = head.score_with_details(
        actions,
        torch.ones_like(actions),
        combat_kinds,
        root_starts=(0, 4),
        action_groups=groups,
        group_starts=(0, 2),
        compute_dtype=torch.float32,
    )
    c_tail, _, _, _, c_has_strat = _compute_tail_barrier_and_diagnostics(
        c_raw, c_centered, c_cond, groups, 2, combat_kinds, owners_dec, 1, c_caps, 0.02,
    )
    assert c_tail.item() == 0.0 and c_has_strat.item() == 0.0


def test_character_strategy_adapter_zero_init_isolation_and_shrink_perturb() -> None:
    torch.manual_seed(13)
    head_base = ActionHead(16, 2, strategy_adapter_rank=0)
    head = ActionHead(16, 2, strategy_adapter_rank=8, num_characters=6)
    head.load_state_dict(head_base.state_dict(), strict=False)

    actions = torch.randn(3, 16)
    context = torch.randn(3, 16)
    groups = torch.tensor([0, 0, 1], dtype=torch.long)
    strat_kinds = torch.ones(3, dtype=torch.long)  # card_select
    combat_kinds = torch.zeros(3, dtype=torch.long)
    char_fool = torch.full((3,), 5, dtype=torch.long)
    char_iron = torch.zeros(3, dtype=torch.long)

    # 1) Zero-init adapter matches baseline bit-for-bit.
    lp_base = head_base.score(
        actions, context, strat_kinds, root_starts=(0, 3), action_groups=groups, group_starts=(0, 2),
        compute_dtype=torch.float32,
    )
    lp_init = head.score(
        actions, context, strat_kinds, root_starts=(0, 3), action_groups=groups, group_starts=(0, 2),
        compute_dtype=torch.float32, action_char_ids=char_fool,
    )
    torch.testing.assert_close(lp_init, lp_base, atol=1e-6, rtol=1e-6)

    # 2) Non-zero adapter modifies ONLY strategic scenes for that character, never combat or other chars.
    with torch.no_grad():
        assert head.strategy_adapter_up is not None and head.strategy_adapter_score is not None
        # Slot for Fool (char=5) in card_select (strat=0) is 5 * 3 + 0 = 15.
        head.strategy_adapter_up[15].fill_(0.5)
        head.strategy_adapter_score[15].fill_(0.3)

    lp_fool_strat = head.score(
        actions, context, strat_kinds, root_starts=(0, 3), action_groups=groups, group_starts=(0, 2),
        compute_dtype=torch.float32, action_char_ids=char_fool,
    )
    lp_iron_strat = head.score(
        actions, context, strat_kinds, root_starts=(0, 3), action_groups=groups, group_starts=(0, 2),
        compute_dtype=torch.float32, action_char_ids=char_iron,
    )
    lp_fool_combat = head.score(
        actions, context, combat_kinds, root_starts=(0, 3), action_groups=groups, group_starts=(0, 2),
        compute_dtype=torch.float32, action_char_ids=char_fool,
    )
    lp_base_combat = head_base.score(
        actions, context, combat_kinds, root_starts=(0, 3), action_groups=groups, group_starts=(0, 2),
        compute_dtype=torch.float32,
    )
    assert not torch.allclose(lp_fool_strat, lp_base, atol=1e-4)
    torch.testing.assert_close(lp_iron_strat, lp_base, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(lp_fool_combat, lp_base_combat, atol=1e-6, rtol=1e-6)

    # 3) Level-2 shrink-and-perturb + AdamW slice reset affects ONLY Fool's slots (15..18).
    model_cfg = ModelConfig(
        16, 2, "A", precision="float32", strategy_adapter_rank=8, critic=CriticConfig(layers=1),
    )
    policy = recipe_policy(16, model_cfg, critic_move_count=2, device="cpu")
    opt = make_optimizer(policy, OptimizerConfig(learning_rate=1e-3).to_json())
    assert policy.action_head.strategy_adapter_down is not None
    assert policy.action_head.strategy_adapter_up is not None
    assert policy.action_head.strategy_adapter_score is not None
    with torch.no_grad():
        for p in (
            policy.action_head.strategy_adapter_down,
            policy.action_head.strategy_adapter_up,
            policy.action_head.strategy_adapter_score,
        ):
            p.grad = torch.ones_like(p)
    opt.step()

    other_before = policy.action_head.strategy_adapter_down[:15].detach().clone()
    fool_before = policy.action_head.strategy_adapter_down[15:18].detach().clone()
    ema = EMAWeights(policy, decay=0.999)
    policy.action_head.shrink_and_perturb_character_adapter(5, rho=0.25)
    reset_count = opt.reset_character_adapter_state(policy, 5)
    assert reset_count == 3
    assert opt.reset_character_adapter_state(policy, -1) == 0
    assert ema.sync_character_adapter(policy, 5) == 3
    torch.testing.assert_close(
        ema.state_dict()["action_head.strategy_adapter_down"][15:18],
        policy.action_head.strategy_adapter_down[15:18],
    )
    torch.testing.assert_close(
        ema.state_dict()["action_head.strategy_adapter_down"][:15],
        other_before,
    )
    torch.testing.assert_close(policy.action_head.strategy_adapter_down[:15], other_before)
    assert not torch.allclose(policy.action_head.strategy_adapter_down[15:18], fool_before)
    for p in (
        policy.action_head.strategy_adapter_down,
        policy.action_head.strategy_adapter_up,
        policy.action_head.strategy_adapter_score,
    ):
        assert opt.adamw is not None
        st = opt.adamw.state[p]
        assert st["exp_avg"][15:18].abs().max().item() == 0.0
        assert st["exp_avg_sq"][15:18].abs().max().item() == 0.0
        assert st["exp_avg"][:15].abs().max().item() > 0.0


def test_critic_trunk_grad_scale_scales_only_shared_trunk_gradients() -> None:
    torch.manual_seed(29)
    cfg_full = ModelConfig(
        16, 2, "A", precision="float32",
        critic=CriticConfig(layers=1, stop_gradient=False, trunk_grad_scale=1.0),
    )
    cfg_scaled = ModelConfig(
        16, 2, "A", precision="float32",
        critic=CriticConfig(layers=1, stop_gradient=False, trunk_grad_scale=0.2),
    )
    m_full = recipe_policy(16, cfg_full, critic_move_count=2, device="cpu")
    m_scaled = recipe_policy(16, cfg_scaled, critic_move_count=2, device="cpu")
    m_scaled.load_state_dict(m_full.state_dict())

    from tests.autospire.conftest import native_decision, native_step

    frame = native_decision(
        "r", [[1], [2]], sections=(("combat", 1), ("hand", 1)),
        actions=(RecipeAction("end_turn", 0, ()),),
    )
    step = native_step(frame, frame, 0)
    priv = (CriticInputs(frame.revision, None, None, None, None, None),)
    req = (((step,), (0,), (False,)),)

    out_full = m_full.training_batch_losses(req, critic_inputs=priv, policy_grad=False).critic_output
    out_scaled = m_scaled.training_batch_losses(req, critic_inputs=priv, policy_grad=False).critic_output
    assert out_full is not None and out_scaled is not None
    (out_full.value_logits.square().mean() + out_full.macro_value_logits.square().mean()).backward()
    (out_scaled.value_logits.square().mean() + out_scaled.macro_value_logits.square().mean()).backward()

    trunk_g_full = m_full.scene.blocks[0].self_attention.qkv_proj.weight.grad
    trunk_g_scaled = m_scaled.scene.blocks[0].self_attention.qkv_proj.weight.grad
    critic_g_full = m_full.critic.readout.weight.grad
    critic_g_scaled = m_scaled.critic.readout.weight.grad
    assert trunk_g_full is not None and trunk_g_scaled is not None
    assert critic_g_full is not None and critic_g_scaled is not None
    torch.testing.assert_close(trunk_g_scaled, trunk_g_full * 0.2, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(critic_g_scaled, critic_g_full, atol=1e-5, rtol=1e-4)


def test_exploration_style_neutral_invariance_and_strategic_only_modulation() -> None:
    torch.manual_seed(41)
    head = ActionHead(16, 2, exploration_styles=4)
    head.configure_exploration_sampling((1.0, 1.6, 1.3, 1.3), (0.0, 0.02, 0.01, 0.01))
    assert head.style_embed is not None and head.style_film is not None

    actions = torch.randn(3, 16)
    context = torch.randn(3, 16)
    groups = torch.tensor([0, 0, 1], dtype=torch.long)
    strat_kinds = torch.ones(3, dtype=torch.long)
    combat_kinds = torch.zeros(3, dtype=torch.long)

    # 1) Fresh cold-start init: style_film receives non-zero gradient immediately (no zero×zero saddle deadlock).
    lp_fresh = head.score(
        actions, context, strat_kinds, root_starts=(0, 3), action_groups=groups, group_starts=(0, 2),
        compute_dtype=torch.float32, action_styles=torch.ones(3, dtype=torch.long),
        apply_style_exploration=False,
    )
    fresh_film_grad, = torch.autograd.grad(lp_fresh[0], (head.style_film.weight,))
    assert fresh_film_grad.abs().sum().item() > 0.0

    # 2) Even after non-zero style_film weights, neutral style (0) stays strictly invariant.
    with torch.no_grad():
        head.style_film.weight.normal_(0.0, 0.5)

    # Neutral style (0) ignores style_embed, style_film, temperatures, and uniform_mix.
    lp_none = head.score(
        actions, context, strat_kinds, root_starts=(0, 3), action_groups=groups, group_starts=(0, 2),
        compute_dtype=torch.float32, action_styles=None,
    )
    lp_zero = head.score(
        actions, context, strat_kinds, root_starts=(0, 3), action_groups=groups, group_starts=(0, 2),
        compute_dtype=torch.float32, action_styles=torch.zeros(3, dtype=torch.long),
    )
    torch.testing.assert_close(lp_zero, lp_none, atol=1e-6, rtol=1e-6)

    # Style 1 modulates strategic multi-option distribution, while style 0 recovers neutral exactly.
    lp_style1 = head.score(
        actions, context, strat_kinds, root_starts=(0, 3), action_groups=groups, group_starts=(0, 2),
        compute_dtype=torch.float32, action_styles=torch.ones(3, dtype=torch.long),
    )
    assert not torch.allclose(lp_style1, lp_zero, atol=1e-3)
    assert math.isclose(lp_style1.exp().sum().item(), 1.0, rel_tol=1e-5)

    # Combat actions (scene_kind == 0) normalize cleanly under both neutral and exploration styles.
    lp_c0 = head.score(
        actions, context, combat_kinds, root_starts=(0, 3), action_groups=groups, group_starts=(0, 2),
        compute_dtype=torch.float32, action_styles=torch.zeros(3, dtype=torch.long),
    )
    lp_c1 = head.score(
        actions, context, combat_kinds, root_starts=(0, 3), action_groups=groups, group_starts=(0, 2),
        compute_dtype=torch.float32, action_styles=torch.ones(3, dtype=torch.long),
    )
    assert math.isclose(lp_c0.exp().sum().item(), 1.0, rel_tol=1e-5)
    assert math.isclose(lp_c1.exp().sum().item(), 1.0, rel_tol=1e-5)


def test_curriculum_exploration_ucb_and_plateau_state_machine_round_trip() -> None:
    fields: JSONObject = _base_training_fields(
        rolloutCharacters=["Ironclad", "Fool"],
        rolloutAscensions={"Ironclad": 0, "Fool": 0},
        curriculum={},
        evaluation={"everyRounds": 64, "greedy": True, "seeds": ["E1", "E2", "E3", "E4"]},
        exploration=ExplorationConfig(explore_fraction=0.15, burst_explore_fraction=0.25).to_json(),
        plateau=PlateauConfig(
            enabled=True,
            stagnation_evals=2,
            min_improvement=0.05,
            dead_option_threshold=0.15,
            burst_rounds=10,
            recover_rounds=20,
            cooldown_rounds=15,
            max_bursts_before_reset=1,
        ).to_json(),
    )
    cfg = TrainingConfig.from_json(fields)
    state = CurriculumState.initial(cfg)

    # 1) Normal explore fraction: ~15% non-neutral targets, evaluation targets strictly neutral (0).
    assert all(t.exploration_style == 0 for t in state.evaluation_targets())
    round_targets = state.targets(1, 200)
    fool_styles = [t.exploration_style for t in round_targets if t.character == "Fool"]
    assert len(fool_styles) == 100
    assert sum(s > 0 for s in fool_styles) == 15
    assert state.burst_characters(1) == frozenset()

    # 2) UCB prefers winning exploration style (style 2 with 100% wins vs style 1/3 with 0% wins).
    obs = [
        *[CurriculumObservation("Fool", 0, 1, 1, exploration_style=2) for _ in range(20)],
        *[CurriculumObservation("Fool", 0, 0, 1, exploration_style=1) for _ in range(20)],
        *[CurriculumObservation("Fool", 0, 0, 1, exploration_style=3) for _ in range(20)],
    ]
    state = state.observe(obs, round_index=1, dead_option_by_character={"Fool": 0.30, "Ironclad": 0.02})
    ucb_styles = [t.exploration_style for t in state.targets(2, 200) if t.character == "Fool" and t.exploration_style > 0]
    assert ucb_styles.count(2) > ucb_styles.count(1) and ucb_styles.count(2) > ucb_styles.count(3)

    # 3) Plateau state machine: Fool stagnates at 25% with high dead_option_ema (0.30 >= 0.15),
    # while Ironclad improves 25% -> 50% -> 75%.
    def _panel(char: str, wins: int) -> JSONObject:
        return {
            "character": char, "target_ascension": 0, "greedy": True,
            "wins": wins, "verified_terminal_runs": 4, "attempts": 4,
        }

    # Eval 1 (round 64): sets best_eval=0.25 for both.
    state, rows = state.advance([_panel("Ironclad", 1), _panel("Fool", 1)], round_index=64)
    assert all(r["plateau_state"] == "normal" for r in rows)
    # Eval 2 (round 128): Ironclad improves (2/4), Fool stagnates (#1).
    state, rows = state.advance([_panel("Ironclad", 2), _panel("Fool", 1)], round_index=128)
    assert rows[1]["plateau_state"] == "normal" and rows[1]["plateau_stagnant_evals"] == 1
    # Eval 3 (round 192): Fool stagnates (#2 == stagnation_evals) -> enters explore_burst (burst #1)!
    state, rows = state.advance([_panel("Ironclad", 2), _panel("Fool", 1)], round_index=192)
    assert rows[0]["plateau_state"] == "normal"
    assert rows[1]["plateau_state"] == "explore_burst"
    assert rows[1]["plateau_adapter_reset"] is False
    assert state.burst_characters(195) == frozenset({"Fool"})

    # Burst raises Fool explore fraction to 25% while Ironclad remains 15%.
    burst_targets = state.targets(195, 200)
    fool_burst = sum(t.exploration_style > 0 for t in burst_targets if t.character == "Fool")
    iron_normal = sum(t.exploration_style > 0 for t in burst_targets if t.character == "Ironclad")
    assert fool_burst == 25 and iron_normal == 15

    # Checkpoint JSON round-trip preserves exact plateau + UCB state!
    restored = CurriculumState.from_json(cfg, state.to_json())
    assert restored == state

    # Round 202 (192 + burst_rounds=10): transitions explore_burst -> recover.
    state = state.observe((), round_index=202)
    assert state.burst_characters(202) == frozenset()
    assert state.to_json()["progress"]["Fool"]["plateau_state"] == "recover"  # type: ignore[index]

    # Round 222 (202 + recover_rounds=20): transitions recover -> normal with cooldown until 237.
    state = state.observe((), round_index=222)
    assert state.to_json()["progress"]["Fool"]["plateau_state"] == "normal"  # type: ignore[index]

    # Stagnate twice more AFTER cooldown (rounds 240, 250) -> burst #2 (> max_bursts_before_reset=1)
    # triggers Level-2 plateau_adapter_reset=True ONLY for Fool!
    state, _ = state.advance([_panel("Ironclad", 3), _panel("Fool", 1)], round_index=240)
    state, rows = state.advance([_panel("Ironclad", 3), _panel("Fool", 1)], round_index=250)
    assert rows[0]["plateau_adapter_reset"] is False
    assert rows[1]["plateau_state"] == "explore_burst"
    assert rows[1]["plateau_adapter_reset"] is True

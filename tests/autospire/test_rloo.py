from math import inf, log, nextafter
from unittest.mock import patch

import numpy as np
import pytest
import torch
from test_recipe_critic import _decode, _rows, _self_step

from autospire.config import CriticConfig, OptimizerConfig
from autospire.json_types import JSONObject
from autospire.recipes import RecipeAction, RecipeRoutes
from autospire.representation.critic_inputs import CriticInputs
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.training import rloo, rloo_credit, rloo_plan
from autospire.training._support import memory_active
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.ema import EMAWeights
from autospire.training.optimizing import MoonlightOptimizer, make_optimizer
from autospire.training.rloo import (
    RLOOBehaviorAuditError,
    RLOOError,
    RLOOMetrics,
    RLOOOptions,
    Rollout,
    train_rloo,
)
from autospire.training.rloo_math import explained_variance_from_moments
from autospire.training.rloo_update import _clip_gradient_groups

_LARGE_BUDGET = 128 << 20


def _tiny_model(seed: int = 17, *, stop_gradient: bool = False) -> RecipePolicy:
    torch.manual_seed(seed)
    return RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, heads=2,
        critic=CriticConfig(layers=1, stop_gradient=stop_gradient),
    )


def _tiny_optimizer(model: RecipePolicy, *, lr: float = 0.005) -> MoonlightOptimizer:
    return make_optimizer(model, OptimizerConfig(learning_rate=lr))


def _make_group(
    model: RecipePolicy,
    rewards: tuple[float, ...],
    *,
    actions: tuple[tuple[int, ...], ...] = ((0, 1), (1, 0)),
    in_combat: tuple[bool, ...] = (True, False),
    bad_logp: float | None = None,
    character: str | None = None,
    ascension: int | None = None,
) -> tuple[Rollout, ...]:
    frame = _decode(_rows(1, 2), RecipeRoutes((
        RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()),
    )))
    prepared = model.prepare_decision(frame)
    private = CriticInputs(frame.revision, None, None, None, None, None)
    step_templates = tuple(_self_step(frame, i, prepared=prepared) for i in (0, 1))

    with torch.no_grad():
        requests = tuple(
            (tuple(step_templates[a] for a in ep_actions), tuple(range(len(ep_actions))), (True,) * len(ep_actions))
            for ep_actions in actions
        )
        all_logps = model.training_batch_losses(requests).log_probs.cpu().tolist()

    group: list[Rollout] = []
    offset = 0
    for ep_idx, (reward, ep_actions) in enumerate(zip(rewards, actions, strict=True)):
        steps = tuple(step_templates[a] for a in ep_actions)
        ep_logps = list(all_logps[offset:offset + len(ep_actions)])
        offset += len(ep_actions)
        if bad_logp is not None and ep_idx == len(rewards) - 1:
            ep_logps[-1] = bad_logp
        credit = tuple(
            CriticCreditStep(combat, battle=1 if combat else 0, floor_delta=1, floors_so_far=i + 1, hp_fraction=0.8)
            for i, combat in enumerate(in_combat[:len(ep_actions)])
        )
        step_rewards = np.full(len(ep_actions), 0.02, dtype=np.float32)
        if reward >= 0.5:
            step_rewards[-1] += 4.0
        group.append(Rollout(
            steps, reward, tuple(ep_logps),
            critic_inputs=(private,) * len(ep_actions),
            critic_credit=credit,
            step_rewards=step_rewards,
            final_floors=len(ep_actions),
            character=character,
            ascension=ascension,
        ))
    return tuple(group)


def test_rloo_options_defaults_and_validation() -> None:
    defaults = RLOOOptions()
    assert defaults.gamma == 1.0
    assert defaults.gae_lambda == 0.99
    assert defaults.macro_gae_lambda == 0.97
    assert defaults.monte_carlo_mix == 0.0
    assert defaults.strategic_monte_carlo_mix == 0.15
    assert defaults.advantage_std_floor == 0.1
    assert defaults.update_minibatches == 2 and defaults.target_kl == 0.015
    assert defaults.combat_entropy_weight == 0.005
    assert defaults.between_combat_entropy_weight == 0.003
    assert defaults.tail_barrier_weight == 0.005
    assert defaults.tail_uniform_mass == 0.02
    assert defaults.proximal_weight_clip == 2.0
    assert defaults.ema_decay == 0.999
    assert defaults.ppo_epochs == 1
    assert defaults.max_grad_norm == 1.2

    assert RLOOOptions.from_config({}) == defaults

    for bad_field in (
        {"advantageStdFloor": 0.0},
        {"macroGaeLambda": 1.5},
        {"strategicMonteCarloMix": -0.1},
        {"tailBarrierWeight": -0.01},
        {"tailUniformMass": 0.0},
        {"tailUniformMass": 1.1},
        {"proximalWeightClip": 0.5},
        {"emaDecay": 1.5},
        {"gamma": 1.5},
        {"maxGradNorm": 0.0},
        {"criticMaxGradNorm": 0.0},
        {"ppoEpochs": 0},
    ):
        payload: JSONObject = {**bad_field}
        with pytest.raises(ValueError):
            RLOOOptions.from_config(payload)


def test_explained_variance_threshold_matches_credit_diagnostics() -> None:
    assert explained_variance_from_moments(0.0, 0.0, 4) is None
    assert explained_variance_from_moments(4e-25, 0.0, 4) is None
    assert explained_variance_from_moments(4.0, 1.0, 4) == pytest.approx(0.75)


def test_rloo_metrics_to_json_uses_single_snake_case_schema() -> None:
    payload = RLOOMetrics(
        1.5, 0.5, 1e-6, 1, 0, 4, 4, True,
        device_batch_count=1, multi_episode_batch_count=1, max_episode_batch_width=2,
        estimated_peak_active_bytes=1024,
        critic_value_loss=0.8, critic_win_loss=0.4, critic_hp_loss=0.02,
        critic_explained_variance=0.5, critic_decisions=4,
        approx_kl=0.01, clip_fraction=0.1, optimizer_steps_performed=2,
    ).to_json()
    assert payload["did_update"] is True
    assert payload["policy_decision_count"] == 4
    assert payload["policy_objective_decision_count"] == 4
    assert payload["policy_active_decision_fraction"] == 1.0
    assert payload["critic_value_loss"] == 0.8
    assert payload["critic_win_loss"] == 0.4
    assert payload["critic_hp_loss"] == 0.02
    assert "between_causal_beta" not in payload
    assert "fork_rank_accuracy" not in payload
    assert "didUpdate" not in payload and "approxKL" not in payload


def test_joint_rloo_update_trains_actor_critic_and_updates_ema_callback() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    ema = EMAWeights(model, decay=0.999)
    group = _make_group(model, (1.0, 0.0), actions=((0, 1), (1, 0)), in_combat=(True, False))
    options = RLOOOptions(combat_entropy_weight=0.01, between_combat_entropy_weight=0.01, update_minibatches=1)

    metrics = train_rloo(
        model, optimizer, (group,), options=options,
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        debug_validation=True,
        on_actor_step=lambda: ema.update(model),
    )
    assert metrics.did_update is True
    assert metrics.optimizer_steps_performed == 1
    assert metrics.actor_steps_performed == 1
    assert ema.step == 1
    assert metrics.critic_decisions == 4
    assert metrics.critic_value_loss is not None and metrics.critic_win_loss is not None
    assert metrics.critic_hp_loss is not None
    assert metrics.actor_gradient_norm is not None and metrics.actor_gradient_norm > 0
    assert metrics.critic_gradient_norm is not None and metrics.critic_gradient_norm > 0


def test_tied_group_still_trains_critic_and_continuous_gae() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    group = _make_group(model, (0.0, 0.0), actions=((0, 1), (1, 0)), in_combat=(True, False))
    metrics = train_rloo(
        model, optimizer, (group,), options=RLOOOptions(update_minibatches=1),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
    )
    assert metrics.did_update is True
    assert metrics.tied_group_count == 1
    assert metrics.critic_decisions == 4
    assert optimizer.step_count == 1


def test_rloo_audit_rejects_behavior_logp_mismatch_before_publication() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    group = _make_group(model, (1.0, 0.0), actions=((0, 1), (1, 0)), bad_logp=-5.0)
    with pytest.raises(RLOOBehaviorAuditError) as exc_info:
        train_rloo(
            model, optimizer, (group,), options=RLOOOptions(update_minibatches=1),
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
            debug_validation=True,
        )
    assert exc_info.value.episode_index == 1
    assert exc_info.value.position == 1
    assert optimizer.step_count == 0
    for name, p in model.named_parameters():
        assert torch.equal(p, before[name])


def test_rloo_debug_validation_rolls_back_weights_and_optimizer_on_step_failure() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    group = _make_group(model, (1.0, 0.0))
    train_rloo(
        model, optimizer, (group,), options=RLOOOptions(update_minibatches=1),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
    )
    assert optimizer.step_count == 1
    saved_params = {name: p.detach().clone() for name, p in model.named_parameters()}
    saved_step = optimizer.step_count

    real_step = optimizer.step

    def corrupt_step() -> None:
        real_step()
        with torch.no_grad():
            next(model.parameters()).fill_(float("nan"))

    group2 = _make_group(model, (1.0, 0.0))
    with (
        patch.object(optimizer, "step", side_effect=corrupt_step),
        pytest.raises(RLOOError, match="Nonfinite RLOO optimizer update"),
    ):
        train_rloo(
            model, optimizer, (group2,), options=RLOOOptions(update_minibatches=1),
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
            debug_validation=True,
        )
    assert optimizer.step_count == saved_step
    for name, p in model.named_parameters():
        assert torch.equal(p, saved_params[name])


def test_rloo_clips_large_finite_gradient_without_norm_overflow() -> None:
    large = nextafter(torch.finfo(torch.float32).max, 0.0) / 4.0
    grad = torch.tensor([large, large], dtype=torch.float32)
    norm, _ = _clip_gradient_groups((([grad], None),), True)[0]
    assert norm is not None and norm > 0 and norm < inf
    clipped_norm, scale = _clip_gradient_groups((([grad], 1.0),), True)[0]
    assert clipped_norm == pytest.approx(norm)
    assert scale is not None and scale < 1.0
    assert torch.isfinite(grad).all()
    assert float(grad.norm().item()) == pytest.approx(1.0, rel=1e-4)


def test_rloo_rejects_impossible_memory_budget_before_forward() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    group = _make_group(model, (1.0, 0.0))
    with pytest.raises(RLOOError, match="memory budget"):
        train_rloo(
            model, optimizer, (group,), options=RLOOOptions(),
            training_memory_budget_bytes=1,
        )
    assert optimizer.step_count == 0


def test_kl_early_stop_freezes_actor_and_trunk_while_updating_critic_on_all_minibatches() -> None:
    # V7 decoupled PPO: stale sampling lag (bad_logp=-5.0) is absorbed into D_lag and clipped
    # importance weight w_t, so MB0 updates safely without false stop; MB1 checks intra-round
    # D_update = KL(nu || pi_theta) > target_kl and freezes Actor & trunk while Critic still updates.
    model = _tiny_model(seed=11, stop_gradient=False)
    optimizer = _tiny_optimizer(model, lr=0.05)
    ema = EMAWeights(model, decay=0.999)
    g1 = _make_group(model, (1.0, 0.0), bad_logp=-5.0)
    g2 = _make_group(model, (1.0, 0.0), bad_logp=-5.0)
    g3 = _make_group(model, (1.0, 0.0), bad_logp=-5.0)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    after_mb0: dict[str, torch.Tensor] = {}

    def on_step() -> None:
        ema.update(model)
        if ema.step == 1:
            after_mb0.update({name: p.detach().clone() for name, p in model.named_parameters()})

    metrics = train_rloo(
        model, optimizer, (g1, g2, g3),
        options=RLOOOptions(target_kl=1e-6, update_minibatches=3),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        off_policy=True,
        on_actor_step=on_step,
    )
    assert metrics.did_update is True
    assert metrics.lag_kl is not None and metrics.lag_kl > 0.015
    assert metrics.kl_early_stop is True
    assert metrics.approx_kl is not None and metrics.approx_kl > 1e-6
    assert metrics.actor_steps_performed == 1
    assert metrics.optimizer_steps_performed == 3
    assert optimizer.actor_step_count == 1
    assert optimizer.critic_step_count == 3
    assert ema.step == 1
    for name, param in model.named_parameters():
        if not name.startswith("critic."):
            assert torch.equal(after_mb0[name], param), f"Shared/Actor param {name} mutated after KL early stop"
    assert any(
        not torch.equal(before[name], param)
        for name, param in model.named_parameters()
        if name.startswith("critic.")
    )


def test_stratified_shuffled_minibatches_distribute_retention_groups_evenly() -> None:
    # Construct 16 groups: 12 frontier (A10) + 4 retention (A0) across 2 characters.
    model = _tiny_model(seed=5)
    groups: list[tuple[Rollout, ...]] = []
    for idx in range(16):
        char = "Ironclad" if idx % 2 == 0 else "Defect"
        asc = 0 if idx >= 12 else 10
        groups.append(_make_group(model, (1.0, 0.0), character=char, ascension=asc))
    episodes, _, _ = rloo._prepare(groups, RLOOOptions(), debug_validation=False)

    parts = rloo_plan.partition_groups_minibatches(groups, episodes, num_minibatches=2, shuffle_seed=12345)
    assert len(parts) == 2
    for mb in parts:
        ret_count = sum(1 for ep in mb if ep.ascension == 0)
        front_count = sum(1 for ep in mb if ep.ascension == 10)
        # Every minibatch gets exactly half the retention episodes (4 episodes = 2 groups) and half frontier.
        assert ret_count == 4
        assert front_count == 12


def test_tail_barrier_only_applies_to_strategic_steps() -> None:
    from autospire.training import rloo_update
    from autospire.training.rloo_math import TrainingBatchLosses, build_policy_advantage_arrays, compute_policy_scales
    from autospire.training.rloo_plan import Block

    model = _tiny_model()
    options = RLOOOptions(
        combat_entropy_weight=0.005,
        between_combat_entropy_weight=0.003,
        tail_barrier_weight=0.008,
    )
    group = _make_group(model, (1.0, 0.0), in_combat=(True, False), character="Ironclad")
    episodes, _, _ = rloo._prepare((group,), options, debug_validation=False)
    blocks = tuple(Block(episode, (0, 1)) for episode in episodes)
    advantages = build_policy_advantage_arrays(episodes, {0: (1.0, 1.0), 1: (-1.0, -1.0)}, std_floor=0.1)
    prepared = rloo_update._build_policy_report_host(
        blocks, advantages_by_episode=advantages,
        policy_scales=compute_policy_scales(episodes, options), include_behavior=True,
    )
    old = torch.tensor([p for episode in episodes for p in episode.behavior_logs])
    current = old.clone().requires_grad_()
    entropies = torch.tensor([1.0, 0.2, 0.2, 0.8], requires_grad=True)
    tail_barrier = torch.tensor([0.5, 0.5, 0.5, 0.5], requires_grad=True)
    losses = TrainingBatchLosses(
        current, entropies, choice_counts=torch.tensor([4, 4, 4, 4]),
        tail_barrier=tail_barrier,
    )
    loss, _, _ = rloo_update._batch_report(
        losses, options, reports=rloo_update._Reports(), debug_validation=True, audit_behavior=False,
        off_policy=True, prepared=prepared, uploaded=None,
    )
    loss.backward()
    assert entropies.grad is not None
    assert entropies.grad[0].item() == pytest.approx(-0.005 / 4.0)
    assert entropies.grad[1].item() == pytest.approx(-0.003 / 4.0)
    assert entropies.grad[3].item() == pytest.approx(-0.003 / 4.0)
    assert tail_barrier.grad is not None
    # Combat steps (0, 2) have 0 tail_scale; strategic steps (1, 3) receive static tail_barrier_weight / 4.
    assert tail_barrier.grad[0].item() == 0.0 and tail_barrier.grad[2].item() == 0.0
    assert tail_barrier.grad[1].item() == pytest.approx(0.008 / 4.0)
    assert tail_barrier.grad[3].item() == pytest.approx(0.008 / 4.0)
    assert 0.8 / log(4) > 0.35


def test_rloo_multi_epoch_preserves_epoch0_behavior_audit_error_without_reauditing_updated_policy() -> None:
    from autospire.training import rloo_update

    model1 = _tiny_model(seed=17)
    opt1 = _tiny_optimizer(model1, lr=0.1)
    group1 = _make_group(model1, (1.0, 0.0), actions=((0, 1), (1, 0)))
    single = train_rloo(
        model1, opt1, (group1,),
        options=RLOOOptions(ppo_epochs=1, update_minibatches=1, behavior_log_probability_tolerance=1e-5),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        debug_validation=True, off_policy=False,
    )
    assert single.optimizer_steps_performed == 1
    assert single.max_behavior_log_probability_error is not None
    assert single.max_behavior_log_probability_error <= 1e-5

    model2 = _tiny_model(seed=17)
    opt2 = _tiny_optimizer(model2, lr=0.1)
    group2 = _make_group(model2, (1.0, 0.0), actions=((0, 1), (1, 0)))
    seen_off_policy: list[bool] = []
    real_batch_report = rloo_update._batch_report

    def spy_batch_report(*args, **kwargs):
        seen_off_policy.append(bool(kwargs.get("off_policy", False)))
        return real_batch_report(*args, **kwargs)

    with patch.object(rloo_update, "_batch_report", side_effect=spy_batch_report):
        multi = train_rloo(
            model2, opt2, (group2,),
            options=RLOOOptions(ppo_epochs=2, update_minibatches=1, target_kl=None, behavior_log_probability_tolerance=1e-5),
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
            debug_validation=True, off_policy=False,
        )
    assert multi.optimizer_steps_performed == 2
    assert seen_off_policy == [False, True]
    assert multi.max_behavior_log_probability_error == pytest.approx(
        single.max_behavior_log_probability_error, abs=1e-12,
    )


def test_ppo_multi_epoch_reuses_prepared_training_batches() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    group = _make_group(model, (1.0, 0.0))
    real_prepare = model.prepare_training_batch
    calls = 0

    def counting_prepare(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_prepare(*args, **kwargs)

    with patch.object(model, "prepare_training_batch", side_effect=counting_prepare):
        metrics = train_rloo(
            model, optimizer, (group,),
            options=RLOOOptions(ppo_epochs=2, update_minibatches=1, target_kl=None),
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        )
    assert metrics.optimizer_steps_performed == 2
    assert calls == metrics.device_batch_count


def test_noncontiguous_report_keeps_lambda_return_win_and_domain_in_request_order() -> None:
    from autospire.training.rloo_plan import Block

    model = _tiny_model()
    group = _make_group(model, (1.0, 0.0), actions=((1, 0, 1, 0), (0, 1)), in_combat=(True, False, True, False))
    episodes, _, _ = rloo._prepare((group,), RLOOOptions(), debug_validation=False)
    lam_returns = {
        0: np.array([1.1, 1.2, 1.3, 1.4], dtype=np.float64),
        1: np.array([0.1, 0.2], dtype=np.float64),
    }
    macro_returns = {
        0: np.array([2.1, 2.2, 2.3, 2.4], dtype=np.float64),
        1: np.array([0.3, 0.4], dtype=np.float64),
    }
    report = rloo_credit._build_critic_report_host(
        (Block(episodes[0], (3, 0, 2)), Block(episodes[1], (1,))),
        lam_returns,
        macro_returns,
    )
    assert report.metadata[0].tolist() == pytest.approx([1.4, 1.1, 1.3, 0.2])
    assert report.metadata[1].tolist() == pytest.approx([2.4, 2.1, 2.3, 0.4])
    assert report.metadata[2].tolist() == [1.0, 1.0, 1.0, 0.0]
    assert report.metadata[4].tolist() == [0.0, 1.0, 1.0, 0.0]


def test_frozen_actor_calibration_advances_only_critic_clock() -> None:
    model = _tiny_model(stop_gradient=False)
    optimizer = _tiny_optimizer(model)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    group = _make_group(model, (1.0, 0.0))
    metrics = train_rloo(
        model, optimizer, (group, group), options=RLOOOptions(policy_update_enabled=False, update_minibatches=2),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
    )
    assert metrics.did_update and metrics.policy_objective_decision_count == 0
    assert optimizer.critic_step_count == metrics.optimizer_steps_performed == 2
    assert optimizer.actor_step_count == metrics.actor_steps_performed == 0
    assert not torch.equal(model.critic.readout.weight, before["critic.readout.weight"])
    for name, param in model.named_parameters():
        if not name.startswith("critic."):
            assert torch.equal(param, before[name])


def test_rloo_actor_character_experts_and_checkpoint_roundtrip() -> None:
    from autospire.config import CharacterExpertsConfig
    from autospire.recipes import RecipeOperand
    from autospire.training._support import _optimizer, _training_optimizer_state
    from tests.autospire.conftest import native_decision

    torch.manual_seed(123)
    chars = ("Ironclad", "Silent")
    model = RecipePolicy(
        16, 16,
        operations=OPERATIONS, roles=ROLES,
        heads=2, schedule="AB",
        critic=CriticConfig(layers=2, readout_layers=1),
        character_experts=CharacterExpertsConfig(layers="AB", shared_width=8, expert_width=8, characters=chars),
    )
    opt = _tiny_optimizer(model, lr=0.005)

    d_combat = native_decision(
        "c0", [[1], [2]],
        actions=(RecipeAction("end_turn", 0, ()), RecipeAction("play_card", 1, ())),
        sections=(("combat", 1), ("hand", 1)),
    )
    d_map = native_decision(
        "m0", [[3], [4]],
        actions=(
            RecipeAction("travel", 0, (
                RecipeOperand("map_node", "row", 0),
                RecipeOperand("row", "scalar", 1),
                RecipeOperand("col", "scalar", 0),
            )),
            RecipeAction("travel", 1, (
                RecipeOperand("map_node", "row", 1),
                RecipeOperand("row", "scalar", 1),
                RecipeOperand("col", "scalar", 1),
            )),
        ),
        sections=(("map_nodes", 2),),
    )
    p_c = model.prepare_decision(d_combat, character="Ironclad")
    p_m = model.prepare_decision(d_map, character="Ironclad")
    step_c0 = _self_step(d_combat, 0, prepared=p_c)
    step_c1 = _self_step(d_combat, 1, prepared=p_c)
    step_m0 = _self_step(d_map, 0, prepared=p_m)
    step_m1 = _self_step(d_map, 1, prepared=p_m)
    private = CriticInputs("rev", None, None, None, None, None)

    with torch.no_grad():
        ep0_steps = (step_c0, step_m0)
        ep1_steps = (step_c1, step_m1)
        lps = model.training_batch_losses((
            (ep0_steps, (0, 1), (True, True)),
            (ep1_steps, (0, 1), (True, True)),
        )).log_probs.cpu().tolist()

    credit = (CriticCreditStep(True, 1), CriticCreditStep(False, 1))
    group = (
        Rollout(
            ep0_steps, 1.0, tuple(lps[:2]),
            critic_inputs=(private, private), critic_credit=credit,
            step_rewards=np.array([0.02, 4.02], dtype=np.float32), final_floors=2,
            character="Ironclad", ascension=10,
        ),
        Rollout(
            ep1_steps, 0.0, tuple(lps[2:]),
            critic_inputs=(private, private), critic_credit=credit,
            step_rewards=np.array([0.02, 0.02], dtype=np.float32), final_floors=2,
            character="Ironclad", ascension=10,
        ),
    )

    actor_char = model.scene.blocks[0].character_experts
    assert actor_char is not None
    absent_char_idx = actor_char.name_to_index["Silent"]
    absent_char_before = actor_char.w_in[absent_char_idx].detach().clone()

    metrics = train_rloo(
        model, opt, (group,),
        options=RLOOOptions(update_minibatches=1),
        training_memory_budget_bytes=_LARGE_BUDGET,
        debug_validation=True,
    )
    assert metrics.did_update
    assert metrics.critic_value_loss is not None and metrics.critic_value_loss > 0.0
    torch.testing.assert_close(actor_char.w_in[absent_char_idx], absent_char_before)
    assert opt.expert_steps[("actor", "character_experts", "Ironclad")] == 1
    assert opt.expert_steps[("actor", "character_experts", "Silent")] == 0

    saved_opt = _training_optimizer_state(model, opt)
    assert not any(k.startswith("scene_encoder_ema.") for k in saved_opt)
    restored_opt = _optimizer(model, OptimizerConfig(learning_rate=0.005).to_json(), saved_opt, expected_updates=1)
    assert restored_opt.expert_steps == opt.expert_steps


def test_critic_warmup_skips_actor_autograd_while_keeping_entropy_metrics() -> None:
    model = _tiny_model(seed=29)
    optimizer = _tiny_optimizer(model, lr=0.05)
    group = _make_group(model, (1.0, 0.0))
    actor_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not name.startswith("critic.")
    }
    critic_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if name.startswith("critic.")
    }
    observed_flags: list[tuple[bool, bool]] = []
    real_losses = model.training_batch_losses

    def spy_losses(*args, **kwargs):
        result = real_losses(*args, **kwargs)
        assert result.critic_output is not None
        observed_flags.append((result.log_probs.requires_grad, result.critic_output.value_logits.requires_grad))
        return result

    with patch.object(model, "training_batch_losses", side_effect=spy_losses):
        metrics = train_rloo(
            model, optimizer, (group,),
            options=RLOOOptions(policy_update_enabled=False, update_minibatches=1),
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        )
    assert observed_flags and all(flag == (False, True) for flag in observed_flags)
    assert metrics.did_update and metrics.optimizer_steps_performed == 1
    assert metrics.actor_steps_performed == 0
    assert metrics.combat_entropy is not None and metrics.between_combat_entropy is not None
    assert metrics.critic_value_loss is not None
    for name, before in actor_before.items():
        assert torch.equal(model.get_parameter(name), before)
    assert any(not torch.equal(model.get_parameter(name), before) for name, before in critic_before.items())


def test_critic_warmup_does_not_poison_joint_memory_calibrator() -> None:
    model = _tiny_model(seed=31)
    optimizer = _tiny_optimizer(model, lr=0.05)
    group = _make_group(model, (1.0, 0.0))
    plan_grad_bytes = 4 * sum(p.numel() for p in model.parameters() if p.requires_grad)
    calibrator = model.training_memory(0, plan_grad_bytes).make_calibrator()
    calibrator.model._min_signal_bytes = 1
    observed_update_flags: list[bool] = []
    real_observe = calibrator.observe

    def spy_observe(*args, **kwargs):
        observed_update_flags.append(bool(kwargs.get("update_weights", True)))
        return real_observe(*args, **kwargs)

    with (
        patch.object(calibrator, "observe", side_effect=spy_observe),
        patch.object(rloo, "_track_calibrator_memory", return_value=True),
        patch.object(rloo, "memory_device_total", return_value=1 << 36),
        patch.object(rloo, "sample_memory_peak", return_value=1 << 20),
        patch.object(rloo, "memory_active", return_value=0),
        patch.object(rloo, "memory_alloc_retries", return_value=0),
    ):
        train_rloo(
            model, optimizer, (group,),
            options=RLOOOptions(policy_update_enabled=False, update_minibatches=1),
            training_memory_budget_bytes=_LARGE_BUDGET,
            calibrator=calibrator,
        )
    assert observed_update_flags and all(flag is False for flag in observed_update_flags)
    assert calibrator.model.observations == 0

    observed_update_flags.clear()
    with (
        patch.object(calibrator, "observe", side_effect=spy_observe),
        patch.object(rloo, "_track_calibrator_memory", return_value=True),
        patch.object(rloo, "memory_device_total", return_value=1 << 36),
        patch.object(rloo, "sample_memory_peak", return_value=1 << 20),
        patch.object(rloo, "memory_active", return_value=0),
        patch.object(rloo, "memory_alloc_retries", return_value=0),
    ):
        train_rloo(
            model, optimizer, (group,),
            options=RLOOOptions(policy_update_enabled=True, update_minibatches=1),
            training_memory_budget_bytes=_LARGE_BUDGET,
            calibrator=calibrator,
        )
    assert observed_update_flags and all(flag is True for flag in observed_update_flags)
    assert calibrator.model.observations > 0


def test_named_policy_and_critic_stat_helpers() -> None:
    from autospire.training.rloo_credit import (
        CRITIC_DOMAIN_WIDTH,
        CRITIC_STAT_WIDTH,
        CriticStat,
        extract_critic_value_loss_sum,
    )
    from autospire.training.rloo_update import (
        POLICY_CORE_WIDTH,
        POLICY_REPORT_WIDTH,
        PolicyStat,
        extract_clip_fraction,
        extract_update_kl,
        zero_rejected_policy_stats,
    )

    assert len(PolicyStat) == POLICY_CORE_WIDTH
    assert len(CriticStat) == CRITIC_DOMAIN_WIDTH

    row = [0.0] * POLICY_REPORT_WIDTH
    row[PolicyStat.TOTAL_LOSS] = 1.25
    row[PolicyStat.POLICY_LOSS] = 0.75
    row[PolicyStat.COMBAT_ENTROPY_SUM] = 3.0
    row[PolicyStat.UPDATE_KL_SUM] = 0.08
    row[PolicyStat.CLIPPED_COUNT] = 1.0
    row[PolicyStat.PPO_CHOICE_COUNT] = 4.0
    row[PolicyStat.LAG_KL_SUM] = 0.02
    row[PolicyStat.TAIL_LOSS_SUM] = 0.01
    row[PolicyStat.LAG_CHOICE_COUNT] = 4.0
    row[PolicyStat.FORK_STEPS] = 2.0

    assert extract_update_kl(row) == pytest.approx(0.02)
    assert extract_clip_fraction(row) == pytest.approx(0.25)

    zero_rejected_policy_stats(row)
    assert row[PolicyStat.POLICY_LOSS] == 0.0
    assert row[PolicyStat.COMBAT_ENTROPY_SUM] == 3.0
    assert row[PolicyStat.FORK_STEPS] == 0.0
    assert extract_update_kl(row) is None
    assert extract_clip_fraction(row) is None

    critic_row = [0.0] * CRITIC_STAT_WIDTH
    critic_row[CriticStat.HL_LOSS] = 1.5
    critic_row[CRITIC_DOMAIN_WIDTH + CriticStat.HL_LOSS] = 2.25
    assert extract_critic_value_loss_sum(critic_row) == pytest.approx(3.75)


def test_fork_step_standardization_preserves_zero_gradient_in_batch_report() -> None:
    from autospire.training import rloo_update
    from autospire.training.rloo_math import (
        TrainingBatchLosses,
        build_policy_and_fork_advantages,
        compute_policy_scales,
    )
    from autospire.training.rloo_plan import Block

    model = _tiny_model()
    options = RLOOOptions(
        combat_entropy_weight=0.0,
        between_combat_entropy_weight=0.0,
        tail_barrier_weight=0.0,
    )
    group = _make_group(model, (1.0, 0.0), in_combat=(False, False), character="Ironclad")
    episodes, _, _ = rloo._prepare((group,), options, debug_validation=False)
    blocks = tuple(Block(episode, (0, 1)) for episode in episodes)

    # Episode 0 step 0 is a tied fork step (A_fork = [0.0, 0.0]); all other strategic steps have +3.0 / +5.0.
    step_advs, fork_advs = build_policy_and_fork_advantages(
        episodes,
        {0: (99.0, 3.0), 1: (3.0, 5.0)},
        std_floor=0.1,
        fork_steps_by_episode={0: {0: (0.0, 0.0)}},
    )
    np.testing.assert_array_equal(fork_advs[0][0], np.zeros(2, dtype=np.float32))
    assert float(step_advs[0][0]) == 0.0

    prepared = rloo_update._build_policy_report_host(
        blocks,
        advantages_by_episode=step_advs,
        policy_scales=compute_policy_scales(episodes, options),
        include_behavior=True,
    )
    old = torch.tensor([p for episode in episodes for p in episode.behavior_logs])
    current = old.clone().requires_grad_()
    entropies = torch.zeros_like(old)
    losses = TrainingBatchLosses(current, entropies, choice_counts=torch.tensor([2, 2, 2, 2]))
    loss, _, _ = rloo_update._batch_report(
        losses,
        options,
        reports=rloo_update._Reports(),
        debug_validation=True,
        audit_behavior=False,
        off_policy=True,
        prepared=prepared,
        uploaded=None,
    )
    loss.backward()
    assert current.grad is not None
    # Tied fork step at index 0 receives exact zero policy gradient despite nonzero domain mean!
    assert float(current.grad[0].item()) == 0.0
    assert float(current.grad[1].item()) != 0.0


def test_train_rloo_fork_steps_stat_isolation_proximal_reuse_and_validation() -> None:
    from dataclasses import replace as dc_replace

    from autospire.training.ytree_rloo import ForkStepSpec, compute_kway_rb_rloo_advantages

    # 1a. Exact stat & Critic count isolation on identical weights (1 minibatch, real optimizer step).
    m_plain = _tiny_model(seed=91)
    m_fork = _tiny_model(seed=91)
    m_fork.load_state_dict(m_plain.state_dict())
    opt_plain = _tiny_optimizer(m_plain, lr=0.005)
    opt_fork = _tiny_optimizer(m_fork, lr=0.005)

    base_group0 = _make_group(m_plain, (1.0,), actions=((0, 1),), in_combat=(False, True), character="Ironclad")
    base_group1 = _make_group(m_plain, (0.0,), actions=((1, 0),), in_combat=(False, True), character="Ironclad")

    with torch.no_grad():
        lp0 = m_plain.training_batch_losses(
            ((base_group0[0].steps, (0,), (True,)),),
        ).all_log_probs
        assert lp0 is not None
        beh0 = lp0[0].cpu().numpy().astype(np.float64)
        lp1 = m_plain.training_batch_losses(
            ((base_group1[0].steps, (0,), (True,)),),
        ).all_log_probs
        assert lp1 is not None
        beh1 = lp1[0].cpu().numpy().astype(np.float64)

    adv0 = compute_kway_rb_rloo_advantages(np.exp(beh0), (4.0, 0.5))
    adv1 = compute_kway_rb_rloo_advantages(np.exp(beh1), (0.5, 4.0))
    spec0 = ForkStepSpec(
        step_index=0, ordinals=(0, 1),
        base_logps=(float(beh0[0]), float(beh0[1])),
        advantages=(float(adv0[0]), float(adv0[1])),
        returns=(4.0, 0.5),
    )
    spec1 = ForkStepSpec(
        step_index=0, ordinals=(1, 0),
        base_logps=(float(beh1[1]), float(beh1[0])),
        advantages=(float(adv1[1]), float(adv1[0])),
        returns=(0.5, 4.0),
    )
    fork_groups = (
        (dc_replace(base_group0[0], fork_steps=(spec0,)),),
        (dc_replace(base_group1[0], fork_steps=(spec1,)),),
    )
    plain_groups = (base_group0, base_group1)

    opts_single = RLOOOptions(
        update_minibatches=1,
        ppo_epochs=1,
        combat_entropy_weight=0.01,
        between_combat_entropy_weight=0.02,
        tail_barrier_weight=0.05,
        target_kl=None,
    )
    met_plain_1 = train_rloo(
        m_plain, opt_plain, plain_groups, options=opts_single,
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        off_policy=True, shuffle_seed=19,
    )
    met_fork_1 = train_rloo(
        m_fork, opt_fork, fork_groups, options=opts_single,
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        off_policy=True, shuffle_seed=19,
    )
    assert met_plain_1.fork_steps == 0
    assert met_fork_1.fork_steps == 2
    assert met_fork_1.to_json()["fork_steps"] == 2
    assert met_fork_1.policy_decision_count == met_plain_1.policy_decision_count
    assert met_fork_1.critic_decisions == met_plain_1.critic_decisions == 4
    assert met_fork_1.critic_combat_decisions == met_plain_1.critic_combat_decisions == 2
    assert met_fork_1.critic_between_combat_decisions == met_plain_1.critic_between_combat_decisions == 2
    assert met_fork_1.combat_entropy == pytest.approx(met_plain_1.combat_entropy, abs=1e-7)
    assert met_fork_1.between_combat_entropy == pytest.approx(met_plain_1.between_combat_entropy, abs=1e-7)
    assert met_fork_1.tail_barrier_loss == pytest.approx(met_plain_1.tail_barrier_loss, abs=1e-7)
    assert met_fork_1.lag_kl == pytest.approx(met_plain_1.lag_kl, abs=1e-7)
    assert met_fork_1.critic_value_loss == pytest.approx(met_plain_1.critic_value_loss, abs=1e-7)
    assert met_fork_1.critic_brier_score == pytest.approx(met_plain_1.critic_brier_score, abs=1e-7)

    # 1b. Multi-minibatch off-policy run reuses proximal_batch.all_logps with ZERO extra proximal forwards.
    m_mb_plain = _tiny_model(seed=91)
    m_mb_fork = _tiny_model(seed=91)
    m_mb_fork.load_state_dict(m_mb_plain.state_dict())
    opts_mb = RLOOOptions(
        update_minibatches=2,
        ppo_epochs=1,
        combat_entropy_weight=0.01,
        between_combat_entropy_weight=0.02,
        tail_barrier_weight=0.05,
        target_kl=None,
    )
    snap_plain = m_mb_plain.make_public_snapshot()
    snap_fork = m_mb_fork.make_public_snapshot()
    prox_calls_plain = 0
    prox_calls_fork = 0
    orig_plain_prox = snap_plain.proximal_batch_log_probs
    orig_fork_prox = snap_fork.proximal_batch_log_probs

    def count_plain(*args, **kwargs):
        nonlocal prox_calls_plain
        prox_calls_plain += 1
        return orig_plain_prox(*args, **kwargs)

    def count_fork(*args, **kwargs):
        nonlocal prox_calls_fork
        prox_calls_fork += 1
        return orig_fork_prox(*args, **kwargs)

    with (
        patch.object(snap_plain, "proximal_batch_log_probs", side_effect=count_plain),
        patch.object(snap_fork, "proximal_batch_log_probs", side_effect=count_fork),
    ):
        met_plain_mb = train_rloo(
            m_mb_plain, _tiny_optimizer(m_mb_plain, lr=0.005), plain_groups, options=opts_mb,
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
            off_policy=True, shuffle_seed=19, proximal_snapshot=snap_plain,
        )
        met_fork_mb = train_rloo(
            m_mb_fork, _tiny_optimizer(m_mb_fork, lr=0.005), fork_groups, options=opts_mb,
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
            off_policy=True, shuffle_seed=19, proximal_snapshot=snap_fork,
        )

    assert prox_calls_plain == 1
    assert prox_calls_fork == 1
    assert met_fork_mb.fork_steps == 2
    assert met_fork_mb.critic_decisions == met_plain_mb.critic_decisions == 4
    assert met_fork_mb.policy_decision_count == met_plain_mb.policy_decision_count
    assert met_fork_mb.update_kl is not None and met_fork_mb.update_kl > 0.0

    # 2. Non-fork train_rloo runs remain bitwise identical to each other with zero fork overhead.
    m_a = _tiny_model(seed=91)
    m_b = _tiny_model(seed=91)
    m_b.load_state_dict(m_a.state_dict())
    met_a = train_rloo(
        m_a, _tiny_optimizer(m_a, lr=0.01), plain_groups, options=opts_mb,
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        off_policy=True, shuffle_seed=19,
    )
    met_b = train_rloo(
        m_b, _tiny_optimizer(m_b, lr=0.01), plain_groups, options=opts_mb,
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        off_policy=True, shuffle_seed=19,
    )
    assert met_a.policy_loss == met_b.policy_loss
    assert met_a.fork_steps == 0
    for (name, pa), (_, pb) in zip(m_a.named_parameters(), m_b.named_parameters(), strict=True):
        assert torch.equal(pa, pb), name

    # 3. Rollout.fork_steps validation in prepare_episodes.
    oob_spec = ForkStepSpec(step_index=9, ordinals=(0, 1), base_logps=(-0.5, -0.5), advantages=(0.0, 0.0), returns=(0.0, 0.0))
    with pytest.raises(RLOOError, match="out of range"):
        rloo._prepare(((dc_replace(base_group0[0], fork_steps=(oob_spec,)),),), opts_mb, debug_validation=False)

    with pytest.raises(RLOOError, match="Duplicate fork step"):
        rloo._prepare(((dc_replace(base_group0[0], fork_steps=(spec0, spec0)),),), opts_mb, debug_validation=False)

    forced_frame = _decode(_rows(1, 2), RecipeRoutes((RecipeAction("end_turn", 0, ()),)))
    forced_step = _self_step(forced_frame, 0, prepared=m_plain.prepare_decision(forced_frame))
    assert not forced_step.has_choice
    forced_rollout = dc_replace(
        base_group0[0],
        steps=(forced_step, base_group0[0].steps[1]),
        fork_steps=(spec0,),
    )
    with pytest.raises(RLOOError, match="choice step"):
        rloo._prepare(((forced_rollout,),), opts_mb, debug_validation=False)

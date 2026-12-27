from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from test_recipe_critic import _decode, _moves, _rooms, _rows, _self_step
from test_visible_round import _model, _step

from autospire.config import CharacterExpertsConfig, CriticConfig, OptimizerConfig
from autospire.critic_inputs import CriticInputs
from autospire.recipes import RecipeAction, RecipeRoutes
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.torch_model.recipe_policy import RecipePolicy, RecipeStep
from autospire.torch_model.visible_round import VisibleRound
from autospire.training import rloo, rloo_credit
from autospire.training._support import memory_active
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.optimizing import make_optimizer
from kernels.torch_device import default_device


def test_joint_backward_scales_only_critic_contribution_to_the_trunk() -> None:
    from autospire.representation.scene_schema import OPERATIONS, ROLES

    torch.manual_seed(174)
    model = RecipePolicy(
        16, 32, operations=OPERATIONS, roles=ROLES, schedule="AB | C", heads=2,
        critic=CriticConfig(layers=3, act_boss_heads=4),
    ).to(default_device())
    frame = _decode(_rows(1, 2), RecipeRoutes((
        RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()),
    )))
    private = CriticInputs(frame.revision, None, None, None, None, None)
    credit = (CriticCreditStep(0.0, False, 0), CriticCreditStep(0.1, True, 1), CriticCreditStep(0.2, True, 1))
    group = tuple(
        rloo.Rollout(
            tuple(_self_step(frame, i, pairs=((0, 0),)) for i in actions),
            reward, (-0.7,) * 3, critic_inputs=(private,) * 3, critic_credit=credit,
        ) for reward, actions in ((0.9, (0, 1, 1)), (0.4, (0, 0, 1)))
    )

    teacher = {name: weight.clone() for name, weight in model.scene_ema_parameters().items()}

    def run(scale: float):
        model.load_scene_ema_parameters(teacher)
        # Zero learning rate keeps the same weights across trials. Capture all gradients before step.
        optimizer = make_optimizer(model, OptimizerConfig(learning_rate=1e-12, weight_decay=0.0))
        gradients = {}

        def record() -> None:
            gradients.update({name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None})

        with (
            patch.object(optimizer, "step", side_effect=record),
            patch.object(model, "_critic_from_prepared", wraps=model._critic_from_prepared) as forward,
            patch.object(model, "_scene_forward_packed", wraps=model._scene_forward_packed) as trunk,
        ):
            metrics = rloo.train_rloo(
                model, optimizer, (group,), training_memory_budget_bytes=memory_active() + (512 << 20),
                options=rloo.RLOOOptions(critic_trunk_grad_scale=scale),
            )
        # No Actor rows were supplied here. The first pass computes frozen
        # values offline. Only one grad-enabled trunk graph should be built.
        assert [call.args[0].packed_visible.requires_grad for call in forward.call_args_list] == [False, True]
        assert [call.args[0].tokens.requires_grad for call in trunk.call_args_list] == [False, True]
        assert metrics.critic_device_batch_count == metrics.device_batch_count == 1
        assert metrics.critic_decisions == metrics.difference_decision_count == 6
        return metrics, gradients

    zero, baseline = run(0)
    half, gradients = run(0.5)
    full, reference = run(1)
    assert zero.loss == half.loss == full.loss
    assert half.difference_grad_effective_ratio == pytest.approx(full.difference_grad_effective_ratio)
    assert half.difference_grad_effective_ratio <= 0.200001
    assert gradients["critic.readout.weight"].count_nonzero()
    assert not torch.equal(baseline["scene_summary"], reference["scene_summary"])
    for name, grad in gradients.items():
        if name.startswith("critic."):
            torch.testing.assert_close(grad, reference[name])
        torch.testing.assert_close(grad, (reference[name] + baseline[name]) / 2, rtol=1e-4, atol=1e-6)


def test_adaptive_mixed_character_actor_groups_merge_and_split_by_budget() -> None:
    torch.manual_seed(498)
    model = RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, schedule="AB | C", heads=2,
        critic=CriticConfig(layers=1, act_boss_heads=4),
        character_experts=CharacterExpertsConfig("B", 8, 8, ("Ironclad", "Silent")),
    )
    frame = _decode(_rows(1, 2), RecipeRoutes((
        RecipeAction("end", 0, ()), RecipeAction("leave", 1, ()),
    )))
    private = CriticInputs(frame.revision, None, None, None, None, None)
    groups = []
    for index, (length, character) in enumerate(((4, "Silent"), (2, "Ironclad"), (4, "Ironclad"), (2, "Silent"))):
        step = _self_step(frame, index % 2, pairs=((0, 0),), character=character)
        groups.append((rloo.Rollout(
            (step,) * length, 0.1 * (index + 1), (-0.7,) * length, critic_inputs=(private,) * length,
            critic_credit=(CriticCreditStep(0, True, 1),) * length,
        ),))

    groups = [tuple(g[0] for g in groups[:2]), tuple(g[0] for g in groups[2:])]
    base_memory = model.training_memory(0, 4 * sum(p.numel() for p in model.parameters()))
    options = rloo.RLOOOptions(advantage_norm_floor=0.02)

    def run(budget: int, *, memory=base_memory):
        optimizer = make_optimizer(model, OptimizerConfig(learning_rate=1e-12, weight_decay=0.0))
        gradients = {}

        def record() -> None:
            gradients.update({name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None})

        with (
            patch.object(optimizer, "step", side_effect=record),
            patch.object(model, "training_memory", return_value=memory),
            patch.object(model, "prepare_training_batch", wraps=model.prepare_training_batch) as actors,
        ):
            result = rloo.train_rloo(model, optimizer, groups, options=options, training_memory_budget_bytes=budget)
        assert result.difference_decision_count == result.critic_decisions == 12
        assert actors.call_count == result.device_batch_count
        return result, gradients, actors.call_args_list

    # Generous budget: different characters with the same private flag merge into a single device batch.
    merged, expected, merged_calls = run(64 << 20)
    assert merged.device_batch_count == 1
    assert {steps[0].character for steps, *_ in merged_calls[0].args[0]} == {"Ironclad", "Silent"}

    # Tight budget: still splits safely across multiple device batches with identical loss & gradients.
    tight_memory = replace(base_memory, scene_hidden=65536)
    split, actual, _ = run(24 << 20, memory=tight_memory)
    assert split.device_batch_count > 1
    assert split.loss == pytest.approx(merged.loss, abs=1e-6)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=5e-4)


def test_frozen_prefetch_only_plans_visible_rows_and_binds_them_on_learner() -> None:
    model = _model()
    steps = (_step(model, combat=False), _step(model, combat=True))
    private = (CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,))),) * 2
    visible = VisibleRound(model.device, model.entities.width, 16)
    visible.begin()
    with torch.no_grad():
        for step in reversed(steps):
            assert step.prepared is not None
            decision, = model.decisions((step.prepared,))
            visible.append_context((step.prepared,), decision._packed_context, [(decision._out_start, decision._out_stop)])
    visible.seal()
    visible.wait()
    groups = ((rloo.Rollout(
        steps, 0.7, (0., 0.), private, (CriticCreditStep(0., False), CriticCreditStep(0.1, True, 1)),
    ),) * 2,)
    options = rloo.RLOOOptions()
    episodes, *_ = rloo._prepare(groups, (), options, debug_validation=False)
    plan = rloo._plan_recipe_update(
        model, episodes, memory=model.training_memory(0, 0), budget_bytes=128 << 20, optimizer_peak_bytes=0,
    )
    frozen, = plan.critic_batches
    with ThreadPoolExecutor(max_workers=1) as worker, patch.object(visible, "gather", side_effect=AssertionError):
        requests, inputs, packed = worker.submit(rloo_credit._prefetch_critic, model, visible, frozen).result()
    assert packed is not None and visible.reused_rows == 0
    assert requests == tuple(block.request for block in frozen)
    assert inputs == private * 2
    expected = model.training_critic_values(
        requests, critic_inputs=private * 2, visible_round=visible,
    )
    with patch.object(model, "_pack_visible_critic", side_effect=AssertionError("Repacked a prefetched batch")):
        actual = model.training_critic_values(
            requests, critic_inputs=private * 2, visible_round=visible, prepared=packed,
        )
    assert visible.reused_rows == 4 * visible.used
    assert not actual.requires_grad
    torch.testing.assert_close(actual, expected)


def test_same_learner_refreshes_frozen_behavior_across_updates() -> None:
    torch.manual_seed(497)
    model = RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, heads=2, critic=CriticConfig(layers=1, act_boss_heads=4),
    )
    optimizer = make_optimizer(model, OptimizerConfig(learning_rate=0.0005))
    frame = _decode(_rows(1, 2), RecipeRoutes((
        RecipeAction("end", 0, ()), RecipeAction("leave", 1, ()),
    )))
    prepared = model.prepare_decision(frame)
    private = CriticInputs(frame.revision, None, None, None, None, None)
    steps = tuple(_self_step(frame, i, pairs=((0, 0),), prepared=prepared) for i in (0, 1))

    @torch.no_grad()
    def sample(action: int, score: float) -> rloo.Rollout[RecipeStep]:
        decision, = model.decisions((prepared,))
        logp = decision.root_log_probs[action].item()
        return rloo.Rollout(
            (steps[action],), score, (logp,), critic_inputs=(private,), critic_credit=(CriticCreditStep(0.0, True, 1),),
        )

    for index in range(1, 5):
        groups = ((sample(0, 0.8), sample(1, 0.1)),)
        result = rloo.train_rloo(
            model, optimizer, groups, options=rloo.RLOOOptions(), debug_validation=True,
            training_memory_budget_bytes=memory_active() + (128 << 20),
        )
        assert result.did_update and result.group_count == 1
        assert result.max_behavior_log_probability_error == pytest.approx(0.0, abs=1e-5)
        assert result.policy_objective_decision_count == result.critic_decisions == 2
        assert optimizer.step_count == index


def test_training_batch_keeps_actor_and_critic_rows_and_gradients_in_order() -> None:
    torch.manual_seed(184)
    model = RecipePolicy(
        16, 16, operations=OPERATIONS, roles=ROLES, schedule="AB | C", heads=2, critic=CriticConfig(layers=3),
    )
    frames = [
        _decode(_rows(*range(length)), RecipeRoutes((
            RecipeAction("end", 0, ()), RecipeAction("leave", 1, ()),
        )))
        for length in (3, 1, 4, 2, 5, 3)
    ]
    steps = tuple(
        _self_step(frame, i % 2, pairs=((0, 0),))
        for i, frame in enumerate(frames)
    )
    inputs = tuple(CriticInputs(frame.revision, None, None, None, None, None) for frame in frames)
    weights = torch.arange(1.0, 7.0)

    def run_batched():
        actor = model.training_batch_losses(
            ((steps, tuple(range(6)), (True,) * 6, False),), critic_inputs=inputs,
        )
        logits = actor.critic_logits
        assert logits is not None
        loss = (actor.log_probs + logits[:, 0]) @ weights
        grads = torch.autograd.grad(loss, (model.scene_summary, model.critic.query, model.critic.readout.weight))
        return logits, actor.log_probs, actor.entropies, grads

    def run_single_items():
        logits_parts, lp_parts, ent_parts = [], [], []
        grad_sums = [
            torch.zeros_like(p)
            for p in (model.scene_summary, model.critic.query, model.critic.readout.weight)
        ]
        for i in range(6):
            actor = model.training_batch_losses(((steps, (i,), (True,), False),), critic_inputs=(inputs[i],))
            logits = actor.critic_logits
            assert logits is not None
            logits_parts.append(logits)
            lp_parts.append(actor.log_probs)
            ent_parts.append(actor.entropies)
            loss = (actor.log_probs + logits[:, 0]) * weights[i]
            grads = torch.autograd.grad(
                loss.sum(), (model.scene_summary, model.critic.query, model.critic.readout.weight),
            )
            for acc, grad in zip(grad_sums, grads, strict=True):
                acc.add_(grad)
        return (
            torch.cat(logits_parts, dim=0),
            torch.cat(lp_parts, dim=0),
            torch.cat(ent_parts, dim=0),
            tuple(grad_sums),
        )

    actual = run_batched()
    expected = run_single_items()
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=5e-4)

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from test_recipe_critic import _decode, _moves, _rooms, _rows
from test_visible_round import _model, _step

from autospire import public_decision_pb as wire
from autospire.config import CharacterExpertsConfig, CriticConfig
from autospire.critic_inputs import CriticInputs
from autospire.torch_model.recipe_policy import RecipePolicy, RecipeStep, RecipeTargets
from autospire.torch_model.visible_round import VisibleRound
from autospire.training import rloo
from autospire.training._support import memory_active
from autospire.training.critic_credit import CriticCreditStep
from kernels.torch_device import default_device


def test_joint_backward_scales_only_critic_contribution_to_the_trunk() -> None:
    torch.manual_seed(174)
    model = RecipePolicy(
        16, 32, operations=("end", "leave"), roles=(), schedule="AB | C", heads=2, critic=CriticConfig(layers=3),
    ).to(default_device())
    frame = _decode(_rows(1, 2), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="end"), wire.RecipeActionRoute(operation="leave", command_ordinal=1),
    ]))
    private = CriticInputs(frame.revision, None, None, None, None, None)
    credit = (CriticCreditStep(0.0, False, 0), CriticCreditStep(0.1, True, 1), CriticCreditStep(0.2, True, 1))
    group = tuple(
        rloo.Rollout(
            tuple(RecipeStep(frame, i, RecipeTargets((0,), frame.entities, (0,)), after=frame) for i in actions),
            reward, (-0.7,) * 3, critic_inputs=(private,) * 3, critic_credit=credit,
        ) for reward, actions in ((0.9, (0, 1, 1)), (0.4, (0, 0, 1)))
    )

    teacher = {name: weight.clone() for name, weight in model.scene_ema_parameters().items()}

    def run(scale: float):
        model.load_scene_ema_parameters(teacher)
        # Zero learning rate keeps the same weights across trials. Capture all gradients before SGD.
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        gradients = {}

        def record(*args):
            gradients.update({name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None})

        optimizer.register_step_pre_hook(record)
        with (
            patch.object(model, "_critic_from_prepared", wraps=model._critic_from_prepared) as forward,
            patch.object(model, "_scene_forward_packed", wraps=model._scene_forward_packed) as trunk,
        ):
            metrics = rloo.train_rloo(
                model, optimizer, (group,), training_memory_budget_bytes=memory_active() + (512 << 20),
                options=rloo.RLOOOptions(
                    critic_value_weight=0.5, critic_trunk_grad_scale=scale, difference_weight=1,
                ),
            )
        # No Actor rows were supplied here. The first pass computes frozen
        # values offline. Only one grad-enabled trunk graph should be built.
        assert [call.args[0].packed_visible.requires_grad for call in forward.call_args_list] == [False, True]
        assert [call.args[0].tokens.requires_grad for call in trunk.call_args_list] == [False, True]
        assert metrics.critic_device_batch_count == metrics.device_batch_count == 1
        assert metrics.critic_decisions == metrics.difference_decision_count == 6
        assert metrics.history_adjoint_cohort_count == 1
        return metrics, gradients

    zero, baseline = run(0)
    half, gradients = run(0.5)
    full, reference = run(1)
    assert zero.loss == half.loss == full.loss
    assert zero.critic_trunk_grad_ratio == 0
    assert half.critic_trunk_grad_cos == pytest.approx(full.critic_trunk_grad_cos)
    assert full.critic_trunk_grad_ratio > 0
    assert half.critic_trunk_grad_ratio == pytest.approx(full.critic_trunk_grad_ratio / 2)
    assert half.difference_grad_effective_ratio == pytest.approx(full.difference_grad_effective_ratio)
    assert half.difference_grad_effective_ratio <= 0.200001
    assert gradients["critic.readout.weight"].count_nonzero()
    assert any(g.count_nonzero() for name, g in gradients.items() if name.startswith("history."))
    assert not torch.equal(baseline["scene_summary"], reference["scene_summary"])
    for name, grad in gradients.items():
        if name.startswith("critic."):
            torch.testing.assert_close(grad, reference[name])
        torch.testing.assert_close(grad, (reference[name] + baseline[name]) / 2, rtol=1e-4, atol=1e-6)


def test_joint_update_packs_prefetched_actor_batches_by_expert_across_history_cohorts() -> None:
    torch.manual_seed(498)
    model = RecipePolicy(
        8, 16, operations=("end", "leave"), roles=(), schedule="AB | C", heads=2, history_slots=2,
        critic=CriticConfig(layers=1), character_experts=CharacterExpertsConfig("B", 8, 8, ("Ironclad", "Silent")),
    )
    frame = _decode(_rows(1, 2), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="end"), wire.RecipeActionRoute(operation="leave", command_ordinal=1),
    ]))
    private = CriticInputs(frame.revision, None, None, None, None, None)
    groups = []
    for index, (length, character) in enumerate(((4, "Silent"), (2, "Ironclad"), (4, "Ironclad"), (2, "Silent"))):
        step = RecipeStep(frame, index % 2, RecipeTargets((0,), frame.entities, (0,)), after=frame, character=character)
        groups.append((rloo.Rollout(
            (step,) * length, 0.1 * (index + 1), (-0.7,) * length, critic_inputs=(private,) * length,
            critic_credit=(CriticCreditStep(0, True, 1),) * length,
        ),))

    # Make history activations dominate the planner so small cohorts still
    # fit in one joint batch per character.
    groups = [tuple(g[0] for g in groups[:2]), tuple(g[0] for g in groups[2:])]
    memory = replace(model.training_memory(0, 4 * sum(p.numel() for p in model.parameters())), history_width=8192)
    options = rloo.RLOOOptions(critic_value_weight=0.5, advantage_norm_floor=0.02, difference_weight=1)

    def run(budget: int):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        gradients = {}

        def record(*args):
            gradients.update({name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None})

        optimizer.register_step_pre_hook(record)
        with (
            patch.object(model, "training_memory", return_value=memory),
            patch.object(model, "prepare_history_batch", wraps=model.prepare_history_batch) as histories,
            patch.object(model, "prepare_training_batch", wraps=model.prepare_training_batch) as actors,
            patch.object(model, "_critic_from_prepared", wraps=model._critic_from_prepared) as critic,
        ):
            result = rloo.train_rloo(model, optimizer, groups, options=options, training_memory_budget_bytes=budget)
        assert histories.call_count == result.history_adjoint_cohort_count
        assert critic.call_count == histories.call_count + result.critic_device_batch_count
        assert result.critic_device_batch_count == 2
        assert result.difference_decision_count == result.critic_decisions == 12
        assert result.difference_grad_effective_ratio is not None
        assert actors.call_count == result.device_batch_count == 2
        for call in actors.call_args_list:
            requests = call.args[0]
            assert len({steps[0].character for steps, *_ in requests}) == 1
            assert sorted(len(positions) for _, positions, *_ in requests) == [2, 4]
        return result, gradients

    reference, expected = run(64 << 20)
    result, actual = run(8 << 20)
    assert reference.history_adjoint_cohort_count == 1
    assert result.history_adjoint_cohort_count > 1
    assert result.loss == pytest.approx(reference.loss, abs=1e-6)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_frozen_prefetch_only_plans_visible_rows_and_binds_them_on_learner() -> None:
    model = _model()
    steps = (_step(model, combat=False), _step(model, combat=True))
    private = (CriticInputs("decision", None, None, None, _moves((0,), (1,)), _rooms((0,), (1,))),) * 2
    visible = VisibleRound(model.device, model.entities.width, model.history.slots, 16)
    visible.begin()
    with torch.no_grad():
        for step in reversed(steps):
            assert step.prepared is not None
            decision, = model.decisions((step.prepared,), (None,))
            visible.append_context((step.prepared,), decision._packed_context, [(decision._out_start, decision._out_stop)])
    visible.seal()
    visible.wait()
    groups = ((rloo.Rollout(
        steps, 0.7, (0., 0.), private, (CriticCreditStep(0., False), CriticCreditStep(0.1, True, 1)),
    ),) * 2,)
    options = rloo.RLOOOptions(critic_value_weight=0.5)
    episodes, *_ = rloo._prepare(groups, (), options, debug_validation=False)
    plan = rloo._plan_recipe_update(
        model, episodes, memory=model.training_memory(0, 0), budget_bytes=128 << 20, optimizer_peak_bytes=0,
    )
    cohort, = plan.cohorts
    with ThreadPoolExecutor(max_workers=1) as worker, patch.object(visible, "gather", side_effect=AssertionError):
        history = worker.submit(model.prepare_history_batch, tuple(block.history_query for block in cohort.episodes)).result()
        frozen, = cohort.critic_batches
        requests, inputs, packed = worker.submit(rloo._prefetch_critic, model, visible, frozen).result()
    assert packed is not None and visible.reused_rows == 0
    assert requests == tuple(block.request for block in cohort.episodes)
    assert inputs == private * 2
    readouts = model.encode_prepared_history(history)
    expected = model.training_critic_values(
        requests, readout_rows=readouts, critic_inputs=private * 2, visible_round=visible,
    )
    with patch.object(model, "_pack_visible_critic", side_effect=AssertionError("Repacked a prefetched batch")):
        actual = model.training_critic_values(
            requests, readout_rows=readouts, critic_inputs=private * 2, visible_round=visible, prepared=packed,
        )
    assert visible.reused_rows == 4 * visible.used
    assert not actual.requires_grad
    torch.testing.assert_close(actual, expected)


def test_same_learner_refreshes_frozen_behavior_across_updates() -> None:
    torch.manual_seed(497)
    model = RecipePolicy(
        8, 16, operations=("end", "leave"), roles=(), heads=2, history_slots=2, critic=CriticConfig(layers=1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    frame = _decode(_rows(1, 2), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="end"), wire.RecipeActionRoute(operation="leave", command_ordinal=1),
    ]))
    prepared = model.prepare_decision(frame)
    private = CriticInputs(frame.revision, None, None, None, None, None)
    steps = tuple(RecipeStep(frame, i, RecipeTargets((0,), frame.entities, (0,)), prepared, after=frame) for i in (0, 1))

    @torch.no_grad()
    def sample(action: int, score: float) -> rloo.Rollout[RecipeStep]:
        decision, = model.decisions((prepared,), (None,))
        logp = model.action_logp_and_entropy(decision, action)[0].item()
        return rloo.Rollout(
            (steps[action],), score, (logp,), critic_inputs=(private,), critic_credit=(CriticCreditStep(0.0, True, 1),),
        )

    for index in range(1, 5):
        groups = ((sample(0, 0.8), sample(1, 0.1)),)
        result = rloo.train_rloo(
            model, optimizer, groups, options=rloo.RLOOOptions(critic_value_weight=0.5), debug_validation=True,
            training_memory_budget_bytes=memory_active() + (128 << 20),
        )
        assert result.did_update and result.group_count == 1
        assert result.max_behavior_log_probability_error == pytest.approx(0.0, abs=1e-5)
        assert result.policy_objective_decision_count == result.critic_decisions == 2
        assert int(optimizer.state[model.critic.readout.weight]["step"]) == index


def test_training_tiles_keep_actor_and_critic_rows_and_gradients_in_order() -> None:
    torch.manual_seed(184)
    model = RecipePolicy(
        16, 16, operations=("end", "leave"), roles=(), schedule="AB | C", heads=2, critic=CriticConfig(layers=3),
    )
    frames = [
        _decode(_rows(*range(length)), wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="end"), wire.RecipeActionRoute(operation="leave", command_ordinal=1),
        ]))
        for length in (3, 1, 4, 2, 5, 3)
    ]
    steps = tuple(
        RecipeStep(frame, i % 2, RecipeTargets((0,), frame.entities, (0,)), after=frame)
        for i, frame in enumerate(frames)
    )
    inputs = tuple(CriticInputs(frame.revision, None, None, None, None, None) for frame in frames)
    requests = ((steps, tuple(range(6)), (True,) * 6, False),)
    rows = torch.randn(6, model.history.slots, 16, requires_grad=True)

    def run():
        actor = model.training_batch_losses(requests, readout_rows=(rows,), critic_inputs=inputs)
        logits = actor.critic_logits
        assert logits is not None
        loss = (actor.log_probs + logits[:, 0]) @ torch.arange(1., 7.)
        grads = torch.autograd.grad(loss, (rows, model.scene_summary, model.critic.query, model.critic.readout.weight))
        return logits, actor.log_probs, actor.entropies, grads

    expected = run()

    def tiles(starts, **kwargs):
        return tuple(tuple(s - starts[a] for s in starts[a:b + 1]) for a, b in ((0, 2), (2, 3), (3, 6)))

    with (
        patch("autospire.torch_model.recipe_policy.training_scene_spans", tiles),
        patch("autospire.torch_model.critic.training_scene_spans", tiles),
    ):
        actual = run()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

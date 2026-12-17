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
from autospire.training.rloo_math import CreditMode
from kernels.torch_device import default_device


def test_single_pass_critic_matches_two_pass_gradients_and_credit(monkeypatch: pytest.MonkeyPatch) -> None:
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
            tuple(RecipeStep(frame, i, None, RecipeTargets((), frame.entities, ()), after=frame) for i in actions),
            reward, (-0.7,) * 3, critic_inputs=(private,) * 3, critic_credit=credit,
        ) for reward, actions in ((0.9, (0, 1, 1)), (0.4, (0, 0, 1)))
    )

    def run():
        # Zero learning rate keeps the same weights across trials. Capture all gradients before SGD.
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        gradients = {}

        def record(*args):
            gradients.update({name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None})

        optimizer.register_step_pre_hook(record)
        with patch.object(model, "_critic_from_prepared", wraps=model._critic_from_prepared) as forward:
            metrics = rloo.train_rloo(
                model, optimizer, tuple((run,) for run in group), training_memory_budget_bytes=memory_active() + (512 << 20),
                options=rloo.RLOOOptions(mode="gae", critic_value_weight=0.5),
            )
        assert all(not call.args[0].packed_visible.requires_grad for call in forward.call_args_list)
        assert forward.call_args.args[1].requires_grad
        return metrics, gradients, forward.call_count

    actual, gradients, calls = run()
    assert calls == 1
    assert actual.critic_explained_variance is not None
    assert actual.history_adjoint_cohort_count == 1
    assert gradients["critic.readout.weight"].count_nonzero()
    assert any(g.count_nonzero() for name, g in gradients.items() if name.startswith("history."))
    monkeypatch.setattr(rloo, "_single_pass_critic", lambda *_: False)
    reference, two_pass, calls = run()
    assert calls == 2
    assert actual.loss == pytest.approx(reference.loss, abs=1e-6)
    assert actual.policy_loss == pytest.approx(reference.policy_loss, abs=1e-6)
    assert actual.critic_value_loss == pytest.approx(reference.critic_value_loss, abs=1e-6)
    assert actual.critic_explained_variance == pytest.approx(reference.critic_explained_variance, abs=1e-6)
    torch.testing.assert_close(gradients, two_pass, rtol=1e-5, atol=1e-6)


def test_gae_packs_prefetched_actor_batches_by_expert_across_history_cohorts() -> None:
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
        step = RecipeStep(frame, index % 2, None, RecipeTargets((0,), frame.entities, (0,)), after=frame, character=character)
        groups.append((rloo.Rollout(
            (step,) * length, 0.1 * (index + 1), (-0.7,) * length, critic_inputs=(private,) * length,
            critic_credit=(CriticCreditStep(0, True, 1),) * length,
        ),))

    # Price the Critic as a larger head to force separate cohorts without
    # changing the real forward/backward or making this a large-model test.
    memory = replace(model.training_memory(0, 4 * sum(p.numel() for p in model.parameters())), critic_layers=128)
    options = rloo.RLOOOptions(mode="gae", critic_value_weight=0.5, advantage_norm_floor=0.02)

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
        assert histories.call_count == critic.call_count == result.critic_device_batch_count
        assert actors.call_count == result.device_batch_count == 2
        for call in actors.call_args_list:
            requests = call.args[0]
            assert len({steps[0].character for steps, *_ in requests}) == 1
            assert sorted(len(positions) for _, positions, *_ in requests) == [2, 4]
        return result, gradients

    reference, expected = run(64 << 20)
    result, actual = run(8 << 20)
    assert reference.critic_device_batch_count == 1
    assert result.critic_device_batch_count == 3
    assert result.loss == pytest.approx(reference.loss, abs=1e-6)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    # Auxiliary PCGrad projections depend on logical Actor group membership.
    # The original per-character order and boundaries must survive unchanged.
    episodes, *_ = rloo._prepare(groups, (), replace(options, difference_weight=1.0), debug_validation=False)
    auxiliary = rloo._plan_recipe_update(model, episodes, memory=memory, budget_bytes=64 << 20, optimizer_peak_bytes=0)
    assert [[b.episode.index for b in batch.blocks] for c in auxiliary.cohorts for batch in c.batches] == [[0, 3], [1, 2]]


def test_gae_prefetch_only_plans_visible_rows_and_binds_them_on_learner() -> None:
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
            if step is steps[1]:
                assert model._pack_visible_critic(steps, private, visible) is None
    visible.seal()
    visible.wait()
    groups = ((rloo.Rollout(
        steps, 0.7, (0., 0.), private, (CriticCreditStep(0., False), CriticCreditStep(0.1, True, 1)),
    ),),)
    options = rloo.RLOOOptions(mode="gae", critic_value_weight=0.5)
    episodes, *_ = rloo._prepare(groups, (), options, debug_validation=False)
    plan = rloo._plan_recipe_update(
        model, episodes, memory=model.training_memory(0, 0), budget_bytes=128 << 20, optimizer_peak_bytes=0,
    )
    cohort, = plan.cohorts
    with ThreadPoolExecutor(max_workers=1) as worker, patch.object(visible, "gather", side_effect=AssertionError):
        history, packed = worker.submit(rloo._prefetch_gae_cohort, model, cohort, visible).result()
    assert packed is not None and visible.reused_rows == 0
    requests = tuple(block.request for block in cohort.episodes)
    readout, = model.encode_prepared_history(history)
    readout = readout.detach().requires_grad_()
    expected = model.training_critic_values(requests, readout_rows=(readout,), critic_inputs=private, visible_round=visible)
    with patch.object(model.critic, "prepare_batch", side_effect=AssertionError("Repacked a prefetched batch")):
        actual = model.training_critic_values_cached(packed, requests, readout_rows=(readout,), critic_inputs=private)
    assert visible.reused_rows == 2 * visible.used
    torch.testing.assert_close(actual, expected)
    params = (readout, model.critic.query, model.critic.readout.weight)
    actual_grad = torch.autograd.grad(actual.square().sum(), params)
    expected_grad = torch.autograd.grad(expected.square().sum(), params)
    torch.testing.assert_close(actual_grad, expected_grad)


def test_same_learner_alternates_complete_groups_and_fresh_segments_with_frozen_policy_audits() -> None:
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
    steps = tuple(RecipeStep(frame, i, None, RecipeTargets((), frame.entities, ()), prepared, after=frame) for i in (0, 1))

    @torch.no_grad()
    def sample(action: int, score: float, prefix: tuple[RecipeStep, ...] = ()) -> rloo.Rollout[RecipeStep]:
        cache, = model.advance_histories((None,), (prefix,))
        decision, = model.decisions((prepared,), (cache,))
        logp = model.action_logp_and_entropy(decision, action, None)[0].item()
        return rloo.Rollout(
            (steps[action],), score, (logp,), critic_inputs=(private,), critic_credit=(CriticCreditStep(0.0, True, 1),),
            history_prefix=prefix, bootstrap_value=0.35 if prefix else None,
        )

    modes: tuple[CreditMode, ...] = ("rloo", "gae", "rloo", "gae")
    for index, expected in enumerate(modes, 1):
        if expected == "rloo":
            groups = ((sample(0, 0.8), sample(1, 0.1)),)
        else:
            groups = ((sample(1, 0.2, steps),), (sample(0, 0.3, steps[:1]),))
        result = rloo.train_rloo(
            model, optimizer, groups, options=rloo.RLOOOptions(mode=expected, critic_value_weight=0.5), debug_validation=True,
            training_memory_budget_bytes=memory_active() + (128 << 20),
        )
        assert result.mode == expected and result.did_update
        assert result.group_count == (1 if expected == "rloo" else 0)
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
        RecipeStep(frame, i % 2, None, RecipeTargets((), frame.entities, ()), after=frame)
        for i, frame in enumerate(frames)
    )
    inputs = tuple(CriticInputs(frame.revision, None, None, None, None, None) for frame in frames)
    requests = ((steps, tuple(range(6)), (True,) * 6, False),)
    rows = torch.randn(6, model.history.slots, 16, requires_grad=True)

    def run():
        logits = model.training_critic_values(requests, readout_rows=(rows,), critic_inputs=inputs)
        actor = model.training_batch_losses(requests, readout_rows=(rows,))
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

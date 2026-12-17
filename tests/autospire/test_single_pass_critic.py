from unittest.mock import patch

import pytest
import torch
from test_recipe_critic import _decode, _rows

from autospire import public_decision_pb as wire
from autospire.config import CriticConfig
from autospire.critic_inputs import CriticInputs
from autospire.torch_model.recipe_policy import RecipePolicy, RecipeStep, RecipeTargets
from autospire.training import rloo
from autospire.training._support import memory_active
from autospire.training.critic_credit import CriticCreditStep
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

    for index, expected in enumerate(("rloo", "gae", "rloo", "gae"), 1):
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

from dataclasses import replace

import numpy as np
import pytest
from test_recipe_critic import _decode, _rows, _self_step
from test_rloo import _LARGE_BUDGET, _make_group, _tiny_model, _tiny_optimizer

from autospire.engine import RunTarget
from autospire.recipes import RecipeAction, RecipeRoutes
from autospire.training.curriculum_metrics import CriticMoments, collect_observations
from autospire.training.rloo import RLOOOptions, Rollout, train_rloo


def test_curriculum_uses_original_group_order_and_frozen_values_even_on_kl_stop() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    targets = (RunTarget("Silent", 9), RunTarget("Ironclad", 10), RunTarget("Silent", 9))
    groups = []
    sampled: dict[int, float] = {}
    for i, target in enumerate(targets):
        group = _make_group(model, (1, 0), actions=((0, 1, 1), (1,)), in_combat=(True, False, False), bad_logp=-5)
        runs = []
        for run in group:
            steps = tuple(replace(step, visible_key=len(sampled) + j) for j, step in enumerate(run.steps))
            for step in steps:
                assert step.visible_key is not None
                sampled[step.visible_key] = run.reward if i == 0 else 0.5 if i == 1 else 1 - run.reward
            runs.append(replace(run, steps=steps, character=target.character, ascension=target.ascension))
        groups.append(runs)
    metrics = train_rloo(
        model, optimizer, groups, options=RLOOOptions(update_minibatches=2),
        training_memory_budget_bytes=_LARGE_BUDGET, sampled_critic_values=sampled, off_policy=True,
        collect_curriculum=True,
    )
    assert metrics.kl_early_stop and not metrics.did_update
    assert tuple(o.target for o in metrics.curriculum_observations) == targets
    assert [o.critic.ev for o in metrics.curriculum_observations] == pytest.approx([1, 0, -3])
    assert [o.critic.bss for o in metrics.curriculum_observations] == pytest.approx([1, 0, -3])
    assert "curriculum_observations" not in metrics.to_json()


def test_each_run_has_equal_weight_and_forced_steps_contribute_to_its_mean_loss() -> None:
    frame = _decode(_rows(1, 2), RecipeRoutes((RecipeAction("end_turn", 0, ()),)))
    forced = _self_step(frame)
    assert not forced.has_choice
    choice = _make_group(_tiny_model(), (1, 0))[0].steps[0]
    assert choice.has_choice
    long = Rollout((choice, forced, choice), 1.0, (), character="Silent", ascension=7)
    short = Rollout((choice,), 0.0, (), character="Silent", ascension=7)
    no_steps = replace(long, steps=())
    values = np.array([1.0, 0.5, 0.0, 0.25])
    values.flags.writeable = False
    observation, = collect_observations(((long, no_steps, short),), values)
    assert (observation.wins, observation.verified) == (2, 3)
    critic = observation.critic
    assert (critic.runs, critic.wins) == (2, 1)
    assert critic.error_sum == pytest.approx(-0.25)
    # Mean squared error is 5/12 for the win and 1/16 for the loss, with equal weights.
    assert critic.squared_error_sum == pytest.approx(23 / 48)
    assert critic.ev == pytest.approx(5 / 48)
    assert critic.bss == pytest.approx(1 / 24)


def test_pool_moments_before_scoring_and_preserve_them_on_resume() -> None:
    wins = CriticMoments(3, 3, -1.5, 0.75)
    losses = CriticMoments(1, 0, 0.5, 0.25)
    for partial in (CriticMoments(), wins, losses):
        assert partial.ev is partial.bss is None
    pooled = CriticMoments.from_json(wins.to_json()) + losses
    assert pooled == CriticMoments() + wins + losses
    # A constant 50% prediction has zero EV but loses to the window's 75% baseline.
    assert pooled.ev == pytest.approx(0)
    assert pooled.bss == pytest.approx(-1 / 3)
    assert CriticMoments.from_json(pooled.to_json()) == pooled


@pytest.mark.parametrize(("key", "bad"), [
    ("wins", True), ("wins", 3), ("runs", -1), ("error_sum", float("nan")),
    ("squared_error_sum", float("inf")), ("squared_error_sum", -0.1), ("error_sum", 1.0),
])
def test_invalid_checkpoint_moments_cannot_advance_curriculum(key: str, bad: float) -> None:
    fields = CriticMoments(2, 1, 0, 0.1).to_json()
    fields[key] = bad
    with pytest.raises(ValueError, match=f"curriculum Critic|{key}"):
        CriticMoments.from_json(fields)

import pytest
from mlx import core as mx
from mlx import nn
from mlx.optimizers import Adam, AdamW, MultiOptimizer, Muon
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from autospire.json_types import JSONObject
from autospire.training.optimizing import (
    adam_comparison_configuration,
    make_optimizer,
    muon_parameter_names,
)


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Module()
        self.scene.blocks = [nn.Linear(2, 2)]
        self.output = nn.Linear(2, 1)


@pytest.mark.metal
def test_muon_routes_hidden_head_weights_to_muon() -> None:
    model = _Model()
    model.policy_head_hidden = [nn.Linear(2, 3), nn.Linear(3, 2)]
    model.successor_head_hidden = [nn.Linear(2, 4)]
    assert muon_parameter_names(model) == {
        "scene.blocks.0.weight", "policy_head_hidden.0.weight", "policy_head_hidden.1.weight",
        "successor_head_hidden.0.weight",
    }


@pytest.mark.metal
@pytest.mark.parametrize(("schedule", "settings", "ratios"), [
    ("constant", {"warmupUpdates": 3}, [1 / 3, 2 / 3, 1, 1, 1, 1]),
    ("linear", {"warmupUpdates": 2, "decayUpdates": 2, "minLearningRateRatio": 0.2}, [0.5, 1, 1, 0.6, 0.2, 0.2]),
    ("cosine", {"decayUpdates": 3, "minLearningRateRatio": 0.2}, [1, 0.8, 0.4, 0.2, 0.2]),
])
def test_learning_rate_schedule_uses_completed_updates(
    schedule: str, settings: JSONObject, ratios: list[float],
) -> None:
    model = _Model()
    config: JSONObject = {"kind": "adam", "learningRate": 0.1, "learningRateSchedule": schedule, **settings}
    optimizer = make_optimizer(model, config)
    params = model.trainable_parameters()
    grads = tree_map(mx.ones_like, params)
    for update, ratio in enumerate(ratios, 1):
        params = optimizer.apply_gradients(grads, params)
        mx.eval(params, optimizer.state)
        assert optimizer.step.item() == update
        assert optimizer.learning_rate.item() == pytest.approx(0.1 * ratio)


@pytest.mark.metal
def test_muon_resumes_both_scheduled_rates_from_optimizer_state() -> None:
    model = _Model()
    config: JSONObject = {
        "kind": "muon", "learningRate": 0.1, "adamWLearningRate": 0.01,
        "beta1": 0.75, "beta2": 0.95, "epsilon": 0.002, "biasCorrection": True,
        "momentum": 0.8, "muonWeightDecay": 0.05, "weightDecay": 0.1, "nesterov": False, "nsSteps": 3,
        "learningRateSchedule": "cosine", "warmupUpdates": 3, "decayUpdates": 4, "minLearningRateRatio": 0.2,
    }
    optimizer = make_optimizer(model, config)
    assert isinstance(optimizer, MultiOptimizer)
    muon, adam = optimizer.optimizers
    assert isinstance(muon, Muon) and isinstance(adam, AdamW)
    assert (muon.momentum, muon.weight_decay, muon.nesterov, muon.ns_steps) == (0.8, 0.05, False, 3)
    assert (adam.betas, adam.eps, adam.bias_correction, adam.weight_decay) == ([0.75, 0.95], 0.002, True, 0.1)
    params = model.trainable_parameters()
    grads = tree_map(mx.ones_like, params)
    params = optimizer.apply_gradients(grads, params)
    mx.eval(params, optimizer.state)
    assert muon.learning_rate.item() == pytest.approx(0.1 / 3)
    assert adam.learning_rate.item() == pytest.approx(0.01 / 3)

    baseline = make_optimizer(model, adam_comparison_configuration(config))
    assert isinstance(baseline, Adam)
    assert (baseline.betas, baseline.eps, baseline.bias_correction) == (adam.betas, adam.eps, adam.bias_correction)
    baseline.apply_gradients(grads, params)
    assert baseline.learning_rate.item() == adam.learning_rate.item()

    restored = make_optimizer(model, config)
    restored.state = tree_unflatten(tree_flatten(optimizer.state))
    observed = restored.apply_gradients(grads, params)
    expected = optimizer.apply_gradients(grads, params)
    mx.eval(observed, expected, restored.state, optimizer.state)
    assert isinstance(restored, MultiOptimizer)
    assert [opt.step.item() for opt in restored.optimizers] == [2, 2]
    assert [opt.learning_rate.item() for opt in restored.optimizers] == pytest.approx([0.1 * 2 / 3, 0.01 * 2 / 3])
    observed_leaves, expected_leaves = dict(tree_flatten(observed)), dict(tree_flatten(expected))
    assert observed_leaves.keys() == expected_leaves.keys()
    assert all(mx.array_equal(value, expected_leaves[key]).item() for key, value in observed_leaves.items())


@pytest.mark.metal
def test_unconfigured_scheduler_preserves_default_adam_update() -> None:
    model = _Model()
    optimizer = make_optimizer(model, {"kind": "adam", "learningRate": 0.001})
    reference = Adam(0.001)
    params = model.trainable_parameters()
    grads = tree_map(mx.ones_like, params)
    original = reference.apply_gradients(grads, params)
    observed = optimizer.apply_gradients(grads, params)
    mx.eval(original, observed, reference.state, optimizer.state)
    for expected, actual in ((original, observed), (reference.state, optimizer.state)):
        expected_leaves, actual_leaves = dict(tree_flatten(expected)), dict(tree_flatten(actual))
        assert expected_leaves.keys() == actual_leaves.keys()
        assert all(mx.array_equal(value, actual_leaves[key]).item() for key, value in expected_leaves.items())

from math import sqrt
from pathlib import Path

import numpy as np
import pytest
from mlx import core as mx
from mlx import nn
from mlx.optimizers import Adam, AdamW, MultiOptimizer
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from autospire.config import MOONLIGHT_MUON_KIND, TrainingConfig, read_config
from autospire.json_types import JSONObject
from autospire.training.optimizing import (
    MoonlightMuon,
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


def _optimizer_settings(overrides: JSONObject) -> JSONObject:
    fields = read_config(Path(__file__).with_name("fixtures") / "rloo.json")
    return TrainingConfig.from_json({**fields, **overrides}).optimizer_configuration()


@pytest.mark.metal
@pytest.mark.parametrize("field", ["beta1", "beta2", "epsilon", "biasCorrection", "weightDecay", "momentum",
                                  "nesterov", "nsSteps", "learningRateSchedule", "warmupUpdates", "minLearningRateRatio"])
def test_optimizer_requires_values_from_the_canonical_configuration(field: str) -> None:
    settings = _optimizer_settings({"optimizer": "muon", "learningRateSchedule": "linear", "decayUpdates": 3})
    del settings[field]
    with pytest.raises(ValueError, match=field):
        make_optimizer(_Model(), settings)


@pytest.mark.metal
def test_muon_routes_linear_weights_at_the_model_root() -> None:
    assert muon_parameter_names(nn.Linear(2, 3)) == {"weight"}


@pytest.mark.metal
def test_moonlight_decay_uses_unscaled_learning_rate_at_zero_gradient() -> None:
    weight = mx.full((2, 7), 4.0)
    optimizer = MoonlightMuon(0.1, weight_decay=0.2)
    observed = optimizer.apply_gradients({"weight": mx.zeros_like(weight)}, {"weight": weight})
    np.testing.assert_allclose(np.asarray(observed["weight"]), 4 * (1 - 0.1 * 0.2), rtol=1e-6)
    assert mx.all(optimizer.state["weight"]["v"] == 0).item()


@pytest.mark.metal
@pytest.mark.parametrize("shape", [(2, 3), (3, 2)])
@pytest.mark.parametrize("nesterov", [False, True])
def test_moonlight_matches_rectangular_update_equation(shape: tuple[int, int], nesterov: bool) -> None:
    rate, decay, beta = 0.03, 0.2, 0.8
    steps = 3
    optimizer = MoonlightMuon(rate, momentum=beta, weight_decay=decay, nesterov=nesterov, ns_steps=steps)
    weight = np.linspace(-1, 1, 6, dtype=np.float32).reshape(shape)
    params = {"weight": mx.array(weight)}
    momentum = np.zeros_like(weight)
    first_gradient = np.array([0.7, 0.4, -0.2, -0.5, 0.1, 0.3], dtype=np.float32)

    for gradient in (first_gradient.reshape(shape), np.roll(first_gradient, 2).reshape(shape)):
        momentum = beta * momentum + gradient
        direction = gradient + beta * momentum if nesterov else momentum
        transpose = shape[0] > shape[1]
        orthogonal = direction.T if transpose else direction
        orthogonal = orthogonal / (np.linalg.norm(orthogonal) + 1e-7)
        for _ in range(steps):
            gram = orthogonal @ orthogonal.T
            orthogonal = 3.4445 * orthogonal + (-4.7750 * gram + 2.0315 * (gram @ gram)) @ orthogonal
        if transpose:
            orthogonal = orthogonal.T
        weight = (1 - rate * decay) * weight - rate * 0.2 * sqrt(max(shape)) * orthogonal
        params = optimizer.apply_gradients({"weight": mx.array(gradient)}, params)
        np.testing.assert_allclose(np.asarray(params["weight"]), weight, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(np.asarray(optimizer.state["weight"]["v"]), momentum, rtol=1e-6, atol=1e-7)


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
    config = _optimizer_settings({"learningRate": 0.1, "learningRateSchedule": schedule, **settings})
    optimizer = make_optimizer(model, config)
    params = model.trainable_parameters()
    grads = tree_map(mx.ones_like, params)
    for update, ratio in enumerate(ratios, 1):
        params = optimizer.apply_gradients(grads, params)
        mx.eval(params, optimizer.state)
        assert optimizer.step.item() == update
        assert optimizer.learning_rate.item() == pytest.approx(0.1 * ratio)


@pytest.mark.metal
def test_moonlight_resumes_shared_schedule_from_optimizer_state() -> None:
    model = _Model()
    config: JSONObject = {
        "kind": MOONLIGHT_MUON_KIND, "learningRate": 0.1,
        "beta1": 0.75, "beta2": 0.95, "epsilon": 0.002, "biasCorrection": True,
        "momentum": 0.8, "weightDecay": 0.1, "nesterov": False, "nsSteps": 3,
        "learningRateSchedule": "cosine", "warmupUpdates": 3, "decayUpdates": 4, "minLearningRateRatio": 0.2,
    }
    optimizer = make_optimizer(model, config)
    assert isinstance(optimizer, MultiOptimizer)
    muon, adam = optimizer.optimizers
    assert isinstance(muon, MoonlightMuon) and isinstance(adam, AdamW)
    assert (muon.momentum, muon.weight_decay, muon.nesterov, muon.ns_steps) == (0.8, 0.1, False, 3)
    assert (adam.betas, adam.eps, adam.bias_correction, adam.weight_decay) == ([0.75, 0.95], 0.002, True, 0.1)
    params = model.trainable_parameters()
    grads = tree_map(mx.ones_like, params)
    params = optimizer.apply_gradients(grads, params)
    mx.eval(params, optimizer.state)
    assert muon.learning_rate.item() == pytest.approx(0.1 / 3)
    assert adam.learning_rate.item() == muon.learning_rate.item()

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
    assert [opt.learning_rate.item() for opt in restored.optimizers] == pytest.approx([0.1 * 2 / 3] * 2)
    observed_leaves, expected_leaves = dict(tree_flatten(observed)), dict(tree_flatten(expected))
    assert observed_leaves.keys() == expected_leaves.keys()
    assert all(mx.array_equal(value, expected_leaves[key]).item() for key, value in observed_leaves.items())


@pytest.mark.metal
def test_unconfigured_scheduler_preserves_default_adam_update() -> None:
    model = _Model()
    optimizer = make_optimizer(model, _optimizer_settings({"learningRate": 0.001}))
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

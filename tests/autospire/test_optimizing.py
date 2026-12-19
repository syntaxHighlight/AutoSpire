from math import sqrt
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from autospire.config import MOONLIGHT_MUON_KIND, TrainingConfig, read_config
from autospire.json_types import JSONObject
from autospire.training.optimizing import (
    CompanionAdamW,
    MoonlightMuon,
    MoonlightOptimizer,
    OptimizerConfigError,
    make_optimizer,
    muon_parameter_names,
)


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Module()
        self.scene.blocks = nn.ModuleList([nn.Linear(2, 2)])
        self.output = nn.Linear(2, 1)


def _optimizer_settings(overrides: JSONObject) -> JSONObject:
    fields = read_config(Path(__file__).with_name("fixtures") / "rloo.json")
    return TrainingConfig.from_json({**fields, **overrides}).optimizer_configuration()


def _assign_ones_grads(model: nn.Module) -> None:
    for param in model.parameters():
        if param.requires_grad:
            param.grad = torch.ones_like(param)


@pytest.mark.parametrize("field", ["beta1", "beta2", "epsilon", "biasCorrection", "weightDecay", "momentum",
                                  "nesterov", "nsSteps", "learningRateSchedule", "warmupUpdates", "minLearningRateRatio"])
def test_optimizer_requires_values_from_the_canonical_configuration(field: str) -> None:
    settings = _optimizer_settings({"learningRateSchedule": "linear", "decayUpdates": 3})
    del settings[field]
    with pytest.raises(ValueError, match=field):
        make_optimizer(_Model(), settings)


def test_muon_routes_linear_weights_at_the_model_root() -> None:
    assert muon_parameter_names(nn.Linear(2, 3)) == {"weight"}


def test_muon_routes_hidden_linears_and_recurrent_matrices_only() -> None:
    model = nn.Module()
    model.backbone = nn.Module()
    model.backbone.layers = nn.Module()
    block = nn.Module()
    block.projection = nn.Linear(4, 4)
    model.backbone.layers.blocks = nn.ModuleList([block])
    model.history = nn.Module()
    model.history.mingru = nn.Module()
    model.history.mingru.layers = nn.ModuleList([nn.Linear(4, 8)])
    model.history.readout = nn.Linear(4, 6)
    model.critic = nn.Module()
    model.critic.transformer = nn.Sequential(nn.Linear(4, 4), nn.RMSNorm(4))
    model.critic.readout_hidden = nn.Linear(4, 8)
    model.critic.readout = nn.Linear(8, 51)
    model.critic.upgrade_projection = nn.Linear(1, 4)
    model.critic.embedding = nn.Embedding(3, 4)
    model.critic.query = nn.Parameter(torch.ones((2, 4)))

    expected = frozenset({
        "backbone.layers.blocks.0.projection.weight", "history.mingru.layers.0.weight", "history.readout.weight",
        "critic.transformer.0.weight", "critic.readout_hidden.weight",
    })
    assert muon_parameter_names(model) == expected
    optimizer_config = _optimizer_settings({"optimizer": "muon", "learningRate": 0.01})
    optimizer = make_optimizer(model, optimizer_config)
    assert isinstance(optimizer, MoonlightOptimizer)
    assert isinstance(optimizer.muon, MoonlightMuon)
    assert isinstance(optimizer.adamw, CompanionAdamW)
    _assign_ones_grads(model)
    optimizer.step()
    state = optimizer.state_tensors()
    assert {
        key.removeprefix("muon.").removesuffix(".v")
        for key in state if key.startswith("muon.") and key.endswith(".v")
    } == expected
    assert {
        key.removeprefix("adamw.").removesuffix(".m")
        for key in state if key.startswith("adamw.") and key.endswith(".m")
    } == ({name for name, _ in model.named_parameters()} - expected)
    assert optimizer.step_count == state["optimizer.step"].item() == 1
    assert all(
        value.item() == 1
        for key, value in state.items() if key.startswith("adamw.") and key.endswith(".step")
    )


def test_moonlight_decay_uses_unscaled_learning_rate_at_zero_gradient() -> None:
    weight = nn.Parameter(torch.full((2, 7), 4.0))
    optimizer = MoonlightMuon([weight], lr=0.1, weight_decay=0.2)
    weight.grad = torch.zeros_like(weight)
    optimizer.step()
    np.testing.assert_allclose(weight.detach().numpy(), 4 * (1 - 0.1 * 0.2), rtol=1e-6)
    assert torch.all(optimizer.state[weight]["v"] == 0).item()


@pytest.mark.parametrize("shape", [(2, 3), (3, 2)])
@pytest.mark.parametrize("nesterov", [False, True])
def test_moonlight_matches_rectangular_update_equation(shape: tuple[int, int], nesterov: bool) -> None:
    rate, decay, beta = 0.03, 0.2, 0.8
    steps = 3
    weight = np.linspace(-1, 1, 6, dtype=np.float32).reshape(shape)
    param = nn.Parameter(torch.tensor(weight))
    optimizer = MoonlightMuon([param], lr=rate, momentum=beta, weight_decay=decay, nesterov=nesterov, ns_steps=steps)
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
        param.grad = torch.tensor(gradient)
        optimizer.step()
        np.testing.assert_allclose(param.detach().numpy(), weight, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(optimizer.state[param]["v"].numpy(), momentum, rtol=1e-6, atol=1e-7)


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
    assert isinstance(optimizer, MoonlightOptimizer)
    assert optimizer.muon is not None and optimizer.adamw is not None
    for update, ratio in enumerate(ratios, 1):
        _assign_ones_grads(model)
        optimizer.step()
        assert optimizer.step_count == update
        assert optimizer.learning_rate == pytest.approx(0.1 * ratio)
        assert optimizer.muon.learning_rate == pytest.approx(0.1 * ratio)
        assert optimizer.adamw.learning_rate == pytest.approx(0.1 * ratio)


def test_moonlight_resumes_shared_schedule_from_optimizer_state() -> None:
    model = _Model()
    config: JSONObject = {
        "kind": MOONLIGHT_MUON_KIND, "learningRate": 0.1,
        "beta1": 0.75, "beta2": 0.95, "epsilon": 0.002, "biasCorrection": True,
        "momentum": 0.8, "weightDecay": 0.1, "nesterov": False, "nsSteps": 3,
        "learningRateSchedule": "cosine", "warmupUpdates": 3, "decayUpdates": 4, "minLearningRateRatio": 0.2,
    }
    optimizer = make_optimizer(model, config)
    assert isinstance(optimizer, MoonlightOptimizer)
    muon, adam = optimizer.muon, optimizer.adamw
    assert isinstance(muon, MoonlightMuon) and isinstance(adam, CompanionAdamW)
    assert (muon.momentum, muon.weight_decay, muon.nesterov, muon.ns_steps) == (0.8, 0.1, False, 3)
    assert (adam.betas, adam.eps, adam.bias_correction, adam.weight_decay) == ((0.75, 0.95), 0.002, True, 0.1)
    _assign_ones_grads(model)
    optimizer.step()
    assert optimizer.learning_rate == pytest.approx(0.1 / 3)
    assert muon.learning_rate == pytest.approx(0.1 / 3)
    assert adam.learning_rate == muon.learning_rate

    restored_model = _Model()
    restored_model.load_state_dict(model.state_dict())
    restored = make_optimizer(restored_model, config)
    restored.load_state_tensors(optimizer.state_tensors())

    _assign_ones_grads(restored_model)
    restored.step()
    _assign_ones_grads(model)
    optimizer.step()

    assert restored.step_count == optimizer.step_count == 2
    assert restored.muon is not None and restored.adamw is not None
    assert [restored.muon.learning_rate, restored.adamw.learning_rate] == pytest.approx([0.1 * 2 / 3] * 2)
    observed_params, expected_params = restored_model.state_dict(), model.state_dict()
    assert observed_params.keys() == expected_params.keys()
    assert all(torch.equal(value, expected_params[key]) for key, value in observed_params.items())
    observed_state, expected_state = restored.state_tensors(), optimizer.state_tensors()
    assert observed_state.keys() == expected_state.keys()
    assert all(torch.equal(value, expected_state[key]) for key, value in observed_state.items())


@pytest.mark.parametrize("step", [None, torch.tensor(1.0), torch.tensor([1]), torch.tensor(-1), torch.tensor(2)])
def test_resume_rejects_invalid_optimizer_step_before_replacing_live_state(step: torch.Tensor | None) -> None:
    model = _Model()
    optimizer = make_optimizer(model, _optimizer_settings({}))
    _assign_ones_grads(model)
    optimizer.step()
    before = optimizer.state_tensors()

    with pytest.raises(OptimizerConfigError, match=r"optimizer\.step"):
        optimizer.load_state_tensors({} if step is None else {"optimizer.step": step}, expected_updates=1)
    torch.testing.assert_close(optimizer.state_tensors(), before, rtol=0, atol=0)


@pytest.mark.parametrize(("slot", "value"), [
    ("step", None), ("step", torch.tensor(0)), ("step", torch.tensor(2)),
    ("step", torch.tensor(1.0)), ("step", torch.tensor([1])), ("m", None), ("v", None),
])
def test_resume_rejects_inconsistent_adamw_slots_before_replacing_live_state(
    slot: str, value: torch.Tensor | None,
) -> None:
    model = nn.Sequential(nn.Linear(2, 2))
    optimizer = make_optimizer(model, _optimizer_settings({}))
    _assign_ones_grads(model)
    optimizer.step()
    before = optimizer.state_tensors()
    broken = before.copy()
    key = f"adamw.0.bias.{slot}"
    if value is None:
        del broken[key]
    else:
        broken[key] = value

    with pytest.raises(OptimizerConfigError, match=rf"adamw\.0\.bias\.{slot}"):
        optimizer.load_state_tensors(broken, expected_updates=1)
    torch.testing.assert_close(optimizer.state_tensors(), before, rtol=0, atol=0)


@pytest.mark.parametrize(("key", "replacement"), [
    ("muon.0.weight.v", torch.ones(4)),
    ("muon.0.weight.v", torch.ones((2, 2), dtype=torch.bfloat16)),
    ("adamw.0.bias.m", torch.ones(1, 2)),
    ("adamw.0.bias.v", torch.ones(2, dtype=torch.float64)),
    ("muon.0.weight.v", torch.full((2, 2), float("-inf"))),
    ("adamw.0.bias.m", torch.tensor([0.0, float("nan")])),
    ("adamw.0.bias.v", torch.tensor([0.0, -1.0])),
    ("adamw.0.weight.v", torch.ones((2, 2))),
    ("muon.0.bias.v", torch.ones(2)),
    ("muon.0.weight.m", torch.ones((2, 2))),
    ("muon.unknown.v", torch.ones(2)),
    ("other", torch.ones(2)),
])
def test_invalid_slot_does_not_replace_live_optimizer(key: str, replacement: torch.Tensor) -> None:
    model = nn.Sequential(nn.Linear(2, 2))
    optimizer = make_optimizer(model, _optimizer_settings({"warmupUpdates": 3}))
    _assign_ones_grads(model)
    optimizer.step()
    broken = optimizer.state_tensors()
    broken[key] = replacement
    optimizer.step()
    before = optimizer.state_tensors()
    learning_rate = optimizer.learning_rate

    with pytest.raises(OptimizerConfigError, match=key):
        optimizer.load_state_tensors(broken, expected_updates=1)
    torch.testing.assert_close(optimizer.state_tensors(), before, rtol=0, atol=0)
    assert optimizer.learning_rate == learning_rate


def test_initial_optimizer_rejects_even_an_isolated_muon_slot() -> None:
    optimizer = make_optimizer(nn.Linear(2, 2), _optimizer_settings({}))
    state = optimizer.state_tensors()
    state["muon.weight.v"] = torch.ones(2, 2)
    with pytest.raises(OptimizerConfigError, match=r"muon\.weight\.v"):
        optimizer.load_state_tensors(state, expected_updates=0)


def test_resume_allows_experts_with_fewer_updates_or_no_slots() -> None:
    experts = nn.ModuleList([nn.Linear(2, 2) for _ in range(3)])
    config = _optimizer_settings({})
    optimizer = make_optimizer(experts, config)
    _assign_ones_grads(experts[0])
    optimizer.step()
    _assign_ones_grads(experts[1])
    optimizer.step()
    state = optimizer.state_tensors()
    assert state["adamw.1.bias.step"].item() == 1
    assert not any(".2." in key for key in state)

    resumed = make_optimizer(experts, config)
    resumed.load_state_tensors(state, expected_updates=2)
    torch.testing.assert_close(resumed.state_tensors(), state, rtol=0, atol=0)
    _assign_ones_grads(experts[2])
    resumed.step()
    assert resumed.step_count == 3
    assert resumed.state_tensors()["adamw.2.bias.step"].item() == 1


def test_training_resume_requires_all_active_expert_layers_and_skips_frozen_parameters() -> None:
    from autospire.training._support import _optimizer, _training_optimizer_state

    config = _optimizer_settings({})
    model = _Model()
    model.output.requires_grad_(False)
    model.get_submodule("scene.blocks.0").add_module("character_experts", nn.ModuleDict({
        character: nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2)) for character in ("A", "B", "C")
    }))
    optimizer = make_optimizer(model, config)
    for character in ("A", "B", "A"):
        optimizer.zero_grad()
        for name, param in model.named_parameters():
            if param.requires_grad and (".character_experts." not in name or f".character_experts.{character}." in name):
                param.grad = torch.ones_like(param)
        optimizer.step()
    state = _training_optimizer_state(model, optimizer)
    assert not any(".character_experts.C." in key or ".output." in key for key in state)
    restored = _optimizer(model, config, state, expected_updates=3)
    torch.testing.assert_close(restored.state_tensors(), optimizer.state_tensors(), rtol=0, atol=0)

    for removed in (".character_experts.B.", ".character_experts.A.0.", ".character_experts.A.1.bias."):
        with pytest.raises(OptimizerConfigError, match="character_experts"):
            _optimizer(model, config, {k: v for k, v in state.items() if removed not in k}, expected_updates=3)
    for name in ("scene.blocks.0.bias", "scene.blocks.0.character_experts.A.1.bias"):
        key = f"adamw.{name}.step"
        with pytest.raises(OptimizerConfigError, match=key):
            _optimizer(model, config, {**state, key: torch.tensor(1)}, expected_updates=3)

    marker = "optimizer.active_experts"
    for value in (None, torch.ones(2, dtype=torch.bool), torch.ones(3, dtype=torch.int64)):
        broken = state.copy()
        if value is None:
            del broken[marker]
        else:
            broken[marker] = value
        with pytest.raises(OptimizerConfigError, match=marker):
            _optimizer(model, config, broken, expected_updates=3)
    for active in ([True, True, True], [False, True, False]):
        with pytest.raises(OptimizerConfigError, match="character_experts"):
            _optimizer(model, config, {**state, marker: torch.tensor(active)}, expected_updates=3)


def test_resume_constant_learning_rate_applies_updated_config_rate() -> None:
    from autospire.training._support import _optimizer

    model = _Model()
    initial_config = _optimizer_settings({"learningRate": 0.01, "learningRateSchedule": "constant"})
    optimizer = make_optimizer(model, initial_config)
    _assign_ones_grads(model)
    optimizer.step()
    saved_state = optimizer.state_tensors()

    restored_model = _Model()
    restored_model.load_state_dict(model.state_dict())
    updated_config = _optimizer_settings({"learningRate": 0.25, "learningRateSchedule": "constant"})
    restored = _optimizer(restored_model, updated_config, saved_state)
    assert isinstance(restored, MoonlightOptimizer)
    assert restored.muon is not None and restored.adamw is not None
    assert [restored.muon.learning_rate, restored.adamw.learning_rate] == pytest.approx([0.25, 0.25])

    _assign_ones_grads(restored_model)
    restored.step()
    _assign_ones_grads(model)
    optimizer.step()
    assert [restored.muon.learning_rate, restored.adamw.learning_rate] == pytest.approx([0.25, 0.25])
    updated_params, old_params = restored_model.state_dict(), model.state_dict()
    assert updated_params.keys() == old_params.keys()
    assert any(not torch.equal(updated_params[key], old_params[key]) for key in updated_params)


def test_critic_learning_rate_multiplier_scales_critic_groups_and_resumes_cleanly() -> None:
    from autospire.training._support import _optimizer
    from autospire.training.optimizing import optimizer_learning_rates

    class _CriticBranch(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden = nn.Linear(4, 4)
            self.readout = nn.Linear(4, 5)

    class _ActorCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scene = nn.Linear(4, 4)
            self.critic = _CriticBranch()

    model = _ActorCritic()
    base_cfg = _optimizer_settings({"learningRate": 0.01, "learningRateSchedule": "constant"})
    assert "criticLearningRateMultiplier" not in base_cfg
    base_opt = make_optimizer(model, base_cfg)
    _assign_ones_grads(model)
    base_opt.step()
    saved = base_opt.state_tensors()
    assert optimizer_learning_rates(base_opt) == {"learning_rate": 0.01, "adamw_learning_rate": 0.01}

    boosted_model = _ActorCritic()
    boosted_model.load_state_dict(model.state_dict())
    boosted_cfg = _optimizer_settings({
        "learningRate": 0.02, "criticLearningRateMultiplier": 2.5,
        "learningRateSchedule": "constant", "warmupUpdates": 4,
    })
    assert boosted_cfg["criticLearningRateMultiplier"] == 2.5
    boosted = _optimizer(boosted_model, boosted_cfg, saved)
    assert isinstance(boosted, MoonlightOptimizer)
    assert boosted.muon is not None and boosted.adamw is not None
    assert len(boosted.muon.param_groups) == 2
    assert len(boosted.adamw.param_groups) == 2
    # Resumed after 1 step -> next step is step index 1 -> warmup ratio (1 + 1) / 4 = 0.5 -> base lr 0.01, critic 0.025.
    _assign_ones_grads(boosted_model)
    boosted.step()
    assert boosted.learning_rate == pytest.approx(0.01)
    assert boosted.critic_learning_rate == pytest.approx(0.025)
    assert [g["lr"] for g in boosted.muon.param_groups] == pytest.approx([0.01, 0.025])
    assert [g["lr"] for g in boosted.adamw.param_groups] == pytest.approx([0.01, 0.025])
    assert optimizer_learning_rates(boosted) == {
        "learning_rate": pytest.approx(0.01),
        "adamw_learning_rate": pytest.approx(0.01),
        "critic_learning_rate": pytest.approx(0.025),
    }
    # Critic parameters received a larger update than identically-initialized actor parameters.
    actor_delta = (boosted_model.scene.weight - model.scene.weight).abs().mean().item()
    critic_delta = (boosted_model.critic.hidden.weight - model.critic.hidden.weight).abs().mean().item()
    assert critic_delta > 2.0 * actor_delta

    with pytest.raises(ValueError, match="criticLearningRateMultiplier"):
        _optimizer_settings({"criticLearningRateMultiplier": 0.0})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16 required")
def test_aligned_muon_uses_bf16_only_for_ns_products() -> None:
    from autospire.training.optimizing import _zeropower_via_newtonschulz5

    direction = torch.randn(3, 64, 32, device="cuda") * torch.tensor([1e-15, 1.0, 1e20], device="cuda")[:, None, None]
    x = direction.mT
    peak = x.abs().amax(dim=(-2, -1), keepdim=True)
    scale = torch.where(peak > 1e15, peak, 1.)
    x = (x / (torch.linalg.vector_norm(x / scale, dim=(-2, -1), keepdim=True) * scale + 1e-7)).bfloat16()
    for _ in range(5):
        gram = x @ x.mT
        x = torch.baddbmm(x, torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315), x, beta=3.4445)
    actual = _zeropower_via_newtonschulz5(direction, steps=5)
    torch.testing.assert_close(actual, x.mT, rtol=0, atol=0)
    parameter = nn.Parameter(torch.zeros_like(direction[0]))
    parameter.grad = direction[1]
    optimizer = MoonlightMuon([parameter])
    optimizer.step()
    torch.testing.assert_close(optimizer.state[parameter]["v"], direction[1])

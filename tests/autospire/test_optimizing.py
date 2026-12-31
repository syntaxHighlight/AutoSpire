from pathlib import Path

import pytest
import torch
from torch import nn

from autospire.config import TrainingConfig, read_config
from autospire.json_types import JSONObject
from autospire.training.optimizing import (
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


def test_optimizer_requires_learning_rate() -> None:
    settings = _optimizer_settings({"learningRateSchedule": "linear", "decayUpdates": 3})
    del settings["learningRate"]
    with pytest.raises(ValueError, match="learningRate"):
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
    model.critic.readout_between = nn.Linear(8, 4)
    model.critic.readout_combat = nn.Linear(8, 4)
    model.critic.upgrade_projection = nn.Linear(1, 4)
    model.critic.embedding = nn.Embedding(3, 4)
    model.critic.query = nn.Parameter(torch.ones((2, 4)))

    expected = frozenset({
        "backbone.layers.blocks.0.projection.weight", "history.mingru.layers.0.weight", "history.readout.weight",
    })
    assert muon_parameter_names(model) == expected
    optimizer_config = _optimizer_settings({"learningRate": 0.01})
    optimizer = make_optimizer(model, optimizer_config)
    assert isinstance(optimizer, MoonlightOptimizer)
    assert isinstance(optimizer.muon, torch.optim.Muon)
    assert isinstance(optimizer.adamw, torch.optim.AdamW)
    _assign_ones_grads(model)
    optimizer.step()
    state = optimizer.state_tensors()
    assert {
        key.removeprefix("muon.").removesuffix(".momentum_buffer")
        for key in state if key.startswith("muon.") and key.endswith(".momentum_buffer")
    } == expected
    assert {
        key.removeprefix("adamw.").removesuffix(".exp_avg")
        for key in state if key.startswith("adamw.") and key.endswith(".exp_avg")
    } == ({name for name, _ in model.named_parameters()} - expected)
    assert optimizer.step_count == state["optimizer.step"].item() == 1
    assert all(
        value.item() == 1
        for key, value in state.items() if key.startswith("adamw.") and key.endswith(".step")
    )


@pytest.mark.parametrize(("schedule", "settings", "ratios"), [
    ("constant", {"warmupUpdates": 3}, [1 / 3, 2 / 3, 1, 1, 1, 1]),
    ("linear", {"warmupUpdates": 2, "decayUpdates": 2, "minLearningRateRatio": 0.2}, [0.5, 1, 1, 0.6, 0.2, 0.2]),
    ("cosine", {"decayUpdates": 3, "minLearningRateRatio": 0.2}, [1, 0.8, 0.4, 0.2, 0.2]),
    ("cosine_restarts", {"decayUpdates": 3, "minLearningRateRatio": 0.2}, [1, 0.8, 0.4, 1, 0.8, 0.4, 1]),
    (
        "cosine_restarts",
        {"warmupUpdates": 2, "decayUpdates": 6, "minLearningRateRatio": 0.2},
        [
            0.5, 1.0,  # initial warmup
            1.0, 0.2 + 0.4 * (1 + (3**0.5) / 2), 0.8, 0.6, 0.4, 0.2 + 0.4 * (1 - (3**0.5) / 2),  # cycle 0
            0.2, 0.6,  # cycle 1 smooth linear ramp (floor -> peak)
            1.0, 0.2 + 0.4 * (1 + (2**0.5) / 2), 0.6, 0.2 + 0.4 * (1 - (2**0.5) / 2),  # cycle 1 cosine decay
            0.2,  # cycle 2 trough
        ],
    ),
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
        assert optimizer.muon.param_groups[0]["lr"] == pytest.approx(0.1 * ratio)
        assert optimizer.adamw.param_groups[0]["lr"] == pytest.approx(0.1 * ratio)


def test_moonlight_resumes_actor_schedule_from_optimizer_state() -> None:
    model = _Model()
    config: JSONObject = {
        "learningRate": 0.1,
        "weightDecay": 0.1,
        "learningRateSchedule": "cosine", "warmupUpdates": 3, "decayUpdates": 4, "minLearningRateRatio": 0.2,
    }
    optimizer = make_optimizer(model, config)
    assert isinstance(optimizer, MoonlightOptimizer)
    muon, adam = optimizer.muon, optimizer.adamw
    assert isinstance(muon, torch.optim.Muon) and isinstance(adam, torch.optim.AdamW)
    mg = muon.param_groups[0]
    ag = adam.param_groups[0]
    assert (mg["momentum"], mg["weight_decay"], mg["nesterov"], mg["ns_steps"], mg["adjust_lr_fn"]) == (
        0.95, 0.1, True, 5, "match_rms_adamw",
    )
    assert (ag["betas"], ag["eps"], ag["weight_decay"]) == ((0.9, 0.999), 1e-8, 0.1)
    _assign_ones_grads(model)
    optimizer.step()
    assert optimizer.learning_rate == pytest.approx(0.1 / 3)
    assert mg["lr"] == pytest.approx(0.1 / 3)
    assert ag["lr"] == mg["lr"]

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
    assert [restored.muon.param_groups[0]["lr"], restored.adamw.param_groups[0]["lr"]] == pytest.approx([0.1 * 2 / 3] * 2)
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
    ("step", None), ("step", torch.tensor(0.0)), ("step", torch.tensor(2.0)),
    ("step", torch.tensor(1)), ("step", torch.tensor([1.0])), ("exp_avg", None), ("exp_avg_sq", None),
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
    ("muon.0.weight.momentum_buffer", torch.ones(4)),
    ("muon.0.weight.momentum_buffer", torch.ones((2, 2), dtype=torch.bfloat16)),
    ("adamw.0.bias.exp_avg", torch.ones(1, 2)),
    ("adamw.0.bias.exp_avg_sq", torch.ones(2, dtype=torch.float64)),
    ("muon.0.weight.momentum_buffer", torch.full((2, 2), float("-inf"))),
    ("adamw.0.bias.exp_avg", torch.tensor([0.0, float("nan")])),
    ("adamw.0.bias.exp_avg_sq", torch.tensor([0.0, -1.0])),
    ("adamw.0.weight.exp_avg_sq", torch.ones((2, 2))),
    ("muon.0.bias.momentum_buffer", torch.ones(2)),
    ("muon.0.weight.exp_avg", torch.ones((2, 2))),
    ("muon.unknown.momentum_buffer", torch.ones(2)),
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
    state["muon.weight.momentum_buffer"] = torch.ones(2, 2)
    with pytest.raises(OptimizerConfigError, match=r"muon\.weight\.momentum_buffer"):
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
            _optimizer(model, config, {**state, key: torch.tensor(1.0)}, expected_updates=3)

    marker = "optimizer.active_experts"
    steps_marker = "optimizer.expert_steps"
    assert state[marker].tolist() == [True, True, False]
    assert state[steps_marker].tolist() == [2, 1, 0]
    for value in (None, torch.ones(2, dtype=torch.bool), torch.ones(3, dtype=torch.int64)):
        broken = state.copy()
        if value is None:
            del broken[marker]
        else:
            broken[marker] = value
        with pytest.raises(OptimizerConfigError, match=marker):
            _optimizer(model, config, broken, expected_updates=3)
    for value in (None, torch.ones(2, dtype=torch.int64), torch.ones(3, dtype=torch.float32)):
        broken = state.copy()
        if value is None:
            del broken[steps_marker]
        else:
            broken[steps_marker] = value
        with pytest.raises(OptimizerConfigError, match=steps_marker):
            _optimizer(model, config, broken, expected_updates=3)
    for active in ([True, True, True], [False, True, False]):
        with pytest.raises(OptimizerConfigError, match="character_experts"):
            _optimizer(model, config, {**state, marker: torch.tensor(active)}, expected_updates=3)
    for bad_steps in ([2, 1, 1], [0, 1, 0], [4, 1, 0], [1, 1, 0]):
        with pytest.raises(OptimizerConfigError, match="character_experts"):
            _optimizer(model, config, {**state, steps_marker: torch.tensor(bad_steps, dtype=torch.int64)}, expected_updates=3)


def test_task033_per_branch_and_scene_expert_active_tracking_and_equivalence() -> None:
    from autospire.training._support import _optimizer, _training_optimizer_state

    class _DualExpertModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scene = nn.Module()
            self.scene.shared = nn.Linear(2, 2)
            self.scene.character_experts = nn.ModuleDict({
                "Ironclad": nn.Linear(2, 2),
                "Silent": nn.Linear(2, 2),
            })
            self.scene.scene_experts = nn.ModuleDict({
                "combat": nn.Linear(2, 2),
                "map": nn.Linear(2, 2),
                "meta": nn.Linear(2, 2),
            })
            self.critic = nn.Module()
            self.critic.shared = nn.Linear(2, 2)
            self.critic.character_experts = nn.ModuleDict({
                "Ironclad": nn.Linear(2, 2),
                "Silent": nn.Linear(2, 2),
            })
            self.critic.scene_experts = nn.ModuleDict({
                "combat": nn.Linear(2, 2),
                "map": nn.Linear(2, 2),
                "meta": nn.Linear(2, 2),
            })

    config = _optimizer_settings({"learningRate": 0.01})
    torch.manual_seed(11)
    model = _DualExpertModel()
    optimizer = make_optimizer(model, config)

    expected_keys = (
        ("actor", "character_experts", "Ironclad"),
        ("actor", "character_experts", "Silent"),
        ("actor", "scene_experts", "combat"),
        ("actor", "scene_experts", "map"),
        ("actor", "scene_experts", "meta"),
        ("critic", "character_experts", "Ironclad"),
        ("critic", "character_experts", "Silent"),
        ("critic", "scene_experts", "combat"),
        ("critic", "scene_experts", "map"),
        ("critic", "scene_experts", "meta"),
    )
    assert optimizer.expert_keys == expected_keys

    # Round 1: Ironclad gets actor+critic; Silent gets ONLY actor;
    # combat gets actor+critic; map gets ONLY actor; meta gets neither.
    def step_selected(target: nn.Module, opt: MoonlightOptimizer, active_keys: set[tuple[str, str, str]]) -> None:
        from autospire.training.optimizing import expert_key_for_parameter

        opt.zero_grad()
        for name, param in target.named_parameters():
            key = expert_key_for_parameter(name)
            if key is None or key in active_keys:
                param.grad = torch.ones_like(param)
        opt.step()

    round1_keys = {
        ("actor", "character_experts", "Ironclad"),
        ("critic", "character_experts", "Ironclad"),
        ("actor", "character_experts", "Silent"),
        ("actor", "scene_experts", "combat"),
        ("critic", "scene_experts", "combat"),
        ("actor", "scene_experts", "map"),
    }
    step_selected(model, optimizer, round1_keys)
    state = _training_optimizer_state(model, optimizer)
    assert state["optimizer.active_experts"].tolist() == [k in round1_keys for k in expected_keys]
    assert state["optimizer.expert_steps"].tolist() == [1 if k in round1_keys else 0 for k in expected_keys]

    # Restore into a fresh model + optimizer cleanly despite Silent/map only activating on actor side.
    restored_model = _DualExpertModel()
    restored_model.load_state_dict(model.state_dict())
    restored_opt = _optimizer(restored_model, config, state, expected_updates=1)
    assert restored_opt.expert_steps == {k: (1 if k in round1_keys else 0) for k in expected_keys}
    torch.testing.assert_close(_training_optimizer_state(restored_model, restored_opt), state, rtol=0, atol=0)

    # Strict error detection: losing an entire active group or single slot is rejected.
    with pytest.raises(OptimizerConfigError, match="scene_experts"):
        _optimizer(
            restored_model, config,
            {k: v for k, v in state.items() if "scene.scene_experts.map." not in k},
            expected_updates=1,
        )
    with pytest.raises(OptimizerConfigError, match="character_experts"):
        _optimizer(
            restored_model, config,
            {k: v for k, v in state.items() if k != "muon.scene.character_experts.Silent.weight.momentum_buffer"},
            expected_updates=1,
        )
    # Old 2-bool character vector is rejected (no legacy compat branch).
    with pytest.raises(OptimizerConfigError, match=r"optimizer\.active_experts"):
        _optimizer(
            restored_model, config,
            {**state, "optimizer.active_experts": torch.tensor([True, True], dtype=torch.bool)},
            expected_updates=1,
        )

    # Round 2: both Ironclad and Silent (plus all scenes) update on both actor and critic -> exact numerical equivalence.
    all_keys = set(expected_keys)
    step_selected(model, optimizer, all_keys)
    step_selected(restored_model, restored_opt, all_keys)
    torch.testing.assert_close(restored_model.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        _training_optimizer_state(restored_model, restored_opt),
        _training_optimizer_state(model, optimizer),
        rtol=0, atol=0,
    )
    assert restored_opt.expert_steps[("actor", "character_experts", "Silent")] == 2
    assert restored_opt.expert_steps[("critic", "character_experts", "Silent")] == 1


def test_bias_free_sparse_ffn_debug_rollback_and_real_training_resume_preserve_local_steps() -> None:
    """#21 + test quality: real bias-free pure-Muon FFN experts preserve local step counts across rollback and resume."""
    from unittest.mock import patch

    from autospire.training._support import _optimizer, _training_optimizer_state
    from autospire.training.rloo_math import RLOOError
    from autospire.training.rloo_update import _publish_update

    class _BiasFreeSparseExpertFFN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scene = nn.Module()
            self.scene.shared = nn.Linear(4, 4, bias=False)
            self.scene.character_experts = nn.ModuleDict({
                "Ironclad": nn.Linear(4, 4, bias=False),
                "Silent": nn.Linear(4, 4, bias=False),
                "Defect": nn.Linear(4, 4, bias=False),
            })

        def forward(self, x: torch.Tensor, character: str) -> torch.Tensor:
            return self.scene.shared(x) + self.scene.character_experts[character](x)

        def clear_compute_weights(self, *_args: object, **_kwargs: object) -> None:
            pass

        def refresh_training_weights(self) -> None:
            pass

    cfg = _optimizer_settings({"learningRate": 0.02, "weightDecay": 0.01})
    torch.manual_seed(77)
    model = _BiasFreeSparseExpertFFN()
    opt = make_optimizer(model, cfg)
    # Confirm every parameter is pure Muon (no AdamW bias params).
    assert opt.adamw is None and opt.muon is not None

    x1 = torch.tensor([[1.0, -0.5, 0.25, 0.75]])
    x2 = torch.tensor([[-0.25, 0.5, -1.0, 0.5]])
    x3 = torch.tensor([[0.3, 0.7, -0.2, -0.6]])

    # Step 1: Ironclad primary + Silent auxiliary sample -> both activate (local step 1 each), Defect stays 0.
    opt.zero_grad()
    (model(x1, "Ironclad").pow(2).sum() + 0.5 * model(x1, "Silent").pow(2).sum()).backward()
    opt.step()

    # Step 2: Only Ironclad activates -> global step=2, Ironclad=2, Silent=1, Defect=0.
    opt.zero_grad()
    model(x2, "Ironclad").pow(2).sum().backward()
    opt.step()

    iron_key = ("actor", "character_experts", "Ironclad")
    silent_key = ("actor", "character_experts", "Silent")
    defect_key = ("actor", "character_experts", "Defect")
    assert opt.step_count == 2
    assert opt.expert_steps == {iron_key: 2, silent_key: 1, defect_key: 0}

    # 1. Debug rollback on failed Step 3 must restore ALL weights, slots, AND pure-Muon local expert steps.
    saved_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    saved_slots = opt.state_tensors()
    real_step = opt.step

    def corrupt_step() -> None:
        real_step()
        with torch.no_grad():
            model.scene.shared.weight.fill_(float("nan"))

    opt.zero_grad()
    (model(x3, "Ironclad").pow(2).sum() + model(x3, "Silent").pow(2).sum()).backward()
    with (
        patch.object(opt, "step", side_effect=corrupt_step),
        pytest.raises(RLOOError, match="Nonfinite RLOO optimizer update"),
    ):
        _publish_update(model, opt, debug_validation=True)  # type: ignore[arg-type]

    assert opt.step_count == 2
    assert opt.expert_steps == {iron_key: 2, silent_key: 1, defect_key: 0}
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, saved_weights[k], rtol=0, atol=0)
    torch.testing.assert_close(opt.state_tensors(), saved_slots, rtol=0, atol=0)

    # 2. Checkpoint save/restore matches continuous training bit-for-bit on the next real step.
    ckpt_state = _training_optimizer_state(model, opt)
    resumed_model = _BiasFreeSparseExpertFFN()
    resumed_model.load_state_dict(model.state_dict())
    resumed_opt = _optimizer(resumed_model, cfg, ckpt_state, expected_updates=2)
    assert resumed_opt.expert_steps == opt.expert_steps

    for m, o in ((model, opt), (resumed_model, resumed_opt)):
        o.zero_grad()
        (m(x3, "Ironclad").pow(2).sum() + m(x3, "Silent").pow(2).sum()).backward()
        o.step()

    assert resumed_opt.expert_steps == opt.expert_steps == {iron_key: 3, silent_key: 2, defect_key: 0}
    torch.testing.assert_close(resumed_model.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        _training_optimizer_state(resumed_model, resumed_opt),
        _training_optimizer_state(model, opt),
        rtol=0, atol=0,
    )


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
    assert [restored.muon.param_groups[0]["lr"], restored.adamw.param_groups[0]["lr"]] == pytest.approx([0.25, 0.25])

    _assign_ones_grads(restored_model)
    restored.step()
    _assign_ones_grads(model)
    optimizer.step()
    assert [restored.muon.param_groups[0]["lr"], restored.adamw.param_groups[0]["lr"]] == pytest.approx([0.25, 0.25])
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
    assert optimizer_learning_rates(base_opt) == {
        "learning_rate": 0.01,
        "adamw_learning_rate": 0.01,
        "critic_learning_rate": 0.01,
    }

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
    assert len(boosted.muon.param_groups) == 1
    assert len(boosted.adamw.param_groups) == 2
    # Resumed after 1 step -> next step is step index 1 -> warmup ratio (1 + 1) / 4 = 0.5 -> base lr 0.01, critic 0.025.
    _assign_ones_grads(boosted_model)
    boosted.step()
    assert boosted.learning_rate == pytest.approx(0.01)
    assert boosted.critic_learning_rate == pytest.approx(0.025)
    assert [g["lr"] for g in boosted.muon.param_groups] == pytest.approx([0.01])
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


@pytest.mark.parametrize("nesterov", [True, False])
def test_batched_muon_step_matches_pytorch_muon(nesterov: bool) -> None:
    from autospire.training.optimizing import _batched_muon_step

    torch.manual_seed(7)
    shapes = [(16, 16), (16, 16), (24, 12), (24, 12), (12, 24), (12, 24)]
    ref_params = [nn.Parameter(torch.randn(s)) for s in shapes]
    bat_params = [nn.Parameter(p.detach().clone()) for p in ref_params]

    ref_opt = torch.optim.Muon(ref_params, lr=0.01, weight_decay=0.05, momentum=0.95, nesterov=nesterov, ns_steps=5, adjust_lr_fn="match_rms_adamw")
    bat_opt = torch.optim.Muon(bat_params, lr=0.01, weight_decay=0.05, momentum=0.95, nesterov=nesterov, ns_steps=5, adjust_lr_fn="match_rms_adamw")

    for _ in range(3):
        for rp, bp in zip(ref_params, bat_params, strict=True):
            g = torch.randn_like(rp)
            rp.grad = g.clone()
            bp.grad = g.clone()
        ref_opt.step()
        _batched_muon_step(bat_opt)

    for rp, bp in zip(ref_params, bat_params, strict=True):
        assert torch.allclose(ref_opt.state[rp]["momentum_buffer"], bat_opt.state[bp]["momentum_buffer"], atol=1e-6)
        assert torch.allclose(rp.detach(), bp.detach(), atol=2e-3)


def test_muon_adjust_lr_uses_match_rms_adamw_formula() -> None:
    from math import sqrt

    from autospire.training.optimizing import _muon_adjust_lr

    assert _muon_adjust_lr(0.01, torch.Size((16, 16))) == pytest.approx(0.01 * 0.2 * sqrt(16))
    assert _muon_adjust_lr(0.02, torch.Size((24, 12))) == pytest.approx(0.02 * 0.2 * sqrt(24))
    assert _muon_adjust_lr(0.02, torch.Size((12, 24))) == pytest.approx(0.02 * 0.2 * sqrt(24))


def test_static_moe_3d_muon_equivalence_sparse_touch_and_checkpoint_validation() -> None:
    from autospire.torch_model.layers import StaticMoEBranch
    from autospire.training._support import _optimizer, _training_optimizer_state

    torch.manual_seed(2026)
    chars = ("ironclad", "silent", "defect")
    scenes = ("combat", "map")

    class _MoEModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scene = nn.Module()
            self.scene.shared = nn.Linear(8, 8, bias=False)
            self.scene.character_experts = StaticMoEBranch(len(chars), 8, 6, names=chars)
            self.scene.scene_experts = StaticMoEBranch(len(scenes), 8, 6, names=scenes)

    model = _MoEModel()
    # Reference 2D per-expert parameters cloned from model's 3D StaticMoEBranch.
    ref_char_in = [nn.Parameter(model.scene.character_experts.w_in[i].detach().clone()) for i in range(len(chars))]
    ref_char_out = [nn.Parameter(model.scene.character_experts.w_out[i].detach().clone()) for i in range(len(chars))]
    absent_in_snap = model.scene.character_experts.w_in[2].detach().clone()
    absent_out_snap = model.scene.character_experts.w_out[2].detach().clone()

    cfg = _optimizer_settings({
        "learningRate": 0.02,
        "weightDecay": 0.05,
        "learningRateSchedule": "constant",
        "warmupUpdates": 0,
    })
    opt = make_optimizer(model, cfg)
    ref_opts_in = [
        torch.optim.Muon([p], lr=0.02, weight_decay=0.05, momentum=0.95, nesterov=True, ns_steps=5, adjust_lr_fn="match_rms_adamw")
        for p in ref_char_in
    ]
    ref_opts_out = [
        torch.optim.Muon([p], lr=0.02, weight_decay=0.05, momentum=0.95, nesterov=True, ns_steps=5, adjust_lr_fn="match_rms_adamw")
        for p in ref_char_out
    ]

    # Step 1: ironclad (0) active with zero-init w_out -> w_in.grad[0] == 0, w_out.grad[0] != 0; combat (0) active.
    # Step 2: ironclad (0) + silent (1) active; both combat (0) & map (1) active.
    # Step 3: ironclad (0) active; combat (0) active. Defect (2) is NEVER active!
    schedule = (
        ([0], [0], True),
        ([0, 1], [0, 1], False),
        ([0], [0], False),
    )
    for active_chars, active_scenes, zero_in_grad in schedule:
        opt.zero_grad()
        model.scene.shared.weight.grad = torch.randn_like(model.scene.shared.weight)
        char_in_g = torch.zeros_like(model.scene.character_experts.w_in)
        char_out_g = torch.zeros_like(model.scene.character_experts.w_out)
        for ci in active_chars:
            g_out = torch.randn_like(ref_char_out[ci])
            char_out_g[ci] = g_out
            ref_char_out[ci].grad = g_out.clone()
            ref_opts_out[ci].step()
            g_in = torch.zeros_like(ref_char_in[ci]) if zero_in_grad else torch.randn_like(ref_char_in[ci])
            char_in_g[ci] = g_in
            ref_char_in[ci].grad = g_in.clone()
            ref_opts_in[ci].step()
        model.scene.character_experts.w_in.grad = char_in_g
        model.scene.character_experts.w_out.grad = char_out_g

        scene_in_g = torch.zeros_like(model.scene.scene_experts.w_in)
        scene_out_g = torch.zeros_like(model.scene.scene_experts.w_out)
        for si in active_scenes:
            scene_in_g[si] = torch.randn_like(scene_in_g[si])
            scene_out_g[si] = torch.randn_like(scene_out_g[si])
        model.scene.scene_experts.w_in.grad = scene_in_g
        model.scene.scene_experts.w_out.grad = scene_out_g

        opt.step()

    # 1) Active slices match independent 2D Muon steps; absent slice (defect=2) is 100% untouched!
    for ci in (0, 1):
        torch.testing.assert_close(model.scene.character_experts.w_in[ci].detach(), ref_char_in[ci].detach(), atol=2e-3, rtol=1e-2)
        torch.testing.assert_close(model.scene.character_experts.w_out[ci].detach(), ref_char_out[ci].detach(), atol=2e-3, rtol=1e-2)
    assert torch.equal(model.scene.character_experts.w_in[2].detach(), absent_in_snap)
    assert torch.equal(model.scene.character_experts.w_out[2].detach(), absent_out_snap)

    # 2) Active markers & local expert steps are sorted by (branch, group, name):
    #    (defect=0, ironclad=3, silent=1) + (combat=3, map=1).
    state = _training_optimizer_state(model, opt)
    assert state["optimizer.active_experts"].tolist() == [False, True, True, True, True]
    assert state["optimizer.expert_steps"].tolist() == [0, 3, 1, 3, 1]
    buf_key = "muon.scene.character_experts.w_in.momentum_buffer"
    assert torch.count_nonzero(state[buf_key][2]) == 0

    # 3) Clean checkpoint round-trip succeeds.
    restored = _optimizer(model, cfg, state, expected_updates=3)
    torch.testing.assert_close(restored.state_tensors(), opt.state_tensors(), rtol=0, atol=0)

    # 4) Corrupt checkpoint with non-zero momentum in inactive slice (defect=2) is rejected!
    corrupt = {k: v.clone() for k, v in state.items()}
    corrupt[buf_key][2].fill_(0.25)
    with pytest.raises(OptimizerConfigError, match="inactive expert"):
        _optimizer(model, cfg, corrupt, expected_updates=3)


def test_3d_critic_moe_sparse_adamw_matches_independent_adamw_and_checkpoint_roundtrip() -> None:
    from autospire.torch_model.layers import StaticMoEBranch
    from autospire.training._support import _optimizer, _training_optimizer_state

    class _CriticMoEModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scene = nn.Linear(8, 8)
            self.critic = nn.Module()
            self.critic.character_experts = StaticMoEBranch(3, 8, 4, names=("ironclad", "silent", "defect"))
            self.critic.readout = nn.Linear(8, 4)

    torch.manual_seed(2027)
    model = _CriticMoEModel()
    assert "critic.character_experts.w_in" not in muon_parameter_names(model)
    assert "critic.character_experts.w_out" not in muon_parameter_names(model)

    ref_in = [nn.Parameter(model.critic.character_experts.w_in[i].detach().clone()) for i in range(3)]
    ref_out = [nn.Parameter(model.critic.character_experts.w_out[i].detach().clone()) for i in range(3)]
    ref_opts_in = [torch.optim.AdamW([p], lr=0.01, weight_decay=0.05) for p in ref_in]
    ref_opts_out = [torch.optim.AdamW([p], lr=0.01, weight_decay=0.05) for p in ref_out]

    cfg = _optimizer_settings({"learningRate": 0.01, "weightDecay": 0.05, "learningRateSchedule": "constant"})
    opt = make_optimizer(model, cfg)
    absent_in_snap = model.critic.character_experts.w_in[2].detach().clone()
    absent_out_snap = model.critic.character_experts.w_out[2].detach().clone()

    for active_chars in ((0,), (0, 1), (0,)):
        model.scene.weight.grad = torch.randn_like(model.scene.weight)
        model.scene.bias.grad = torch.randn_like(model.scene.bias)
        model.critic.readout.weight.grad = torch.randn_like(model.critic.readout.weight)
        model.critic.readout.bias.grad = torch.randn_like(model.critic.readout.bias)
        in_g = torch.zeros_like(model.critic.character_experts.w_in)
        out_g = torch.zeros_like(model.critic.character_experts.w_out)
        for ci in active_chars:
            gi = torch.randn_like(ref_in[ci])
            go = torch.randn_like(ref_out[ci])
            in_g[ci] = gi
            out_g[ci] = go
            ref_in[ci].grad = gi.clone()
            ref_out[ci].grad = go.clone()
            ref_opts_in[ci].step()
            ref_opts_out[ci].step()
        model.critic.character_experts.w_in.grad = in_g
        model.critic.character_experts.w_out.grad = out_g
        opt.step()

    for ci in (0, 1):
        torch.testing.assert_close(model.critic.character_experts.w_in[ci].detach(), ref_in[ci].detach(), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(model.critic.character_experts.w_out[ci].detach(), ref_out[ci].detach(), atol=1e-6, rtol=1e-5)
    assert torch.equal(model.critic.character_experts.w_in[2].detach(), absent_in_snap)
    assert torch.equal(model.critic.character_experts.w_out[2].detach(), absent_out_snap)

    state = _training_optimizer_state(model, opt)
    assert state["optimizer.active_experts"].tolist() == [False, True, True]
    assert state["optimizer.expert_steps"].tolist() == [0, 3, 1]
    sq_key = "adamw.critic.character_experts.w_in.exp_avg_sq"
    assert torch.count_nonzero(state[sq_key][2]) == 0

    restored = _optimizer(model, cfg, state, expected_updates=3)
    torch.testing.assert_close(restored.state_tensors(), opt.state_tensors(), rtol=0, atol=0)

    corrupt = {k: v.clone() for k, v in state.items()}
    corrupt[sq_key][2].fill_(0.1)
    with pytest.raises(OptimizerConfigError, match="inactive expert"):
        _optimizer(model, cfg, corrupt, expected_updates=3)

    # Shape, dtype, negative second moment, and missing slot checks on 3D MoE AdamW slots.
    bad_shape = {**state, sq_key: torch.zeros((3, 4, 8), dtype=torch.float32)}
    with pytest.raises(OptimizerConfigError, match=sq_key):
        _optimizer(model, cfg, bad_shape, expected_updates=3)
    bad_dtype = {**state, sq_key: state[sq_key].to(torch.float64)}
    with pytest.raises(OptimizerConfigError, match=sq_key):
        _optimizer(model, cfg, bad_dtype, expected_updates=3)
    bad_neg = {k: v.clone() for k, v in state.items()}
    bad_neg[sq_key][0].fill_(-0.01)
    with pytest.raises(OptimizerConfigError, match="finite and nonnegative"):
        _optimizer(model, cfg, bad_neg, expected_updates=3)
    missing_sq = {k: v for k, v in state.items() if k != sq_key}
    with pytest.raises(OptimizerConfigError, match=f"Missing optimizer slot {sq_key}"):
        _optimizer(model, cfg, missing_sq, expected_updates=3)


@pytest.mark.parametrize("multiplier", [1.0, 2.5])
def test_actor_warmup_starts_after_critic_calibration_and_resumes(multiplier: float) -> None:
    model = nn.Module()
    model.actor = nn.Linear(2, 2)
    model.critic = nn.Linear(2, 2)
    settings: JSONObject = {
        "learningRate": 0.032, "warmupUpdates": 32, "weightDecay": 0,
        "criticLearningRateMultiplier": multiplier,
    }
    opt = make_optimizer(model, settings)
    for _ in range(2):
        _assign_ones_grads(model.critic)
        opt.step()
    assert opt.critic_learning_rate == pytest.approx(0.002 * multiplier)
    restored = make_optimizer(model, settings)
    restored.load_state_tensors(opt.state_tensors(training_checkpoint=True), expected_updates=2, training_checkpoint=True)
    before = model.actor.bias.detach().clone()
    _assign_ones_grads(model)
    restored.step()
    torch.testing.assert_close(before - model.actor.bias, torch.full_like(before, 0.001))
    assert restored.learning_rate == pytest.approx(0.001)
    assert restored.critic_learning_rate == pytest.approx(0.003 * multiplier)
    assert (restored.actor_step_count, restored.critic_step_count, restored.step_count) == (1, 3, 3)
    assert restored.muon is not None and restored.muon.param_groups[0]["lr"] == pytest.approx(0.001)
    model.critic.zero_grad(set_to_none=True)
    restored.step()
    assert (restored.actor_step_count, restored.critic_step_count, restored.step_count) == (2, 3, 4)
    assert restored.learning_rate == pytest.approx(0.002)
    assert restored.critic_learning_rate == pytest.approx(0.003 * multiplier)
    state = restored.state_tensors(training_checkpoint=True)
    restored.zero_grad()
    _assign_ones_grads(model.critic)
    restored.step()
    restored.load_state_tensors(state, expected_updates=4, training_checkpoint=True)
    assert (restored.actor_step_count, restored.critic_step_count) == (2, 3)
    assert restored.learning_rate == pytest.approx(0.002)
    assert restored.critic_learning_rate == pytest.approx(0.003 * multiplier)


@pytest.mark.parametrize("train_critic", [True, False])
def test_frozen_branch_and_empty_steps_do_not_advance_warmup(train_critic: bool) -> None:
    model = nn.Module()
    model.scene = nn.Linear(2, 2).requires_grad_(not train_critic)
    model.critic = nn.Linear(2, 2).requires_grad_(train_critic)
    settings: JSONObject = {"learningRate": 0.032, "warmupUpdates": 32}
    opt = make_optimizer(model, settings)
    opt.step()
    assert opt.step_count == opt.actor_step_count == opt.critic_step_count == 0
    _assign_ones_grads(model)
    opt.step()
    state = opt.state_tensors(training_checkpoint=True)
    restored = make_optimizer(model, settings)
    restored.load_state_tensors(state, expected_updates=1, training_checkpoint=True)
    restored.step()
    assert restored.step_count == 2
    assert (restored.actor_step_count, restored.critic_step_count) == ((0, 2) if train_critic else (2, 0))
    assert (restored.critic_learning_rate if train_critic else restored.learning_rate) == pytest.approx(0.002)


@pytest.mark.parametrize(("key", "value"), [
    ("optimizer.actor_step", torch.tensor(2)),
    ("optimizer.actor_step", torch.tensor(-1)),
    ("optimizer.critic_step", torch.tensor(1.0)),
    ("optimizer.critic_step", torch.tensor(0)),
    ("optimizer.actor_step", torch.tensor(1)),
])
def test_invalid_branch_steps_are_rejected_before_loading(key: str, value: torch.Tensor) -> None:
    model = nn.Module()
    model.scene = nn.Linear(2, 2)
    model.critic = nn.Linear(2, 2)
    opt = make_optimizer(model, {"learningRate": 0.032, "warmupUpdates": 32})
    _assign_ones_grads(model.critic)
    opt.step()
    state = opt.state_tensors(training_checkpoint=True)
    with pytest.raises(OptimizerConfigError):
        opt.load_state_tensors({**state, key: value}, training_checkpoint=True)
    torch.testing.assert_close(opt.state_tensors(training_checkpoint=True), state, rtol=0, atol=0)


def test_adaptive_kl_adjusts_clamps_and_round_trips_checkpoint() -> None:
    def _actor_critic_model() -> nn.Module:
        m = nn.Module()
        m.scene = nn.Linear(4, 4)
        m.critic = nn.Linear(4, 1)
        return m

    model = _actor_critic_model()
    config: JSONObject = {
        "learningRate": 0.00005,
        "criticLearningRateMultiplier": 1.5,
        "learningRateSchedule": "adaptive_kl",
        "warmupUpdates": 2,
        "adaptiveKlTarget": 0.006,
        "adaptiveKlMinLearningRate": 0.000015,
        "adaptiveKlMaxLearningRate": 0.00008,
        "adaptiveKlFactor": 1.25,
        "adaptiveKlIncreaseFactor": 1.25,
        "adaptiveKlEmaDecay": 0.0,
        "adaptiveKlCooldownRounds": 0,
        "adaptiveKlIncreasePatience": 1,
    }
    optimizer = make_optimizer(model, config)
    assert isinstance(optimizer, MoonlightOptimizer)
    _assign_ones_grads(model)
    optimizer.step()
    assert optimizer.learning_rate == pytest.approx(0.000025)
    _assign_ones_grads(model)
    optimizer.step()
    assert optimizer.learning_rate == pytest.approx(0.00005)
    assert optimizer.critic_learning_rate == pytest.approx(0.000075)

    # Deadband [0.003, 0.009]: no change
    assert optimizer.observe_kl(0.006) == pytest.approx(0.00005)
    # Low KL: scale up and clamp at max_lr
    assert optimizer.observe_kl(0.002) == pytest.approx(0.0000625)
    assert optimizer.observe_kl(0.001) == pytest.approx(0.000078125)
    assert optimizer.observe_kl(0.001) == pytest.approx(0.00008)
    # High KL: scale down by factor
    assert optimizer.observe_kl(0.010) == pytest.approx(0.00008 / 1.25)
    # KL early stop: scale down by factor^2 without polluting EMA
    assert optimizer.observe_kl(0.020, kl_early_stop=True) == pytest.approx((0.00008 / 1.25) / (1.25 * 1.25))

    # Checkpoint round-trip preserves adapted LR, EMA, cooldown, and low-KL streak
    saved = optimizer.state_tensors()
    assert "optimizer.adaptive_lr" in saved and "optimizer.adaptive_kl_ema" in saved
    restored = make_optimizer(_actor_critic_model(), config)
    restored.load_state_tensors(saved)
    assert restored.learning_rate == pytest.approx(optimizer.learning_rate)
    assert restored.critic_learning_rate == pytest.approx(optimizer.critic_learning_rate)

    # V7 stop-peak-free EMA + cooldown + patience + independent Critic LR
    v7_cfg: JSONObject = {
        "learningRate": 0.00005,
        "criticLearningRate": 0.00007,
        "learningRateSchedule": "adaptive_kl",
        "adaptiveKlTarget": 0.004,
        "adaptiveKlMinLearningRate": 0.000015,
        "adaptiveKlMaxLearningRate": 0.00009,
        "adaptiveKlFactor": 1.1,
        "adaptiveKlIncreaseFactor": 1.03,
        "adaptiveKlEmaDecay": 0.85,
        "adaptiveKlCooldownRounds": 2,
        "adaptiveKlIncreasePatience": 2,
    }
    v7_opt = make_optimizer(_actor_critic_model(), v7_cfg)
    assert v7_opt.critic_learning_rate == pytest.approx(0.00007)
    v7_opt.observe_kl(0.001)  # seeds EMA at 0.001 (< 0.5 * target=0.002)
    after_stop = v7_opt.observe_kl(0.020, kl_early_stop=True)
    assert after_stop == pytest.approx(0.00005 / (1.1 * 1.1))
    # Stop peak (0.020) did NOT pollute EMA (still 0.001), and Critic LR stayed independent (0.00007).
    assert v7_opt._adaptive_kl_ema == pytest.approx(0.001)
    assert v7_opt.critic_learning_rate == pytest.approx(0.00007)
    # During cooldown (2 rounds), low KL cannot ramp Actor LR up.
    assert v7_opt.observe_kl(0.0005) == pytest.approx(after_stop)
    assert v7_opt.observe_kl(0.0005) == pytest.approx(after_stop)
    # After cooldown expires, patience=2 requires 2 consecutive low-KL rounds before 1.03x step up.
    assert v7_opt.observe_kl(0.0005) == pytest.approx(after_stop)
    assert v7_opt.observe_kl(0.0005) == pytest.approx(after_stop * 1.03)
    v7_saved = v7_opt.state_tensors()
    v7_restored = make_optimizer(_actor_critic_model(), v7_cfg)
    v7_restored.load_state_tensors(v7_saved)
    assert v7_restored._adaptive_kl_ema == pytest.approx(v7_opt._adaptive_kl_ema)
    assert v7_restored.critic_learning_rate == pytest.approx(0.00007)

    # Switching a non-adaptive checkpoint into adaptive_kl initializes cleanly at base_lr
    del saved["optimizer.adaptive_lr"]
    del saved["optimizer.adaptive_kl_ema"]
    switched = make_optimizer(_actor_critic_model(), config)
    switched.load_state_tensors(saved)
    assert switched.learning_rate == pytest.approx(0.00005)

    # Switching an adaptive_kl checkpoint into constant ignores adaptive tensors cleanly
    const_opt = make_optimizer(_actor_critic_model(), _optimizer_settings({"learningRate": 0.0001, "learningRateSchedule": "constant"}))
    const_opt.load_state_tensors(optimizer.state_tensors())
    assert const_opt.learning_rate == pytest.approx(0.0001)

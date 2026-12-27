import json
from dataclasses import replace
from pathlib import Path

import pytest

from autospire.config import (
    ModelConfig,
    TrainingConfig,
    preset_paths,
    read_config,
)
from autospire.json_types import JSONObject, JSONValue, json_object
from tests.autospire._support_fields import base_training_fields as _base_training_fields

_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
_MODEL_FIELDS: JSONObject = {
    "width": 32, "heads": 4,
    "sceneLayers": "AB | C", "precision": "bfloat16", "critic": {"layers": 1},
}
_MODEL_DEFAULTS: JSONObject = {"noncombatMapDepth": 5}
_ALL_CHARACTERS = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool")


def test_omitted_defaults_match_explicit_values_in_json() -> None:
    implicit = ModelConfig.from_json(_MODEL_FIELDS)
    explicit = ModelConfig.from_json({**_MODEL_FIELDS, **_MODEL_DEFAULTS})
    assert implicit.to_json() == explicit.to_json() == {**_MODEL_FIELDS, **_MODEL_DEFAULTS}
    assert implicit.noncombat_map_depth == 5


@pytest.mark.parametrize("settings", [
    {"noncombatMapDepth": 0},
    {"noncombatMapDepth": 3},
])
def test_model_settings_round_trip(settings: JSONObject) -> None:
    model = ModelConfig.from_json({**_MODEL_FIELDS, **settings})
    serialized = model.to_json()
    assert serialized == {**_MODEL_FIELDS, **_MODEL_DEFAULTS, **settings}
    assert ModelConfig.from_json(serialized).to_json() == serialized


@pytest.mark.parametrize(("override", "error"), [
    ({"noncombatMapDepth": -1}, "noncombatMapDepth"),
    ({"noncombatMapDepth": True}, "noncombatMapDepth"),
    ({"noncombatMapDepth": 1.5}, "noncombatMapDepth"),
    ({"noncombatMapDepth": 2**31}, "int32"),
    ({"unknownField": 1}, "Unknown model fields: unknownField"),
    ({"architecture": "unrelated"}, "architecture"),
])
def test_model_rejects_invalid_or_unknown_settings(override: JSONObject, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        ModelConfig.from_json({**_MODEL_FIELDS, **override})


def test_difference_grad_cap_validation() -> None:
    fields = _base_training_fields()
    TrainingConfig.from_json({**fields, "differenceGradCap": 0.2})
    TrainingConfig.from_json({**fields, "differenceGradCap": 0.0})
    with pytest.raises(ValueError, match="differenceGradCap"):
        TrainingConfig.from_json({**fields, "differenceGradCap": -0.1})
    with pytest.raises(ValueError, match="differenceGradCap"):
        TrainingConfig.from_json({**fields, "differenceGradCap": True})


def test_training_budget_uses_selected_device_and_honors_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import torch

    fields = read_config(_CONFIGS / "training/rloo-48x4-g4-v2.yaml")
    key = "AUTOSPIRE_TRAINING_MEMORY_BUDGET_MIB"
    monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    assert TrainingConfig.from_json(fields).training_memory_budget_mib == 12_288
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cuda:1")

    props = SimpleNamespace()

    def properties(device: torch.device):
        assert device == torch.device("cuda:1")
        return props

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    for total_mib, expected in ((8192, 5939), (23034, 18554), (32607, 26691), (40960, 33792)):
        props.total_memory = total_mib << 20
        assert TrainingConfig.from_json(fields).training_memory_budget_mib == expected
    fields["trainingMemoryBudgetMiB"] = 6144
    assert TrainingConfig.from_json(fields).training_memory_budget_mib == 6144
    monkeypatch.setenv(key, "7168")
    assert TrainingConfig.from_json(fields).training_memory_budget_mib == 7168
    for value in ("0", "8G", "-1"):
        monkeypatch.setenv(key, value)
        with pytest.raises(ValueError, match=key):
            TrainingConfig.from_json(fields)


def test_yaml_and_json_configurations_load_the_same_values(tmp_path: Path) -> None:
    yaml_path = tmp_path / "training.yaml"
    json_path = tmp_path / "training.json"
    yaml_path.write_text(
        "# Execution budget\n"
        "trainingMemoryBudgetMiB: 12288\n"
        "trainingSeed: 18446744073709551615\n"
        "learningRate: 3e-4\n"
        "evaluation:\n"
        "  seeds: [ON, '0010', '😀']\n",
    )
    json_path.write_text(
        '{"trainingMemoryBudgetMiB":12288,"trainingSeed":18446744073709551615,'
        r'"learningRate":3e-4,'
        r'"evaluation":{"seeds":["ON","0010","\uD83D\uDE00"]}}',
    )
    expected: JSONObject = {
        "trainingMemoryBudgetMiB": 12288,
        "trainingSeed": 2**64 - 1,
        "learningRate": 0.0003,
        "evaluation": {"seeds": ["ON", "0010", "😀"]},
    }
    assert read_config(yaml_path) == read_config(json_path) == expected


@pytest.mark.parametrize("contents", [
    "width: 16\nwidth: 32\n", "engine: {1: Ironclad}\n", "rate: .inf\n", "[16, 32]\n", "loop: &a [*a]\n",
])
def test_read_config_reports_invalid_yaml_with_its_path(tmp_path: Path, contents: str) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(contents)
    with pytest.raises(ValueError, match=r"invalid\.yaml"):
        read_config(path)


def test_project_model_is_l8_d256_v3_with_six_character_and_scene_experts() -> None:
    path = preset_paths(_CONFIGS / "autospire.yaml", model=None)["model"]
    assert path.name == "scene-l8-d256-v3.yaml"
    model_fields = read_config(path)
    model = ModelConfig.from_json(model_fields)
    assert (model.width, model.heads) == (256, 4)
    assert model.precision == "bfloat16"
    assert model.critic.layers == 3
    assert model.critic.readout_layers == 1
    assert model.critic.act_boss_heads == 4
    assert model.critic.domain_readouts is True
    assert model.actor_scene_layers == "ABCDEFGH"
    assert model.successor_scene_layers == ""
    assert not model.has_successor_head
    assert model.scene_action_heads is True
    assert model.logit_softcap == 24.0
    assert model.noncombat_map_depth == 5
    assert model.character_experts is not None
    assert model.character_experts.layers == "ABCDEFGH"
    assert (model.character_experts.shared_width, model.character_experts.expert_width) == (256, 384)
    assert model.character_experts.characters == _ALL_CHARACTERS
    assert model.scene_experts is not None
    assert model.scene_experts.layers == "ABCDEFGH"
    assert model.scene_experts.expert_width == 256
    assert model.scene_experts.scenes == ("combat", "card_select", "map", "meta")
    assert ModelConfig.from_json(model.to_json()) == model


def test_training_preset_round_trip(tmp_path: Path) -> None:
    training_fields = read_config(_CONFIGS / "training/rloo-48x4-g4-v2.yaml")
    yaml_cfg = TrainingConfig.from_json(training_fields)
    path = tmp_path / "rloo.json"
    path.write_text(json.dumps(training_fields), encoding="utf-8")
    json_cfg = TrainingConfig.from_json(read_config(path))
    assert yaml_cfg.optimizer_configuration() == json_cfg.optimizer_configuration()


def test_generated_evaluation_seeds_match_the_explicit_list() -> None:
    fields = read_config(_CONFIGS / "training/rloo-48x4-g4-v2.yaml")
    explicit = TrainingConfig.from_json({
        **fields, "evaluation": {"everyRounds": 2, "seeds": [f"EVAL{index:02d}" for index in range(1, 65)]},
    })
    generated = TrainingConfig.from_json({
        **fields, "evaluation": {"everyRounds": 2, "seeds": {"prefix": "EVAL", "count": 64}},
    })
    assert generated.evaluation == explicit.evaluation


def test_rollout_character_order_and_curriculum_normalization() -> None:
    fields = _base_training_fields()
    default = TrainingConfig.from_json(fields)
    single = TrainingConfig.from_json({**fields, "rolloutCharacters": ["Ironclad"]})
    mixed = {**fields, "rolloutCharacters": ["Silent", "Ironclad"]}
    fixed = TrainingConfig.from_json(mixed)
    settings: JSONObject = {"maxAscension": 10, "promotionWinRate": 0.5}
    adaptive = TrainingConfig.from_json({**mixed, "curriculum": settings})
    explicit = TrainingConfig.from_json({**mixed, "curriculum": {
        **settings, "retentionFraction": 0.25, "frontierMinFraction": 0.5,
        "consecutivePasses": 2, "roleExplorationFraction": 0.25,
    }})

    assert default.rollout_characters == single.rollout_characters == ("Ironclad",)
    assert fixed.rollout_characters == ("Silent", "Ironclad")
    assert fixed.curriculum is None
    assert adaptive.curriculum is not None
    assert adaptive.curriculum == explicit.curriculum


def test_role_exploration_fraction_normalization() -> None:
    fields = _base_training_fields()

    def configured(settings: JSONObject) -> TrainingConfig:
        return TrainingConfig.from_json({**fields, "curriculum": {"promotionWinRate": 0.5, **settings}})

    default = configured({})
    explicit = configured({"roleExplorationFraction": 0.25})
    disabled = configured({"roleExplorationFraction": None})
    custom = configured({"roleExplorationFraction": 0.5})

    assert default.curriculum is not None
    assert default.curriculum == explicit.curriculum
    assert default.curriculum.role_exploration_fraction == 0.25
    assert disabled.curriculum is not None
    assert disabled.curriculum.role_exploration_fraction is None
    assert custom.curriculum is not None
    assert custom.curriculum.role_exploration_fraction == 0.5

    with pytest.raises(ValueError, match="Unknown curriculum fields: unknownCurriculumField"):
        configured({"unknownCurriculumField": 1})


@pytest.mark.parametrize(("value", "error"), [
    (0, "roleExplorationFraction"),
    (1.1, "roleExplorationFraction"),
    (-0.1, "roleExplorationFraction"),
    (True, "roleExplorationFraction"),
])
def test_training_rejects_invalid_role_exploration_fraction(value: JSONValue, error: str) -> None:
    fields = _base_training_fields()
    curriculum = {"promotionWinRate": 0.5, "roleExplorationFraction": value}
    with pytest.raises(ValueError, match=error):
        TrainingConfig.from_json({**fields, "curriculum": curriculum})


@pytest.mark.parametrize("characters", [[], "Silent", ["Ironclad", "Ironclad"], ["Unknown"], [False]])
def test_training_rejects_an_invalid_rollout_character_list(characters: JSONValue) -> None:
    with pytest.raises(ValueError, match="rolloutCharacters"):
        TrainingConfig.from_json(_base_training_fields(rolloutCharacters=characters))


@pytest.mark.parametrize(("settings", "error"), [
    ({}, "promotionWinRate"),
    ({"maxAscension": -1}, "maxAscension"),
    ({"maxAscension": 11}, "maxAscension"),
    ({"promotionWinRate": 0}, "promotionWinRate"),
    ({"promotionWinRate": 1.1}, "promotionWinRate"),
    ({"retentionFraction": 1}, "retentionFraction"),
    ({"retentionFraction": 0}, "retentionFraction"),
    ({"retentionFraction": -0.1}, "retentionFraction"),
    ({"frontierMinFraction": 0}, "frontierMinFraction"),
    ({"frontierMinFraction": 1}, "frontierMinFraction"),
    ({"frontierMinFraction": 0.8}, "frontierMinFraction.*retentionFraction"),
    ({"consecutivePasses": 0}, "consecutivePasses"),
])
def test_training_rejects_invalid_curriculum_parameters(settings: JSONObject, error: str) -> None:
    fields = _base_training_fields()
    curriculum = {"promotionWinRate": 0.5, **settings} if settings else settings
    with pytest.raises(ValueError, match=error):
        TrainingConfig.from_json({**fields, "curriculum": curriculum})


def test_curriculum_requires_evaluation_and_respects_initial_ascension() -> None:
    fields = _base_training_fields()
    engine = json_object(fields["engine"], "engine")
    adaptive = {**fields, "curriculum": {"maxAscension": 2, "promotionWinRate": 0.5}}
    with pytest.raises(ValueError, match="configured evaluation"):
        TrainingConfig.from_json({**adaptive, "evaluation": None})
    with pytest.raises(ValueError, match="initial ascension"):
        TrainingConfig.from_json({**adaptive, "engine": {**engine, "ascension": 3}})


def test_model_config_round_trips_critic_readout_layers(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_text(json.dumps({
        **_MODEL_FIELDS, "noncombatMapDepth": 3, "critic": {"layers": 2, "readoutLayers": 2},
    }))
    raw = read_config(path)
    model = ModelConfig.from_json(raw)
    assert model.to_json() == raw
    assert model.critic.layers == 2
    assert model.critic.readout_layers == 2
    assert model.noncombat_map_depth == 3


def test_critic_config_uses_defaults_for_omitted_fields() -> None:
    model = ModelConfig.from_json({**_MODEL_FIELDS, "critic": {}})
    assert model.to_json() == {**_MODEL_FIELDS, **_MODEL_DEFAULTS, "critic": {"layers": 4}}


def test_model_and_critic_reject_unknown_fields() -> None:
    with pytest.raises(ValueError, match="Unknown model fields: extraModelField"):
        ModelConfig.from_json({**_MODEL_FIELDS, "extraModelField": 1})
    with pytest.raises(ValueError, match="Unknown critic fields: extraCriticField"):
        ModelConfig.from_json({**_MODEL_FIELDS, "critic": {"layers": 1, "extraCriticField": 1}})


def test_scene_schedule_keeps_execution_order_and_independent_successor_layer_names() -> None:
    model = ModelConfig.from_json({**_MODEL_FIELDS, "sceneLayers": " ABCABC   DE|  FG "})
    assert model.to_json()["sceneLayers"] == "ABCABCDE | FG"
    assert model.actor_scene_layers == "ABCABCDE"
    assert model.scene_layers == 8
    assert model.successor_scene_layers == "FG"


def test_scene_schedule_expands_ranges(tmp_path: Path) -> None:
    path = tmp_path / "model.yaml"
    path.write_text('sceneLayers: "[A-D][A-B] Z | [E-F] [X-X]"\n', encoding="utf-8")
    shorthand = ModelConfig.from_json({**_MODEL_FIELDS, **read_config(path)})
    expanded = ModelConfig.from_json({**_MODEL_FIELDS, "sceneLayers": "ABCDABZ | EFX"})

    assert shorthand == expanded
    assert replace(expanded, scene_schedule="[A-D]ABZ | [E-F]X") == expanded
    assert shorthand.to_json()["sceneLayers"] == "ABCDABZ | EFX"


@pytest.mark.parametrize("schedule", [
    2, "", " | B", "A |", "A | B | C", "Ab | C", "A, B | C",
    "[D-A] | B", "[A-D | B", "[A-d] | B", "[AB] | B", "A-D | B",
    "A | A", "AB | B", "[A-D] | D",
])
def test_scene_schedule_rejects_invalid_syntax(schedule: int | str) -> None:
    with pytest.raises(ValueError, match="sceneLayers"):
        ModelConfig.from_json({**_MODEL_FIELDS, "sceneLayers": schedule})


def test_v3_model_config_scene_experts_critic_and_successor_free_schedule() -> None:
    v3_fields = read_config(_CONFIGS / "models/scene-l8-d256-v3.yaml")
    v3 = ModelConfig.from_json(v3_fields)
    assert (v3.width, v3.heads) == (256, 4)
    assert v3.actor_scene_layers == "ABCDEFGH"
    assert v3.successor_scene_layers == ""
    assert not v3.has_successor_head
    assert v3.scene_schedule == "ABCDEFGH"
    assert v3.scene_action_heads is True
    assert v3.character_experts is not None
    assert (v3.character_experts.shared_width, v3.character_experts.expert_width) == (256, 384)
    assert v3.scene_experts is not None
    assert v3.scene_experts.layers == "ABCDEFGH"
    assert v3.scene_experts.expert_width == 256
    assert v3.scene_experts.scenes == ("combat", "card_select", "map", "meta")
    assert v3.critic.layers == 3
    assert v3.critic.readout_layers == 1
    assert v3.critic.act_boss_heads == 4
    assert v3.critic.domain_readouts is True
    assert ModelConfig.from_json(v3.to_json()) == v3

    # V2 configs omit V3 defaults in to_json() to keep V2 manifests & digests intact.
    v2 = ModelConfig.from_json(read_config(_CONFIGS / "models/scene-l8-d384-v2.yaml"))
    v2_json = v2.to_json()
    assert "sceneExperts" not in v2_json
    assert "sceneActionHeads" not in v2_json
    assert "actBossHeads" not in v2_json["critic"]  # type: ignore[operator]
    assert "domainReadouts" not in v2_json["critic"]  # type: ignore[operator]

    # Validation checks for sceneExperts, sceneActionHeads, actBossHeads, domainReadouts.
    base = {**_MODEL_FIELDS, "sceneLayers": "[A-D]"}
    for bad, error in (
        ({"layers": "E", "expertWidth": 32}, "subset of actor"),
        ({"layers": "CC", "expertWidth": 32}, "distinct uppercase"),
        ({"layers": "A", "expertWidth": 0}, "expertWidth"),
        ({"layers": "A", "expertWidth": 32, "scenes": []}, "nonempty"),
        ({"layers": "A", "expertWidth": 32, "scenes": ["combat"]}, "cover all 4 scenes"),
        ({"layers": "A", "expertWidth": 32, "scenes": ["combat", "map"]}, "cover all 4 scenes"),
        ({"layers": "A", "expertWidth": 32, "scenes": ["combat", "combat"]}, "distinct"),
        ({"layers": "A", "expertWidth": 32, "scenes": ["bogus"]}, "known scene"),
        ({"layers": "A", "expertWidth": 32, "extra": 1}, "Unknown sceneExperts"),
    ):
        with pytest.raises(ValueError, match=error):
            ModelConfig.from_json({**base, "sceneExperts": bad})
    with pytest.raises(ValueError, match="actBossHeads"):
        ModelConfig.from_json({**base, "critic": {"layers": 1, "actBossHeads": 5}})
    with pytest.raises(ValueError, match="actBossHeads"):
        ModelConfig.from_json({**base, "critic": {"layers": 1, "actBossHeads": 2}})
    with pytest.raises(ValueError, match="domainReadouts"):
        ModelConfig.from_json({**base, "critic": {"layers": 1, "domainReadouts": "yes"}})
    with pytest.raises(ValueError, match="sceneActionHeads"):
        ModelConfig.from_json({**base, "sceneActionHeads": 1})


def test_default_project_config_targets_v3_distill_caps_a9_and_rl_validation_guards() -> None:
    from autospire.config import RLOOError, validate_rl_training_config

    defaults = preset_paths(_CONFIGS / "autospire.yaml", model=None, training=None)
    assert defaults["model"].name == "scene-l8-d256-v3.yaml"
    assert defaults["training"].name == "rloo-64x4-g4-v3.yaml"

    v3_model = ModelConfig.from_json(read_config(defaults["model"]))
    v3_training = TrainingConfig.from_json(read_config(defaults["training"]))
    validate_rl_training_config(v3_model, v3_training)

    distill_cfg = TrainingConfig.from_json(read_config(_CONFIGS / "training/distill-v3.yaml"))
    assert distill_cfg.curriculum is not None
    assert distill_cfg.curriculum.max_ascension == 9

    # 3-head V2 model is rejected for RL training (read-only inference / frozen teacher only).
    v2_model = ModelConfig.from_json(read_config(_CONFIGS / "models/scene-l8-d384-v2.yaml"))
    assert v2_model.critic.act_boss_heads == 3
    with pytest.raises(RLOOError, match="4-head V3 critic"):
        validate_rl_training_config(v2_model, v3_training)

    # Successor-free 4-head model with differenceGradCap > 0 is rejected statically.
    bad_diff = TrainingConfig.from_json({**_base_training_fields(), "differenceGradCap": 0.2})
    with pytest.raises(RLOOError, match="SuccessorHead"):
        validate_rl_training_config(v3_model, bad_diff)


def test_training_defaults_to_moonlight_muon() -> None:
    fields = _base_training_fields()
    default = TrainingConfig.from_json(fields)
    assert default.optimizer_configuration() == {"learningRate": 0.0003, "weightDecay": 0.01}

    updated = TrainingConfig.from_json({
        **fields,
        "criticLearningRateMultiplier": 2.5,
        "weightDecay": 0.005,
        "learningRateSchedule": "cosine",
        "warmupUpdates": 3,
        "decayUpdates": 15,
        "minLearningRateRatio": 0.1,
    })
    assert updated.optimizer_configuration() == {
        "learningRate": 0.0003,
        "criticLearningRateMultiplier": 2.5,
        "weightDecay": 0.005,
        "learningRateSchedule": "cosine", "warmupUpdates": 3, "decayUpdates": 15, "minLearningRateRatio": 0.1,
    }


def test_project_preset_collects_full_groups_and_uses_v3_defaults() -> None:
    paths = preset_paths(_CONFIGS / "autospire.yaml", model=None, training=None)
    assert paths["model"].name == "scene-l8-d256-v3.yaml"
    assert paths["training"].name == "rloo-64x4-g4-v3.yaml"
    fields = read_config(paths["training"])
    config = TrainingConfig.from_json(fields)
    assert config.rollout_characters == _ALL_CHARACTERS
    assert config.evaluation is not None
    assert config.evaluation.every_rounds == 128
    assert config.evaluation.greedy is True
    assert len(config.evaluation.seeds) == 256
    assert config.rounds == 8192
    assert config.groups_per_round == 64 and config.group_size == 4
    assert config.rollout.concurrency == 256
    assert config.rollout.batch_size == 64
    assert config.rollout.work_limit == 131_072
    assert config.rloo_options.ppo_epochs == 1
    assert config.rloo_options.target_kl == pytest.approx(0.02)
    assert config.optimizer.learning_rate == pytest.approx(0.0009)
    assert config.optimizer.critic_learning_rate_multiplier == pytest.approx(2.0)
    assert config.optimizer.learning_rate_schedule == "constant"
    assert config.optimizer.warmup_updates == 32
    assert config.optimizer.decay_updates is None
    assert config.optimizer.min_learning_rate_ratio is None
    assert config.rloo_options.critic_lambda is None
    assert config.rloo_options.combat_lambda is None
    assert config.rloo_options.combat_terminal_mix == pytest.approx(0.15)
    assert config.rloo_options.combat_policy_share == pytest.approx(0.65)
    assert config.rloo_options.max_grad_norm == pytest.approx(1.2)
    assert config.rloo_options.critic_max_grad_norm == pytest.approx(1.5)
    assert config.rloo_options.critic_trunk_grad_scale == pytest.approx(0.5)
    assert config.rloo_options.difference_grad_cap == pytest.approx(0.0)
    assert config.rloo_options.difference_enabled is False
    assert config.adaptive_lr is not None and config.adaptive_lr.enabled is True


@pytest.mark.parametrize(("key", "value"), [
    ("maxGradNorm", 0), ("criticMaxGradNorm", 0), ("criticMaxGradNorm", False),
    ("criticTrunkGradScale", -0.1), ("criticTrunkGradScale", True), ("criticTrunkGradScale", float("inf")),
    ("combatTerminalMix", -0.05), ("combatTerminalMix", 1.05), ("combatTerminalMix", float("nan")),
    ("unknownField", 1),
])
def test_training_rejects_invalid_credit_settings(key: str, value: JSONValue) -> None:
    fields = _base_training_fields(**{key: value})
    with pytest.raises(ValueError, match=key):
        TrainingConfig.from_json(fields)


def test_training_rejects_unknown_top_level_field() -> None:
    with pytest.raises(ValueError, match="Unknown training fields: extraTrainingField"):
        TrainingConfig.from_json(_base_training_fields(extraTrainingField=1))


def test_evaluation_avoids_training_seed_namespace() -> None:
    fields = _base_training_fields()
    with pytest.raises(ValueError, match="held-out"):
        TrainingConfig.from_json({
            **fields, "evaluation": {"everyRounds": 2, "seeds": {"prefix": "grp-", "count": 1}},
        })


@pytest.mark.parametrize(("override", "error"), [
    ({"width": 31, "heads": 2}, "width"),
    ({"historyWidth": 31, "historyHeads": 2}, "Unknown model fields"),
    ({"critic": True}, "critic must be an object"),
    ({"critic": {"layers": -1}}, "layers"),
    ({"critic": {"readoutLayers": -1}}, "readoutLayers"),
])
def test_model_rejects_invalid_critic_or_model_dimensions(override: JSONObject, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        ModelConfig.from_json({**_MODEL_FIELDS, **override})


@pytest.mark.parametrize(("override", "error"), [
    ({"weightDecay": -0.01}, "weightDecay"),
    ({"criticLearningRateMultiplier": 0}, "criticLearningRateMultiplier"),
    ({"learningRateSchedule": "cosine"}, "decayUpdates"),
    ({"learningRateSchedule": "linear", "decayUpdates": 3, "minLearningRateRatio": 1.1}, "minLearningRateRatio"),
    ({"learningRateSchedule": "constant", "decayUpdates": 3}, "decayUpdates"),
    ({"warmupUpdates": -2}, "warmupUpdates"),
])
def test_training_rejects_invalid_optimizer_settings(override: JSONObject, error: str) -> None:
    fields = _base_training_fields()
    with pytest.raises(ValueError, match=error):
        TrainingConfig.from_json({**fields, **override})


def test_model_config_validates_logit_softcap() -> None:
    cfg = ModelConfig.from_json({**_MODEL_FIELDS, "logitSoftcap": 15.0})
    assert cfg.logit_softcap == 15.0
    assert cfg.to_json()["logitSoftcap"] == 15.0
    assert cfg.to_json()["critic"] == {"layers": 1}
    with pytest.raises(ValueError, match="logitSoftcap"):
        ModelConfig.from_json({**_MODEL_FIELDS, "logitSoftcap": 0})


def test_model_config_validates_and_round_trips_character_experts() -> None:
    base = {**_MODEL_FIELDS, "sceneLayers": "[A-D] | E"}
    cfg = ModelConfig.from_json({
        **base,
        "characterExperts": {"layers": "[C-D]", "sharedWidth": 64, "expertWidth": 32},
    })
    assert cfg.character_experts is not None
    assert cfg.character_experts.layers == "CD"
    assert cfg.character_experts.shared_width == 64
    assert cfg.character_experts.expert_width == 32
    assert cfg.character_experts.characters == _ALL_CHARACTERS
    assert cfg.to_json()["characterExperts"] == {
        "layers": "CD", "sharedWidth": 64, "expertWidth": 32,
        "characters": list(_ALL_CHARACTERS),
    }

    custom_characters = ["Fool", "Ironclad"]
    dynamic = ModelConfig.from_json({
        **base,
        "characterExperts": {"layers": "D", "sharedWidth": 48, "expertWidth": 48, "characters": custom_characters},
    })
    assert dynamic.character_experts is not None
    assert dynamic.character_experts.characters == tuple(custom_characters)

    for bad, error in (
        ({"layers": "E", "sharedWidth": 32, "expertWidth": 32}, "subset of actor"),
        ({"layers": "CC", "sharedWidth": 32, "expertWidth": 32}, "distinct uppercase"),
        ({"layers": "[D-C]", "sharedWidth": 32, "expertWidth": 32}, "ascending"),
        ({"layers": "C", "sharedWidth": 0, "expertWidth": 32}, "sharedWidth"),
        ({"layers": "C", "sharedWidth": 32, "expertWidth": 0}, "expertWidth"),
        ({"layers": "C", "sharedWidth": 32, "expertWidth": 32, "characters": []}, "nonempty"),
        ({"layers": "C", "sharedWidth": 32, "expertWidth": 32, "characters": ["Ironclad", "IRONCLAD"]}, "distinct"),
        ({"layers": "C", "sharedWidth": 32, "expertWidth": 32, "characters": ["CHARACTER.IRONCLAD"]}, "identifier"),
        ({"layers": "C", "sharedWidth": 32, "expertWidth": 32, "characters": ["0"]}, "identifier"),
        ({"layers": "C", "sharedWidth": 32, "expertWidth": 32, "extra": 1}, "Unknown characterExperts"),
    ):
        with pytest.raises(ValueError, match=error):
            ModelConfig.from_json({**base, "characterExperts": bad})


def test_all_v2_model_and_training_configs_and_project_defaults_parse() -> None:
    expected_models = [
        "scene-l8-d256-v3.yaml",
        "scene-l8-d384-v2.yaml",
        "scene-l12-d384-v2.yaml",
        "scene-l12-d512-v2.yaml",
    ]
    expected_all_trainings = [
        "base.yaml",
        "distill-v3.yaml",
        "rloo-48x4-g4-v2.yaml",
        "rloo-64x4-g4-v2.yaml",
        "rloo-64x4-g4-v3.yaml",
        "rloo-64x4-pro6000.yaml",
    ]
    expected_trainings = [
        "rloo-48x4-g4-v2.yaml",
        "rloo-64x4-g4-v2.yaml",
        "rloo-64x4-g4-v3.yaml",
        "rloo-64x4-pro6000.yaml",
    ]
    assert sorted(p.name for p in (_CONFIGS / "models").glob("*.yaml")) == sorted(expected_models)
    assert sorted(p.name for p in (_CONFIGS / "training").glob("*.yaml")) == sorted(expected_all_trainings)
    assert sorted(p.name for p in (_CONFIGS / "training").glob("rloo-*.yaml")) == sorted(expected_trainings)

    defaults = preset_paths(_CONFIGS / "autospire.yaml", model=None, training=None)
    assert defaults["model"].name == "scene-l8-d256-v3.yaml"
    assert defaults["training"].name == "rloo-64x4-g4-v3.yaml"
    ModelConfig.from_json(read_config(defaults["model"]))
    TrainingConfig.from_json(read_config(defaults["training"]))

    for name in expected_models:
        ModelConfig.from_json(read_config(_CONFIGS / "models" / name))
    parsed_trainings: dict[str, TrainingConfig] = {}
    for name in expected_trainings:
        parsed_trainings[name] = TrainingConfig.from_json(read_config(_CONFIGS / "training" / name))
    distill_v3 = TrainingConfig.from_json(read_config(_CONFIGS / "training" / "distill-v3.yaml"))
    assert distill_v3.rounds == 192
    assert distill_v3.groups_per_round == 64
    assert distill_v3.group_size == 2

    g4_v2 = parsed_trainings["rloo-64x4-g4-v2.yaml"]
    assert g4_v2.rloo_options.ppo_epochs == 1
    assert g4_v2.rloo_options.max_grad_norm == pytest.approx(1.2)
    assert g4_v2.optimizer.learning_rate == pytest.approx(0.00075)
    assert g4_v2.adaptive_lr is None
    assert ModelConfig.from_json(read_config(defaults["model"])).logit_softcap == pytest.approx(24.0)

    g4_v3 = parsed_trainings["rloo-64x4-g4-v3.yaml"]
    assert g4_v3.groups_per_round == 64
    assert g4_v3.group_size == 4
    assert g4_v3.optimizer.learning_rate == pytest.approx(0.0009)
    assert g4_v3.adaptive_lr is not None
    assert g4_v3.adaptive_lr.enabled is True
    assert g4_v3.rloo_options.adaptive_lr == g4_v3.adaptive_lr
    assert g4_v3.rloo_options.ppo_epochs == 1
    assert g4_v3.rloo_options.target_kl == pytest.approx(0.02)
    assert g4_v3.rloo_options.combat_policy_share == pytest.approx(0.65)
    assert g4_v3.rloo_options.combat_terminal_mix == pytest.approx(0.15)
    assert g4_v3.rloo_options.pure_victory is False
    assert g4_v3.rloo_options.difference_grad_cap == pytest.approx(0.0)
    assert g4_v3.rloo_options.difference_enabled is False
    assert g4_v3.rloo_options.critic_lambda is None
    assert g4_v3.rloo_options.combat_lambda is None
    assert g4_v3.rloo_options.efficiency_penalty == pytest.approx(0.0)
    assert g4_v3.rloo_options.adaptive_entropy is not None
    assert g4_v3.rloo_options.adaptive_entropy.effective_targets(0.0) == pytest.approx((0.40, 0.35))
    assert g4_v3.rloo_options.adaptive_entropy.effective_targets(1.0) == pytest.approx((0.22, 0.20))


def test_v3_training_knobs_adaptive_lr_pure_victory_and_nullable_lambdas() -> None:
    from autospire.config import AdaptiveLrConfig, RLOOOptions

    fields = _base_training_fields()
    default_cfg = TrainingConfig.from_json(fields)
    assert default_cfg.adaptive_lr is None
    assert default_cfg.rloo_options.pure_victory is False
    assert default_cfg.rloo_options.efficiency_penalty == 0.0
    assert default_cfg.rloo_options.critic_lambda == pytest.approx(0.985)
    assert default_cfg.rloo_options.combat_lambda == pytest.approx(0.985)

    # Boolean and dict forms for adaptiveLr.
    assert TrainingConfig.from_json({**fields, "adaptiveLr": False}).adaptive_lr is None
    assert TrainingConfig.from_json({**fields, "adaptiveLr": True}).adaptive_lr == AdaptiveLrConfig()
    custom_lr = TrainingConfig.from_json({**fields, "adaptiveLr": {"desiredKl": 0.006, "plateauPatience": 3}})
    assert custom_lr.adaptive_lr == AdaptiveLrConfig(desired_kl=0.006, plateau_patience=3)

    # Nullable criticLambda / combatLambda & pureVictory.
    v3_opts = TrainingConfig.from_json({
        **fields,
        "criticLambda": None,
        "combatLambda": None,
        "pureVictory": True,
    }).rloo_options
    assert v3_opts.critic_lambda is None
    assert v3_opts.combat_lambda is None
    assert v3_opts.pure_victory is True

    # RLOOOptions() no-arg defaults stay intact.
    assert RLOOOptions.from_config({}) == RLOOOptions()
    assert RLOOOptions().efficiency_penalty == 0.0

    with pytest.raises(ValueError, match="adaptiveLr"):
        TrainingConfig.from_json({**fields, "adaptiveLr": "enabled"})
    with pytest.raises(ValueError, match="pureVictory"):
        TrainingConfig.from_json({**fields, "pureVictory": 1})
    with pytest.raises(ValueError, match="criticLambda"):
        TrainingConfig.from_json({**fields, "criticLambda": 1.2})
    with pytest.raises(ValueError, match="combatLambda"):
        TrainingConfig.from_json({**fields, "combatLambda": -0.1})


def test_training_config_auto_rollout_concurrency_and_ppo_epochs() -> None:
    fields = dict(read_config(_CONFIGS / "training" / "rloo-48x4-g4-v2.yaml"))
    fields.pop("rolloutConcurrency", None)
    cfg = TrainingConfig.from_json(fields)
    # 48 * 4 = 192 planned -> reserves min(64, 192 // 4) = 48 -> 144
    assert cfg.rollout_concurrency == 144
    assert cfg.rloo_options.ppo_epochs == 1
    assert cfg.rloo_options.target_kl is None

    from autospire.training.rloo_math import RLOOOptions

    opts = RLOOOptions.from_config({**fields, "ppoEpochs": 2, "targetKl": 0.015})
    assert opts.ppo_epochs == 2
    assert opts.target_kl == pytest.approx(0.015)

    with pytest.raises(ValueError, match="ppoEpochs"):
        TrainingConfig.from_json({**fields, "ppoEpochs": 0})
    with pytest.raises(ValueError, match="targetKl"):
        TrainingConfig.from_json({**fields, "targetKl": 0.0})


def test_engine_and_evaluation_configs_reject_unknown_fields() -> None:
    from autospire.config import EngineConfig, EvaluationConfig

    fields = _base_training_fields()
    engine = json_object(fields["engine"], "engine")
    evaluation = json_object(fields["evaluation"], "evaluation")

    with pytest.raises(ValueError, match="Unknown engine fields: decisionBudgt"):
        EngineConfig.from_json({**engine, "decisionBudgt": 100})
    with pytest.raises(ValueError, match="Unknown engine fields: extraEngineKey"):
        TrainingConfig.from_json({**fields, "engine": {**engine, "extraEngineKey": True}})

    with pytest.raises(ValueError, match="Unknown evaluation fields: gready"):
        EvaluationConfig.from_json({**evaluation, "gready": False})
    with pytest.raises(ValueError, match="Unknown evaluation fields: gready"):
        TrainingConfig.from_json({**fields, "evaluation": {**evaluation, "gready": False}})
    with pytest.raises(ValueError, match="Unknown evaluation.seeds fields: prefx"):
        EvaluationConfig.from_json({**evaluation, "seeds": {"prefix": "EVAL", "count": 2, "prefx": "typo"}})

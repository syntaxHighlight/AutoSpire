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

_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
_MODEL_FIELDS: JSONObject = {
    "width": 32, "heads": 4,
    "sceneLayers": "AB | C", "precision": "bfloat16", "critic": {"layers": 1},
}
_MODEL_DEFAULTS: JSONObject = {"noncombatMapDepth": 5}
_ALL_CHARACTERS = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool")


def _base_training_fields(**overrides: JSONValue) -> JSONObject:
    fields: JSONObject = {
        "rounds": 4,
        "groupsPerRound": 1,
        "groupSize": 4,
        "rolloutConcurrency": 2,
        "rolloutBatchWorkLimit": 65536,
        "trainingSeed": 20261121,
        "learningRate": 0.0003,
        "engine": {
            "fork": "vendor/spire-sim",
            "character": "Ironclad",
            "ascension": 0,
            "decisionBudget": 1500,
            "timeoutSeconds": 120,
        },
        "evaluation": {
            "everyRounds": 2,
            "seeds": ["EVAL01", "EVAL02"],
        },
    }
    fields.update(overrides)
    return fields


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


def test_project_model_is_l8_d384_v2_with_six_character_experts() -> None:
    path = preset_paths(_CONFIGS / "autospire.yaml", model=None)["model"]
    assert path.name == "scene-l8-d384-v2.yaml"
    model_fields = read_config(path)
    model = ModelConfig.from_json(model_fields)
    assert (model.width, model.heads) == (384, 6)
    assert model.precision == "bfloat16"
    assert model.critic.layers == 4
    assert model.critic.readout_layers == 1
    assert model.actor_scene_layers == "ABCDEFGH"
    assert model.successor_scene_layers == "I"
    assert model.logit_softcap == 24.0
    assert model.noncombat_map_depth == 5
    expected_model = {
        **model_fields,
        "sceneLayers": f"{model.actor_scene_layers} | {model.successor_scene_layers}",
    }
    assert model.character_experts is not None
    assert model.character_experts.layers == "ABCDEFGH"
    assert (model.character_experts.shared_width, model.character_experts.expert_width) == (384, 640)
    assert model.character_experts.characters == _ALL_CHARACTERS
    expected_model["characterExperts"] = model.character_experts.to_json()
    expected_model["critic"] = model.critic.to_json()
    assert model.to_json() == expected_model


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


def test_role_exploration_fraction_normalizes_and_rejects_legacy_role_sampling() -> None:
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

    with pytest.raises(ValueError, match="Unknown curriculum fields: roleSampling"):
        configured({"roleSampling": {}})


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


@pytest.mark.parametrize(("override", "error"), [
    ({"embeddingWidth": 48}, "Unknown model fields: embeddingWidth"),
    ({"embeddingPrecision": "bfloat16"}, "Unknown model fields: embeddingPrecision"),
    ({"feedForwardWidth": 96}, "Unknown model fields: feedForwardWidth"),
    ({"sceneVisibility": "full"}, "Unknown model fields: sceneVisibility"),
    ({"critic": {"layers": 1, "readoutHiddenWidth": 48}}, "Unknown critic fields: readoutHiddenWidth"),
    ({"critic": {"layers": 1, "hlGaussSigmaRatio": 1.25}}, "Unknown critic fields: hlGaussSigmaRatio"),
])
def test_model_rejects_removed_legacy_fields(override: JSONObject, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        ModelConfig.from_json({**_MODEL_FIELDS, **override})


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
    2, "A", " | B", "A |", "A | B | C", "Ab | C", "A, B | C",
    "[D-A] | B", "[A-D | B", "[A-d] | B", "[AB] | B", "A-D | B",
    "A | A", "AB | B", "[A-D] | D",
])
def test_scene_schedule_rejects_invalid_syntax(schedule: int | str) -> None:
    with pytest.raises(ValueError, match="sceneLayers"):
        ModelConfig.from_json({**_MODEL_FIELDS, "sceneLayers": schedule})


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


def test_project_preset_collects_full_groups_and_trains_all_three_heads() -> None:
    paths = preset_paths(_CONFIGS / "autospire.yaml", model=None, training=None)
    assert paths["model"].name == "scene-l8-d384-v2.yaml"
    assert paths["training"].name == "rloo-64x4-g4-v2.yaml"
    fields = read_config(paths["training"])
    config = TrainingConfig.from_json(fields)
    assert config.rollout_characters == _ALL_CHARACTERS
    assert config.evaluation is not None
    assert config.evaluation.every_rounds == 128
    assert config.evaluation.greedy is True
    assert len(config.evaluation.seeds) == 256
    assert config.rounds == 4096
    assert config.groups_per_round == 64 and config.group_size == 4
    assert config.rollout.concurrency == 256
    assert config.rollout.batch_size == 64
    assert config.rollout.work_limit == 131_072
    assert config.rloo_options.ppo_epochs == 1
    assert config.optimizer.learning_rate == pytest.approx(0.00075)
    assert config.optimizer.critic_learning_rate_multiplier == pytest.approx(2.5)
    assert config.optimizer.learning_rate_schedule == "constant"
    assert config.optimizer.warmup_updates == 32
    assert config.optimizer.decay_updates is None
    assert config.optimizer.min_learning_rate_ratio is None
    assert config.rloo_options.critic_lambda == pytest.approx(0.985)
    assert config.rloo_options.combat_lambda == pytest.approx(0.985)
    assert config.rloo_options.combat_policy_share == pytest.approx(0.65)
    assert config.rloo_options.max_grad_norm == pytest.approx(1.2)
    assert config.rloo_options.critic_max_grad_norm == pytest.approx(1.5)
    assert config.rloo_options.critic_trunk_grad_scale == pytest.approx(0.5)
    assert config.rloo_options.difference_grad_cap == pytest.approx(0.2)
    assert config.rloo_options.difference_min_cold_start_rounds == 128
    assert config.rloo_options.difference_anneal_rounds == 256


@pytest.mark.parametrize(("key", "value"), [
    ("maxGradNorm", 0), ("criticMaxGradNorm", 0), ("criticMaxGradNorm", False),
    ("criticTrunkGradScale", -0.1), ("criticTrunkGradScale", True), ("criticTrunkGradScale", float("inf")),
    ("unknownField", 1),
])
def test_training_rejects_invalid_credit_settings(key: str, value: JSONValue) -> None:
    fields = _base_training_fields(**{key: value})
    with pytest.raises(ValueError, match=key):
        TrainingConfig.from_json(fields)


@pytest.mark.parametrize(("key", "value"), [
    ("onlineMaximumInFlight", 16),
    ("combatPolicyWeight", 1.0),
    ("betweenCombatPolicyWeight", 1.0),
    ("criticValueWeight", 1.0),
    ("differenceWeight", 0.5),
    ("combatEntropyWeight", 0.01),
    ("betweenCombatEntropyWeight", 0.01),
    ("adamBetas", [0.9, 0.999]),
    ("adamEpsilon", 1e-8),
    ("muonMomentum", 0.95),
    ("muonNesterov", True),
    ("muonNsSteps", 5),
    ("rolloutBatchWaitMilliseconds", 2),
    ("behaviorLogProbabilityTolerance", 0.005),
    ("ppoClipEps", 0.2),
    ("advantageNormFloor", 0.02),
    ("criticRelativeLossWeight", 0.5),
    ("betaTargetEv", 0.45),
    ("floorAnnealThreshold", 0.45),
    ("efficiencyPenalty", 0.03),
    ("differenceConflictThreshold", 0.45),
    ("sceneEncoderEmaDecay", 0.98),
    ("roleSampling", {}),
])
def test_training_rejects_removed_legacy_fields(key: str, value: JSONValue) -> None:
    fields = _base_training_fields(**{key: value})
    with pytest.raises(ValueError, match=f"Unknown training fields: {key}"):
        TrainingConfig.from_json(fields)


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
        "scene-l8-d384-v2.yaml",
        "scene-l12-d384-v2.yaml",
        "scene-l12-d512-v2.yaml",
    ]
    expected_all_trainings = [
        "base.yaml",
        "rloo-48x4-g4-v2.yaml",
        "rloo-64x4-g4-v2.yaml",
        "rloo-64x4-pro6000.yaml",
    ]
    expected_trainings = [
        "rloo-48x4-g4-v2.yaml",
        "rloo-64x4-g4-v2.yaml",
        "rloo-64x4-pro6000.yaml",
    ]
    assert sorted(p.name for p in (_CONFIGS / "models").glob("*.yaml")) == sorted(expected_models)
    assert sorted(p.name for p in (_CONFIGS / "training").glob("*.yaml")) == sorted(expected_all_trainings)
    assert sorted(p.name for p in (_CONFIGS / "training").glob("rloo-*.yaml")) == sorted(expected_trainings)

    defaults = preset_paths(_CONFIGS / "autospire.yaml", model=None, training=None)
    assert defaults["model"].name == "scene-l8-d384-v2.yaml"
    assert defaults["training"].name == "rloo-64x4-g4-v2.yaml"
    ModelConfig.from_json(read_config(defaults["model"]))
    TrainingConfig.from_json(read_config(defaults["training"]))

    for name in expected_models:
        ModelConfig.from_json(read_config(_CONFIGS / "models" / name))
    parsed_trainings: dict[str, TrainingConfig] = {}
    for name in expected_trainings:
        parsed_trainings[name] = TrainingConfig.from_json(read_config(_CONFIGS / "training" / name))

    g4_v2 = parsed_trainings["rloo-64x4-g4-v2.yaml"]
    assert g4_v2.rloo_options.ppo_epochs == 1
    assert g4_v2.rloo_options.max_grad_norm == pytest.approx(1.2)
    assert g4_v2.optimizer.learning_rate == pytest.approx(0.00075)
    assert ModelConfig.from_json(read_config(defaults["model"])).logit_softcap == pytest.approx(24.0)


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

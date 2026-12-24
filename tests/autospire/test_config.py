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
_TRAINING_FIXTURE = Path(__file__).with_name("fixtures") / "rloo.json"
_MODEL_FIELDS: JSONObject = {
    "width": 32, "heads": 4,
    "sceneLayers": "AB | C", "precision": "bfloat16", "critic": {"layers": 1, "hlGaussSigmaRatio": 1.25},
}
_MODEL_DEFAULTS: JSONObject = {"noncombatMapDepth": 2}
_ALL_CHARACTERS = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool")


def test_omitted_defaults_match_explicit_values_in_json() -> None:
    implicit = ModelConfig.from_json(_MODEL_FIELDS)
    explicit = ModelConfig.from_json({**_MODEL_FIELDS, **_MODEL_DEFAULTS})
    assert implicit.to_json() == explicit.to_json() == {**_MODEL_FIELDS, **_MODEL_DEFAULTS}
    assert implicit.noncombat_map_depth == 2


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
    fields = read_config(_TRAINING_FIXTURE)
    TrainingConfig.from_json({**fields, "differenceGradCap": 0.2})
    TrainingConfig.from_json({**fields, "differenceGradCap": 0.0})
    with pytest.raises(ValueError, match="differenceGradCap"):
        TrainingConfig.from_json({**fields, "differenceGradCap": -0.1})
    with pytest.raises(ValueError, match="differenceGradCap"):
        TrainingConfig.from_json({**fields, "differenceGradCap": True})


def test_training_budget_uses_selected_device_and_honors_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import torch

    fields = read_config(_CONFIGS / "training/rloo-32x4-l4.yaml")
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


def test_project_model_has_eight_layers_and_six_character_experts() -> None:
    path = preset_paths(_CONFIGS / "autospire.yaml", model=None)["model"]
    model_fields = read_config(path)
    model = ModelConfig.from_json(model_fields)
    assert (model.width, model.heads) == (256, 8)
    assert model.critic.layers == 4
    assert model.critic.hl_gauss_sigma_ratio == 1.25
    assert model.actor_scene_layers == "ABCDEFGH"
    assert model.successor_scene_layers == "I"
    expected_model = {
        **model_fields,
        "sceneLayers": f"{model.actor_scene_layers} | {model.successor_scene_layers}",
    }
    assert model.character_experts is not None
    assert model.character_experts.layers == "EFGH"
    assert model.character_experts.characters == _ALL_CHARACTERS
    expected_model["characterExperts"] = model.character_experts.to_json()
    assert model.to_json() == expected_model


def test_training_preset_round_trip(tmp_path: Path) -> None:
    training_fields = read_config(_CONFIGS / "training/rloo-32x4-l4.yaml")
    yaml_cfg = TrainingConfig.from_json(training_fields)
    path = tmp_path / "rloo.json"
    path.write_text(json.dumps(training_fields), encoding="utf-8")
    json_cfg = TrainingConfig.from_json(read_config(path))
    assert yaml_cfg.optimizer_configuration() == json_cfg.optimizer_configuration()


def test_generated_evaluation_seeds_match_the_explicit_list() -> None:
    fields = read_config(_CONFIGS / "training/rloo-32x4-l4.yaml")
    explicit = TrainingConfig.from_json({
        **fields, "evaluation": {"everyRounds": 2, "seeds": [f"EVAL{index:02d}" for index in range(1, 65)]},
    })
    generated = TrainingConfig.from_json({
        **fields, "evaluation": {"everyRounds": 2, "seeds": {"prefix": "EVAL", "count": 64}},
    })
    assert generated.evaluation == explicit.evaluation


def test_rollout_character_order_and_curriculum_normalization() -> None:
    fields = read_config(_TRAINING_FIXTURE)
    default = TrainingConfig.from_json(fields)
    single = TrainingConfig.from_json({**fields, "rolloutCharacters": ["Ironclad"]})
    mixed = {**fields, "rolloutCharacters": ["Silent", "Ironclad"]}
    fixed = TrainingConfig.from_json(mixed)
    settings: JSONObject = {"maxAscension": 10, "promotionWinRate": 0.5}
    adaptive = TrainingConfig.from_json({**mixed, "curriculum": settings})
    explicit = TrainingConfig.from_json({**mixed, "curriculum": {
        **settings, "retentionFraction": 0.25, "frontierMinFraction": 0.5, "consecutivePasses": 2,
    }})

    assert default.rollout_characters == single.rollout_characters == ("Ironclad",)
    assert fixed.rollout_characters == ("Silent", "Ironclad")
    assert fixed.curriculum is None
    assert adaptive.curriculum is not None
    assert adaptive.curriculum == explicit.curriculum


def test_role_sampling_normalizes_settings() -> None:
    fields = read_config(_TRAINING_FIXTURE)

    def configured(settings: JSONObject) -> TrainingConfig:
        return TrainingConfig.from_json({**fields, "curriculum": {"promotionWinRate": 0.5, **settings}})

    disabled = configured({})
    disabled_explicitly = configured({"roleSampling": None})
    enabled = configured({"roleSampling": {}})
    explicit_defaults: JSONObject = {"explorationFraction": 0.25, "groupsPerWindow": 8}
    enabled_explicitly = configured({"roleSampling": explicit_defaults})

    assert disabled.curriculum is not None
    assert disabled.curriculum == disabled_explicitly.curriculum
    assert disabled.curriculum.role_sampling is None
    assert "roleSampling" not in disabled.curriculum.to_json()
    assert enabled.curriculum is not None
    assert enabled.curriculum == enabled_explicitly.curriculum
    assert enabled.curriculum.role_sampling is not None
    assert enabled.curriculum.role_sampling.exploration_fraction == 0.25
    assert enabled.curriculum.role_sampling.groups_per_window == 8
    assert enabled.curriculum.to_json()["roleSampling"] == explicit_defaults


@pytest.mark.parametrize(("sampling", "error"), [
    (False, "roleSampling"),
    ({"explorationFraction": 0}, "explorationFraction"),
    ({"explorationFraction": 1.1}, "explorationFraction"),
    ({"explorationFraction": True}, "explorationFraction"),
    ({"groupsPerWindow": 1}, "groupsPerWindow"),
    ({"groupsPerWindow": 2.0}, "groupsPerWindow"),
])
def test_training_rejects_invalid_role_sampling_settings(sampling: JSONValue, error: str) -> None:
    fields = read_config(_TRAINING_FIXTURE)
    curriculum = {"promotionWinRate": 0.5, "roleSampling": sampling}
    with pytest.raises(ValueError, match=error):
        TrainingConfig.from_json({**fields, "curriculum": curriculum})


@pytest.mark.parametrize("characters", [[], "Silent", ["Ironclad", "Ironclad"], ["Unknown"], [False]])
def test_training_rejects_an_invalid_rollout_character_list(characters: JSONValue) -> None:
    with pytest.raises(ValueError, match="rolloutCharacters"):
        TrainingConfig.from_json({**read_config(_TRAINING_FIXTURE), "rolloutCharacters": characters})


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
    fields = read_config(_TRAINING_FIXTURE)
    curriculum = {"promotionWinRate": 0.5, **settings} if settings else settings
    with pytest.raises(ValueError, match=error):
        TrainingConfig.from_json({**fields, "curriculum": curriculum})


def test_curriculum_requires_evaluation_and_respects_initial_ascension() -> None:
    fields = read_config(_TRAINING_FIXTURE)
    engine = json_object(fields["engine"], "engine")
    adaptive = {**fields, "curriculum": {"maxAscension": 2, "promotionWinRate": 0.5}}
    with pytest.raises(ValueError, match="configured evaluation"):
        TrainingConfig.from_json({**adaptive, "evaluation": None})
    with pytest.raises(ValueError, match="initial ascension"):
        TrainingConfig.from_json({**adaptive, "engine": {**engine, "ascension": 3}})


def test_model_config_round_trips_shared_layer_width_and_critic_readout(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_text(json.dumps({
        **_MODEL_FIELDS, "feedForwardWidth": 96, "critic": {"layers": 2, "readoutHiddenWidth": 72, "hlGaussSigmaRatio": 0.8},
    }))
    raw = read_config(path)
    model = ModelConfig.from_json(raw)
    assert model.to_json() == {**raw, **_MODEL_DEFAULTS}


def test_critic_config_uses_defaults_for_omitted_fields() -> None:
    model = ModelConfig.from_json({**_MODEL_FIELDS, "critic": {}})
    assert model.to_json() == {**_MODEL_FIELDS, **_MODEL_DEFAULTS, "critic": {"layers": 4, "hlGaussSigmaRatio": 1.25}}


def test_model_round_trips_independent_embedding_and_critic_settings() -> None:
    model = {
        **_MODEL_FIELDS, **_MODEL_DEFAULTS,
        "embeddingWidth": 48,
        "embeddingPrecision": "bfloat16",
        "noncombatMapDepth": 3,
        "critic": {"layers": 1, "readoutHiddenWidth": 48, "readoutLayers": 2, "hlGaussSigmaRatio": 2.0},
    }
    assert ModelConfig.from_json(model).to_json() == model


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
    fields = read_config(_TRAINING_FIXTURE)
    default = TrainingConfig.from_json(fields)
    assert default.optimizer_configuration()["weightDecay"] == 0.01

    updated = TrainingConfig.from_json({
        **fields,
        "adamBetas": [0.85, 0.97],
        "adamEpsilon": 1e-7,
        "muonMomentum": 0.9,
        "muonNesterov": False,
        "muonNsSteps": 4,
        "weightDecay": 0.005,
        "learningRateSchedule": "cosine",
        "warmupUpdates": 3,
        "decayUpdates": 15,
        "minLearningRateRatio": 0.1,
    })
    assert updated.optimizer_configuration() == {
        "learningRate": 0.0003,
        "adamBetas": [0.85, 0.97], "adamEpsilon": 1e-7,
        "weightDecay": 0.005,
        "muonMomentum": 0.9, "muonNesterov": False, "muonNsSteps": 4,
        "learningRateSchedule": "cosine", "warmupUpdates": 3, "decayUpdates": 15, "minLearningRateRatio": 0.1,
    }


def test_project_preset_collects_full_groups_and_trains_all_three_heads() -> None:
    fields = read_config(preset_paths(_CONFIGS / "autospire.yaml", training=None)["training"])
    config = TrainingConfig.from_json(fields)
    assert config.rollout_characters == _ALL_CHARACTERS
    assert config.evaluation is not None
    assert config.evaluation.every_rounds == 128
    assert len(config.evaluation.seeds) == 64
    assert fields["groupsPerRound"] == 32 and fields["groupSize"] == 4
    assert fields["rolloutConcurrency"] == fields["onlineMaximumInFlight"] == 128
    assert fields["rolloutBatchSize"] == 64
    assert fields["rolloutBatchWaitMilliseconds"] == 4
    assert fields["learningRateSchedule"] == "constant"
    assert fields["warmupUpdates"] == 32
    assert "decayUpdates" not in fields
    assert "minLearningRateRatio" not in fields
    assert fields["criticAuxWeight"] == 0.25
    assert fields["maxGradNorm"] == 3.0 and fields["criticMaxGradNorm"] == 1.5
    assert fields["criticTrunkGradScale"] == 0.5
    assert fields["betweenCombatEntropyWeight"] == 0.006
    assert fields["differenceWeight"] == 1.0
    assert fields["differenceGradCap"] == 0.2
    assert fields["sceneEncoderEmaDecay"] == 0.98


@pytest.mark.parametrize(("key", "value"), [
    ("maxGradNorm", 0), ("criticMaxGradNorm", 0), ("criticMaxGradNorm", False),
    ("criticTrunkGradScale", -0.1), ("criticTrunkGradScale", True), ("criticTrunkGradScale", float("inf")),
    ("criticValueWeight", 0), ("criticValueWeight", -0.1),
    ("unknownField", 1),
])
def test_training_rejects_invalid_credit_settings(key: str, value: JSONValue) -> None:
    fields = {**read_config(_TRAINING_FIXTURE), key: value}
    with pytest.raises(ValueError, match=key):
        TrainingConfig.from_json(fields)


def test_evaluation_avoids_training_seed_namespace() -> None:
    fields = read_config(_TRAINING_FIXTURE)
    with pytest.raises(ValueError, match="held-out"):
        TrainingConfig.from_json({
            **fields, "evaluation": {"everyRounds": 2, "seeds": {"prefix": "grp-", "count": 1}},
        })


@pytest.mark.parametrize(("override", "error"), [
    ({"feedForwardWidth": 0}, "feedForwardWidth"),
    ({"embeddingWidth": 0}, "embeddingWidth"),
    ({"embeddingPrecision": "float16"}, "embeddingPrecision"),
    ({"historyWidth": 31, "historyHeads": 2}, "historyWidth"),
    ({"critic": True}, "critic must be an object"),
    ({"critic": {"layers": -1}}, "layers"),
    ({"critic": {"hlGaussSigmaRatio": 0}}, "hlGaussSigmaRatio"),
    ({"critic": {"hlGaussSigmaRatio": True}}, "hlGaussSigmaRatio"),
    ({"critic": {"hlGaussSigmaRatio": float("nan")}}, "hlGaussSigmaRatio"),
    ({"critic": {"readoutHiddenWidth": 0}}, "readoutHiddenWidth"),
])
def test_model_rejects_invalid_critic_or_model_dimensions(override: JSONObject, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        ModelConfig.from_json({**_MODEL_FIELDS, **override})


@pytest.mark.parametrize(("override", "error"), [
    ({"adamBetas": [0.9]}, "adamBetas"),
    ({"adamBetas": [1, 0.98]}, "adamBetas"),
    ({"adamEpsilon": 0}, "adamEpsilon"),
    ({"adamEpsilon": 1e-50}, "adamEpsilon"),
    ({"muonMomentum": 1.0}, "muonMomentum"),
    ({"weightDecay": -0.01}, "weightDecay"),
    ({"learningRateSchedule": "cosine"}, "decayUpdates"),
    ({"learningRateSchedule": "linear", "decayUpdates": 3, "minLearningRateRatio": 1.1}, "minLearningRateRatio"),
    ({"learningRateSchedule": "constant", "decayUpdates": 3}, "decayUpdates"),
    ({"warmupUpdates": -2}, "warmupUpdates"),
])
def test_training_rejects_invalid_optimizer_settings(override: JSONObject, error: str) -> None:
    fields = read_config(_TRAINING_FIXTURE)
    with pytest.raises(ValueError, match=error):
        TrainingConfig.from_json({**fields, **override})


def test_model_config_validates_logit_softcap_and_critic_bins() -> None:
    cfg = ModelConfig.from_json({**_MODEL_FIELDS, "logitSoftcap": 15.0, "critic": {"bins": 31}})
    assert cfg.logit_softcap == 15.0
    assert cfg.critic.bins == 31
    assert cfg.to_json()["logitSoftcap"] == 15.0
    assert cfg.to_json()["critic"] == {"layers": 4, "bins": 31, "hlGaussSigmaRatio": 1.25}
    with pytest.raises(ValueError, match="logitSoftcap"):
        ModelConfig.from_json({**_MODEL_FIELDS, "logitSoftcap": 0})
    with pytest.raises(ValueError, match="bins"):
        ModelConfig.from_json({**_MODEL_FIELDS, "critic": {"bins": 1}})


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


def test_all_four_hardware_targeted_model_and_training_configs_parse() -> None:
    expected_models = [
        "scene-l8-d256-l4.yaml",
        "scene-l12-d384-5090.yaml",
        "scene-l16-d384-a100.yaml",
        "scene-l16-d512-pro6000.yaml",
    ]
    expected_trainings = [
        "rloo-32x4-a100.yaml",
        "rloo-32x4-l4.yaml",
        "rloo-48x4-5090.yaml",
        "rloo-48x4-g4.yaml",
        "rloo-64x4-pro6000.yaml",
    ]
    assert sorted(p.name for p in (_CONFIGS / "models").glob("*.yaml")) == sorted(expected_models)
    assert sorted(p.name for p in (_CONFIGS / "training").glob("rloo-*.yaml")) == sorted(expected_trainings)
    for name in expected_models:
        ModelConfig.from_json(read_config(_CONFIGS / "models" / name))
    for name in expected_trainings:
        TrainingConfig.from_json(read_config(_CONFIGS / "training" / name))


def test_training_config_auto_rollout_concurrency_and_ppo_epochs() -> None:
    fields = dict(read_config(_CONFIGS / "training" / "rloo-48x4-5090.yaml"))
    fields.pop("rolloutConcurrency", None)
    cfg = TrainingConfig.from_json(fields)
    # 48 * 4 = 192 planned -> reserves min(64, 192 // 4) = 48 -> 144
    assert cfg.rollout_concurrency == 144

    from autospire.training.rloo_math import RLOOOptions

    opts = RLOOOptions.from_config(fields)
    assert opts.ppo_epochs == 2
    assert opts.target_kl == pytest.approx(0.015)

    with pytest.raises(ValueError, match="ppoEpochs"):
        TrainingConfig.from_json({**fields, "ppoEpochs": 0})
    with pytest.raises(ValueError, match="targetKl"):
        TrainingConfig.from_json({**fields, "targetKl": 0.0})

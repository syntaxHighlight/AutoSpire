import json
from dataclasses import replace
from pathlib import Path

import pytest

from autospire.config import (
    MOONLIGHT_MUON_KIND,
    ModelConfig,
    TrainingConfig,
    read_config,
)
from autospire.json_types import JSONObject, JSONValue, json_object

_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
_ADAM_TRAINING = Path(__file__).with_name("fixtures") / "rloo.json"
_MODEL_FIELDS: JSONObject = {
    "width": 32, "heads": 4, "historySlots": 4, "historyLayers": 1,
    "sceneLayers": "AB | B", "precision": "bfloat16",
}
_DEFAULT_V8_FIELDS: JSONObject = {"embeddingNormalization": "rmsnorm", "noncombatMapDepth": 2}


def test_omitted_v8_defaults_match_explicit_values_in_json_and_experiment_identity() -> None:
    training = TrainingConfig.from_json(read_config(_ADAM_TRAINING))
    implicit = ModelConfig.from_json(_MODEL_FIELDS)
    explicit = ModelConfig.from_json({**_MODEL_FIELDS, **_DEFAULT_V8_FIELDS})
    assert implicit.to_json() == explicit.to_json() == {**_MODEL_FIELDS, **_DEFAULT_V8_FIELDS}
    assert implicit.embedding_normalization == "rmsnorm"
    assert implicit.noncombat_map_depth == 2
    assert training.experiment_id(implicit) == training.experiment_id(explicit)


@pytest.mark.parametrize("settings", [
    {"noncombatMapDepth": 0},
    {"noncombatMapDepth": 3},
    {"embeddingNormalization": "none"},
])
def test_v8_model_settings_round_trip_and_affect_experiment_identity(settings: JSONObject) -> None:
    training = TrainingConfig.from_json(read_config(_ADAM_TRAINING))
    default = ModelConfig.from_json(_MODEL_FIELDS)
    model = ModelConfig.from_json({**_MODEL_FIELDS, **settings})
    serialized = model.to_json()
    assert serialized == {**_MODEL_FIELDS, **_DEFAULT_V8_FIELDS, **settings}
    assert ModelConfig.from_json(serialized).to_json() == serialized
    assert training.experiment_id(model) != training.experiment_id(default)


@pytest.mark.parametrize(("override", "error"), [
    ({"noncombatMapDepth": -1}, "noncombatMapDepth"),
    ({"noncombatMapDepth": True}, "noncombatMapDepth"),
    ({"noncombatMapDepth": 1.5}, "noncombatMapDepth"),
    ({"noncombatMapDepth": 2**31}, "int32"),
    ({"embeddingNormalization": "layernorm"}, "embeddingNormalization"),
    ({"compression": {"width": 32}}, "Unknown model fields: compression"),
])
def test_model_rejects_invalid_v8_or_removed_settings(override: JSONObject, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        ModelConfig.from_json({**_MODEL_FIELDS, **override})


def test_difference_grad_cap_normalizes_defaults_and_affects_experiment_identity() -> None:
    model = ModelConfig.from_json(_MODEL_FIELDS)
    fields = read_config(_ADAM_TRAINING)
    default = TrainingConfig.from_json(fields)
    explicit = TrainingConfig.from_json({**fields, "differenceGradCap": 0.2})
    disabled = TrainingConfig.from_json({**fields, "differenceGradCap": 0.0})
    higher = TrainingConfig.from_json({**fields, "differenceGradCap": 0.5})
    assert default.experiment_id(model) == explicit.experiment_id(model)
    assert disabled.experiment_id(model) != default.experiment_id(model)
    assert higher.experiment_id(model) != default.experiment_id(model)
    with pytest.raises(ValueError, match="differenceGradCap"):
        TrainingConfig.from_json({**fields, "differenceGradCap": -0.1})
    with pytest.raises(ValueError, match="differenceGradCap"):
        TrainingConfig.from_json({**fields, "differenceGradCap": True})


def test_yaml_and_json_configurations_load_the_same_values(tmp_path: Path) -> None:
    yaml_path = tmp_path / "training.yaml"
    json_path = tmp_path / "training.json"
    yaml_path.write_text(
        "# Execution budget\n"
        "trainingMemoryBudgetMiB: 12288\n"
        "trainingSeed: 18446744073709551615\n"
        "learningRate: 3e-4\n"
        "profileDeviceMemory: false\n"
        "evaluation:\n"
        "  seeds: [ON, '0010', '😀']\n"
        "adaptiveRollout: null\n",
    )
    json_path.write_text(
        '{"trainingMemoryBudgetMiB":12288,"trainingSeed":18446744073709551615,'
        r'"learningRate":3e-4,"profileDeviceMemory":false,'
        r'"evaluation":{"seeds":["ON","0010","\uD83D\uDE00"]},"adaptiveRollout":null}',
    )
    expected: JSONObject = {
        "trainingMemoryBudgetMiB": 12288,
        "trainingSeed": 2**64 - 1,
        "learningRate": 0.0003,
        "profileDeviceMemory": False,
        "evaluation": {"seeds": ["ON", "0010", "😀"]},
        "adaptiveRollout": None,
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


def test_retained_model_preset_round_trips() -> None:
    fields = read_config(_CONFIGS / "models/scene-20m-mingru-critic.yaml")
    model = ModelConfig.from_json(fields)
    assert model.to_json() == {**fields, "sceneLayers": f"{model.actor_scene_layers} | {model.successor_scene_layers}"}


def test_critic_preset_keeps_the_same_training_identity_in_yaml_and_json(tmp_path: Path) -> None:
    model = ModelConfig.from_json(read_config(_CONFIGS / "models/scene-20m-mingru-critic.yaml"))
    assert model.critic is not None
    fields = read_config(_CONFIGS / "training/rloo-critic.yaml")
    yaml = TrainingConfig.from_json(fields)
    path = tmp_path / "rloo-critic.json"
    path.write_text(json.dumps(fields), encoding="utf-8")
    equivalent = TrainingConfig.from_json(read_config(path))
    assert yaml.optimizer_configuration() == equivalent.optimizer_configuration()
    assert yaml.optimizer_configuration()["kind"] == MOONLIGHT_MUON_KIND
    assert yaml.experiment_id(model) == equivalent.experiment_id(model)


def test_omitted_act_pool_has_the_explicit_standard_training_identity() -> None:
    model = ModelConfig.from_json(_MODEL_FIELDS)
    fields = read_config(_ADAM_TRAINING)
    engine = dict(json_object(fields["engine"], "engine"))
    explicit = TrainingConfig.from_json(fields)
    engine.pop("actPool")
    default = TrainingConfig.from_json({**fields, "engine": engine})
    assert default.engine["actPool"] == "standard_unlocked"
    assert default.experiment_id(model) == explicit.experiment_id(model)
    profile = TrainingConfig.from_json({**fields, "engine": {**engine, "actPool": "native_profile"}})
    assert profile.engine["actPool"] == "native_profile"
    assert profile.experiment_id(model) != explicit.experiment_id(model)


def test_generated_evaluation_seeds_match_the_explicit_list_and_experiment_identity() -> None:
    model = ModelConfig.from_json(read_config(_CONFIGS / "models/scene-20m-mingru-critic.yaml"))
    fields = read_config(_CONFIGS / "training/rloo-critic.yaml")
    explicit = TrainingConfig.from_json({
        **fields, "evaluation": {"everyRounds": 2, "seeds": [f"EVAL{index:02d}" for index in range(1, 65)]},
    })
    generated = TrainingConfig.from_json({
        **fields, "evaluation": {"everyRounds": 2, "seeds": {"prefix": "EVAL", "count": 64}},
    })
    assert generated.evaluation == explicit.evaluation
    assert generated.experiment_id(model) == explicit.experiment_id(model)


def test_rollout_character_order_and_curriculum_affect_training_identity() -> None:
    fields = read_config(_ADAM_TRAINING)
    model = ModelConfig.from_json(_MODEL_FIELDS)
    default = TrainingConfig.from_json(fields)
    single = TrainingConfig.from_json({**fields, "rolloutCharacters": ["Ironclad"]})
    mixed = {**fields, "rolloutCharacters": ["Silent", "Ironclad"]}
    fixed = TrainingConfig.from_json(mixed)
    settings: JSONObject = {"maxAscension": 10, "promotionWinRate": 0.5}
    adaptive = TrainingConfig.from_json({**mixed, "curriculum": settings})
    explicit = TrainingConfig.from_json({**mixed, "curriculum": {
        **settings, "retentionFraction": 0.25, "frontierMinFraction": 0.5, "consecutivePasses": 2,
    }})
    higher_floor = TrainingConfig.from_json({**mixed, "curriculum": {**settings, "frontierMinFraction": 0.6}})

    assert default.rollout_characters == single.rollout_characters == ("Ironclad",)
    assert fixed.rollout_characters == ("Silent", "Ironclad")
    assert fixed.curriculum is None
    assert adaptive.curriculum is not None
    assert adaptive.curriculum == explicit.curriculum
    assert default.experiment_id(model) == single.experiment_id(model)
    assert adaptive.experiment_id(model) == explicit.experiment_id(model)
    assert adaptive.experiment_id(model) != higher_floor.experiment_id(model)
    assert len({default.experiment_id(model), fixed.experiment_id(model), adaptive.experiment_id(model)}) == 3
    assert fixed.experiment_id(model) != TrainingConfig.from_json({
        **mixed, "rolloutCharacters": ["Ironclad", "Silent"],
    }).experiment_id(model)


def test_role_sampling_normalizes_settings_and_affects_training_identity() -> None:
    fields = read_config(_ADAM_TRAINING)
    model = ModelConfig.from_json(_MODEL_FIELDS)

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
    assert disabled.experiment_id(model) == disabled_explicitly.experiment_id(model)
    assert enabled.curriculum is not None
    assert enabled.curriculum == enabled_explicitly.curriculum
    assert enabled.curriculum.role_sampling is not None
    assert enabled.curriculum.role_sampling.exploration_fraction == 0.25
    assert enabled.curriculum.role_sampling.groups_per_window == 8
    assert enabled.curriculum.to_json()["roleSampling"] == explicit_defaults
    assert enabled.experiment_id(model) == enabled_explicitly.experiment_id(model)
    assert enabled.experiment_id(model) != disabled.experiment_id(model)
    assert enabled.experiment_id(model) != configured({
        "roleSampling": {"explorationFraction": 1},
    }).experiment_id(model)
    assert enabled.experiment_id(model) != configured({
        "roleSampling": {"groupsPerWindow": 2},
    }).experiment_id(model)


@pytest.mark.parametrize(("sampling", "error"), [
    (False, "roleSampling"),
    ({"explorationFraction": 0}, "explorationFraction"),
    ({"explorationFraction": 1.1}, "explorationFraction"),
    ({"explorationFraction": True}, "explorationFraction"),
    ({"groupsPerWindow": 1}, "groupsPerWindow"),
    ({"groupsPerWindow": 2.0}, "groupsPerWindow"),
])
def test_training_rejects_invalid_role_sampling_settings(sampling: JSONValue, error: str) -> None:
    fields = read_config(_ADAM_TRAINING)
    curriculum = {"promotionWinRate": 0.5, "roleSampling": sampling}
    with pytest.raises(ValueError, match=error):
        TrainingConfig.from_json({**fields, "curriculum": curriculum})


@pytest.mark.parametrize("characters", [[], "Silent", ["Ironclad", "Ironclad"], ["Unknown"], [False]])
def test_training_rejects_an_invalid_rollout_character_list(characters: JSONValue) -> None:
    with pytest.raises(ValueError, match="rolloutCharacters"):
        TrainingConfig.from_json({**read_config(_ADAM_TRAINING), "rolloutCharacters": characters})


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
    fields = read_config(_ADAM_TRAINING)
    curriculum = {"promotionWinRate": 0.5, **settings} if settings else settings
    with pytest.raises(ValueError, match=error):
        TrainingConfig.from_json({**fields, "curriculum": curriculum})


def test_curriculum_requires_evaluation_and_standard_pool_and_respects_initial_ascension() -> None:
    fields = read_config(_ADAM_TRAINING)
    engine = json_object(fields["engine"], "engine")
    adaptive = {**fields, "curriculum": {"maxAscension": 2, "promotionWinRate": 0.5}}
    with pytest.raises(ValueError, match="configured evaluation"):
        TrainingConfig.from_json({**adaptive, "evaluation": None})
    with pytest.raises(ValueError, match="standard_unlocked"):
        TrainingConfig.from_json({**adaptive, "engine": {**engine, "actPool": "native_profile"}})
    with pytest.raises(ValueError, match="initial ascension"):
        TrainingConfig.from_json({**adaptive, "engine": {**engine, "ascension": 3}})


def test_model_config_round_trips_shared_layer_width_and_critic_readout(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_text(json.dumps({
        **_MODEL_FIELDS, "feedForwardWidth": 96, "critic": {"layers": 0, "readoutHiddenWidth": 72},
    }))
    raw = read_config(path)
    model = ModelConfig.from_json(raw)
    training = TrainingConfig.from_json(read_config(_ADAM_TRAINING))
    assert model.to_json() == {**raw, **_DEFAULT_V8_FIELDS}
    assert training.experiment_id(model) != training.experiment_id(ModelConfig.from_json(_MODEL_FIELDS))


def test_critic_config_uses_defaults_for_omitted_fields() -> None:
    model = ModelConfig.from_json({**_MODEL_FIELDS, "critic": {}})
    assert model.to_json() == {**_MODEL_FIELDS, **_DEFAULT_V8_FIELDS, "critic": {"layers": 1}}


def test_model_round_trips_independent_embedding_history_and_critic_settings() -> None:
    model = {
        **_MODEL_FIELDS,
        "embeddingWidth": 48,
        "embeddingPrecision": "bfloat16",
        "embeddingNormalization": "none",
        "noncombatMapDepth": 3,
        "historyWidth": 128,
        "historyHeads": 4,
        "critic": {"layers": 1, "readoutHiddenWidth": 48, "readoutLayers": 2},
    }
    assert ModelConfig.from_json(model).to_json() == model


def test_scene_schedule_keeps_execution_order_and_shared_layer_names() -> None:
    model = ModelConfig.from_json({**_MODEL_FIELDS, "sceneLayers": " ABCABC   DE|  DE "})
    assert model.to_json()["sceneLayers"] == "ABCABCDE | DE"
    assert model.actor_scene_layers == "ABCABCDE"
    assert model.scene_layers == 8
    assert model.successor_scene_layers == "DE"


def test_scene_schedule_expands_ranges_without_changing_experiment_identity(tmp_path: Path) -> None:
    path = tmp_path / "model.yaml"
    path.write_text('sceneLayers: "[A-D][A-B] Z | [C-D] [Z-Z]"\n', encoding="utf-8")
    shorthand = ModelConfig.from_json({**_MODEL_FIELDS, **read_config(path)})
    expanded = ModelConfig.from_json({**_MODEL_FIELDS, "sceneLayers": "ABCDABZ | CDZ"})
    training = TrainingConfig.from_json(read_config(_ADAM_TRAINING))

    assert shorthand == expanded
    assert replace(expanded, scene_schedule="[A-D]ABZ | [C-D]Z") == expanded
    assert shorthand.to_json()["sceneLayers"] == "ABCDABZ | CDZ"
    assert training.experiment_id(shorthand) == training.experiment_id(expanded)


@pytest.mark.parametrize("schedule", [
    2, "A", " | B", "A |", "A | B | C", "Ab | C", "A, B | C",
    "[D-A] | B", "[A-D | B", "[A-d] | B", "[AB] | B", "A-D | B",
])
def test_scene_schedule_rejects_invalid_syntax(schedule: int | str) -> None:
    with pytest.raises(ValueError, match="sceneLayers"):
        ModelConfig.from_json({**_MODEL_FIELDS, "sceneLayers": schedule})


def test_training_writes_optimizer_parameters_and_schedule_to_checkpoint_contract() -> None:
    fields = read_config(_ADAM_TRAINING)
    updated = TrainingConfig.from_json({
        **fields,
        "optimizer": "muon",
        "adamBetas": [0.85, 0.97],
        "adamEpsilon": 1e-7,
        "adamBiasCorrection": True,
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
        "kind": MOONLIGHT_MUON_KIND, "learningRate": 0.0003,
        "beta1": 0.85, "beta2": 0.97, "epsilon": 1e-7, "biasCorrection": True,
        "weightDecay": 0.005,
        "momentum": 0.9, "nesterov": False, "nsSteps": 4,
        "learningRateSchedule": "cosine", "warmupUpdates": 3, "decayUpdates": 15, "minLearningRateRatio": 0.1,
    }


def test_muon_implicit_shared_decay_keeps_experiment_identity() -> None:
    model = ModelConfig.from_json(read_config(_CONFIGS / "models/scene-20m-mingru-critic.yaml"))
    fields = read_config(_CONFIGS / "training/rloo-critic.yaml")
    before = TrainingConfig.from_json(fields)
    after = TrainingConfig.from_json({key: value for key, value in fields.items() if key != "weightDecay"})
    assert before.optimizer_configuration() == after.optimizer_configuration()
    assert before.experiment_id(model) == after.experiment_id(model)


def test_explicit_new_defaults_preserve_experiment_and_checkpoint_identity() -> None:
    model = ModelConfig.from_json(read_config(_CONFIGS / "models/scene-20m-mingru-critic.yaml"))
    fields = read_config(_ADAM_TRAINING)
    default = TrainingConfig.from_json(fields)
    explicit = TrainingConfig.from_json({
        **fields, "adamBetas": [0.9, 0.999], "adamEpsilon": 1e-8, "adamBiasCorrection": False,
        "learningRateSchedule": "constant", "warmupUpdates": 0, "criticValueReduction": "perDecision",
        "criticWarmupRounds": 0, "combatCreditWeight": 0.5, "betweenCombatCreditWeight": 0.5,
    })
    assert explicit.optimizer_configuration() == default.optimizer_configuration()
    assert explicit.experiment_id(model) == default.experiment_id(model)


@pytest.mark.parametrize(("override", "error"), [
    ({"feedForwardWidth": 0}, "feedForwardWidth"),
    ({"embeddingWidth": 0}, "embeddingWidth"),
    ({"embeddingPrecision": "float16"}, "embeddingPrecision"),
    ({"historyWidth": 31, "historyHeads": 2}, "historyWidth"),
    ({"critic": True}, "critic must be an object"),
    ({"critic": {"layers": -1}}, "layers"),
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
    ({"muonMomentum": 0.9}, "Muon"),
    ({"optimizer": "muon", "weightDecay": -0.01}, "weightDecay"),
    ({"learningRateSchedule": "cosine"}, "decayUpdates"),
    ({"learningRateSchedule": "linear", "decayUpdates": 3, "minLearningRateRatio": 1.1}, "minLearningRateRatio"),
    ({"learningRateSchedule": "constant", "decayUpdates": 3}, "decayUpdates"),
    ({"warmupUpdates": -2}, "warmupUpdates"),
])
def test_training_rejects_invalid_optimizer_settings(override: JSONObject, error: str) -> None:
    fields = read_config(_ADAM_TRAINING)
    with pytest.raises(ValueError, match=error):
        TrainingConfig.from_json({**fields, **override})


def test_critic_target_is_part_of_only_critic_experiment_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire import config

    identities: list[JSONObject] = []

    def capture_identity(namespace: str, value: JSONObject) -> str:
        identities.append(value)
        return namespace

    monkeypatch.setattr(config, "content_id", capture_identity)
    training = TrainingConfig.from_json(read_config(_ADAM_TRAINING))
    training.experiment_id(ModelConfig.from_json(_MODEL_FIELDS))
    training.experiment_id(ModelConfig.from_json({**_MODEL_FIELDS, "critic": {}}))
    assert "critic_target" not in identities[0]
    assert identities[1]["critic_target"] == "hl-gauss-td-lambda-v2"


def test_model_config_validates_logit_softcap_and_critic_bins() -> None:
    cfg = ModelConfig.from_json({**_MODEL_FIELDS, "logitSoftcap": 15.0, "critic": {"bins": 31}})
    assert cfg.logit_softcap == 15.0
    assert cfg.critic is not None and cfg.critic.bins == 31
    assert cfg.to_json()["logitSoftcap"] == 15.0
    assert cfg.to_json()["critic"] == {"layers": 1, "bins": 31}
    with pytest.raises(ValueError, match="logitSoftcap"):
        ModelConfig.from_json({**_MODEL_FIELDS, "logitSoftcap": 0})
    with pytest.raises(ValueError, match="bins"):
        ModelConfig.from_json({**_MODEL_FIELDS, "critic": {"bins": 1}})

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
from autospire.presets import preset_paths

_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
_TRAINING_FIXTURE = Path(__file__).with_name("fixtures") / "rloo.json"
_MODEL_FIELDS: JSONObject = {
    "width": 32, "heads": 4, "historySlots": 4, "historyLayers": 1,
    "sceneLayers": "AB | C", "precision": "bfloat16", "critic": {"layers": 1},
}
_DEFAULT_V8_FIELDS: JSONObject = {"noncombatMapDepth": 2}
_ALL_CHARACTERS = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool")


def test_omitted_v8_defaults_match_explicit_values_in_json() -> None:
    implicit = ModelConfig.from_json(_MODEL_FIELDS)
    explicit = ModelConfig.from_json({**_MODEL_FIELDS, **_DEFAULT_V8_FIELDS})
    assert implicit.to_json() == explicit.to_json() == {**_MODEL_FIELDS, **_DEFAULT_V8_FIELDS}
    assert implicit.noncombat_map_depth == 2


@pytest.mark.parametrize("settings", [
    {"noncombatMapDepth": 0},
    {"noncombatMapDepth": 3},
])
def test_v8_model_settings_round_trip(settings: JSONObject) -> None:
    model = ModelConfig.from_json({**_MODEL_FIELDS, **settings})
    serialized = model.to_json()
    assert serialized == {**_MODEL_FIELDS, **_DEFAULT_V8_FIELDS, **settings}
    assert ModelConfig.from_json(serialized).to_json() == serialized


@pytest.mark.parametrize(("override", "error"), [
    ({"noncombatMapDepth": -1}, "noncombatMapDepth"),
    ({"noncombatMapDepth": True}, "noncombatMapDepth"),
    ({"noncombatMapDepth": 1.5}, "noncombatMapDepth"),
    ({"noncombatMapDepth": 2**31}, "int32"),
    ({"unknownField": 1}, "Unknown model fields: unknownField"),
])
def test_model_rejects_invalid_v8_or_unknown_settings(override: JSONObject, error: str) -> None:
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

    fields = read_config(_CONFIGS / "training/rloo-all-characters.yaml")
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
    for total_mib, expected in ((8192, 6963), (23034, 19578), (40960, 34816)):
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


def test_project_model_has_twelve_layers_and_six_character_experts() -> None:
    path = preset_paths(_CONFIGS / "autospire.yaml", model=None)["model"]
    model_fields = read_config(path)
    model = ModelConfig.from_json(model_fields)
    assert (model.width, model.heads) == (256, 8)
    assert model.actor_scene_layers == "ABCDEFGHIJKL"
    assert model.successor_scene_layers == "M"
    expected_model = {
        **model_fields,
        "sceneLayers": f"{model.actor_scene_layers} | {model.successor_scene_layers}",
    }
    assert model.character_experts is not None
    assert model.character_experts.layers == "GHIJKL"
    assert model.character_experts.characters == _ALL_CHARACTERS
    expected_model["characterExperts"] = model.character_experts.to_json()
    assert model.to_json() == expected_model


def test_training_preset_round_trip(tmp_path: Path) -> None:
    training_fields = read_config(_CONFIGS / "training/rloo-all-characters.yaml")
    yaml_cfg = TrainingConfig.from_json(training_fields)
    path = tmp_path / "rloo.json"
    path.write_text(json.dumps(training_fields), encoding="utf-8")
    json_cfg = TrainingConfig.from_json(read_config(path))
    assert yaml_cfg.optimizer_configuration() == json_cfg.optimizer_configuration()
    assert yaml_cfg.optimizer_configuration()["kind"] == MOONLIGHT_MUON_KIND


def test_act_pool_is_fixed_to_standard_unlocked() -> None:
    fields = read_config(_TRAINING_FIXTURE)
    engine = dict(json_object(fields["engine"], "engine"))
    engine.pop("actPool")
    default = TrainingConfig.from_json({**fields, "engine": engine})
    assert default.engine["actPool"] == "standard_unlocked"
    with pytest.raises(ValueError, match="standard_unlocked"):
        TrainingConfig.from_json({**fields, "engine": {**engine, "actPool": "native_profile"}})


def test_generated_evaluation_seeds_match_the_explicit_list() -> None:
    fields = read_config(_CONFIGS / "training/rloo-all-characters.yaml")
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
        **_MODEL_FIELDS, "feedForwardWidth": 96, "critic": {"layers": 2, "readoutHiddenWidth": 72},
    }))
    raw = read_config(path)
    model = ModelConfig.from_json(raw)
    assert model.to_json() == {**raw, **_DEFAULT_V8_FIELDS}


def test_critic_config_uses_defaults_for_omitted_fields() -> None:
    model = ModelConfig.from_json({**_MODEL_FIELDS, "critic": {}})
    assert model.to_json() == {**_MODEL_FIELDS, **_DEFAULT_V8_FIELDS, "critic": {"layers": 1}}


def test_model_round_trips_independent_embedding_history_and_critic_settings() -> None:
    model = {
        **_MODEL_FIELDS,
        "embeddingWidth": 48,
        "embeddingPrecision": "bfloat16",
        "noncombatMapDepth": 3,
        "historyWidth": 128,
        "historyHeads": 4,
        "critic": {"layers": 1, "readoutHiddenWidth": 48, "readoutLayers": 2},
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
    assert default.optimizer_configuration()["kind"] == MOONLIGHT_MUON_KIND
    assert default.optimizer_configuration()["weightDecay"] == 0.01

    updated = TrainingConfig.from_json({
        **fields,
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


@pytest.mark.parametrize(("bootstrap", "period", "expected"), [
    (0, 0, "GGGGGGGG"),
    (0, 1, "RRRRRRRR"),
    (2, 0, "RRGGGGGG"),
    (2, 3, "RRGGRGGR"),
    (0, 4, "GGGRGGGR"),
])
def test_credit_schedule_uses_absolute_round_after_resume(bootstrap: int, period: int, expected: str) -> None:
    fields = {
        **read_config(_TRAINING_FIXTURE), "rounds": 8, "bootstrapRounds": bootstrap,
        "rlooEveryRounds": period, "gaeHorizon": 7, "rolloutConcurrency": 3,
    }
    config = TrainingConfig.from_json(fields)
    assert config.gae_horizon == 7
    modes = ["gae" if kind == "G" else "rloo" for kind in expected]
    assert [config.credit_mode(n) for n in range(1, 9)] == modes
    restored = TrainingConfig.from_json(json.loads(json.dumps(config.fields)))
    assert [restored.credit_mode(n) for n in range(5, 9)] == modes[4:]


def test_default_credit_schedule_is_pure_rloo() -> None:
    config = TrainingConfig.from_json(read_config(_TRAINING_FIXTURE))
    assert config.gae_horizon == 192
    assert config.credit_mode(1) == config.credit_mode(4) == "rloo"
    with pytest.raises(ValueError, match="round"):
        config.credit_mode(0)


def test_project_preset_trains_both_modes_without_auxiliary_loss() -> None:
    fields = read_config(preset_paths(_CONFIGS / "autospire.yaml", training=None)["training"])
    config = TrainingConfig.from_json(fields)
    assert config.rollout_characters == _ALL_CHARACTERS
    assert config.evaluation is not None
    assert config.evaluation["everyRounds"] == 128
    assert len(config.evaluation["seeds"]) == 64
    assert config.gae_horizon == 192
    assert config.credit_mode(1) == config.credit_mode(32) == "rloo"
    assert config.credit_mode(33) == config.credit_mode(39) == "gae"
    assert config.credit_mode(40) == "rloo"
    assert fields["groupsPerRound"] == 16 and fields["groupSize"] == 4
    assert fields.get("differenceWeight", 0) == 0


@pytest.mark.parametrize(("key", "value"), [
    ("bootstrapRounds", -1), ("bootstrapRounds", True),
    ("rlooEveryRounds", -1), ("rlooEveryRounds", 1.5), ("rlooEveryRounds", False),
    ("gaeHorizon", 0), ("gaeHorizon", -1), ("gaeHorizon", True),
    ("criticValueWeight", 0), ("criticValueWeight", -0.1),
    ("unknownField", 1),
])
def test_training_rejects_invalid_credit_settings(key: str, value: JSONValue) -> None:
    fields = {**read_config(_TRAINING_FIXTURE), "rlooEveryRounds": 0, key: value}
    with pytest.raises(ValueError, match=key):
        TrainingConfig.from_json(fields)


@pytest.mark.parametrize("prefix", ["grp-", "gae-"])
def test_evaluation_avoids_both_training_seed_namespaces(prefix: str) -> None:
    fields = read_config(_TRAINING_FIXTURE)
    with pytest.raises(ValueError, match="held-out"):
        TrainingConfig.from_json({
            **fields, "evaluation": {"everyRounds": 2, "seeds": {"prefix": prefix, "count": 1}},
        })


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
    ({"optimizer": "adam"}, "optimizer"),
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
    assert cfg.to_json()["critic"] == {"layers": 1, "bins": 31}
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

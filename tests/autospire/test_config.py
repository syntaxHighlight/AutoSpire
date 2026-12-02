import json
from pathlib import Path

import pytest

from autospire.config import ModelConfig, TrainingConfig, read_config
from autospire.json_types import JSONObject

_CONFIGS = Path(__file__).resolve().parents[2] / "configs"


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


@pytest.mark.parametrize("preset", ["scene.json", "scene-40m.json", "scene-20m-mingru.yaml", "scene-20m-mingru-critic.yaml"])
def test_retained_model_presets_round_trip(preset: str) -> None:
    fields = read_config(_CONFIGS / "models" / preset)
    model = ModelConfig.from_json(fields)
    assert model.to_json() == fields


def test_critic_preset_keeps_the_same_training_identity_in_yaml_and_json(tmp_path: Path) -> None:
    model = ModelConfig.from_json(read_config(_CONFIGS / "models/scene-20m-mingru-critic.yaml"))
    assert model.critic is not None
    fields = read_config(_CONFIGS / "training/rloo-critic.yaml")
    yaml = TrainingConfig.from_json(fields)
    path = tmp_path / "rloo-critic.json"
    path.write_text(json.dumps(fields), encoding="utf-8")
    equivalent = TrainingConfig.from_json(read_config(path))
    assert yaml.optimizer_configuration() == equivalent.optimizer_configuration()
    assert yaml.experiment_id(model) == equivalent.experiment_id(model)


def test_model_config_round_trips_explicit_scene_and_critic_widths(tmp_path: Path) -> None:
    fields = read_config(_CONFIGS / "models/scene.json")
    path = tmp_path / "model.json"
    path.write_text(
        '{"width":32,"heads":4,"historySlots":4,"historyLayers":1,"sceneLayers":2,'
        '"feedForwardWidth":96,"precision":"bfloat16","critic":{"width":48,"heads":3,"layers":0,"hiddenWidth":72}}',
    )
    raw = read_config(path)
    model = ModelConfig.from_json(raw)
    training = TrainingConfig.from_json(read_config(_CONFIGS / "training/rloo.json"))
    assert model.to_json() == raw
    assert training.experiment_id(model) != training.experiment_id(ModelConfig.from_json(fields))


def test_critic_config_uses_defaults_for_omitted_fields() -> None:
    fields = read_config(_CONFIGS / "models/scene.json")
    model = ModelConfig.from_json({**fields, "critic": {}})
    assert model.to_json() == {**fields, "critic": {"width": 64, "heads": 2, "layers": 1, "hiddenWidth": 128}}


def test_model_round_trips_independent_embedding_history_and_head_settings() -> None:
    model = {
        **read_config(_CONFIGS / "models/scene.json"),
        "embeddingWidth": 48,
        "embeddingPrecision": "bfloat16",
        "embeddingNormalization": "rmsnorm",
        "historyWidth": 128,
        "historyHeads": 4,
        "historyFeedForwardWidth": 240,
        "policyHeadHiddenWidth": 64,
        "policyHeadLayers": 2,
        "successorHeadHiddenWidth": 112,
        "successorHeadLayers": 1,
        "critic": {
            "width": 64, "heads": 2, "layers": 1, "hiddenWidth": 128,
            "transformerFeedForwardWidth": 96, "readoutHiddenWidth": 48, "readoutLayers": 2,
        },
    }
    assert ModelConfig.from_json(model).to_json() == model


def test_training_writes_optimizer_parameters_and_schedule_to_checkpoint_contract() -> None:
    fields = read_config(_CONFIGS / "training/rloo.json")
    updated = TrainingConfig.from_json({
        **fields,
        "optimizer": "muon",
        "muonLearningRate": 0.09,
        "adamBetas": [0.85, 0.97],
        "adamEpsilon": 1e-7,
        "adamBiasCorrection": True,
        "muonMomentum": 0.9,
        "muonWeightDecay": 0.02,
        "muonNesterov": False,
        "muonNsSteps": 4,
        "adamWWeightDecay": 0.005,
        "learningRateSchedule": "cosine",
        "warmupUpdates": 3,
        "decayUpdates": 15,
        "minLearningRateRatio": 0.1,
    })
    assert updated.optimizer_configuration() == {
        "kind": "muon", "learningRate": 0.09, "adamWLearningRate": 0.0003,
        "beta1": 0.85, "beta2": 0.97, "epsilon": 1e-7, "biasCorrection": True,
        "weightDecay": 0.005, "muonWeightDecay": 0.02,
        "momentum": 0.9, "nesterov": False, "nsSteps": 4,
        "learningRateSchedule": "cosine", "warmupUpdates": 3, "decayUpdates": 15, "minLearningRateRatio": 0.1,
    }


def test_explicit_new_defaults_preserve_experiment_and_checkpoint_identity() -> None:
    model = ModelConfig.from_json(read_config(_CONFIGS / "models/scene-20m-mingru-critic.yaml"))
    fields = read_config(_CONFIGS / "training/rloo.json")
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
    ({"policyHeadLayers": -1}, "policyHeadLayers"),
    ({"critic": True}, "critic must be an object"),
    ({"critic": {"width": 63, "heads": 2}}, "critic"),
    ({"critic": {"layers": -1}}, "layers"),
    ({"critic": {"hiddenWidth": 0}}, "hiddenWidth"),
])
def test_model_rejects_invalid_critic_or_scene_width(override: JSONObject, error: str) -> None:
    fields = read_config(_CONFIGS / "models/scene.json")
    with pytest.raises(ValueError, match=error):
        ModelConfig.from_json({**fields, **override})


@pytest.mark.parametrize(("override", "error"), [
    ({"adamBetas": [0.9]}, "adamBetas"),
    ({"adamBetas": [1, 0.98]}, "adamBetas"),
    ({"adamEpsilon": 0}, "adamEpsilon"),
    ({"adamEpsilon": 1e-50}, "adamEpsilon"),
    ({"muonMomentum": 0.9}, "Muon"),
    ({"learningRateSchedule": "cosine"}, "decayUpdates"),
    ({"learningRateSchedule": "linear", "decayUpdates": 3, "minLearningRateRatio": 1.1}, "minLearningRateRatio"),
    ({"learningRateSchedule": "constant", "decayUpdates": 3}, "decayUpdates"),
    ({"warmupUpdates": -2}, "warmupUpdates"),
])
def test_training_rejects_invalid_optimizer_settings(override: JSONObject, error: str) -> None:
    fields = read_config(_CONFIGS / "training/rloo.json")
    with pytest.raises(ValueError, match=error):
        TrainingConfig.from_json({**fields, **override})

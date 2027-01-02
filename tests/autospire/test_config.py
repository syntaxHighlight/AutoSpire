import json
from dataclasses import replace
from pathlib import Path

import pytest

from autospire.config import (
    CurriculumConfig,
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
    "sceneLayers": "AB", "precision": "bfloat16", "critic": {"layers": 1},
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


def test_training_budget_uses_selected_device_and_honors_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import torch

    fields = read_config(_CONFIGS / "training/ppo-256x1-g4-v8.yaml")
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
    for total_mib, expected in (
        (8192, 5529),
        (23034, 17403),
        (32607, 25061),
        (40960, 31744),
        (97250, 76776),
    ):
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


def test_project_model_is_l12_d512_v8_with_hl_gauss_critic_and_character_experts() -> None:
    path = preset_paths(_CONFIGS / "autospire.yaml", model=None)["model"]
    assert path.name == "scene-l12-d512-v8.yaml"
    model_fields = read_config(path)
    model = ModelConfig.from_json(model_fields)
    assert (model.width, model.heads) == (512, 8)
    assert model.precision == "bfloat16"
    assert model.critic.layers == 2
    assert model.critic.readout_layers == 1
    assert model.critic.hl_gauss_bins == 128
    assert model.critic.value_min == pytest.approx(-0.5)
    assert model.critic.value_max == pytest.approx(9.5)
    assert model.critic.hl_gauss_sigma_ratio == pytest.approx(0.75)
    assert model.critic.stop_gradient is False
    assert model.critic.trunk_grad_scale == pytest.approx(0.2)
    assert model.critic.value_loss_weight == pytest.approx(0.5)
    assert model.critic.macro_value_loss_weight == pytest.approx(0.5)
    assert model.critic.win_aux_weight == pytest.approx(0.25)
    assert model.critic.hp_aux_weight == pytest.approx(0.10)
    assert model.actor_scene_layers == "ABCDEFGHIJKL"
    assert model.logit_softcap == 24.0
    assert model.scene_logit_softcaps == {"combat": 14.0, "card_select": 8.0, "map": 10.0, "meta": 10.0}
    assert model.group_logit_softcap == pytest.approx(10.0)
    assert model.noncombat_map_depth == 5
    assert model.character_experts is not None
    assert model.character_experts.layers == "ABCDEFGHIJKL"
    assert (model.character_experts.shared_width, model.character_experts.expert_width) == (1024, 1024)
    assert model.character_experts.characters == _ALL_CHARACTERS
    assert ModelConfig.from_json(model.to_json()) == model


def test_training_preset_round_trip(tmp_path: Path) -> None:
    training_fields = read_config(_CONFIGS / "training/ppo-256x1-g4-v8.yaml")
    yaml_cfg = TrainingConfig.from_json(training_fields)
    path = tmp_path / "rloo.json"
    path.write_text(json.dumps(training_fields), encoding="utf-8")
    json_cfg = TrainingConfig.from_json(read_config(path))
    assert yaml_cfg.optimizer_configuration() == json_cfg.optimizer_configuration()


def test_generated_evaluation_seeds_match_the_explicit_list() -> None:
    fields = read_config(_CONFIGS / "training/ppo-256x1-g4-v8.yaml")
    explicit = TrainingConfig.from_json({
        **fields, "evaluation": {"everyRounds": 2, "seeds": [f"EVAL{index:02d}" for index in range(1, 65)]},
    })
    generated = TrainingConfig.from_json({
        **fields, "evaluation": {"everyRounds": 2, "seeds": {"prefix": "EVAL", "count": 64}},
    })
    assert generated.evaluation == explicit.evaluation


def test_rollout_character_order_and_fixed_ascensions() -> None:
    fields = _base_training_fields()
    default = TrainingConfig.from_json(fields)
    assert default.rollout_characters == ("Ironclad",)
    assert default.rollout_ascensions == {"Ironclad": 9}
    mixed = TrainingConfig.from_json({
        **fields, "rolloutCharacters": ["Silent", "Ironclad"],
        "rolloutAscensions": {"Ironclad": 10, "Silent": 0},
    })
    assert mixed.rollout_characters == ("Silent", "Ironclad")
    assert mixed.rollout_ascensions == {"Silent": 0, "Ironclad": 10}


def test_curriculum_is_optional_and_independent_of_fixed_ascensions() -> None:
    fields = _base_training_fields(rolloutAscensions={"Ironclad": 8})
    enabled = TrainingConfig.from_json({**fields, "curriculum": {}})
    assert enabled.curriculum is not None
    assert enabled.curriculum.to_json() == {
        "initialAscension": 0, "maxAscension": 10,
        "frontierFraction": 0.55, "previousFraction": 0.20, "previewFraction": 0.15, "retentionFraction": 0.10,
        "promotionWinRate": 0.55, "forcePromotionWinRate": 0.85, "consecutivePasses": 2,
    }
    for disabled in (fields, {**fields, "curriculum": None, "evaluation": None}):
        fixed = TrainingConfig.from_json(disabled)
        assert fixed.curriculum is None
        assert fixed.rollout_ascensions == enabled.rollout_ascensions == {"Ironclad": 8}
        assert fixed.rloo_options == enabled.rloo_options


@pytest.mark.parametrize("evaluation", [None, {"everyRounds": 1, "greedy": False, "seeds": ["eval"]}])
def test_curriculum_requires_greedy_evaluation(evaluation: JSONValue) -> None:
    with pytest.raises(ValueError, match="curriculum.*greedy"):
        TrainingConfig.from_json(_base_training_fields(curriculum={}, evaluation=evaluation))


def test_curriculum_four_buckets_and_backoff_settings_round_trip() -> None:
    fields: JSONObject = {
        "initialAscension": 3, "maxAscension": 8,
        "frontierFraction": 0.5, "previousFraction": 0.25, "previewFraction": 0.15, "retentionFraction": 0.1,
        "promotionWinRate": 1.0, "forcePromotionWinRate": 1.0, "consecutivePasses": 1,
        "cooldownRounds": 16, "backoffWinRate": 0.08, "backoffRecoveryWinRate": 0.16,
        "backoffEvalDrop": 0.2, "backoffMinVerified": 32,
    }
    settings = TrainingConfig.from_json(_base_training_fields(curriculum=fields)).curriculum
    assert settings is not None
    assert settings.to_json() == fields
    assert CurriculumConfig.from_json(settings.to_json()) == settings
    # Omitting forcePromotionWinRate when promotionWinRate > 0.85 elevates it cleanly.
    omitted = {k: v for k, v in fields.items() if k != "forcePromotionWinRate"}
    assert CurriculumConfig.from_json(omitted) == settings
    with pytest.raises(ValueError, match="forcePromotionWinRate"):
        CurriculumConfig.from_json({"promotionWinRate": 0.6, "forcePromotionWinRate": 0.5})
    assert CurriculumConfig.from_json({
        "frontierFraction": 1, "previousFraction": 0, "previewFraction": 0, "retentionFraction": 0,
    }).frontier_fraction == 1


@pytest.mark.parametrize(("settings", "error"), [
    (False, "curriculum must be an object"),
    ({"maxAscension": 11}, "maxAscension"),
    ({"initialAscension": -1}, "initialAscension"),
    ({"maxAscension": 4, "initialAscension": 5}, "initialAscension.*maxAscension"),
    ({"promotionWinRate": 0}, "promotionWinRate"),
    ({"promotionWinRate": 1.1}, "promotionWinRate"),
    ({"minCriticEv": 0.15}, "Unknown curriculum fields"),
    ({"retentionFraction": 1}, "sum to 1"),
    ({"retentionFraction": -0.1}, "retentionFraction"),
    ({"frontierFraction": 0, "previousFraction": 0.5, "previewFraction": 0.25, "retentionFraction": 0.25}, "frontierFraction"),
    ({"frontierFraction": 0.6, "previousFraction": 0.2, "previewFraction": 0.2, "retentionFraction": 0.1}, "sum to 1"),
    ({"cooldownRounds": -1}, "cooldownRounds"),
    ({"backoffWinRate": 0.3, "backoffRecoveryWinRate": 0.2}, "backoffRecoveryWinRate"),
    ({"backoffEvalDrop": 0}, "backoffEvalDrop"),
    ({"backoffMinVerified": 0}, "backoffMinVerified"),
    ({"consecutivePasses": 0}, "consecutivePasses"),
    ({"consecutivePasses": True}, "consecutivePasses"),
    ({"roleExplorationFraction": 0.25}, "Unknown curriculum fields"),
])
def test_training_rejects_invalid_curriculum_parameters(settings: JSONValue, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        TrainingConfig.from_json(_base_training_fields(curriculum=settings))


@pytest.mark.parametrize("levels", [
    {}, [], {"Defect": 9}, {"Ironclad": 9, "Silent": 10}, {"Ironclad": 11},
    {"Ironclad": -1}, {"Ironclad": False}, {"Ironclad": 9.5},
])
def test_training_rejects_invalid_ascensions(levels: JSONValue) -> None:
    with pytest.raises(ValueError, match="rolloutAscensions"):
        TrainingConfig.from_json(_base_training_fields(rolloutAscensions=levels))


@pytest.mark.parametrize("characters", [[], "Silent", ["Ironclad", "Ironclad"], ["Unknown"], [False]])
def test_training_rejects_an_invalid_rollout_character_list(characters: JSONValue) -> None:
    with pytest.raises(ValueError, match="rolloutCharacters"):
        TrainingConfig.from_json(_base_training_fields(rolloutCharacters=characters))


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


def test_scene_schedule_keeps_execution_order() -> None:
    model = ModelConfig.from_json({**_MODEL_FIELDS, "sceneLayers": " ABCABC   DE "})
    assert model.to_json()["sceneLayers"] == "ABCABCDE"
    assert model.actor_scene_layers == "ABCABCDE"
    assert model.scene_layers == 8


def test_scene_schedule_expands_ranges(tmp_path: Path) -> None:
    path = tmp_path / "model.yaml"
    path.write_text('sceneLayers: "[A-D][A-B] Z [X-X]"\n', encoding="utf-8")
    shorthand = ModelConfig.from_json({**_MODEL_FIELDS, **read_config(path)})
    expanded = ModelConfig.from_json({**_MODEL_FIELDS, "sceneLayers": "ABCDABZX"})

    assert shorthand == expanded
    assert replace(expanded, scene_schedule="[A-D]ABZX") == expanded
    assert shorthand.to_json()["sceneLayers"] == "ABCDABZX"


@pytest.mark.parametrize("schedule", [
    2, "", " | B", "A |", "A | B", "A | B | C", "Ab", "A, B",
    "[D-A]", "[A-D", "[A-d]", "[AB]", "A-D",
])
def test_scene_schedule_rejects_invalid_syntax(schedule: int | str) -> None:
    with pytest.raises(ValueError, match="sceneLayers"):
        ModelConfig.from_json({**_MODEL_FIELDS, "sceneLayers": schedule})


def test_model_config_rejects_unknown_fields() -> None:
    base = {**_MODEL_FIELDS, "sceneLayers": "[A-D]"}
    with pytest.raises(ValueError, match="Unknown model fields: unknownModelField"):
        ModelConfig.from_json({**base, "unknownModelField": True})
    with pytest.raises(ValueError, match="Unknown critic fields: unknownCriticField"):
        ModelConfig.from_json({**base, "critic": {"layers": 1, "unknownCriticField": 4}})


def test_default_project_config_passes_rl_validation() -> None:
    from autospire.config import validate_rl_training_config

    defaults = preset_paths(_CONFIGS / "autospire.yaml", model=None, training=None)
    assert defaults["model"].name == "scene-l12-d512-v8.yaml"
    assert defaults["training"].name == "ppo-256x1-g4-v8.yaml"

    model = ModelConfig.from_json(read_config(defaults["model"]))
    training = TrainingConfig.from_json(read_config(defaults["training"]))
    validate_rl_training_config(model, training)

    with pytest.raises(ValueError, match="Unknown training fields: unknownTrainingKnob"):
        TrainingConfig.from_json({**_base_training_fields(), "unknownTrainingKnob": 0.2})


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


def test_project_preset_collects_full_groups_and_uses_v8_defaults() -> None:
    paths = preset_paths(_CONFIGS / "autospire.yaml", model=None, training=None)
    assert paths["model"].name == "scene-l12-d512-v8.yaml"
    assert paths["training"].name == "ppo-256x1-g4-v8.yaml"
    fields = read_config(paths["training"])
    config = TrainingConfig.from_json(fields)
    assert config.rollout_characters == _ALL_CHARACTERS
    assert config.curriculum == CurriculumConfig()
    assert config.evaluation is not None
    assert config.evaluation.every_rounds == 64
    assert config.evaluation.greedy is True
    assert len(config.evaluation.seeds) == 256
    assert config.rounds == 4096
    assert config.groups_per_round == 256 and config.group_size == 1
    assert config.rollout_ascensions == {name: 10 for name in _ALL_CHARACTERS}
    assert config.rollout.concurrency == 256
    assert config.rollout.batch_size == 128
    assert config.rollout.work_limit == 262_144
    assert config.rloo_options.ppo_epochs == 1
    assert config.rloo_options.target_kl == pytest.approx(0.015)
    assert config.optimizer.learning_rate == pytest.approx(0.00004)
    assert config.optimizer.critic_learning_rate == pytest.approx(0.00006)
    assert config.checkpoint_archive_every_rounds == 1024
    assert config.optimizer.learning_rate_schedule == "adaptive_kl"
    assert config.optimizer.warmup_updates == 32
    assert config.optimizer.decay_updates is None
    assert config.optimizer.min_learning_rate_ratio is None
    assert config.optimizer.adaptive_kl_target == pytest.approx(0.0035)
    assert config.optimizer.adaptive_kl_min_learning_rate == pytest.approx(0.000015)
    assert config.optimizer.adaptive_kl_max_learning_rate == pytest.approx(0.00009)
    assert config.optimizer.adaptive_kl_factor == pytest.approx(1.08)
    assert config.optimizer.adaptive_kl_increase_factor == pytest.approx(1.03)
    assert config.optimizer.adaptive_kl_ema_decay == pytest.approx(0.85)
    assert config.optimizer.adaptive_kl_cooldown_rounds == 8
    assert config.optimizer.adaptive_kl_increase_patience == 4
    assert config.restart_fraction == pytest.approx(0.25)
    assert config.rewards.progress_scale == pytest.approx(0.5)
    assert config.rewards.macro_progress_scale == pytest.approx(0.15)
    assert config.rewards.effective_macro_progress_scale == pytest.approx(0.15)
    assert config.rewards.pbrs_scale == pytest.approx(0.0)
    assert config.rloo_options.critic_warmup_rounds == 0
    assert config.rloo_options.gamma == pytest.approx(1.0)
    assert config.rloo_options.gae_lambda == pytest.approx(0.99)
    assert config.rloo_options.macro_gae_lambda == pytest.approx(0.97)
    assert config.rloo_options.monte_carlo_mix == pytest.approx(0.0)
    assert config.rloo_options.strategic_monte_carlo_mix == pytest.approx(0.15)
    assert config.rloo_options.tail_barrier_weight == pytest.approx(0.005)
    assert config.rloo_options.tail_uniform_mass == pytest.approx(0.02)
    assert config.rloo_options.proximal_weight_clip == pytest.approx(2.0)
    assert config.rloo_options.advantage_std_floor == pytest.approx(0.1)
    assert config.rloo_options.max_grad_norm == pytest.approx(1.2)
    assert config.rloo_options.critic_max_grad_norm == pytest.approx(1.5)
    assert config.rloo_options.update_minibatches == 4
    assert config.rloo_options.ppo_clip_eps == pytest.approx(0.2)
    assert config.rloo_options.combat_entropy_weight == pytest.approx(0.005)
    assert config.rloo_options.between_combat_entropy_weight == pytest.approx(0.003)
    assert config.rloo_options.ema_decay == pytest.approx(0.999)
    assert config.rewards.floor_reward == pytest.approx(0.02)
    assert config.rewards.act1_boss_reward == pytest.approx(0.10)
    assert config.rewards.act2_boss_reward == pytest.approx(0.50)
    assert config.rewards.act3_first_boss_reward == pytest.approx(1.50)
    assert config.rewards.victory_reward == pytest.approx(8.00)
    assert config.rewards.progress_scale == pytest.approx(0.5)
    assert config.rewards.macro_progress_scale == pytest.approx(0.15)
    assert config.rewards.pbrs_scale == pytest.approx(0.0)
    assert config.rewards.withhold_progress_until_win is False


@pytest.mark.parametrize(("key", "value"), [
    ("maxGradNorm", 0), ("criticMaxGradNorm", 0), ("criticMaxGradNorm", False),
    ("gamma", 1.01), ("gaeLambda", 1.01), ("monteCarloMix", 1.1),
    ("advantageStdFloor", 0), ("emaDecay", 1.1), ("betweenEntropyCeiling", 0),
    ("combatEntropyWeight", -0.05), ("betweenCombatEntropyWeight", float("nan")),
    ("ppoClipEps", 0), ("criticWarmupRounds", -1),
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
    ({"learningRateSchedule": "cosine_restarts"}, "decayUpdates"),
    ({"learningRateSchedule": "linear", "decayUpdates": 3, "minLearningRateRatio": 1.1}, "minLearningRateRatio"),
    ({"learningRateSchedule": "constant", "decayUpdates": 3}, "decayUpdates"),
    ({"learningRateSchedule": "adaptive_kl", "decayUpdates": 3}, "decayUpdates"),
    ({"learningRateSchedule": "constant", "adaptiveKlTarget": 0.006}, "adaptiveKl"),
    ({"learningRateSchedule": "adaptive_kl", "adaptiveKlTarget": 0}, "adaptiveKlTarget"),
    ({"learningRateSchedule": "adaptive_kl", "adaptiveKlFactor": 1.0}, "adaptiveKlFactor"),
    ({"learningRateSchedule": "adaptive_kl", "adaptiveKlEmaDecay": 1.0}, "adaptiveKlEmaDecay"),
    ({"learningRateSchedule": "adaptive_kl", "adaptiveKlEmaDecay": -0.1}, "adaptiveKlEmaDecay"),
    ({"learningRateSchedule": "adaptive_kl", "learningRate": 0.001, "adaptiveKlMinLearningRate": 0.002}, "adaptiveKlMinLearningRate"),
    ({"learningRateSchedule": "adaptive_kl", "learningRate": 0.001, "adaptiveKlMaxLearningRate": 0.0005}, "adaptiveKlMaxLearningRate"),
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
    base = {**_MODEL_FIELDS, "sceneLayers": "[A-D]"}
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
        ({"layers": "E", "sharedWidth": 32, "expertWidth": 32}, "subset of sceneLayers"),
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


def test_all_presets_parse() -> None:
    for path in (_CONFIGS / "models").glob("*.yaml"):
        ModelConfig.from_json(read_config(path))
    for path in (_CONFIGS / "training").glob("*.yaml"):
        TrainingConfig.from_json(read_config(path))


def test_fixed_credit_settings_are_configurable() -> None:
    from autospire.config import RLOOOptions

    assert RLOOOptions.from_config({}) == RLOOOptions()
    opts = TrainingConfig.from_json(_base_training_fields(
        gamma=0.99, gaeLambda=0.95, macroGaeLambda=0.92, monteCarloMix=0.1,
        strategicMonteCarloMix=0.25, advantageStdFloor=0.2,
        combatEntropyWeight=0, betweenCombatEntropyWeight=0, tailBarrierWeight=0.01,
        tailUniformMass=0.05, proximalWeightClip=3.0,
        emaDecay=0.995, ppoClipEps=0.1, criticWarmupRounds=3,
    )).rloo_options
    assert opts.gamma == pytest.approx(0.99)
    assert opts.gae_lambda == pytest.approx(0.95)
    assert opts.macro_gae_lambda == pytest.approx(0.92)
    assert opts.monte_carlo_mix == pytest.approx(0.1)
    assert opts.strategic_monte_carlo_mix == pytest.approx(0.25)
    assert opts.advantage_std_floor == pytest.approx(0.2)
    assert opts.tail_barrier_weight == pytest.approx(0.01)
    assert opts.tail_uniform_mass == pytest.approx(0.05)
    assert opts.proximal_weight_clip == pytest.approx(3.0)
    assert opts.ema_decay == pytest.approx(0.995)
    assert not opts.entropy_enabled
    assert opts.ppo_clip_eps == 0.1
    assert opts.critic_warmup_rounds == 3


def test_training_config_auto_rollout_concurrency_and_ppo_epochs() -> None:
    fields = dict(read_config(_CONFIGS / "training" / "ppo-256x1-g4-v8.yaml"))
    fields.pop("rolloutConcurrency", None)
    cfg = TrainingConfig.from_json(fields)
    assert cfg.rollout_concurrency == 192  # 256 planned, 64 reserved
    assert cfg.rloo_options.ppo_epochs == 1
    assert cfg.rloo_options.target_kl == pytest.approx(0.015)

    from autospire.config import RLOOOptions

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


def test_validate_character_experts_reused_by_rl_config_validation() -> None:
    from autospire.config import CharacterExpertsConfig, validate_character_experts, validate_rl_training_config

    model = ModelConfig(
        16, 2, "A",
        character_experts=CharacterExpertsConfig(
            layers="A", shared_width=16, expert_width=16, characters=("Ironclad", "Silent"),
        ),
    )
    validate_character_experts(model, ("Ironclad", "SILENT"))
    with pytest.raises(ValueError, match="missing rollout characters: Defect"):
        validate_character_experts(model, ("Ironclad", "Defect"))

    cfg_ok = TrainingConfig.from_json(_base_training_fields(rolloutCharacters=["Ironclad", "Silent"]))
    validate_rl_training_config(model, cfg_ok)
    cfg_bad = TrainingConfig.from_json(_base_training_fields(rolloutCharacters=["Ironclad", "Defect"]))
    with pytest.raises(ValueError, match="missing rollout characters: Defect"):
        validate_rl_training_config(model, cfg_bad)


def test_v6_fixed_training_distribution_and_dense_width() -> None:
    from autospire.config import scene_feed_forward_width

    assert scene_feed_forward_width(384) == 1536
    cfg = TrainingConfig.from_json(_base_training_fields(rolloutCharacters=list(_ALL_CHARACTERS)))
    assert cfg.rollout_ascensions == {
        "Ironclad": 9, "Silent": 9, "Defect": 10, "Regent": 10, "Necrobinder": 9, "Fool": 9,
    }
    assert cfg.rloo_options.gae_lambda == pytest.approx(0.99)


def test_rloo_options_explicit_null_disables_target_kl_and_max_grad_norm() -> None:
    from autospire.config import DEFAULT_MAX_GRAD_NORM, RLOOOptions, _encode_dataclass

    defaults = TrainingConfig.from_json(_base_training_fields())
    assert defaults.rloo_options.target_kl == pytest.approx(0.015)
    assert defaults.rloo_options.max_grad_norm == DEFAULT_MAX_GRAD_NORM

    disabled = TrainingConfig.from_json(_base_training_fields(targetKl=None, maxGradNorm=None))
    assert disabled.rloo_options.target_kl is None
    assert disabled.rloo_options.max_grad_norm is None

    serialized = _encode_dataclass(disabled.rloo_options)
    assert serialized["targetKl"] is None
    assert serialized["maxGradNorm"] is None
    roundtripped = RLOOOptions.from_config(serialized)
    assert roundtripped.target_kl is None
    assert roundtripped.max_grad_norm is None


def test_async_pipeline_lag_validation() -> None:
    assert TrainingConfig.from_json(_base_training_fields()).async_pipeline_lag == 1
    assert TrainingConfig.from_json(_base_training_fields(asyncPipelineLag=0)).async_pipeline_lag == 0
    assert TrainingConfig.from_json(_base_training_fields(asyncPipelineLag=1)).async_pipeline_lag == 1
    assert TrainingConfig.from_json(_base_training_fields(asyncPipelineLag=3, groupSize=1)).async_pipeline_lag == 3
    for bad in (-1, True, 0.5):
        with pytest.raises(ValueError, match="asyncPipelineLag"):
            TrainingConfig.from_json(_base_training_fields(asyncPipelineLag=bad))
    with pytest.raises(ValueError, match="groupSize == 1"):
        TrainingConfig.from_json(_base_training_fields(asyncPipelineLag=2, groupSize=2))


def test_fool_fast_v8_presets_are_valid_and_dense() -> None:
    from autospire.config import validate_rl_training_config

    model = ModelConfig.from_json(read_config(_CONFIGS / "models/scene-l8-d256-dense-v8.yaml"))
    training = TrainingConfig.from_json(read_config(_CONFIGS / "training/ppo-256x1-fool-fast-v8.yaml"))
    validate_rl_training_config(model, training)

    assert (model.width, model.heads) == (256, 4)
    assert model.actor_scene_layers == "ABCDEFGH"
    assert model.character_experts is None
    assert model.critic.trunk_grad_scale == pytest.approx(0.2)
    assert model.critic.macro_value_loss_weight == pytest.approx(0.5)
    assert training.rollout_characters == ("Fool",)
    assert training.rollout.batch_size == 128
    assert training.rollout.work_limit == 262_144
    assert training.evaluation is not None
    assert training.evaluation.every_rounds == 32
    assert len(training.evaluation.seeds) == 128


def test_optimizer_and_training_event_fields_and_codec_key_derivation() -> None:
    from autospire.config import _TRAINING_CONFIG_FIELDS, OptimizerConfig, RLOOOptions, _codec_keys

    assert _codec_keys(OptimizerConfig) <= _TRAINING_CONFIG_FIELDS
    assert _codec_keys(RLOOOptions) <= _TRAINING_CONFIG_FIELDS

    default_cfg = TrainingConfig.from_json(_base_training_fields())
    default_events = default_cfg.to_event_fields()
    assert default_events["learning_rate"] == 0.0003
    assert default_events["weight_decay"] == 0.01
    assert default_events["critic_learning_rate_multiplier"] == 1.0
    assert "learning_rate_schedule" not in default_events
    assert "warmup_updates" not in default_events
    assert "critic_warmup_rounds" not in default_events
    assert default_events["target_kl"] == pytest.approx(0.015)

    adaptive_cfg = TrainingConfig.from_json(_base_training_fields(
        learningRateSchedule="adaptive_kl",
        warmupUpdates=4,
        adaptiveKlTarget=0.005,
        criticLearningRate=0.0005,
        criticWarmupRounds=2,
        targetKl=None,
        maxGradNorm=None,
    ))
    adaptive_events = adaptive_cfg.to_event_fields()
    assert adaptive_events["learning_rate_schedule"] == "adaptive_kl"
    assert adaptive_events["warmup_updates"] == 4
    assert adaptive_events["adaptive_kl_target"] == pytest.approx(0.005)
    assert adaptive_events["critic_learning_rate"] == pytest.approx(0.0005)
    assert adaptive_events["critic_warmup_rounds"] == 2
    assert "target_kl" not in adaptive_events
    assert "max_grad_norm" in adaptive_events and adaptive_events["max_grad_norm"] is None
    assert OptimizerConfig.from_json(adaptive_cfg.optimizer.to_json()) == adaptive_cfg.optimizer


def test_forking_config_defaults_round_trip_and_event_fields() -> None:
    import subprocess
    import sys

    from autospire.config import _KNOWN_SCENES, ForkingConfig
    from autospire.representation.scene_schema import SCENE_KINDS

    assert frozenset(SCENE_KINDS) == _KNOWN_SCENES

    # Pure control-side import of autospire.config keeps zero torch/numpy dependencies.
    probe = subprocess.run(
        [sys.executable, "-c", "import sys, autospire.config; assert 'torch' not in sys.modules and 'numpy' not in sys.modules"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0

    default_training = TrainingConfig.from_json(_base_training_fields())
    assert default_training.forking is None
    assert default_training.to_event_fields()["forking"] is None

    null_training = TrainingConfig.from_json(_base_training_fields(forking=None))
    assert null_training.forking is None

    empty_fork = TrainingConfig.from_json(_base_training_fields(forking={})).forking
    assert empty_fork == ForkingConfig()
    assert empty_fork is not None
    assert empty_fork.to_json() == {
        "enabled": False,
        "maxBranches": 2,
        "minActionProb": 0.05,
        "maxTop1Prob": 0.85,
        "minEntropy": 0.20,
        "minFloor": 1,
        "maxAct": 2,
        "minWinRate": 0.0,
        "maxWinRate": 1.0,
        "sceneWeights": {"card_select": 0.12, "map": 0.06},
        "maxForkBudgetFraction": 0.25,
        "maxFamilyLagRounds": 4,
    }
    assert ForkingConfig.from_json(empty_fork.to_json()) == empty_fork

    custom_fields: JSONObject = {
        "enabled": True,
        "maxBranches": 4,
        "minActionProb": 0.08,
        "maxTop1Prob": 0.90,
        "minEntropy": 0.25,
        "minFloor": 0,
        "maxAct": 3,
        "minWinRate": 0.15,
        "maxWinRate": 0.85,
        "sceneWeights": {"card_select": 0.2, "map": 0.1, "combat": 0.0, "meta": 0.05},
        "maxForkBudgetFraction": 1.5,
        "maxFamilyLagRounds": 6,
    }
    custom_training = TrainingConfig.from_json(_base_training_fields(forking=custom_fields))
    assert custom_training.forking is not None
    assert custom_training.forking.to_json() == custom_fields
    assert ForkingConfig.from_json(custom_training.forking.to_json()) == custom_training.forking
    assert custom_training.to_event_fields()["forking"] == custom_fields


@pytest.mark.parametrize(("settings", "error"), [
    (True, "forking must be an object"),
    ({"enabled": "yes"}, "enabled"),
    ({"maxBranches": 1}, "maxBranches"),
    ({"maxBranches": 5}, "maxBranches"),
    ({"maxBranches": True}, "maxBranches"),
    ({"minActionProb": -0.01}, "minActionProb"),
    ({"minActionProb": 0.51}, "minActionProb"),
    ({"maxTop1Prob": 0.0}, "maxTop1Prob"),
    ({"maxTop1Prob": 1.0}, "maxTop1Prob"),
    ({"minEntropy": -0.1}, "minEntropy"),
    ({"minFloor": -1}, "minFloor"),
    ({"maxAct": 0}, "maxAct"),
    ({"maxAct": 4}, "maxAct"),
    ({"minWinRate": -0.1}, "minWinRate"),
    ({"maxWinRate": 1.1}, "maxWinRate"),
    ({"minWinRate": 0.6, "maxWinRate": 0.4}, "maxWinRate"),
    ({"sceneWeights": ["map"]}, "sceneWeights"),
    ({"sceneWeights": {"unknown_scene": 0.1}}, "unknown scene"),
    ({"sceneWeights": {"map": 1.1}}, "sceneWeights.map"),
    ({"sceneWeights": {"map": True}}, "sceneWeights.map"),
    ({"maxForkBudgetFraction": 0.0}, "maxForkBudgetFraction"),
    ({"maxForkBudgetFraction": 4.1}, "maxForkBudgetFraction"),
    ({"maxFamilyLagRounds": 0}, "maxFamilyLagRounds"),
    ({"unknownForkKnob": 1}, "Unknown forking fields: unknownForkKnob"),
])
def test_training_rejects_invalid_forking_parameters(settings: JSONValue, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        TrainingConfig.from_json(_base_training_fields(forking=settings))

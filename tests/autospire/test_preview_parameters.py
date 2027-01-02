from dataclasses import replace

import pytest

from autospire.config import ModelConfig
from autospire.representation.preview_parameters import detailed_parameter_breakdown, parameter_breakdown


def test_parameter_counts_can_include_vocabulary_dependent_tables() -> None:
    config = ModelConfig.from_json({
        "width": 24, "heads": 3, "sceneLayers": "ABA",
        "critic": {"layers": 1},
    })
    fixed, fixed_sub = detailed_parameter_breakdown(config, training=True)
    assert "history" not in fixed
    assert "embedding.entity_ffn" in fixed_sub and fixed_sub["embedding.entity_ffn"] == 4 * 24 * 24
    assert (
        fixed_sub["embedding.bag"]
        + fixed_sub["embedding.norm"]
        + fixed_sub["embedding.entity_ffn"]
        + fixed_sub["embedding.owner_bind"]
        == fixed["embedding"]
    )
    resolved = parameter_breakdown(config, training=True, vocabulary_size=5100, critic_move_count=21)
    assert resolved == {**fixed, "embedding": fixed["embedding"] + 5100 * 24, "critic": fixed["critic"] + 21 * 24}
    assert parameter_breakdown(config, training=False, vocabulary_size=5100, critic_move_count=21) == {
        **resolved, "critic": 0,
    }


@pytest.mark.parametrize(("schedule", "critic_layers", "readout_layers"), [
    ("ABAC", 1, 0),
    ("ABAB", 1, 0),
    ("[A-D]", 1, 1),
    ("ABA", 2, 3),
])
def test_parameter_breakdown_matches_model_weights(
    schedule: str, critic_layers: int, readout_layers: int,
) -> None:
    from autospire.torch_model.recipe_runtime import recipe_policy

    critic = {"layers": critic_layers, "readoutLayers": readout_layers}
    config = ModelConfig.from_json({
        "width": 32, "heads": 4, "sceneLayers": schedule,
        "critic": critic,
        "precision": "bfloat16",
    })
    vocabulary_size, move_count = 5111, 21
    model = recipe_policy(vocabulary_size, config, critic_move_count=move_count)
    assert "category_embeddings.weight" not in model.state_dict()
    weights = {name: param.numel() for name, param in model.named_parameters() if param.requires_grad}
    expected = parameter_breakdown(config, training=True, vocabulary_size=vocabulary_size, critic_move_count=move_count)

    groups = {
        "embedding": ("entities.",),
        "actor_scene": ("scene.",),
        "action_scoring": ("action_head.",),
        "critic": ("critic.",),
    }
    assert {group: sum(size for name, size in weights.items() if name.startswith(prefixes))
            for group, prefixes in groups.items()} == expected
    assert sum(expected.values()) == sum(weights.values())

    sampling = parameter_breakdown(config, training=False, vocabulary_size=vocabulary_size, critic_move_count=move_count)
    assert sum(sampling.values()) == sum(size for name, size in weights.items()
                                         if not name.startswith("critic."))


def test_parameter_breakdown_matches_character_expert_model_weights() -> None:
    from autospire.torch_model.recipe_runtime import recipe_policy

    config = ModelConfig.from_json({
        "width": 32, "heads": 4, "sceneLayers": "[A-D]",
        "precision": "bfloat16", "critic": {"layers": 1},
        "characterExperts": {
            "layers": "[C-D]", "sharedWidth": 48, "expertWidth": 48,
            "characters": ["Ironclad", "Silent", "Defect"],
        },
    })
    vocabulary_size, move_count = 128, 9
    model = recipe_policy(vocabulary_size, config, critic_move_count=move_count)
    weights = {name: param.numel() for name, param in model.named_parameters() if param.requires_grad}
    expected = parameter_breakdown(config, training=True, vocabulary_size=vocabulary_size, critic_move_count=move_count)
    active = parameter_breakdown(
        config, training=True, vocabulary_size=vocabulary_size, critic_move_count=move_count, active_only=True,
    )
    assert sum(expected.values()) == sum(weights.values())
    assert sum(active.values()) == model.active_parameter_count()
    assert expected["actor_scene"] == sum(size for name, size in weights.items() if name.startswith("scene."))
    assert sum(expected.values()) > sum(active.values())


def test_architecture_digest_and_preview_win_logit() -> None:
    import json

    from autospire.representation.preview import render_model_preview

    config = ModelConfig.from_json({
        "width": 32, "heads": 4, "sceneLayers": "AB",
        "critic": {"layers": 1},
    })
    assert len(config.architecture_digest) == 64
    assert config.architecture_digest != replace(config, width=64).architecture_digest

    doc = json.loads(render_model_preview(config, "test", training=True))
    outputs = [port["name"] for port in doc["modules"][0]["outputs"]]
    assert outputs == ["action_scores", "win_logit"]


def test_static_bucket_specs_propagate_to_layout() -> None:
    from autospire.torch_model.actor_graph import _v8_bucket_layout
    from autospire.torch_model.sampling_policy import SamplingPolicy
    from autospire.torch_model.static_buckets import StaticActorBucketSpec, default_actor_bucket

    model = SamplingPolicy(16, 16, heads=2, schedule="A")
    custom = StaticActorBucketSpec(batch=2, backbone_cap=40, action_k_cap=16)
    layout = _v8_bucket_layout(model, custom)
    assert layout is not None
    by_name = {field.name: field for field in layout.fields}
    assert by_name["cat_ids"].numel == 40 * 32
    assert by_name["action_ops"].numel == 2 * 16
    assert "char_group_ids" not in by_name

    spec = default_actor_bucket(128, action_k_cap=64)
    assert spec.backbone_cap == 128 * 64 and spec.action_k_cap == 64

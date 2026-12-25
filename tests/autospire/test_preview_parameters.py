from dataclasses import replace

import pytest

from autospire.config import ModelConfig
from autospire.representation.preview_parameters import detailed_parameter_breakdown, parameter_breakdown


def test_parameter_counts_can_include_vocabulary_dependent_tables() -> None:
    config = ModelConfig.from_json({
        "width": 24, "heads": 3, "sceneLayers": "ABA | CD",
        "critic": {"layers": 1},
    })
    fixed, fixed_sub = detailed_parameter_breakdown(config, training=True)
    assert "history" not in fixed
    assert "embedding.entity_ffn" in fixed_sub and fixed_sub["embedding.entity_ffn"] == 3 * 24 * 24
    assert (
        fixed_sub["embedding.bag"] + fixed_sub["embedding.norm"] + fixed_sub["embedding.entity_ffn"]
        == fixed["embedding"]
    )
    resolved = parameter_breakdown(config, training=True, vocabulary_size=5100, critic_move_count=21)
    assert resolved == {**fixed, "embedding": fixed["embedding"] + 5100 * 24, "critic": fixed["critic"] + 21 * 24}
    assert parameter_breakdown(config, training=False, vocabulary_size=5100, critic_move_count=21) == {
        **resolved, "critic": 0, "successor_scene": 0,
    }


@pytest.mark.parametrize(("schedule", "critic_layers", "readout_layers"), [
    ("ABAC | D", 1, 0),
    ("ABAB | EF", 1, 0),
    ("[A-D] | E", 1, 1),
    ("ABA | CDD", 2, 3),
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
        "scene_encoding": ("scene_encoder.",),
        "action_slots": ("scene_summary",),
        "actor_scene": ("scene.",),
        "action_scoring": (
            "operation_embeddings.", "role_embeddings.",
            "scalar_weight", "position_weight",
            "action_head.",
        ),
        "successor_scene": ("successor_head.", "removed"),
        "critic": ("critic.",),
    }
    assert {group: sum(size for name, size in weights.items() if name.startswith(prefixes))
            for group, prefixes in groups.items()} == expected
    assert sum(expected.values()) == sum(weights.values())

    sampling = parameter_breakdown(config, training=False, vocabulary_size=vocabulary_size, critic_move_count=move_count)
    assert sum(sampling.values()) == sum(size for name, size in weights.items()
                                         if not name.startswith((*groups["successor_scene"], "critic.")))


def test_parameter_breakdown_matches_character_expert_model_weights() -> None:
    from autospire.torch_model.recipe_runtime import recipe_policy

    config = ModelConfig.from_json({
        "width": 32, "heads": 4, "sceneLayers": "[A-D] | E",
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


def test_architecture_digest_and_preview_critic_aux_outputs() -> None:
    import json

    from autospire.representation.preview import render_model_preview

    config = ModelConfig.from_json({
        "width": 32, "heads": 4, "sceneLayers": "AB | C",
        "critic": {"layers": 1},
    })
    assert len(config.architecture_digest) == 64
    assert config.architecture_digest != replace(config, width=64).architecture_digest

    doc = json.loads(render_model_preview(config, "test", training=True))
    outputs = [port["name"] for port in doc["modules"][0]["outputs"]]
    assert "act1_boss_logit" in outputs
    assert "act2_boss_logit" in outputs
    assert "act3_boss_logit" in outputs


def test_static_bucket_specs_propagate_to_layout() -> None:
    from autospire.torch_model.static_actions import static_actions_layout
    from autospire.torch_model.static_buckets import StaticActionBucketSpec, default_scene_bucket

    custom = StaticActionBucketSpec(batch=2, action_cap=10, operand_cap=20, max_choices=8)
    layout = static_actions_layout(2, spec=custom)
    assert layout[0][0] == 10 * 4
    assert layout[1][0] == 20 * 3

    scene_spec = default_scene_bucket(128)
    assert scene_spec.owner_tags == 64

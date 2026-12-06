from dataclasses import replace

import pytest

from autospire.config import ModelConfig
from autospire.mlx_model.preview_parameters import parameter_breakdown


def test_parameter_counts_can_include_vocabulary_dependent_tables() -> None:
    config = ModelConfig.from_json({
        "width": 24, "heads": 3, "historySlots": 2, "historyLayers": 1, "sceneLayers": "ABA | BAC",
        "embeddingWidth": 16, "critic": {"layers": 0},
    })
    fixed = parameter_breakdown(config, training=True)
    assert fixed["history"] == 4728
    more_slots = parameter_breakdown(replace(config, history_slots=3), training=True)
    assert more_slots["history"] - fixed["history"] == config.width
    resolved = parameter_breakdown(config, training=True, vocabulary_size=5100, critic_move_count=21)
    assert resolved == {**fixed, "embedding": fixed["embedding"] + 5100 * 16, "critic": fixed["critic"] + 21 * 24}
    assert parameter_breakdown(config, training=False, vocabulary_size=5100, critic_move_count=21) == {
        **resolved, "critic": 0, "successor_scene": 0,
    }


@pytest.mark.metal
@pytest.mark.parametrize(("schedule", "critic_layers", "readout_layers", "sharing", "compression_width"), [
    ("ABAC | CABA", None, 0, "shared", 32),
    ("ABAB | ADBC", 0, 0, "perGroup", 32),
    ("AAA | BBD", 1, 1, "shared", 16),
    ("ABA | CDD", 2, 3, "perGroup", 16),
])
def test_parameter_breakdown_matches_model_weights(
    schedule: str, critic_layers: int | None, readout_layers: int, sharing: str, compression_width: int,
) -> None:
    pytest.importorskip("mlx.core")
    from mlx.utils import tree_flatten

    from autospire.mlx_model.recipe_runtime import recipe_policy

    critic = None if critic_layers is None else {"layers": critic_layers, "readoutHiddenWidth": 20,
                                                  "readoutLayers": readout_layers}
    config = ModelConfig.from_json({
        "width": 32, "heads": 4, "historySlots": 3, "historyLayers": 2, "sceneLayers": schedule,
        "embeddingWidth": 19 if critic_layers in (1, 2) else 32, "embeddingNormalization": "rmsnorm",
        "historyWidth": 24 if critic is not None else None,
        "historyHeads": 3 if critic is not None else None, "critic": critic,
        "feedForwardWidth": 40 if critic is not None else None, "precision": "bfloat16",
        "compression": {"width": compression_width, "heads": compression_width // 8, "layers": 3, "sharing": sharing},
    })
    vocabulary_size, move_count = 5111, 21
    model = recipe_policy(vocabulary_size, config, critic_move_count=move_count)
    weights = {name: array.size for name, array in tree_flatten(model.trainable_parameters())}
    for adapter in ("compression_in", "compression_out"):
        assert (f"scene_encoder.{adapter}.weight" in weights) == (compression_width != config.width)
    expected = parameter_breakdown(config, training=True, vocabulary_size=vocabulary_size, critic_move_count=move_count)

    blocks = tuple(dict.fromkeys(config.actor_scene_layers + config.successor_scene_layers))
    actor_blocks = tuple(f"scene.blocks.{i}." for i, letter in enumerate(blocks) if letter in config.actor_scene_layers)
    successor_blocks = tuple(f"scene.blocks.{i}." for i, letter in enumerate(blocks) if letter not in config.actor_scene_layers)
    groups = {
        "embedding": ("entities.",),
        "scene_encoding": ("scene_encoder.",),
        "history": ("history.", "history_before.", "history_after.", "removed"),
        "action_slots": ("scene_query",),
        "actor_scene": (*actor_blocks, "scene.final_norm."),
        "action_scoring": ("operation_embeddings.", "role_embeddings.", "category_embeddings.",
                           "controls.", "scalar_weight", "position_weight"),
        "successor_scene": successor_blocks,
        "critic": ("critic.",),
    }
    assert {group: sum(size for name, size in weights.items() if name.startswith(prefixes))
            for group, prefixes in groups.items()} == expected
    assert sum(expected.values()) == sum(weights.values())

    sampling = parameter_breakdown(config, training=False, vocabulary_size=vocabulary_size, critic_move_count=move_count)
    assert sum(sampling.values()) == sum(size for name, size in weights.items()
                                        if not name.startswith((*successor_blocks, "critic.")))

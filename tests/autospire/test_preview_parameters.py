from dataclasses import replace

import pytest

from autospire.config import ModelConfig
from autospire.representation.preview_parameters import parameter_breakdown


def test_parameter_counts_can_include_vocabulary_dependent_tables() -> None:
    config = ModelConfig.from_json({
        "width": 24, "heads": 3, "historySlots": 2, "historyLayers": 1, "sceneLayers": "ABA | CD",
        "embeddingWidth": 16, "critic": {"layers": 1},
    })
    fixed = parameter_breakdown(config, training=True)
    # History always includes readout_norm (width) + readout Linear ((width + 1) * width).
    assert fixed["history"] == 4728 + 24 + 25 * 24
    more_slots = parameter_breakdown(replace(config, history_slots=3), training=True)
    assert more_slots["history"] - fixed["history"] == config.width
    resolved = parameter_breakdown(config, training=True, vocabulary_size=5100, critic_move_count=21)
    assert resolved == {**fixed, "embedding": fixed["embedding"] + 5100 * 16, "critic": fixed["critic"] + 21 * 24}
    assert parameter_breakdown(config, training=False, vocabulary_size=5100, critic_move_count=21) == {
        **resolved, "critic": 0, "successor_scene": 0,
    }


@pytest.mark.metal
@pytest.mark.parametrize(("schedule", "critic_layers", "readout_layers", "embedding_norm"), [
    ("ABAC | D", 1, 0, "rmsnorm"),
    ("ABAB | EF", 1, 0, "none"),
    ("[A-D] | E", 1, 1, "rmsnorm"),
    ("ABA | CDD", 2, 3, "none"),
])
def test_parameter_breakdown_matches_model_weights(
    schedule: str, critic_layers: int, readout_layers: int, embedding_norm: str,
) -> None:
    pytest.importorskip("mlx.core")
    from mlx.utils import tree_flatten

    from autospire.mlx_model.recipe_runtime import recipe_policy

    critic = {"layers": critic_layers, "readoutHiddenWidth": 20, "readoutLayers": readout_layers}
    config = ModelConfig.from_json({
        "width": 32, "heads": 4, "historySlots": 3, "historyLayers": 2, "sceneLayers": schedule,
        "embeddingWidth": 19 if readout_layers > 0 else 32, "embeddingNormalization": embedding_norm,
        "historyWidth": 24 if embedding_norm == "rmsnorm" else None,
        "historyHeads": 3 if embedding_norm == "rmsnorm" else None, "critic": critic,
        "feedForwardWidth": 40 if critic_layers > 1 else None, "precision": "bfloat16",
    })
    vocabulary_size, move_count = 5111, 21
    model = recipe_policy(vocabulary_size, config, critic_move_count=move_count)
    weights = {name: array.size for name, array in tree_flatten(model.trainable_parameters())}
    expected = parameter_breakdown(config, training=True, vocabulary_size=vocabulary_size, critic_move_count=move_count)

    groups = {
        "embedding": ("entities.",),
        "scene_encoding": ("scene_encoder.",),
        "history": ("history.", "history_before.", "history_after.", "removed"),
        "action_slots": ("scene_summary",),
        "actor_scene": ("scene.",),
        "action_scoring": (
            "operation_embeddings.", "role_embeddings.", "category_embeddings.",
            "controls.", "scalar_weight", "position_weight", "choice_bounds.",
            "action_scorer_in.", "action_scorer_out.", "choice_scorer_in.", "choice_scorer_out.",
        ),
        "successor_scene": ("successor_blocks.", "successor_norm.", "successor_out."),
        "critic": ("critic.",),
    }
    assert {group: sum(size for name, size in weights.items() if name.startswith(prefixes))
            for group, prefixes in groups.items()} == expected
    assert sum(expected.values()) == sum(weights.values())

    sampling = parameter_breakdown(config, training=False, vocabulary_size=vocabulary_size, critic_move_count=move_count)
    assert sum(sampling.values()) == sum(size for name, size in weights.items()
                                         if not name.startswith((*groups["successor_scene"], "critic.")))


@pytest.mark.metal
def test_parameter_breakdown_matches_character_expert_model_weights() -> None:
    pytest.importorskip("mlx.core")
    from mlx.utils import tree_flatten

    from autospire.mlx_model.recipe_runtime import recipe_policy

    config = ModelConfig.from_json({
        "width": 32, "heads": 4, "historySlots": 2, "historyLayers": 1, "sceneLayers": "[A-D] | E",
        "precision": "bfloat16", "critic": {"layers": 1},
        "characterExperts": {
            "layers": "[C-D]", "sharedWidth": 48, "expertWidth": 48,
            "characters": ["Ironclad", "Silent", "Defect"],
        },
    })
    vocabulary_size, move_count = 128, 9
    model = recipe_policy(vocabulary_size, config, critic_move_count=move_count)
    weights = {name: array.size for name, array in tree_flatten(model.trainable_parameters())}
    expected = parameter_breakdown(config, training=True, vocabulary_size=vocabulary_size, critic_move_count=move_count)
    active = parameter_breakdown(
        config, training=True, vocabulary_size=vocabulary_size, critic_move_count=move_count, active_only=True,
    )
    assert sum(expected.values()) == sum(weights.values())
    assert sum(active.values()) == model.active_parameter_count()
    assert expected["actor_scene"] == sum(size for name, size in weights.items() if name.startswith("scene."))
    assert sum(expected.values()) > sum(active.values())

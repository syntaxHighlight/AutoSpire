"""Count the parameters of a recipe policy without constructing MLX arrays."""

from autospire.config import ModelConfig, default_feed_forward_width, scene_feed_forward_width

from .recipe_symbols import CATEGORIES, OPERATIONS, RELATIONS, ROLES


def _affine(inputs: int, outputs: int) -> int:
    return (inputs + 1) * outputs


def parameter_breakdown(
    config: ModelConfig, *, training: bool, vocabulary_size: int = 0, critic_move_count: int = 0,
) -> dict[str, int]:
    """Attribute each visible weight to one node, omitting tables with unknown row counts."""
    width = config.width
    slots = config.history_slots
    embedding_width = config.embedding_width or width
    scene_hidden = scene_feed_forward_width(width, config.feed_forward_width)
    history_width = config.history_width or width
    history_hidden = config.history_feed_forward_width or default_feed_forward_width(history_width)
    actor_blocks = set(config.actor_scene_layers)
    successor_only_blocks = set(config.successor_scene_layers) - actor_blocks

    block = 4 * width**2 + 2 * width + _affine(width, 2 * scene_hidden) + _affine(scene_hidden, width)
    pooling_attention = 2 * history_width * (history_width + width)
    history = (
        2 * width**2 + width  # Before/after projections and the removed-row embedding.
        + slots * history_width + pooling_attention
        + _affine(slots * history_width, history_hidden) + _affine(history_hidden, history_width)
        + config.history_layers * _affine(history_width, 2 * history_width)
        + _affine(history_width, slots * width)
    )
    critic_count = 0
    if training and (critic := config.critic) is not None:
        # Query, upgrade projection, availability projection, and fixed token tables.
        critic_tokens = 2 + (5 + 1) + (5 + 8 + 5) + critic_move_count
        critic_count = width * (2 * width + embedding_width + critic_tokens)
        if critic.layers:
            critic_count += critic.layers * block + width
        if critic.readout_layers:
            readout_width = critic.readout_hidden_width or scene_hidden
            critic_count += _affine(width, readout_width)
            critic_count += (critic.readout_layers - 1) * _affine(readout_width, readout_width)
        else:
            readout_width = width
        critic_count += _affine(readout_width, 1)

    return {
        "embedding": embedding_width * (vocabulary_size + (width if embedding_width != width else 0))
        + (width if config.embedding_normalization == "rmsnorm" else 0),
        "relations": len(RELATIONS) * width + 2 * width**2,
        "history": history,
        "action_slots": 3 * width,
        "actor_scene": len(actor_blocks) * block + width,
        "action_scoring": (len(OPERATIONS) + len(ROLES) + len(CATEGORIES) + 4 + 2) * width,
        "successor_scene": len(successor_only_blocks) * block if training else 0,
        "critic": critic_count,
    }

"""Count the parameters of a recipe policy without constructing MLX arrays."""

from autospire.config import ModelConfig, scene_feed_forward_width

from .recipe_symbols import CATEGORIES, OPERATIONS, RELATIONS, ROLES
from .scene_layout import COMBAT_FOLD_KINDS, PILE_QUERIES, PILE_SECTIONS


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
    actor_blocks = set(config.actor_scene_layers)
    successor_only_blocks = set(config.successor_scene_layers) - actor_blocks

    block = 4 * width**2 + 2 * width + _affine(width, 2 * scene_hidden) + _affine(scene_hidden, width)
    relation_encoding = (len(RELATIONS) + 1) * width + 2 * width**2
    typed_folds = len(COMBAT_FOLD_KINDS) * width**2
    compression_width, _ = config.compression.dimensions(width, config.heads)
    compression_hidden = scene_feed_forward_width(compression_width, config.feed_forward_width
                                                  if compression_width == width else None)
    groups = len(PILE_SECTIONS) + 1
    compression_stacks = 1 if config.compression.sharing == "shared" else groups
    compression_block = (
        4 * compression_width**2 + 2 * compression_width
        + _affine(compression_width, 2 * compression_hidden) + _affine(compression_hidden, compression_width)
    )
    compression_encoder = (
        (2 * width * compression_width if compression_width != width else 0)  # Input and output adapters.
        + (groups + (PILE_QUERIES + 2) * len(PILE_SECTIONS)) * compression_width
        + compression_stacks * (config.compression.layers * compression_block + compression_width)
    )
    pooling_attention = 2 * history_width * (history_width + width)
    history_projection = _affine(history_width, width) if history_width != width else 0
    history = (
        2 * width**2 + width  # Before/after projections and the removed-row embedding.
        + slots * history_width + pooling_attention
        + config.history_layers * _affine(history_width, 2 * history_width)
        + history_projection
    )
    critic_count = 0
    if training and (critic := config.critic) is not None:
        # Query, upgrade and anchor projections, availability and count projection,
        # then kind, draw-position, encounter-position, room and move embeddings.
        critic_tokens = 3 + (2 * 5 + 1) + (5 + 8 + 3 + 5) + critic_move_count
        definition_adapter = embedding_width * width if embedding_width != width else 0
        critic_count = width * (2 * width + critic_tokens) + definition_adapter
        if critic.layers:
            critic_count += critic.layers * block + width
        if critic.readout_layers:
            readout_width = critic.readout_hidden_width or scene_hidden
            critic_count += _affine(width, readout_width)
            critic_count += (critic.readout_layers - 1) * _affine(readout_width, readout_width)
        else:
            readout_width = width
        critic_count += 2 * _affine(readout_width, 1)

    return {
        "embedding": embedding_width * (vocabulary_size + (width if embedding_width != width else 0))
        + (width if config.embedding_normalization == "rmsnorm" else 0),
        "scene_encoding": relation_encoding + typed_folds + compression_encoder,
        "history": history,
        "action_slots": 3 * width,
        "actor_scene": len(actor_blocks) * block + width,
        "action_scoring": (len(OPERATIONS) + len(ROLES) + len(CATEGORIES) + 4 + 2) * width,
        "successor_scene": len(successor_only_blocks) * block if training else 0,
        "critic": critic_count,
    }

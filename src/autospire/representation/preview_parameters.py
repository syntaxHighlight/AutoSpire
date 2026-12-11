"""Count the parameters of a recipe policy without constructing PyTorch tensors."""

from autospire.config import ModelConfig, scene_feed_forward_width

from .scene_layout import LEAF_FOLD_KINDS
from .symbols import CATEGORIES, OPERATIONS, RELATIONS, ROLES


def _affine(inputs: int, outputs: int) -> int:
    return (inputs + 1) * outputs


def parameter_breakdown(
    config: ModelConfig, *, training: bool, vocabulary_size: int = 0, critic_move_count: int = 0,
    active_only: bool = False,
) -> dict[str, int]:
    """Attribute each visible weight to one node, omitting tables with unknown row counts."""
    width = config.width
    slots = config.history_slots
    embedding_width = config.embedding_width or width
    scene_hidden = scene_feed_forward_width(width, config.feed_forward_width)
    history_width = config.history_width or width
    actor_blocks = set(config.actor_scene_layers)
    successor_blocks = set(config.successor_scene_layers)

    block = 4 * width**2 + 2 * width + _affine(width, 2 * scene_hidden) + _affine(scene_hidden, width)
    if (experts := config.character_experts) is not None:
        expert_block_count = len(actor_blocks & set(experts.layers))
        shared_block_count = len(actor_blocks) - expert_block_count
        expert_count = 1 if active_only else len(experts.characters)
        expert_ffn = _affine(width, 2 * experts.expert_width) + _affine(experts.expert_width, width)
        expert_block = (
            4 * width**2 + 2 * width
            + _affine(width, 2 * experts.shared_width) + _affine(experts.shared_width, width)
            + expert_count * expert_ffn
        )
        actor_scene = shared_block_count * block + expert_block_count * expert_block + width
    else:
        actor_scene = len(actor_blocks) * block + width
    scene_encoding = (
        (len(RELATIONS) + 2 * len(LEAF_FOLD_KINDS) + 4) * width  # relations + FiLM fold kind scale/bias + biases/norm
        + 5 * width**2  # relation_source/target + map_up/down + shared fold_projection
    )
    pooling_attention = 2 * history_width * (history_width + width)
    history_readout = history_width + _affine(history_width, width)  # readout_norm + readout Linear
    history = (
        2 * width**2 + width  # Before/after projections and the removed-row embedding.
        + slots * history_width + pooling_attention
        + config.history_layers * _affine(history_width, 2 * history_width)
        + history_readout
    )
    action_scoring = (
        (len(OPERATIONS) + len(ROLES) + len(CATEGORIES) + 4 + 2) * width
        + 3 * width  # choice_bounds
        + 2 * (_affine(2 * width, 2 * width) + _affine(width, 1))  # action_scorer + choice_scorer
    )
    successor_scene = (
        len(successor_blocks) * block + width + _affine(width, width)  # blocks + successor_norm + successor_out
        if training else 0
    )
    critic_count = 0
    if training:
        critic = config.critic
        critic_tokens = 3 + (2 * 5 + 1) + (5 + 8 + 3 + 5) + critic_move_count
        definition_adapter = embedding_width * width if embedding_width != width else 0
        critic_count = width * (2 * width + critic_tokens) + definition_adapter + critic.layers * block + width
        if critic.readout_layers:
            readout_width = critic.readout_hidden_width or scene_hidden
            critic_count += _affine(width, readout_width)
            critic_count += (critic.readout_layers - 1) * _affine(readout_width, readout_width)
        else:
            readout_width = width
        critic_count += _affine(readout_width, critic.bins)

    return {
        "embedding": embedding_width * (vocabulary_size + (width if embedding_width != width else 0))
        + (width if config.embedding_normalization == "rmsnorm" else 0),
        "scene_encoding": scene_encoding,
        "history": history,
        "action_slots": width,
        "actor_scene": actor_scene,
        "action_scoring": action_scoring,
        "successor_scene": successor_scene,
        "critic": critic_count,
    }

"""Count the parameters of a recipe policy via zero-allocation PyTorch meta tensors."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from autospire.config import ModelConfig
from autospire.representation.scene_schema import SCENE_KINDS

_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("embedding", ("entities.",)),
    ("scene_encoding", ("scene_encoder.",)),
    ("action_slots", ("scene_summary",)),
    ("actor_scene", ("scene.",)),
    (
        "action_scoring",
        (
            "operation_embeddings.",
            "role_embeddings.",
            "scalar_weight",
            "position_weight",
            "action_head.",
            "scene_action_heads.",
        ),
    ),
    ("successor_scene", ("successor_head.", "removed")),
    ("critic", ("critic.",)),
)


_SUBGROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("embedding.bag", ("entities.embedding.",)),
    (
        "embedding.norm",
        (
            "entities.normalization.",
            "entities.discrete_norm.",
            "entities.numeric_norm.",
            "entities.numeric_scale",
        ),
    ),
    ("embedding.entity_ffn", ("entities.entity_ffn_in.", "entities.entity_ffn_out.")),
    (
        "scene_encoding.leaf_fold",
        (
            "scene_encoder.fold_projection.",
            "scene_encoder.fold_kind_scale.",
            "scene_encoder.fold_kind_bias.",
            "scene_encoder.relation_position",
        ),
    ),
    (
        "scene_encoding.owner_bind",
        (
            "scene_encoder.owner_tag_embedding.",
            "scene_encoder.owner_rel_scale.",
            "scene_encoder.owner_rel_bias.",
            "scene_encoder.owner_tag_weight",
            "scene_encoder.owner_pos_weight",
        ),
    ),
    (
        "scene_encoding.cold_pool",
        (
            "scene_encoder.cold_pool_queries",
            "scene_encoder.cold_pool_ctx.",
            "scene_encoder.cold_pool_q.",
            "scene_encoder.cold_pool_k.",
            "scene_encoder.cold_pool_v.",
            "scene_encoder.cold_pool_out.",
            "scene_encoder.cold_pool_norm.",
        ),
    ),
    ("scene_encoding.output_norm", ("scene_encoder.output_norm.",)),
)


def _group_for_name(name: str) -> str:
    for group, prefixes in _GROUPS:
        if name.startswith(prefixes):
            return group
    raise KeyError(f"Unclassified RecipePolicy parameter {name!r}")


def _subgroup_for_name(name: str) -> str | None:
    for subgroup, prefixes in _SUBGROUPS:
        if name.startswith(prefixes):
            return subgroup
    return None


@dataclass(frozen=True, slots=True)
class PreviewModelSummary:
    """Parameter counts and actual per-layer widths extracted from a meta-device RecipePolicy."""

    counts: dict[str, int]
    subcounts: dict[str, int]
    active_counts: dict[str, int]
    actor_block_ffn_widths: dict[str, int]
    critic_ffn_width: int
    critic_shared_ffn_width: int
    critic_has_character_experts: bool
    critic_has_scene_experts: bool
    critic_has_draw_next_turn: bool
    critic_per_character_readout: bool
    critic_readout_out_features: int


def inspect_preview_model(
    config: ModelConfig, *, training: bool, vocabulary_size: int = 0, critic_move_count: int = 0,
) -> PreviewModelSummary:
    """Instantiate RecipePolicy once on torch.device('meta') to extract exact counts and widths."""
    from autospire.torch_model.recipe_runtime import recipe_policy

    with torch.device("meta"):
        model = recipe_policy(
            vocabulary_size,
            config,
            critic_move_count=critic_move_count,
            device=torch.device("meta"),
        )

    counts = {group: 0 for group, _ in _GROUPS}
    active_counts = {group: 0 for group, _ in _GROUPS}
    subcounts = {subgroup: 0 for subgroup, _ in _SUBGROUPS}
    seen_ids: set[int] = set()
    experts = config.character_experts
    active_char_marker = f".character_experts.{experts.characters[0]}." if experts is not None else None
    scene_experts = config.scene_experts
    active_scene_marker = f".scene_experts.{scene_experts.scenes[0]}." if scene_experts is not None else None
    active_action_head_prefix = f"scene_action_heads.{SCENE_KINDS[0]}." if config.scene_action_heads else None

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        group = _group_for_name(name)
        if not training and group in ("successor_scene", "critic"):
            continue
        numel = int(param.numel())
        counts[group] += numel
        subgroup = _subgroup_for_name(name)
        if subgroup is not None:
            subcounts[subgroup] += numel

        inactive = (
            (active_char_marker is not None and ".character_experts." in name and active_char_marker not in name)
            or (active_scene_marker is not None and ".scene_experts." in name and active_scene_marker not in name)
            or (
                active_action_head_prefix is not None
                and name.startswith("scene_action_heads.")
                and not name.startswith(active_action_head_prefix)
            )
            or name.startswith("critic.readout_norm_between.")
            or name.startswith("critic.readout_blocks_between.")
            or name.startswith("critic.readout_between.")
        )
        if not inactive:
            active_counts[group] += numel

    distinct_actor_symbols = tuple(dict.fromkeys(config.actor_scene_layers))
    actor_block_ffn_widths = {
        symbol: block.active_feed_forward_width
        for symbol, block in zip(distinct_actor_symbols, model.scene.blocks, strict=True)
    }
    critic_block = model.critic.transformer.blocks[0]
    readout_linear = model.critic.readout_combat if model.critic.has_domain_readouts else model.critic.readout
    return PreviewModelSummary(
        counts=counts,
        subcounts=subcounts,
        active_counts=active_counts,
        actor_block_ffn_widths=actor_block_ffn_widths,
        critic_ffn_width=critic_block.active_feed_forward_width,
        critic_shared_ffn_width=int(critic_block.feed_forward_out.weight.shape[1]),
        critic_has_character_experts=critic_block.has_character_experts,
        critic_has_scene_experts=model.critic.has_scene_experts,
        critic_has_draw_next_turn=model.critic.draw_next_turn is not None,
        critic_per_character_readout=model.critic._per_character_readout,
        critic_readout_out_features=int(readout_linear.out_features) if readout_linear is not None else 0,
    )


def _collect_parameter_counts(
    config: ModelConfig, *, training: bool, vocabulary_size: int = 0, critic_move_count: int = 0,
    active_only: bool = False,
) -> tuple[dict[str, int], dict[str, int]]:
    """Instantiate RecipePolicy on torch.device('meta') and attribute every unique trainable weight."""
    summary = inspect_preview_model(
        config, training=training, vocabulary_size=vocabulary_size, critic_move_count=critic_move_count,
    )
    if not active_only:
        return summary.counts, summary.subcounts
    return summary.active_counts, summary.subcounts


def parameter_breakdown(
    config: ModelConfig, *, training: bool, vocabulary_size: int = 0, critic_move_count: int = 0,
    active_only: bool = False,
) -> dict[str, int]:
    """Instantiate RecipePolicy on torch.device('meta') and attribute every unique trainable weight."""
    counts, _ = _collect_parameter_counts(
        config, training=training, vocabulary_size=vocabulary_size,
        critic_move_count=critic_move_count, active_only=active_only,
    )
    return counts


def detailed_parameter_breakdown(
    config: ModelConfig, *, training: bool, vocabulary_size: int = 0, critic_move_count: int = 0,
    active_only: bool = False,
) -> tuple[dict[str, int], dict[str, int]]:
    """Return both top-level group counts and internal sub-stage counts from one meta pass."""
    return _collect_parameter_counts(
        config, training=training, vocabulary_size=vocabulary_size,
        critic_move_count=critic_move_count, active_only=active_only,
    )

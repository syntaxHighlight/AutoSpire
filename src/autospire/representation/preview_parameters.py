"""Count the parameters of a recipe policy via zero-allocation PyTorch meta tensors."""

from __future__ import annotations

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


def _collect_parameter_counts(
    config: ModelConfig, *, training: bool, vocabulary_size: int = 0, critic_move_count: int = 0,
    active_only: bool = False,
) -> tuple[dict[str, int], dict[str, int]]:
    """Instantiate RecipePolicy on torch.device('meta') and attribute every unique trainable weight."""
    from autospire.torch_model.recipe_runtime import recipe_policy

    with torch.device("meta"):
        model = recipe_policy(
            vocabulary_size,
            config,
            critic_move_count=critic_move_count,
            device=torch.device("meta"),
        )

    counts = {group: 0 for group, _ in _GROUPS}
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
        if active_only:
            if active_char_marker is not None and ".character_experts." in name and active_char_marker not in name:
                continue
            if active_scene_marker is not None and ".scene_experts." in name and active_scene_marker not in name:
                continue
            if (
                active_action_head_prefix is not None
                and name.startswith("scene_action_heads.")
                and not name.startswith(active_action_head_prefix)
            ):
                continue
            if (
                name.startswith("critic.readout_norm_between.")
                or name.startswith("critic.readout_blocks_between.")
                or name.startswith("critic.readout_between.")
            ):
                continue
        numel = int(param.numel())
        counts[group] += numel
        subgroup = _subgroup_for_name(name)
        if subgroup is not None:
            subcounts[subgroup] += numel

    return counts, subcounts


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

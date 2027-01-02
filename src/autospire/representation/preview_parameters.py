"""Count the parameters of a recipe policy via zero-allocation PyTorch meta tensors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from autospire.config import ModelConfig

if TYPE_CHECKING:
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.torch_model.sampling_policy import SamplingPolicy

_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("embedding", ("entities.",)),
    ("actor_scene", ("scene.",)),
    ("action_scoring", ("action_head.",)),
    ("critic", ("critic.",)),
)


_SUBGROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("embedding.bag", ("entities.embedding.",)),
    (
        "embedding.norm",
        (
            "entities.discrete_norm.",
            "entities.numeric_norm.",
            "entities.numeric_scale",
            "entities.normalization.",
            "entities.output_norm.",
        ),
    ),
    ("embedding.entity_ffn", ("entities.entity_ffn_in.", "entities.entity_ffn_out.")),
    (
        "embedding.owner_bind",
        (
            "entities.owner_tag_embedding.",
            "entities.owner_tag_weight",
            "entities.owner_rel_scale.",
            "entities.owner_rel_bias.",
            "entities.owner_pos_weight",
            "entities.scene_summary_embed.",
        ),
    ),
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
    """Parameter counts, actual per-layer widths, and meta model extracted from a meta-device RecipePolicy."""

    counts: dict[str, int]
    subcounts: dict[str, int]
    active_counts: dict[str, int]
    actor_block_ffn_widths: dict[str, int]
    actor_dense_layers: str
    critic_ffn_width: int
    critic_readout_out_features: int
    model: RecipePolicy = field(repr=False, compare=False)


def actor_layer_layout(config: ModelConfig, model: SamplingPolicy) -> tuple[dict[str, int], str]:
    """Read active widths and shared-layer placement from the configured actor."""
    distinct_actor_symbols = tuple(dict.fromkeys(config.actor_scene_layers))
    actor_blocks = dict(zip(distinct_actor_symbols, model.scene.blocks, strict=True))
    actor_dense_layers = "".join(
        symbol for symbol in config.actor_scene_layers
        if not actor_blocks[symbol].has_character_experts
    )
    return {symbol: block.active_feed_forward_width for symbol, block in actor_blocks.items()}, actor_dense_layers


def inspect_preview_model(
    config: ModelConfig, *, training: bool, vocabulary_size: int = 0, critic_move_count: int = 0,
) -> PreviewModelSummary:
    """Instantiate RecipePolicy once on torch.device('meta') to extract exact counts, widths, and model."""
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.torch_model.sampling_policy import active_parameter_numel

    with torch.device("meta"):
        model = RecipePolicy.from_config(
            vocabulary_size,
            config,
            critic_move_count=critic_move_count,
            device=torch.device("meta"),
        )

    counts = {group: 0 for group, _ in _GROUPS}
    active_counts = {group: 0 for group, _ in _GROUPS}
    subcounts = {subgroup: 0 for subgroup, _ in _SUBGROUPS}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        group = _group_for_name(name)
        if not training and group == "critic":
            continue
        numel = int(param.numel())
        counts[group] += numel
        subgroup = _subgroup_for_name(name)
        if subgroup is not None:
            subcounts[subgroup] += numel

        active_counts[group] += active_parameter_numel(name, param)

    actor_widths, actor_dense_layers = actor_layer_layout(config, model)
    critic_block = model.critic.transformer.blocks[0]
    return PreviewModelSummary(
        counts=counts,
        subcounts=subcounts,
        active_counts=active_counts,
        actor_block_ffn_widths=actor_widths,
        actor_dense_layers=actor_dense_layers,
        critic_ffn_width=critic_block.active_feed_forward_width,
        critic_readout_out_features=int(model.critic.readout.out_features),
        model=model,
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

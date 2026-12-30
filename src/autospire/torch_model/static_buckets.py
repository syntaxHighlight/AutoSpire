"""Authoritative static bucket capacity specifications shared with Rust static_pack.rs."""

from __future__ import annotations

from dataclasses import dataclass

DENSE_ACTION_BUCKET = 128
DEFAULT_OWNER_TAGS = 64
SCENE_ROWS_PER_ROOT = 144
TERMS_PER_ROOT = 1536
BACKBONE_ROWS_PER_ROOT = 64


@dataclass(frozen=True, slots=True)
class StaticActionBucketSpec:
    """Explicit capacities for static actor action packing."""

    batch: int
    action_cap: int
    operand_cap: int
    max_choices: int


@dataclass(frozen=True, slots=True)
class StaticSceneBucketSpec:
    """Explicit capacities for static scene graph packing."""

    rows: int
    fold_cap: int
    owner_cap: int
    owner_tags: int


@dataclass(frozen=True, slots=True)
class StaticActorBucketSpec:
    """Fixed-capacity Actor CUDA Graph bucket specification.

    Decouples post-folding backbone token capacity from raw entity
    rows so dense late-game scenes stay on compact Transformer graphs.
    """

    batch: int
    backbone_cap: int
    scene_rows: int
    terms: int

    @property
    def label(self) -> str:
        if self.backbone_cap == self.batch * BACKBONE_ROWS_PER_ROOT:
            return str(self.batch)
        return f"{self.batch}@{self.backbone_cap}"


def default_action_bucket(batch: int) -> StaticActionBucketSpec:
    action_cap = batch * 16
    operand_cap = batch * 64
    return StaticActionBucketSpec(
        batch=batch,
        action_cap=action_cap,
        operand_cap=operand_cap,
        max_choices=action_cap,
    )


def default_scene_bucket(rows: int) -> StaticSceneBucketSpec:
    return StaticSceneBucketSpec(
        rows=rows,
        fold_cap=max(16, rows * 5 // 8),
        owner_cap=max(24, rows * 3 // 8),
        owner_tags=DEFAULT_OWNER_TAGS,
    )


def default_actor_bucket(batch: int) -> StaticActorBucketSpec:
    # Match the compact 64@2048 graph for smaller batches. Only the packed
    # backbone shrinks. Longer spans promote without dropping entities.
    rows_per_root = 32 if batch < 64 else BACKBONE_ROWS_PER_ROOT
    return StaticActorBucketSpec(
        batch=batch,
        backbone_cap=batch * rows_per_root,
        scene_rows=batch * SCENE_ROWS_PER_ROOT,
        terms=batch * TERMS_PER_ROOT,
    )


ACTOR_GRAPH_BUCKETS: tuple[StaticActorBucketSpec, ...] = (
    default_actor_bucket(4),
    default_actor_bucket(8),
    default_actor_bucket(16),
    default_actor_bucket(24),
    default_actor_bucket(32),
    default_actor_bucket(48),
    # Full-width (batch=64 and batch=128) sub-buckets decouple compact backbone token counts
    # from raw late-game entity/fold rows, avoiding wasted Transformer padding.
    StaticActorBucketSpec(batch=64, backbone_cap=2048, scene_rows=6144, terms=65536),
    StaticActorBucketSpec(batch=64, backbone_cap=3072, scene_rows=9216, terms=98304),
    default_actor_bucket(64),
    StaticActorBucketSpec(batch=128, backbone_cap=4096, scene_rows=12288, terms=131072),
    StaticActorBucketSpec(batch=128, backbone_cap=6144, scene_rows=18432, terms=196608),
    default_actor_bucket(DENSE_ACTION_BUCKET),
)

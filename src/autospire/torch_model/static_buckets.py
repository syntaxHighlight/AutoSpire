"""Authoritative static bucket capacity specifications shared with Rust static_pack.rs."""

from __future__ import annotations

from dataclasses import dataclass

DENSE_ACTION_BUCKET = 128
DEFAULT_OWNER_TAGS = 64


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
    cold_group_cap: int
    cold_member_cap: int


def default_action_bucket(batch: int) -> StaticActionBucketSpec:
    action_cap = batch * 16
    operand_cap = batch * 48
    return StaticActionBucketSpec(
        batch=batch,
        action_cap=action_cap,
        operand_cap=operand_cap,
        max_choices=action_cap,
    )


def default_scene_bucket(rows: int) -> StaticSceneBucketSpec:
    return StaticSceneBucketSpec(
        rows=rows,
        fold_cap=max(16, rows * 3 // 8),
        owner_cap=max(16, rows // 2),
        owner_tags=DEFAULT_OWNER_TAGS,
        cold_group_cap=max(8, rows // 16),
        cold_member_cap=max(32, rows // 2),
    )

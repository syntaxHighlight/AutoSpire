"""Authoritative V8 fixed-width Actor CUDA Graph bucket specifications shared with Rust v8_pack.rs."""

from __future__ import annotations

from dataclasses import dataclass

DENSE_ACTION_BUCKET = 256
BACKBONE_ROWS_PER_ROOT = 64


@dataclass(frozen=True, slots=True)
class StaticActorBucketSpec:
    """Fixed-capacity V8 Actor CUDA Graph bucket specification.

    All buffers are strictly rectangular:
    - Tokens: `[backbone_cap, 32]` cat/num + `[backbone_cap, 4]` owner tags
    - Actions: `[batch, action_k_cap]` dense masked ops, groups, `[3]` refs, `[15]` scalars
    """

    batch: int
    backbone_cap: int
    action_k_cap: int = 32

    @property
    def label(self) -> str:
        base = (
            str(self.batch)
            if self.backbone_cap == self.batch * BACKBONE_ROWS_PER_ROOT
            else f"{self.batch}@{self.backbone_cap}"
        )
        return base if self.action_k_cap == 32 else f"{base}:k{self.action_k_cap}"


def default_actor_bucket(batch: int, *, action_k_cap: int = 32) -> StaticActorBucketSpec:
    rows_per_root = 32 if batch < 64 else BACKBONE_ROWS_PER_ROOT
    return StaticActorBucketSpec(
        batch=batch,
        backbone_cap=batch * rows_per_root,
        action_k_cap=action_k_cap,
    )


ACTOR_GRAPH_BUCKETS: tuple[StaticActorBucketSpec, ...] = (
    default_actor_bucket(4, action_k_cap=32),
    default_actor_bucket(8, action_k_cap=32),
    default_actor_bucket(16, action_k_cap=32),
    default_actor_bucket(24, action_k_cap=32),
    default_actor_bucket(32, action_k_cap=32),
    default_actor_bucket(48, action_k_cap=32),
    # batch=64: decoupled backbone_cap × action_k_cap
    StaticActorBucketSpec(batch=64, backbone_cap=2048, action_k_cap=16),
    StaticActorBucketSpec(batch=64, backbone_cap=2048, action_k_cap=32),
    StaticActorBucketSpec(batch=64, backbone_cap=3072, action_k_cap=16),
    StaticActorBucketSpec(batch=64, backbone_cap=3072, action_k_cap=32),
    StaticActorBucketSpec(batch=64, backbone_cap=4096, action_k_cap=32),
    default_actor_bucket(64, action_k_cap=64),
    # batch=128: decoupled backbone_cap × action_k_cap
    StaticActorBucketSpec(batch=128, backbone_cap=4096, action_k_cap=16),
    StaticActorBucketSpec(batch=128, backbone_cap=4096, action_k_cap=32),
    StaticActorBucketSpec(batch=128, backbone_cap=5120, action_k_cap=16),
    StaticActorBucketSpec(batch=128, backbone_cap=5120, action_k_cap=32),
    StaticActorBucketSpec(batch=128, backbone_cap=6144, action_k_cap=16),
    StaticActorBucketSpec(batch=128, backbone_cap=6144, action_k_cap=32),
    StaticActorBucketSpec(batch=128, backbone_cap=8192, action_k_cap=32),
    default_actor_bucket(128, action_k_cap=64),
    # batch=256: decoupled backbone_cap × action_k_cap (eliminates K=64 fallback on span>12288)
    StaticActorBucketSpec(batch=256, backbone_cap=8192, action_k_cap=16),
    StaticActorBucketSpec(batch=256, backbone_cap=8192, action_k_cap=24),
    StaticActorBucketSpec(batch=256, backbone_cap=8192, action_k_cap=32),
    StaticActorBucketSpec(batch=256, backbone_cap=10240, action_k_cap=16),
    StaticActorBucketSpec(batch=256, backbone_cap=10240, action_k_cap=24),
    StaticActorBucketSpec(batch=256, backbone_cap=10240, action_k_cap=32),
    StaticActorBucketSpec(batch=256, backbone_cap=12288, action_k_cap=16),
    StaticActorBucketSpec(batch=256, backbone_cap=12288, action_k_cap=24),
    StaticActorBucketSpec(batch=256, backbone_cap=12288, action_k_cap=32),
    StaticActorBucketSpec(batch=256, backbone_cap=12288, action_k_cap=64),
    StaticActorBucketSpec(batch=256, backbone_cap=14336, action_k_cap=24),
    StaticActorBucketSpec(batch=256, backbone_cap=14336, action_k_cap=32),
    StaticActorBucketSpec(batch=256, backbone_cap=16384, action_k_cap=32),
    default_actor_bucket(DENSE_ACTION_BUCKET, action_k_cap=64),
)

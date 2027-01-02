"""Thin re-export facade over V8 actor packing, Critic packing, and pinned host slab upload."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from autospire.engine import packing as native_batch
from autospire.engine.packing import SlabFloat, SlabInteger

from .critic_packing import (
    CriticTokenKind,
    HiddenMapV8,
    PackedCriticAnchors,
    PackedCriticBatch,
    pack_actor_critic_batches,
    pack_critic_batch,
    pack_critic_native,
)
from .v8_packing import (
    ActionBucketPlan,
    PackedV8Batch,
    _apply_owner_tag_perms,
    build_action_bucket_plan,
    pack_v8_decisions,
    prepare_decision,
)

if TYPE_CHECKING:
    import torch

    from kernels.torch_device import ColumnTransfer


def pack_slab(
    device: torch.device,
    integers: Sequence[SlabInteger],
    floats: Sequence[SlabFloat] = (),
    *,
    int32s: Sequence[NDArray[np.int32] | None] = (),
) -> ColumnTransfer | None:
    """Pack host slab via engine.packing, returning a ColumnTransfer directly."""
    return native_batch.pack_slab(device, integers, floats, int32s=int32s)


__all__ = [
    "ActionBucketPlan",
    "CriticTokenKind",
    "HiddenMapV8",
    "PackedCriticAnchors",
    "PackedCriticBatch",
    "PackedV8Batch",
    "SlabFloat",
    "SlabInteger",
    "_apply_owner_tag_perms",
    "build_action_bucket_plan",
    "pack_actor_critic_batches",
    "pack_critic_batch",
    "pack_critic_native",
    "pack_slab",
    "pack_v8_decisions",
    "prepare_decision",
]

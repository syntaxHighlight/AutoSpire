"""Action scores and the serialization contract of the Scene/Trace policy."""

import hashlib
import json
from dataclasses import asdict, dataclass

from torch import Tensor

from autospire.encoding.scene_input import (
    ATTACHMENT_RELATIONS,
    BLOCK_ORDER,
    SCENE_INPUT_SCHEMA,
    SCENE_TYPES,
    BlockStatus,
)
from autospire.encoding.tensors import (
    DISCRETE_NUMBER_LIMITS,
    IDENTITY_FIELDS,
    IDENTITY_SCHEMA,
    LAYOUTS,
    RATIO_FIELDS,
    SCALES,
)
from autospire.game.numbers import SCALAR_BUCKET_BOUNDARIES
from autospire.policy.trace_backbone import trace_backbone_config

SYMBOLS = (
    "buy_card",
    "buy_potion",
    "buy_relic",
    "choose_option",
    "discard_potion",
    "end_turn",
    "finish",
    "leave_room",
    "leave_rewards",
    "take_reward",
    "skip_reward",
    "play_card",
    "remove_card",
    "select_bundle",
    "select_card_reward",
    "select_cards",
    "select_map_node",
    "select_reward_alternative",
    "use_potion",
)


@dataclass(frozen=True)
class ActionScores:
    logits: Tensor
    tokens: tuple[tuple[str, ...], ...]


def schema_fingerprint() -> str:
    """Bind stored weights to current encoding and causal action semantics.

    Model dimensions and loop counts live in the configuration. This fingerprint
    binds the fixed computation and input contract.
    """
    payload = {
        "identity": {"schema": IDENTITY_SCHEMA, "fields": IDENTITY_FIELDS},
        "scene_input": {
            "schema": SCENE_INPUT_SCHEMA,
            "types": SCENE_TYPES,
            "blocks": BLOCK_ORDER,
            "states": tuple(BlockStatus),
            "attachments": ATTACHMENT_RELATIONS,
        },
        "scene_encoder": "recursive-owner-gru-cross-record-sum-post-ln-relu-v1",
        "summary": "learned-query-multihead-attention-v1",
        "trace": trace_backbone_config(),
        "history": "map-version-summary-completed-action-causal-v1",
        "action_head": "symbol-classifier-current-scene-pointer-role-v1",
        "layouts": {kind: asdict(layout) for kind, layout in LAYOUTS.items()},
        "scales": SCALES,
        "symbols": SYMBOLS,
        "integers": "int32-sign-digits10-v1",
        "decimals": "dotnet96-sign-digits29-scale28-v1",
        "numeric_embedding": {
            "version": "semantic-buckets-continuous-silu-v1",
            "discrete_limits": DISCRETE_NUMBER_LIMITS,
            "scalar_boundaries": SCALAR_BUCKET_BOUNDARIES,
            "ratios": RATIO_FIELDS,
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

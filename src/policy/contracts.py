"""Action scores and the serialization contract of the Scene/Trace policy."""

import hashlib
import json
from dataclasses import asdict, dataclass

from torch import Tensor

from encoding.scene_input import (
    ATTACHMENT_RELATIONS,
    BLOCK_ORDER,
    SCENE_INPUT_SCHEMA,
    SCENE_TYPES,
    BlockStatus,
)
from encoding.vocabulary import (
    DISCRETE_NUMBER_LIMITS,
    IDENTITY_FIELDS,
    IDENTITY_SCHEMA,
    LAYOUTS,
    RATIO_FIELDS,
    SCALES,
)
from game.action_structure import ACTION_SYMBOLS
from game.number_schema import SCALAR_BUCKET_BOUNDARIES
from policy.trace_backbone import trace_backbone_config

SYMBOLS = ACTION_SYMBOLS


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
        "scene_encoder": "owner-attribute-and-crystal-channel-shared-scene-transformer-v4",
        "summary": "shared-scene-queries-concatenated-v4",
        "trace": trace_backbone_config(),
        "history": "current-scene-original-scene-previous-complete-action-concat-linear-start-v1",
        "action_head": "fixed-stage-and-crystal-tool-x-y-conditional-v3",
        "complete_action": "role-ordered-objects-count-sinusoidal-bidirectional-128x2x4-v1",
        "map_input": "static-update-current-legal-scene-entities-shared-act-row-col-v1",
        "value": "remaining-progress-decision-scalar-huber-trajectory-mean-detached-awr-v1",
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

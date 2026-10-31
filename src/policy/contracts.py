"""Runtime-independent encoding and action semantics bound into MLX checkpoints."""

import hashlib
import json
from dataclasses import asdict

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
from game.action_structure import ACTION_STRUCTURE_SCHEMA, ACTION_SYMBOLS
from game.number_schema import SCALAR_BUCKET_BOUNDARIES, SHARED_NUMBER_SCALE
from game.selection_order import SELECTION_ORDER_SCHEMA
from policy.mlx_config import MODEL_VERSION

SYMBOLS = ACTION_SYMBOLS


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
        "model": MODEL_VERSION,
        "scene_encoder": "query-summary-contextual-entity-writeback-v2",
        "summary": "query-concatenation-projection-v1",
        "trace": "mlx-native-gdn-conv4-no-position-v1",
        "history": "alternating-scene-complete-action-v1",
        "action_head": "compact-pointer-adaln-remdm-grid8-rescale-half-v1",
        "complete_action": "shared-roles-ordered-unknown-unordered-selection-v1",
        "map_input": "static-update-current-legal-scene-entities-shared-act-row-col-v1",
        "value": "remaining-progress-pre-action-v-complete-action-twin-q-iql-v1",
        "layouts": {kind: asdict(layout) for kind, layout in LAYOUTS.items()},
        "scales": SCALES,
        "symbols": SYMBOLS,
        "action_structure": ACTION_STRUCTURE_SCHEMA,
        "selection_order": SELECTION_ORDER_SCHEMA,
        "integers": "exact-int32-array-int64-shared-scalar-v1",
        "decimals": "dotnet96-exact-coefficient-scale28-array-v1",
        "numeric_embedding": {
            "version": "shared-multiscale-scalar-v1",
            "scale": SHARED_NUMBER_SCALE,
            "discrete_limits": DISCRETE_NUMBER_LIMITS,
            "scalar_boundaries": SCALAR_BUCKET_BOUNDARIES,
            "ratios": RATIO_FIELDS,
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

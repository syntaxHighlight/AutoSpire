"""CPU field preparation and a fixed, bucketed MLX array-only input tree."""

from collections.abc import Sequence
from typing import TypeAlias, cast

import mlx.core as mx
import numpy as np

from encoding.arrays import ArraySceneInput
from encoding.host_field_inputs import capacity as capacity
from encoding.host_field_inputs import prepare_fields_many as prepare_host_fields_many
from encoding.host_field_inputs import row_capacity as row_capacity
from encoding.vocabulary import Vocabulary

# categories, numbers, availability, Act value/status, destination row, valid row.
FieldGroupInputs: TypeAlias = tuple[mx.array, mx.array, mx.array, mx.array, mx.array,
                                  mx.array, mx.array]
FieldArrayInputs: TypeAlias = tuple[tuple[FieldGroupInputs, ...], mx.array]


def prepare_fields_many(scenes: Sequence[ArraySceneInput], vocabulary: Vocabulary,
                        *, entity_capacity: int | None = None) -> FieldArrayInputs:
    host = prepare_host_fields_many(scenes, vocabulary, entity_capacity=entity_capacity)
    return cast(FieldArrayInputs, consume_arrays(host))


def consume_arrays(tree: object) -> object:
    """Convert only NumPy leaves, preserving the fixed input tuple structure."""
    if isinstance(tree, tuple):
        return tuple(consume_arrays(child) for child in tree)
    if isinstance(tree, np.ndarray):
        return mx.array(tree)
    raise TypeError('MLX consumption requires a tuple tree of NumPy arrays')

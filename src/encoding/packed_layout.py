"""Scene-local ownership metadata routed into contiguous, isolated entity segments."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from encoding.owner_layout import (
    ATTACHMENT_TYPES,
    CONTENT_RELATIONS,
    AttachmentLevel,
    OwnerLayout,
    SubjectRelationLayout,
)
from game.observation import ProtocolError


@dataclass(frozen=True)
class PackedOwnerLayout:
    """Raw and retained subject offsets; every edge uses a global raw row index."""

    entity_offsets: NDArray[np.int64]
    subject_offsets: NDArray[np.int64]
    scene_ids: NDArray[np.int64]
    main_indices: NDArray[np.int64]
    block_ids: NDArray[np.int64]
    context_indices: NDArray[np.int64]
    references: tuple[tuple[str, ...], ...]
    levels: tuple[AttachmentLevel, ...]
    subject_relations: SubjectRelationLayout


def pack_owner_layouts(layouts: Sequence[OwnerLayout]) -> PackedOwnerLayout:
    """Merge CPU routing by ownership depth and relation kind, never by reference text."""
    entity_offsets = np.array([0, *(len(layout.references) for layout in layouts)], dtype=np.int64).cumsum()
    subject_offsets = np.array([0, *(layout.interaction_count for layout in layouts)], dtype=np.int64).cumsum()
    roots = [np.concatenate([layout.record_indices, layout.map_indices]).astype(np.int64)
             for layout in layouts]
    contexts = [np.flatnonzero(layout.block_ids[root] == 0)
                for layout, root in zip(layouts, roots, strict=True)]
    if any(len(indices) != 1 for indices in contexts):
        raise ProtocolError('Scene requires exactly one explicit context subject')

    def concatenate(arrays: Sequence[NDArray[np.generic]]) -> NDArray[np.int64]:
        return np.concatenate(arrays).astype(np.int64) if arrays else np.empty(0, dtype=np.int64)

    levels = []
    for depth in range(max((len(layout.levels) for layout in layouts), default=0) - 1, -1, -1):
        # OwnerLayout stores deepest first, so align by distance from the root,
        # rather than zipping levels of scenes with different attachment depths.
        selected = [(int(entity_offsets[index]), layout.levels[-depth - 1])
                    for index, layout in enumerate(layouts) if depth < len(layout.levels)]
        row_offsets = np.array([0, *(len(level.indices) for _, level in selected)], dtype=np.int64).cumsum()
        levels.append(AttachmentLevel(
            concatenate([level.indices + offset for offset, level in selected]),
            tuple(concatenate([level.child_indices[kind] + offset for offset, level in selected])
                  for kind in range(len(ATTACHMENT_TYPES))),
            tuple(concatenate([level.child_owners[kind] + row_offsets[index]
                               for index, (_, level) in enumerate(selected)])
                  for kind in range(len(ATTACHMENT_TYPES))),
            np.concatenate([level.counts for _, level in selected]),
            np.concatenate([level.applicable for _, level in selected]),
        ))
    relations = [layout.subject_relations for layout in layouts]
    relation = SubjectRelationLayout(
        concatenate([item.candidate_indices + entity_offsets[index]
                     for index, item in enumerate(relations)]),
        tuple(concatenate([item.content_sources[kind] + entity_offsets[index]
                           for index, item in enumerate(relations)])
              for kind in range(len(CONTENT_RELATIONS))),
        tuple(concatenate([item.content_targets[kind] + entity_offsets[index]
                           for index, item in enumerate(relations)])
              for kind in range(len(CONTENT_RELATIONS))),
        concatenate([item.map_sources + entity_offsets[index] for index, item in enumerate(relations)]),
        np.concatenate([item.map_coordinates for item in relations]) if relations else
        np.empty((0, 2), dtype=np.int64),
    )
    return PackedOwnerLayout(
        entity_offsets, subject_offsets,
        np.repeat(np.arange(len(layouts), dtype=np.int64), np.diff(subject_offsets)),
        concatenate([layout.main_indices[root] + entity_offsets[index]
                     for index, (layout, root) in enumerate(zip(layouts, roots, strict=True))]),
        concatenate([layout.block_ids[root] for layout, root in zip(layouts, roots, strict=True)]),
        np.array([int(subject_offsets[index]) + int(indices[0])
                  for index, indices in enumerate(contexts)], dtype=np.int64),
        tuple((*layout.record_references, *layout.map_references) for layout in layouts),
        tuple(levels), relation,
    )

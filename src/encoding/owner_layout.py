"""Deterministic hierarchical attachment routing over lossless raw arrays."""

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from encoding.arrays import ArrayNumber, ArraySceneInput
from encoding.scene_input import ATTACHMENT_RELATIONS
from encoding.vocabulary import Vocabulary
from game.observation import ProtocolError
from game.wire import Availability

CONTENT_RELATIONS = ('offered_by', 'member_of')


@dataclass(frozen=True)
class SubjectRelationLayout:
    """Raw entity indices and exact public destination coordinates."""

    candidate_indices: NDArray[np.generic]
    content_sources: tuple[NDArray[np.generic], ...]
    content_targets: tuple[NDArray[np.generic], ...]
    map_sources: NDArray[np.generic]
    map_coordinates: NDArray[np.generic]


ATTACHMENT_TYPES = tuple(ATTACHMENT_RELATIONS)
_ATTACHMENT_OWNERS = {
    'power': {'player', 'enemy', 'pet'},
    'card_effect': {'card'},
    'intent': {'enemy'},
}


@dataclass(frozen=True)
class AttachmentLevel:
    """One depth of owners and their already-completed immediate children."""

    indices: NDArray[np.generic]
    child_indices: tuple[NDArray[np.generic], ...]
    child_owners: tuple[NDArray[np.generic], ...]
    counts: NDArray[np.generic]
    applicable: NDArray[np.generic]


@dataclass(frozen=True)
class OwnerLayout:
    """CPU metadata: one global interaction position per real subject."""

    references: tuple[str, ...]
    main_indices: NDArray[np.generic]
    levels: tuple[AttachmentLevel, ...]
    token_owners: NDArray[np.generic]
    block_ids: NDArray[np.generic]
    context_index: int
    record_indices: NDArray[np.generic]
    map_indices: NDArray[np.generic]
    attachment_indices: NDArray[np.generic]
    record_references: tuple[str, ...]
    map_references: tuple[str, ...]
    attachment_references: tuple[str, ...]
    subject_relations: SubjectRelationLayout

    @property
    def interaction_count(self) -> int:
        return len(self.main_indices)


def prepare_owner_layout(
    item: ArraySceneInput, vocabulary: Vocabulary, *,
    referenced_refs: Collection[str] = (),
) -> OwnerLayout:
    """Validate supported addressing and preserve immediate ownership bottom-up.

    Legal references are the full action space, never demonstration labels.
    Raw fields and transport ownership edges remain untouched.
    """
    if item.vocabulary_fingerprint != vocabulary.fingerprint():
        raise ProtocolError('vocabulary fingerprint mismatch')
    positions = {ref: index for index, ref in enumerate(item.references)}
    required = set(referenced_refs)
    if not required.issubset(positions):
        raise ProtocolError('legal action reference absent from scene')
    kinds = {location: kind for kind, group in item.groups.items()
             for location in group.locations.tolist()}
    attachments = {index for index, kind in kinds.items() if kind in ATTACHMENT_RELATIONS}
    if any(positions[ref] in attachments for ref in required):
        raise ProtocolError('direct attachment action references are unsupported')
    ownership = {vocabulary.relations.index(relation) for relation in ATTACHMENT_RELATIONS.values()}
    owned_by = vocabulary.relations.index('owned_by')
    edges = item.relations.tolist()
    owners: dict[int, int] = {}
    candidates: set[int] = set()
    content: dict[str, list[tuple[int, int]]] = {kind: [] for kind in CONTENT_RELATIONS}
    map_edges: list[tuple[int, int]] = []
    for source, kind, target in edges:
        relation = vocabulary.relations[kind]
        if source in attachments and kind in ownership:
            if kind != vocabulary.relations.index(ATTACHMENT_RELATIONS[kinds[source]]):
                raise ProtocolError('attachment has an invalid typed owner')
            if source in owners:
                raise ProtocolError('attachment requires exactly one typed owner')
            if target not in kinds:
                raise ProtocolError('attachment owner is absent from scene')
            allowed = _ATTACHMENT_OWNERS.get(kinds[source])
            if allowed is not None and kinds[target] not in allowed:
                raise ProtocolError('attachment owner has an invalid object type')
            owners[source] = target
        elif source in attachments or target in attachments:
            raise ProtocolError('non-ownership attachment cross-links are unsupported')
        elif kind in ownership:
            raise ProtocolError('ownership relation source must be an attachment')
        elif kind == owned_by:
            continue
        elif relation == 'choice_in':
            if kinds[source] not in {'choice', 'reward'} or kinds[target] != 'context':
                raise ProtocolError('choice relation requires the current context')
        elif relation == 'candidate_for':
            if kinds[target] != 'prompt':
                raise ProtocolError('candidate relation requires a prompt')
            candidates.add(source)
        elif relation in CONTENT_RELATIONS:
            allowed_targets = {'choice', 'reward'} if relation == 'offered_by' else {'bundle'}
            if kinds[source] != 'card' or kinds[target] not in allowed_targets:
                raise ProtocolError('content relation requires a card and its selectable subject')
            content[relation].append((source, target))
        elif relation == 'map_edge':
            if kinds[source] != 'map_node' or kinds[target] != 'map_node':
                raise ProtocolError('map relation requires map nodes')
            map_edges.append((source, target))
        else:
            raise ProtocolError('unsupported subject relation')
    if attachments != owners.keys():
        raise ProtocolError('attachment requires exactly one typed owner')
    depths: dict[int, int] = {}
    for index in kinds:
        chain: list[int] = []
        visiting: set[int] = set()
        cursor = index
        while cursor not in depths:
            if cursor in visiting:
                raise ProtocolError('cycle in attachment ownership')
            visiting.add(cursor)
            chain.append(cursor)
            if cursor not in owners:
                depths[cursor] = 0
                break
            cursor = owners[cursor]
        for child in reversed(chain):
            if child not in depths:
                depths[child] = depths[owners[child]] + 1
    # Choice/reward/bundle subjects receive completed card instances, including
    # their effects and attributes. Keep a source row only when the full legal
    # space can address it independently or it is itself an active candidate.
    folded = {source for pairs in content.values() for source, _ in pairs
              if item.references[source] not in required and source not in candidates}
    mains = [index for index in range(len(item.references))
             if index not in attachments and index not in folded]
    main_positions = {raw: index for index, raw in enumerate(mains)}
    contexts = [index for index in mains if kinds[index] == 'context']
    if len(contexts) != 1:
        raise ProtocolError('scene requires exactly one context subject')
    levels = []
    for depth in range(max(depths.values(), default=0), -1, -1):
        indices = [index for index in range(len(item.references)) if depths[index] == depth]
        rows = {index: row for row, index in enumerate(indices)}
        child_indices = []
        child_owners = []
        counts = [[0] * len(ATTACHMENT_TYPES) for _ in indices]
        applicable = np.array([
            [kind == 'attribute' or kinds[index] in _ATTACHMENT_OWNERS[kind]
             for kind in ATTACHMENT_TYPES] for index in indices], dtype=np.bool_)
        for type_index, kind in enumerate(ATTACHMENT_TYPES):
            children = [child for child, parent in owners.items()
                        if parent in rows and kinds[child] == kind]
            targets = [rows[owners[child]] for child in children]
            child_indices.append(np.array(children, dtype=np.int64))
            child_owners.append(np.array(targets, dtype=np.int64))
            for target in targets:
                counts[target][type_index] += 1
        levels.append(AttachmentLevel(np.array(indices, dtype=np.int64),
                                      tuple(child_indices), tuple(child_owners),
                                      np.array(counts, dtype=np.int64), applicable))

    def routed(indices: NDArray[np.generic]) -> tuple[NDArray[np.generic], tuple[str, ...]]:
        kept = [index for index in indices.tolist() if index in main_positions]
        return (np.array([main_positions[index] for index in kept], dtype=np.int64),
                tuple(item.references[index] for index in kept))

    records, record_refs = routed(item.record_indices)
    maps, map_refs = routed(item.map_indices)
    coordinates: dict[int, tuple[int, int]] = {}
    if map_edges:
        group = item.groups['map_node']
        row_values, columns = group.numbers['row'], group.numbers['col']
        if not isinstance(row_values, ArrayNumber) or not isinstance(columns, ArrayNumber):
            raise ProtocolError('map coordinates require integers')
        for index, row, column, row_status, column_status in zip(
            group.locations.tolist(), row_values.values.tolist(), columns.values.tolist(),
            row_values.status.tolist(), columns.status.tolist(), strict=True,
        ):
            if row_status != int(Availability.KNOWN) or column_status != int(Availability.KNOWN):
                raise ProtocolError('map topology requires known coordinates')
            coordinates[index] = (row, column)
    subject_relations = SubjectRelationLayout(
        np.array(sorted(candidates), dtype=np.int64),
        tuple(np.array([source for source, _ in content[kind]], dtype=np.int64)
              for kind in CONTENT_RELATIONS),
        tuple(np.array([target for _, target in content[kind]], dtype=np.int64)
              for kind in CONTENT_RELATIONS),
        np.array([source for source, _ in map_edges], dtype=np.int64),
        np.array([coordinates[target] for _, target in map_edges],
                     dtype=np.int64).reshape(-1, 2),
    )
    return OwnerLayout(
        item.references, np.array(mains, dtype=np.int64), tuple(levels),
        np.arange(len(mains)),
        item.block_ids[mains], main_positions[contexts[0]], records, maps,
        np.empty(0, dtype=np.int64), record_refs, map_refs, (), subject_relations,
    )

"""Deterministic hierarchical attachment routing over lossless raw arrays."""

from collections.abc import Collection
from dataclasses import dataclass

import torch
from torch import Tensor

from encoding.arrays import ArraySceneInput
from encoding.scene_input import ATTACHMENT_RELATIONS
from encoding.tensors import Vocabulary
from game.observation import ProtocolError

ATTACHMENT_TYPES = tuple(ATTACHMENT_RELATIONS)
_ATTACHMENT_OWNERS = {
    'power': {'player', 'enemy', 'pet'},
    'card_effect': {'card'},
    'intent': {'enemy'},
}


@dataclass(frozen=True)
class AttachmentLevel:
    """One depth of owners and their already-completed immediate children."""

    indices: Tensor
    child_indices: tuple[Tensor, ...]
    child_owners: tuple[Tensor, ...]
    counts: Tensor
    applicable: Tensor


@dataclass(frozen=True)
class OwnerLayout:
    """CPU metadata: one global interaction position per real subject."""

    references: tuple[str, ...]
    main_indices: Tensor
    levels: tuple[AttachmentLevel, ...]
    token_owners: Tensor
    relations: Tensor
    block_ids: Tensor
    context_index: int
    record_indices: Tensor
    map_indices: Tensor
    attachment_indices: Tensor
    record_references: tuple[str, ...]
    map_references: tuple[str, ...]
    attachment_references: tuple[str, ...]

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
    global_edges = []
    for source, kind, target in edges:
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
        elif kind != owned_by:
            global_edges.append((source, kind, target))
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
    mains = [index for index in range(len(item.references)) if index not in attachments]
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
        applicable = torch.tensor([
            [kind == 'attribute' or kinds[index] in _ATTACHMENT_OWNERS[kind]
             for kind in ATTACHMENT_TYPES] for index in indices], dtype=torch.bool)
        for type_index, kind in enumerate(ATTACHMENT_TYPES):
            children = [child for child, parent in owners.items()
                        if parent in rows and kinds[child] == kind]
            targets = [rows[owners[child]] for child in children]
            child_indices.append(torch.tensor(children, dtype=torch.int64))
            child_owners.append(torch.tensor(targets, dtype=torch.int64))
            for target in targets:
                counts[target][type_index] += 1
        levels.append(AttachmentLevel(torch.tensor(indices, dtype=torch.int64),
                                      tuple(child_indices), tuple(child_owners),
                                      torch.tensor(counts, dtype=torch.int64), applicable))

    def routed(indices: Tensor) -> tuple[Tensor, tuple[str, ...]]:
        kept = [index for index in indices.tolist() if index in main_positions]
        return (torch.tensor([main_positions[index] for index in kept], dtype=torch.int64),
                tuple(item.references[index] for index in kept))

    records, record_refs = routed(item.record_indices)
    maps, map_refs = routed(item.map_indices)
    return OwnerLayout(
        item.references, torch.tensor(mains, dtype=torch.int64), tuple(levels),
        torch.arange(len(mains)),
        torch.tensor([(main_positions[source], kind, main_positions[target])
                      for source, kind, target in global_edges], dtype=torch.int64).reshape(-1, 3),
        item.block_ids[mains], main_positions[contexts[0]], records, maps,
        torch.empty(0, dtype=torch.int64), record_refs, map_refs, (),
    )

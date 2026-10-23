"""Deterministic interaction layout over lossless, vocabulary-bound raw arrays."""

from collections.abc import Collection
from dataclasses import dataclass

import torch
from torch import Tensor

from encoding.arrays import ArraySceneInput
from encoding.tensors import Vocabulary
from game.observation import ProtocolError


@dataclass(frozen=True)
class OwnerLayout:
    """Raw field routing and global token routing, all indices owned by the CPU.

    Main tokens precede optional owner summaries. Only main tokens are pointer
    targets. A field belongs to its immediate parent, never a transitive root.
    """

    references: tuple[str, ...]
    owner_slots: int
    main_indices: Tensor
    field_indices: Tensor
    field_owners: Tensor
    summary_owners: Tensor
    token_owners: Tensor
    relations: Tensor
    block_ids: Tensor
    record_indices: Tensor
    map_indices: Tensor
    attachment_indices: Tensor
    record_references: tuple[str, ...]
    map_references: tuple[str, ...]
    attachment_references: tuple[str, ...]

    @property
    def interaction_count(self) -> int:
        return len(self.token_owners)


def prepare_owner_layout(
    item: ArraySceneInput, vocabulary: Vocabulary, *,
    referenced_refs: Collection[str] = (), owner_slots: int = 1,
) -> OwnerLayout:
    """Fold ordinary attributes unless an actual target or another edge needs them.

    ``referenced_refs`` is the full legal action space, never demonstration
    labels. The original arrays and exact numeric columns remain untouched.
    Attributes which themselves own attachments stay independent so nested
    ownership retains the immediate parent rather than being flattened.
    """
    if type(owner_slots) is not int or owner_slots not in (1, 2):
        raise ValueError('owner_slots must be one or two')
    positions = {ref: index for index, ref in enumerate(item.references)}
    required = set(referenced_refs)
    if not required.issubset(positions):
        raise ProtocolError('legal action reference absent from scene')
    group = item.groups.get('attribute')
    attributes = set() if group is None else set(group.locations.tolist())
    ownership = vocabulary.relations.index('attribute_of')
    edges = item.relations.tolist()
    owners: dict[int, int] = {}
    independent = {positions[ref] for ref in required}
    for source, kind, target in edges:
        if source in attributes and kind == ownership:
            owners[source] = target
            # Retaining an attribute parent expresses the direct ownership of
            # its own children without inventing a transitive binding.
            if target in attributes:
                independent.add(target)
        else:
            independent.update((source, target))
    folded = attributes.intersection(owners).difference(independent)
    mains = [index for index in range(len(item.references)) if index not in folded]
    main_positions = {raw: index for index, raw in enumerate(mains)}
    fields = sorted(folded)
    field_owners = [main_positions[owners[index]] for index in fields]
    summary_owners = sorted(set(field_owners)) if owner_slots == 2 else []
    token_owners = [*range(len(mains)), *summary_owners]
    relations = [(main_positions[source], kind, main_positions[target])
                 for source, kind, target in edges if source not in folded and target not in folded]
    # Summary slots carry explicit, typed ownership in global interaction too.
    relations.extend((len(mains) + offset, ownership, owner)
                     for offset, owner in enumerate(summary_owners))

    def routed(indices: Tensor) -> tuple[Tensor, tuple[str, ...]]:
        kept = [index for index in indices.tolist() if index in main_positions]
        return (torch.tensor([main_positions[index] for index in kept], dtype=torch.int64),
                tuple(item.references[index] for index in kept))

    records, record_refs = routed(item.record_indices)
    maps, map_refs = routed(item.map_indices)
    roots = set(item.record_indices.tolist()) | set(item.map_indices.tolist())
    attachments, attachment_refs = routed(torch.tensor(
        [index for index in mains if index not in roots], dtype=torch.int64))
    raw_token_owners = [mains[index] for index in token_owners]
    return OwnerLayout(
        item.references, owner_slots, torch.tensor(mains, dtype=torch.int64),
        torch.tensor(fields, dtype=torch.int64), torch.tensor(field_owners, dtype=torch.int64),
        torch.tensor(summary_owners, dtype=torch.int64),
        torch.tensor(token_owners, dtype=torch.int64),
        torch.tensor(relations, dtype=torch.int64).reshape(-1, 3),
        item.block_ids[raw_token_owners], records, maps, attachments,
        record_refs, map_refs, attachment_refs,
    )

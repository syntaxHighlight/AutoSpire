"""CPU ownership routes and width-batched self gates for attachment sums."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from encoding.owner_layout import ATTACHMENT_TYPES, OwnerLayout
from encoding.subject_relations import PreparedSubjectRelations, prepare_subject_relations


@dataclass(frozen=True)
class AttachmentEdgeRouting:
    sources: Tensor
    targets: Tensor
    owners: Tensor
    source_attribute: bool
    target_attribute: bool


@dataclass(frozen=True)
class AttachmentLevelRouting:
    edges: tuple[AttachmentEdgeRouting, ...]


@dataclass(frozen=True)
class AttachmentRouting:
    levels: tuple[AttachmentLevelRouting, ...]
    raw_subject_indices: Tensor
    raw_attribute_indices: Tensor
    raw_to_subject: Tensor
    raw_to_attribute: Tensor
    relations: PreparedSubjectRelations


def prepare_attachment_routing(layouts: Sequence[OwnerLayout], raw_width: int) -> AttachmentRouting:
    """Resolve true rows and dependency levels before entering tensor computation.

    Every level batches edges by their actual source/target bank, not attachment
    type. Attributes and padding never acquire full Scene-width storage.
    """
    attribute_type = ATTACHMENT_TYPES.index('attribute')
    attributes = sorted({int(child) + index * raw_width
                         for index, layout in enumerate(layouts) for level in layout.levels
                         for child in level.child_indices[attribute_type].tolist()})
    attribute_set = set(attributes)
    subjects = sorted({int(row) + index * raw_width
                       for index, layout in enumerate(layouts) for level in layout.levels
                       for row in level.indices.tolist()} - attribute_set)
    positions = ({raw: index for index, raw in enumerate(subjects)},
                 {raw: index for index, raw in enumerate(attributes)})
    raw_to_subject = torch.full((len(layouts) * raw_width,), -1, dtype=torch.int64)
    raw_to_attribute = raw_to_subject.clone()
    raw_subject_indices = torch.tensor(subjects, dtype=torch.int64)
    raw_attribute_indices = torch.tensor(attributes, dtype=torch.int64)
    raw_to_subject[raw_subject_indices] = torch.arange(len(subjects))
    raw_to_attribute[raw_attribute_indices] = torch.arange(len(attributes))
    levels = []
    maximum_depth = max(len(layout.levels) for layout in layouts)
    for depth in range(maximum_depth - 1, -1, -1):
        selected = [(index, layout.levels[len(layout.levels) - 1 - depth])
                    for index, layout in enumerate(layouts) if depth < len(layout.levels)]
        grouped: dict[tuple[bool, bool], tuple[list[int], list[int]]] = {}
        for index, level in selected:
            level_indices = level.indices.tolist()
            for type_index, kind in enumerate(ATTACHMENT_TYPES):
                source_attribute = kind == 'attribute'
                for child, owner in zip(level.child_indices[type_index].tolist(),
                                        level.child_owners[type_index].tolist(), strict=True):
                    raw_child = int(child) + index * raw_width
                    raw_owner = int(level_indices[owner]) + index * raw_width
                    target_attribute = raw_owner in attribute_set
                    if target_attribute and not source_attribute:
                        raise ValueError('simple attributes can only own attributes')
                    sources, targets = grouped.setdefault((source_attribute, target_attribute), ([], []))
                    sources.append(positions[int(source_attribute)][raw_child])
                    targets.append(positions[int(target_attribute)][raw_owner])
        edges = []
        for (source_attribute, target_attribute), (sources, targets) in grouped.items():
            owners, inverse = torch.unique(torch.tensor(targets, dtype=torch.int64), sorted=True,
                                            return_inverse=True)
            edges.append(AttachmentEdgeRouting(torch.tensor(sources, dtype=torch.int64),
                                                inverse, owners, source_attribute, target_attribute))
        if edges:
            levels.append(AttachmentLevelRouting(tuple(edges)))
    return AttachmentRouting(tuple(levels), raw_subject_indices, raw_attribute_indices,
                             raw_to_subject, raw_to_attribute,
                             prepare_subject_relations(layouts, raw_width, raw_to_subject))


class AttachmentGates(nn.Module):
    """One learned self gate per actual width, shared across attachment kinds."""

    def __init__(self, dimension: int, attribute_dimension: int) -> None:
        super().__init__()
        self.gates = nn.ModuleDict({str(width): nn.Linear(width, width)
                                   for width in sorted({dimension, attribute_dimension})})

    def gate(self, values: Tensor) -> Tensor:
        gate: Tensor = self.gates[str(values.shape[-1])](values)
        return (values * gate.sigmoid()).to(values.dtype)

    def forward(self, values: Tensor) -> Tensor:
        return self.gate(values)

"""CPU relation routing and public subject updates using prebatched numbers."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from game.numbers import SHARED_NUMBER_SCALE, DecimalFeatures
from game.wire import Availability

if TYPE_CHECKING:
    from encoding.owner_layout import OwnerLayout

CONTENT_RELATIONS = ('offered_by', 'member_of')


@dataclass(frozen=True)
class SubjectRelationLayout:
    """Raw entity indices and exact, untruncated public destination coordinates."""

    candidate_indices: Tensor
    content_sources: tuple[Tensor, ...]
    content_targets: tuple[Tensor, ...]
    map_sources: Tensor
    map_coordinates: Tensor


@dataclass(frozen=True)
class ContentRouting:
    sources: Tensor
    targets: Tensor
    owners: Tensor
    number_indices: Tensor


@dataclass(frozen=True)
class PreparedSubjectRelations:
    candidate_indices: Tensor
    content: tuple[ContentRouting, ...]
    maps: ContentRouting
    map_number_indices: Tensor
    numbers: DecimalFeatures


def prepare_subject_relations(
    layouts: Sequence['OwnerLayout'], raw_width: int, raw_to_subject: Tensor,
) -> PreparedSubjectRelations:
    """Resolve sparse positive counts and all coordinates on CPU once per group."""
    def mapped(parts: Sequence[Tensor]) -> Tensor:
        return raw_to_subject[torch.cat([part + index * raw_width
                                        for index, part in enumerate(parts)])]

    values: list[Tensor] = []
    offset = 0

    def route(sources: Tensor, targets: Tensor) -> ContentRouting:
        nonlocal offset
        owners, inverse, counts = torch.unique(targets, sorted=True, return_inverse=True,
                                               return_counts=True)
        indices = torch.arange(offset, offset + len(counts))
        offset += len(counts)
        values.append(counts)
        return ContentRouting(sources, inverse, owners, indices)

    relations = [layout.subject_relations for layout in layouts]
    candidate_indices = mapped([item.candidate_indices for item in relations])
    content = tuple(route(mapped([item.content_sources[index] for item in relations]),
                          mapped([item.content_targets[index] for item in relations]))
                    for index in range(len(CONTENT_RELATIONS)))
    map_sources = mapped([item.map_sources for item in relations])
    maps = route(map_sources, map_sources)
    coordinates = torch.cat([item.map_coordinates for item in relations])
    map_number_indices = torch.arange(offset, offset + coordinates.numel()).reshape(-1, 2)
    values.append(coordinates.flatten())
    all_values = torch.cat(values).to(torch.int64)
    # Repeated coordinates and counts share values inside this forward too.
    unique, inverse = torch.unique(all_values, sorted=True, return_inverse=True)
    content = tuple(ContentRouting(item.sources, item.targets, item.owners,
                                    inverse[item.number_indices]) for item in content)
    maps = ContentRouting(maps.sources, maps.targets, maps.owners, inverse[maps.number_indices])
    magnitude = unique.float() / SHARED_NUMBER_SCALE
    numbers = DecimalFeatures(torch.full_like(unique, int(Availability.KNOWN)),
                              torch.stack((magnitude, magnitude.sign() * magnitude.abs().log1p()), -1))
    return PreparedSubjectRelations(candidate_indices, content, maps,
                                     inverse[map_number_indices], numbers)


class SubjectRelationEncoder(nn.Module):
    """Aggregate real relation destinations; numeric learning runs in field encoder."""

    def __init__(self, dimension: int, number_embedding_dim: int = 8) -> None:
        super().__init__()
        self.dimension = dimension
        self.candidate = nn.Embedding(2, dimension)
        self.content = nn.ModuleDict({
            kind: nn.Sequential(nn.Linear(dimension, dimension), nn.SiLU(),
                                nn.Linear(dimension, dimension, bias=False))
            for kind in CONTENT_RELATIONS
        })
        self.content_count_projection = nn.Linear(number_embedding_dim, dimension, bias=False)
        self.map_destination = nn.Sequential(
            nn.Linear(2 * number_embedding_dim, dimension), nn.SiLU(),
            nn.Linear(dimension, dimension, bias=False))
        self.map_count_projection = nn.Linear(number_embedding_dim, dimension, bias=False)

    def forward(self, completed: Tensor, routing: PreparedSubjectRelations, numbers: Tensor) -> Tensor:
        device = completed.device
        flags = torch.zeros(len(completed), dtype=torch.int64, device=device)
        flags[routing.candidate_indices.to(device)] = 1
        subjects: Tensor = completed + self.candidate(flags).to(completed.dtype)
        result = subjects
        for kind, item in zip(CONTENT_RELATIONS, routing.content, strict=True):
            if len(item.sources):
                messages = self.content[kind](subjects[item.sources.to(device)])
                update = messages.new_zeros((len(item.owners), self.dimension)).index_add(
                    0, item.targets.to(device), messages)
                update = update + self.content_count_projection(numbers[item.number_indices.to(device)])
                result = result.index_add(0, item.owners.to(device), update.to(result.dtype))
        maps = routing.maps
        if len(maps.sources):
            coordinates = numbers[routing.map_number_indices.to(device)].flatten(1)
            destinations = self.map_destination(coordinates)
            update = destinations.new_zeros((len(maps.owners), self.dimension)).index_add(
                0, maps.targets.to(device), destinations)
            update = update + self.map_count_projection(numbers[maps.number_indices.to(device)])
            result = result.index_add(0, maps.owners.to(device), update.to(result.dtype))
        return result

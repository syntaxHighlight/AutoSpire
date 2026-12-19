"""Validated online inputs for the value head."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .representation.planning import CriticCounts

_MAX_DRAW_ORDER = 8
_MAX_ENCOUNTER_PREFIX = 3


@dataclass(frozen=True, slots=True, eq=False)
class CriticDrawOrder:
    card_definition_index: NDArray[np.uint32]
    upgrade_level: NDArray[np.uint32]


@dataclass(frozen=True, slots=True, eq=False)
class CriticEnemyMoves:
    enemy_row: NDArray[np.uint32]
    move_index: NDArray[np.uint32]


@dataclass(frozen=True, slots=True, eq=False)
class CriticUnknownRooms:
    map_node_row: NDArray[np.uint32]
    room_kind: NDArray[np.uint8]


@dataclass(frozen=True, slots=True, eq=False)
class CriticInputs:
    revision: str
    draw_order: CriticDrawOrder | None
    normal_definition_indices: NDArray[np.uint32] | None
    elite_definition_indices: NDArray[np.uint32] | None
    enemy_moves: CriticEnemyMoves | None
    unknown_rooms: CriticUnknownRooms | None
    planning: bytes = field(init=False, repr=False)

    @property
    def record_counts(self) -> tuple[int, ...]:
        return (
            0 if self.draw_order is None else self.draw_order.card_definition_index.size,
            0 if self.normal_definition_indices is None else self.normal_definition_indices.size,
            0 if self.elite_definition_indices is None else self.elite_definition_indices.size,
            0 if self.enemy_moves is None else self.enemy_moves.enemy_row.size,
            0 if self.unknown_rooms is None else self.unknown_rooms.map_node_row.size,
        )

    def __post_init__(self) -> None:
        counts = self.record_counts
        planning = CriticCounts(extra_tokens=2 + sum(n > 0 for n in counts), pool_records=sum(counts))
        object.__setattr__(self, "planning", planning.pack())

"""Validated online inputs for the value head."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .representation.planning import CriticCounts


@dataclass(frozen=True, slots=True, eq=False)
class CriticDrawOrder:
    card_definition_index: NDArray[np.uint32]
    upgrade_level: NDArray[np.uint32]
    next_turn_draw: NDArray[np.uint8] | None = None


@dataclass(frozen=True, slots=True, eq=False)
class CriticEnemyMoves:
    enemy_row: NDArray[np.uint32]
    move_index: NDArray[np.uint32]


@dataclass(frozen=True, slots=True, eq=False)
class CriticUnknownRooms:
    map_node_row: NDArray[np.uint32]
    room_kind: NDArray[np.uint8]
    event_definition_index: NDArray[np.uint32] | None = None


@dataclass(frozen=True, slots=True, eq=False)
class CriticInputs:
    revision: str
    draw_order: CriticDrawOrder | None
    normal_definition_indices: NDArray[np.uint32] | None
    elite_definition_indices: NDArray[np.uint32] | None
    enemy_moves: CriticEnemyMoves | None
    unknown_rooms: CriticUnknownRooms | None
    record_counts: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        counts = (
            0 if self.draw_order is None else self.draw_order.card_definition_index.size,
            0 if self.normal_definition_indices is None else self.normal_definition_indices.size,
            0 if self.elite_definition_indices is None else self.elite_definition_indices.size,
            0 if self.enemy_moves is None else self.enemy_moves.enemy_row.size,
            0 if self.unknown_rooms is None else self.unknown_rooms.map_node_row.size,
        )
        object.__setattr__(self, "record_counts", counts)

    def planning(self, *, hidden_map_count: int) -> CriticCounts[int]:
        """Include the scene's hidden nodes that do not already have a room preview."""
        total = sum(self.record_counts) + hidden_map_count
        return CriticCounts(extra_tokens=2 + total, pool_records=total)

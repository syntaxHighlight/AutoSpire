"""Validated online inputs for the value head."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from . import public_decision_pb as wire
from .recipes import DecisionRecipes, RecipeError, RecipeVocabulary
from .representation.planning import CriticCounts

_FIRST_DEFINITION = 4097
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

    @classmethod
    def _bind(
        cls, message: wire.CriticInputs, decision: DecisionRecipes, vocabulary: RecipeVocabulary, move_count: int,
    ) -> CriticInputs:
        definition_limit = _FIRST_DEFINITION + len(vocabulary.message.definitions)
        normal = (_encounter_prefix(message.normal_definition_indices_u32, definition_limit)
                  if message.has_field("normal_definition_indices_u32") else None)
        elite = (_encounter_prefix(message.elite_definition_indices_u32, definition_limit)
                 if message.has_field("elite_definition_indices_u32") else None)

        draw_order = None
        if (draw := message.draw_order) is not None:
            cards = _u32(draw.card_definition_index_u32, "draw order")
            levels = _u32(draw.upgrade_level_u32, "draw order")
            if cards.size != levels.size or cards.size > _MAX_DRAW_ORDER:
                raise RecipeError("Invalid critic draw order column lengths")
            if cards.size and (int(cards.min()) < _FIRST_DEFINITION or int(cards.max()) >= definition_limit):
                raise RecipeError("Critic card definition index is outside the installed vocabulary")
            draw_order = CriticDrawOrder(cards, levels)

        enemy_moves = None
        if (moves := message.enemy_moves) is not None:
            rows = _u32(moves.enemy_row_u32, "enemy moves")
            indices = _u32(moves.move_index_u32, "enemy moves")
            _validate_rows(rows, indices.size, "enemies", decision)
            if indices.size and int(indices.max()) >= move_count:
                raise RecipeError("Critic enemy move index is outside the installed vocabulary")
            enemy_moves = CriticEnemyMoves(rows, indices)

        unknown_rooms = None
        if (rooms := message.unknown_rooms) is not None:
            rows = _u32(rooms.map_node_row_u32, "unknown rooms")
            kinds = np.frombuffer(rooms.room_kind_u8, dtype="u1")
            _validate_rows(rows, kinds.size, "map_nodes", decision)
            if kinds.size:
                if int(kinds.min()) < 1 or int(kinds.max()) > 5:
                    raise RecipeError("Invalid critic room kind")
                _validate_room_destinations(rows, decision)
            unknown_rooms = CriticUnknownRooms(rows, kinds)

        return cls(decision.revision, draw_order, normal, elite, enemy_moves, unknown_rooms)


def _encounter_prefix(data: bytes, definition_limit: int) -> NDArray[np.uint32]:
    indices = _u32(data, "encounter prefix")
    if not 1 <= indices.size <= _MAX_ENCOUNTER_PREFIX:
        raise RecipeError("Invalid Critic encounter prefix length")
    if int(indices.min()) < _FIRST_DEFINITION or int(indices.max()) >= definition_limit:
        raise RecipeError("Critic encounter definition index is outside the installed vocabulary")
    return indices


def _u32(data: bytes, block: str) -> NDArray[np.uint32]:
    if len(data) % 4:
        raise RecipeError(f"Critic {block} column has a partial item")
    return np.frombuffer(data, dtype="<u4")


def _validate_rows(
    rows: NDArray[np.uint32], value_count: int, section: str, decision: DecisionRecipes,
) -> None:
    if rows.size != value_count:
        raise RecipeError(f"Critic {section} column lengths differ")
    if rows.size:
        section_count = next((count for name, count in decision.sections if name == section), 0)
        if int(rows.max()) >= section_count or len(set(rows.tolist())) != rows.size:
            raise RecipeError(f"Critic {section} rows must be unique and within their recipe section")


def _validate_room_destinations(rows: NDArray[np.uint32], decision: DecisionRecipes) -> None:
    node_start = 0
    for name, count in decision.sections:
        if name == "map_nodes":
            break
        node_start += count
    assert decision.routes is not None
    legal = {
        int(operand.value) - node_start
        for action in decision.routes.actions if action.operation == "travel"
        for operand in action.operands if operand.role == "map_node" and operand.kind == "row"
    }
    if not legal.issuperset(rows.tolist()):
        raise RecipeError("Critic room predictions must refer to legal map destinations")

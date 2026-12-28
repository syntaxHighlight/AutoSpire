"""Read the training frame's private column via PyO3 `make_test_frame`."""

from functools import cache
from pathlib import Path

import numpy as np

from autospire.engine import load_catalog
from autospire.engine.native import load_native_extension
from autospire.engine.native_frame import BorrowedFrame
from autospire.representation.packing import pack_critic_batch

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor/spire-sim"


@cache
def _vocab():
    return load_catalog(FORK, ROOT)


def _frame(*rows: tuple[int, ...]) -> BorrowedFrame:
    ext = load_native_extension(FORK)
    raw = ext.make_test_frame(
        _vocab()._raw,
        sections=[],
        offsets=[0],
        indices=[],
        critic=[list(r) for r in rows],
    )
    return BorrowedFrame(raw)


def test_critic_borrows_sparse_rows_and_preserves_their_local_indices() -> None:
    frame = _frame((0, 17, 0), (0, 17, 3), (1, 42, 0), (3, 1, 0), (3, 3, 9))
    combat = frame.critic("combat")
    assert combat.revision == "combat" and combat.record_counts == (2, 1, 0, 2, 0)
    assert combat.unknown_rooms is None and combat.elite_definition_indices is None
    assert combat.draw_order is not None and combat.enemy_moves is not None
    assert combat.draw_order.card_definition_index.tolist() == [17, 17]
    assert combat.draw_order.upgrade_level.tolist() == [0, 3]
    assert combat.enemy_moves.enemy_row.tolist() == [1, 3]
    assert combat.enemy_moves.move_index.tolist() == [0, 9]

    travel = _frame((2, 32, 0), (4, 58, 4), (4, 1, 1), (4, 22, 5))
    decision = travel.decision("map")
    private = travel.critic(decision.revision)
    assert private is not None and private.revision == decision.revision
    assert private.draw_order is None and private.enemy_moves is None
    assert private.record_counts == (0, 0, 1, 0, 3)
    rooms = private.unknown_rooms
    assert rooms is not None
    assert rooms.room_kind.dtype == np.uint8 and rooms.map_node_row.dtype == np.uint32
    for column in (rooms.map_node_row, rooms.room_kind):
        assert np.shares_memory(column, travel.column(7)) and not column.flags.writeable
    packed = pack_critic_batch([0, 3, 4], [combat, private])
    assert packed.room_local_rows is not None and packed.room_local_rows.tolist() == [58, 1, 22]
    assert packed.room_kinds is not None and packed.room_kinds.tolist() == [4, 1, 5]
    assert packed.draw_levels is not None and packed.draw_levels.tolist() == [0, 3]
    assert packed.enemy_local_rows is not None and packed.enemy_local_rows.tolist() == [1, 3]


def test_known_empty_pile_sets_availability_without_inventing_a_card_or_token() -> None:
    empty = _frame((3, 2, 5), (5, 0, 0)).critic("combat")
    absent = _frame().critic("selection")
    assert empty.draw_order is not None and empty.draw_order.upgrade_level.size == 0
    assert empty.unknown_rooms is None and absent.draw_order is None
    packed = pack_critic_batch([0, 1, 2], [empty, absent])
    assert packed.availability[:, 0].tolist() == [1, 0]
    assert packed.availability[:, 5].tolist() == [0, 0]
    assert packed.draw_cards is None and packed.draw_levels is None
    assert packed.enemy_moves is not None and packed.enemy_moves.tolist() == [5]


def test_critic_draw_next_turn_and_unknown_room_event_definition_roundtrip() -> None:
    combat_frame = _frame((0, 17, 0, 1), (0, 29, 2, 1), (0, 31, 0, 0))
    combat = combat_frame.critic("combat")
    assert combat.draw_order is not None
    assert combat.draw_order.next_turn_draw is not None
    assert combat.draw_order.next_turn_draw.dtype == np.uint8
    assert combat.draw_order.next_turn_draw.tolist() == [1, 1, 0]
    assert np.shares_memory(combat.draw_order.next_turn_draw, combat_frame.column(7))
    assert not combat.draw_order.next_turn_draw.flags.writeable

    map_frame = _frame((4, 10, 1, 777), (4, 11, 4, 0))
    travel = map_frame.critic("map")
    assert travel.unknown_rooms is not None
    assert travel.unknown_rooms.room_kind.tolist() == [1, 4]
    assert travel.unknown_rooms.event_definition_index is not None
    assert travel.unknown_rooms.event_definition_index.dtype == np.uint32
    assert travel.unknown_rooms.event_definition_index.tolist() == [777, 0]
    assert np.shares_memory(travel.unknown_rooms.event_definition_index, map_frame.column(7))
    assert not travel.unknown_rooms.event_definition_index.flags.writeable

    # Rooms without event definitions remain None for backward compatibility.
    shop_only = _frame((4, 11, 4, 0)).critic("shop_only")
    assert shop_only.unknown_rooms is not None
    assert shop_only.unknown_rooms.event_definition_index is None

    packed = pack_critic_batch([0, 2, 4, 5], [combat, travel, shop_only])
    assert packed.draw_next_turn is not None and packed.draw_next_turn.tolist() == [1, 1, 0]
    assert packed.room_event_ids is not None and packed.room_event_ids.tolist() == [777, 0, 0]

"""Read the training frame's private column via PyO3 `make_test_frame`."""

from functools import cache
from pathlib import Path

import numpy as np

from autospire.engine import load_catalog
from autospire.engine.native import load_native_extension
from autospire.engine.rollout import BorrowedFrame
from autospire.representation.packing import pack_critic_batch

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor/spire-sim"


@cache
def _vocab():
    return load_catalog(FORK, ROOT)


def _frame(*rows: tuple[int, int, int]) -> BorrowedFrame:
    ext = load_native_extension(FORK)
    raw = ext.make_test_frame(
        _vocab()._raw,
        sections=[],
        offsets=[0],
        indices=[],
        critic=list(rows),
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
    assert packed.private_counts.tolist() == [1]
    assert packed.enemy_moves is not None and packed.enemy_moves.tolist() == [5]

"""Public decisions keep the legal ordinal domain when grouped for scoring."""

import json

import numpy as np
import pytest

from autospire.engine.native import load_native_extension
from autospire.engine.native_frame import BorrowedFrame
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.representation.scene_layout import native_layout


@pytest.mark.parametrize(("entities", "actions", "expected"), [
    (
        [
            dict(entity_type="card", zone="hand", content_id="CARD.BASH"),
            dict(entity_type="card", zone="hand", content_id="CARD.DEFEND_FOOL"),
            dict(entity_type="potion", content_id="POTION.FIRE_POTION"),
        ],
        [("PLAY_CARD", 0), ("END_TURN", None), ("PLAY_CARD", 1), ("USE_POTION", 2), ("DISCARD_POTION", 2)],
        [0, 1, 0, 2, 3],
    ),
    (
        [
            dict(entity_type="card", zone="reward", content_id="CARD.BASH"),
            dict(entity_type="reward_alternative", content_id="Skip"),
            dict(entity_type="card", zone="reward", content_id="CARD.DEFEND_FOOL"),
        ],
        [("TAKE_CARD_REWARD", 0), ("CHOOSE_REWARD_ALTERNATIVE", 1), ("TAKE_CARD_REWARD", 2)],
        [0, 1, 0],
    ),
    (
        [
            dict(entity_type="map_node", floor=3, col=i, content_id=room, reachable=True)
            for i, room in enumerate(("Unknown", "Monster", "Unknown", "Elite", "Monster"))
        ],
        [("MOVE_TO_NODE", i) for i in (3, 1, 0, 2, 4)],
        [0, 1, 2, 2, 1],
    ),
    (
        [
            dict(entity_type="shop_item", content_id=item)
            for item in ("CARD.BASH", "RELIC.BURNING_BLOOD", "MerchantCardRemovalEntry",
                         "CARD.DEFEND_FOOL", "POTION.FIRE_POTION", "RELIC.WUPPY")
        ],
        [*(("BUY_ITEM", i) for i in range(6)), ("LEAVE_ROOM", None)],
        [0, 1, 2, 0, 3, 1, 4],
    ),
    ([], [("CANCEL", None), ("FINISH_SELECTION", None)], [0, 0]),
])
def test_public_group_ids_follow_legal_ordinals(
    installed_vocab: InstalledVocabulary,
    entities: list[dict[str, object]],
    actions: list[tuple[str, int | None]],
    expected: list[int],
) -> None:
    payload = dict(
        in_combat=actions[0][0] == "PLAY_CARD",
        entities=[
            dict(entity_type="player", ref="player", act=2, floor=3, ascension=9),
            *(dict(row, ref=f"src:{i}") for i, row in enumerate(entities)),
        ],
        candidates=[dict(kind=kind, source_ref=None if i is None else f"src:{i}") for kind, i in actions],
    )
    frame = BorrowedFrame(load_native_extension().encode_public_frame(installed_vocab._raw, json.dumps(payload)))
    scene = native_layout(frame, 3)._native
    assert scene is not None
    routes = scene._raw.routes
    assert routes is not None
    groups = routes.group_ids
    assert isinstance(groups, np.ndarray) and groups.dtype == np.int32 and not groups.flags.writeable
    assert groups.tolist() == expected
    assert (frame.act, frame.ascension) == (2, 9)


@pytest.mark.parametrize("groups", [[0], [-1, 0], [0, 2]])
def test_standalone_routes_reject_missing_or_invalid_local_groups(groups: list[int]) -> None:
    empty = ([], [], [])
    with pytest.raises(ValueError, match="group"):
        load_native_extension().PyActionRoutes([0, 0], groups, empty, empty, empty, empty)

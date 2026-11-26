import base64

import pytest

from autospire.actions import ActionContractError, BoundActions, CompleteAction
from autospire.combat_action_pb import CombatActionIr, CombatPicker
from autospire.json_types import JSONObject, JSONValue
from autospire.publication import (
    AdvanceReceipt,
    AdvanceStop,
    Publication,
    PublicationError,
)

Move = CombatActionIr.Move


def _encoded(message: CombatActionIr) -> str:
    return base64.b64encode(message.to_binary()).decode("ascii")


def _frame(phase: str, **extra: JSONValue) -> JSONObject:
    return {
        "type": "decision", "decision": phase,
        "autospire": {
            "schema": Publication.schema, "action_ir_schema": Publication.action_ir_schema, "revision": "r1",
            "cards": [{"ref": "deck", "zone": "deck", "index": 9}, {"ref": "hand", "zone": "hand", "index": 2}],
            "enemies": [{"ref": "enemy", "index": 4}], "potions": [{"ref": "bottle", "index": 3}], **extra,
        },
    }


def _command(name: str, **args: JSONValue) -> JSONObject:
    return {"cmd": "action", "action": name, "args": args}


def test_finite_routes_resolve_only_current_public_indices_and_preserve_advance_boundary() -> None:
    message = CombatActionIr(
        move=[Move.PLAY_CARD, Move.END_TURN, Move.DISCARD_POTION, Move.USE_POTION, Move.USE_POTION],
        source=[2, -1, 3, 3, 3], target=[4, -1, -1, -1, 4],
    )
    frame = _frame("combat_play", combat_action_ir_v1=_encoded(message))
    publication = Publication(frame)
    binding = BoundActions.bind(publication)
    routes = [
        (CompleteAction("use", source="hand", target="enemy"), _command("play_card", card_index=2, target_index=4)),
        (CompleteAction("end_turn"), _command("end_turn")),
        (CompleteAction("discard", source="bottle"), _command("discard_potion", potion_index=3)),
        (CompleteAction("use", source="bottle"), _command("use_potion", potion_index=3)),
        (CompleteAction("use", source="bottle", target="enemy"), _command("use_potion", potion_index=3, target_index=4)),
    ]
    for action, command in routes:
        assert binding.route(action, "r1") == command
        assert binding.route(action, "r0") is None
    assert binding.route(CompleteAction("use", source="hand"), "r1") is None
    forced = _command("leave_rewards")
    start = Publication(_frame("reward_screen", revision="r0", rewards=[], legal_actions=[{"command": forced, "parameters": []}]))
    advance = {
        "type": "advance_result", "version": 2, "start_revision": "r0", "stop": "external",
        "steps": [{"command": forced, "completed": True, "after": frame}],
    }
    parsed = AdvanceReceipt.parse(start, advance)
    assert parsed.stop is AdvanceStop.EXTERNAL and parsed.final.has_finite_actions
    assert parsed.final.forced_command is None


@pytest.mark.parametrize("minimum", [0, 2])
def test_picker_uses_card_rows_and_keeps_native_order_private(minimum: int) -> None:
    picker = CombatPicker(card_row=[2, 0, 1], minimum=minimum, maximum=2, hand_ui=False, ordered=False, cancelable=True)
    publication = Publication(_frame(
        "card_select", cards=[{"ref": "m", "zone": "draw"}, {"ref": "a", "zone": "draw"}, {"ref": "z", "zone": "draw"}],
        combat_action_ir_v1=_encoded(CombatActionIr(picker=picker)), prompt={"kind": "card_select"},
    ))
    binding = BoundActions.bind(publication)
    assert [(value.ref, value.index) for value in binding.selection_candidates] == [("a", 2), ("m", 1), ("z", 0)]
    assert binding.scene["selection"]["candidate_display_order"] == "unverified"
    assert binding.route(CompleteAction("choose", control="submit", selected=("a", "z")), "r1") == _command("select_cards", indices="0,2")
    empty = _command("select_cards", indices="")
    assert binding.route(CompleteAction("choose", control="submit", selected=()), "r1") == (empty if minimum == 0 else None)
    assert binding.route(CompleteAction("choose", control="cancel"), "r1") == (empty if minimum else None)
    result = AdvanceReceipt.parse(publication, {
        "type": "advance_result", "version": 2, "start_revision": "r1", "steps": [], "stop": "empty",
    })
    assert result.stop is AdvanceStop.EMPTY


@pytest.mark.parametrize(("encoded", "error"), [
    ("%", "payload"),
    (base64.b64encode(b"\x0a\x04\x02").decode(), "payload"),
    (_encoded(CombatActionIr(move=[Move.END_TURN], source=[-1])), "unequal lengths"),
    (_encoded(CombatActionIr(move=[Move.UNSPECIFIED], source=[-1], target=[-1])), "unknown combat operation"),
    (_encoded(CombatActionIr(move=[Move.END_TURN], source=[0], target=[-1])), "cannot have"),
    (_encoded(CombatActionIr(move=[Move.PLAY_CARD], source=[9], target=[-1])), "unknown source"),
    (_encoded(CombatActionIr(move=[Move.DISCARD_POTION], source=[3], target=[4])), "invalid target"),
    (_encoded(CombatActionIr(move=[Move.USE_POTION], source=[3], target=[-2])), "invalid target"),
    (_encoded(CombatActionIr(move=[Move.PLAY_CARD], source=[2], target=[-1])), "lacks end turn"),
    (_encoded(CombatActionIr(move=[Move.END_TURN] * 2, source=[-1] * 2, target=[-1] * 2)), "duplicate combat action"),
])
def test_invalid_finite_domain_cannot_bind(encoded: str, error: str) -> None:
    with pytest.raises(PublicationError, match=error):
        Publication(_frame("combat_play", combat_action_ir_v1=encoded))


def test_picker_rejects_ambiguous_sources_missing_presence_and_bad_references() -> None:
    picker = CombatPicker(card_row=[0], minimum=0, maximum=1, ordered=False, hand_ui=True)
    def frame(**more: JSONValue) -> JSONObject:
        return _frame("card_select", combat_action_ir_v1=_encoded(CombatActionIr(picker=picker)), **more)

    with pytest.raises(PublicationError, match="two sources"):
        Publication(frame(legal_actions=[]))
    with pytest.raises(PublicationError, match="required field"):
        Publication(frame(prompt={"kind": "card_select"}))
    picker.cancelable = False
    with pytest.raises(PublicationError, match="duplicates its public contract"):
        Publication(frame(prompt={"kind": "card_select", "candidates": []}))
    picker.card_row = [99]
    with pytest.raises(PublicationError, match="unknown card"):
        Publication(frame(prompt={"kind": "card_select"}))
    picker.card_row = [0, 0]
    with pytest.raises(ActionContractError, match="distinct cards"):
        BoundActions.bind(Publication(frame(prompt={"kind": "card_select"})))
    with pytest.raises(PublicationError, match="outside a public combat decision"):
        Publication(_frame("reward_screen", combat_action_ir_v1=_encoded(CombatActionIr(picker=picker))))

from collections.abc import Sequence

import pytest

from autospire.actions import ActionContractError, BoundActions, CompleteAction
from autospire.json_types import JSONObject, JSONValue
from autospire.publication import Publication


def _decision(phase: str, *, legal: Sequence[JSONObject] = (), **extensions: JSONValue) -> Publication:
    return Publication({
        "type": "decision", "decision": phase,
        "autospire": {
            "schema": "autospire-observation-v5", "action_ir_schema": "autospire-action-ir-v2",
            "revision": "r0", "legal_actions": list(legal), **extensions,
        },
    })


def _action(action: str, **args: JSONValue) -> JSONObject:
    return {"cmd": "action", "action": action, "args": args}


def _route(command: JSONObject, **refs: str) -> JSONObject:
    return {"command": command, "parameters": [{"role": role, "ref": ref} for role, ref in refs.items()]}


def _card_prompt(
    refs: Sequence[str], *, minimum: int, maximum: int, order: str, cancelable: bool = True,
    zone: str = "deck", definitions: Sequence[str] | None = None,
) -> BoundActions:
    rows = [{"ref": ref, "index": index} for index, ref in enumerate(refs)]
    cards = [dict(row, zone=zone) for row in rows]
    if definitions is not None:
        for card, definition in zip(cards, definitions, strict=True):
            card["kind"] = definition
    prompt = {
        "kind": "card_select", "selection_order_schema": "autospire-selection-order-v3",
        "selection_order": order, "selection_ui": "grid", "allow_repeated": False,
        "parameter_role": "selected", "min_select": minimum, "max_select": maximum,
        "cancelable": cancelable, "candidates": rows,
    }
    if definitions is not None:
        prompt["submission_order_normalization"] = "definition_ordinal_v1"
    return BoundActions.bind(_decision("card_select", cards=cards, prompt=prompt))


def _select(*refs: str) -> CompleteAction:
    return CompleteAction("choose", selected=refs, control="submit")


def test_combat_routes_constrain_native_indices_and_joint_targets() -> None:
    card, enemy = {"ref": "hand:1", "index": 1, "zone": "hand"}, {"ref": "enemy:3", "index": 3}
    play, end = _action("play_card", card_index=1, target_index=3), _action("end_turn")
    binding = BoundActions.bind(_decision(
        "combat_play", cards=[card], enemies=[{"ref": "enemy:2", "index": 2}, enemy],
        legal=[_route(play, source=card["ref"], target=enemy["ref"]), _route(end)],
    ))
    action = CompleteAction("use", source="hand:1", target="enemy:3")
    assert binding.route(action, "r0") == play
    assert binding.route(action, "stale") is None
    assert binding.route(CompleteAction("use", source="hand:1", target="enemy:2"), "r0") is None
    assert binding.actions == {"kind": "active", "rules": [{"kind": "finite", "legal": [
        {"operation": "use", "source": "hand:1", "target": "enemy:3"}, {"operation": "end_turn"},
    ]}]}

    bad = _route(_action("play_card", card_index=1, target_index=2), source=card["ref"], target=enemy["ref"])
    with pytest.raises(ActionContractError, match="target reference and index disagree"):
        BoundActions.bind(_decision("combat_play", cards=[card], enemies=[enemy], legal=[bad]))


def test_composition_enforces_order_cancel_and_native_draw_positions() -> None:
    ordered = _card_prompt(["z", "a", "m"], minimum=0, maximum=999, order="ordered")
    assert ordered.scene["selection"]["maximum"] == 3
    reverse = _select("m", "z")
    assert ordered.route(reverse, "r0") == _action("select_cards", indices="2,0")
    assert ordered.route(reverse, "stale") is None
    assert ordered.route(_select(), "r0") == _action("select_cards", indices="")
    assert ordered.route(CompleteAction("choose", control="cancel"), "r0") is None

    unordered = _card_prompt(["z", "a", "m"], minimum=2, maximum=2, order="unordered")
    assert unordered.actions == {"kind": "active", "rules": [{"kind": "pending_cards"}]}
    cancel = CompleteAction("choose", control="cancel")
    assert unordered.route(cancel, "r0") == _action("select_cards", indices="")
    assert unordered.route(_select("z", "m"), "r0") == _action("select_cards", indices="0,2")
    assert unordered.route(reverse, "r0") is None
    assert unordered.route(_select("z", "z"), "r0") is None
    assert unordered.route(_select("z", "unknown"), "r0") is None
    assert unordered.route(_select("z"), "r0") is None
    assert unordered.route(_select("z", "a", "m"), "r0") is None

    draw = _card_prompt(["z", "a", "m"], minimum=2, maximum=2, order="unordered", cancelable=False, zone="draw")
    assert draw.scene["selection"]["candidate_display_order"] == "unverified"
    assert [row["ref"] for row in draw.selection_rows] == ["a", "m", "z"]
    assert draw.route(_select("a", "z"), "r0") == _action("select_cards", indices="0,1")


def test_definition_order_validates_submissions_and_preserves_ties() -> None:
    binding = _card_prompt(
        ["zeta", "alpha-first", "delta", "alpha-second", "beta", "gamma"], minimum=5, maximum=5,
        order="ordered", cancelable=False,
        definitions=["CARD.ZETA", "CARD.ALPHA", "CARD.DELTA", "CARD.ALPHA", "CARD.BETA", "CARD.GAMMA"],
    )
    selected = _select("alpha-second", "alpha-first", "beta", "delta", "zeta")
    assert binding.route(selected, "r0") == _action("select_cards", indices="3,1,4,2,0")
    assert binding.route(_select("alpha-first", "alpha-second", "beta", "delta", "zeta"), "r0") == _action(
        "select_cards", indices="1,3,4,2,0",
    )
    assert binding.route(_select("zeta", "alpha-second", "alpha-first", "beta", "delta"), "r0") is None


def test_composition_is_forced_only_when_there_is_one_complete_result() -> None:
    cards = tuple(f"deck:{number}" for number in range(2048))
    binding = _card_prompt(cards, minimum=len(cards), maximum=len(cards), order="unordered", cancelable=False)
    assert binding.space is not None
    forced = binding.space.forced_action
    assert forced == _select(*cards)
    assert binding.route(forced, "r0") == _action("select_cards", indices=",".join(map(str, range(len(cards)))))

    ordered = _card_prompt(("a", "b"), minimum=2, maximum=2, order="ordered", cancelable=False).space
    assert ordered is not None and ordered.forced_action is None

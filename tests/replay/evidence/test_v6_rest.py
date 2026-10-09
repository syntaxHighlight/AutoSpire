"""Real v6 unoffered campfire picks require native actions and their effects."""

import copy
import json
from decimal import Decimal
from pathlib import Path

import pytest

import autospire.replay.execution.segment as execution_segment

ROOT = Path(__file__).parents[3]


def rest_run(
    monkeypatch,
    *,
    cancels=0,
    heal=False,
    fault=None,
    version=6,
    native_heal=False,
    later_damage=True,
    native_heal_amount="21.0",
    heal_before_hp=55,
    heal_before_max=70,
    display_heal_amount=None,
    offered=False,
    starting_deck=None,
):
    steps = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"]
    before, middle = steps[1]["before"], steps[2]["before"]
    middle["autospire"]["prompt"]["cancelable"] = True
    chosen = next(c for c in middle["autospire"]["cards"] if c["kind"] == "CARD.BASH")
    if fault == "duplicate":
        chosen = next(
            c for c in middle["autospire"]["cards"] if c["kind"] == "CARD.STRIKE_IRONCLAD"
        )
    after = copy.deepcopy(before)
    after["decision"] = "map_select"
    after["autospire"]["choices"] = []
    after_card = next(c for c in after["autospire"]["cards"] if c["ref"] == chosen["ref"])
    after_card["upgrade"] += int(not heal)
    if heal:
        before["player"]["hp"] = 70
        after["player"]["hp"] = 80
    location = {"act": 1, "floor": 4}
    if native_heal:
        source_heal_delta = int(Decimal(native_heal_amount))
        first_healed_hp = min(heal_before_hp + source_heal_delta, heal_before_max)
        final_hp = first_healed_hp - (5 if later_damage else 0)
        before["player"].update(hp=heal_before_hp, max_hp=heal_before_max)
        before["autospire"]["choices"][0]["stats"]["heal"] = (
            native_heal_amount if display_heal_amount is None else display_heal_amount
        )
        after["player"].update(hp=final_hp, max_hp=heal_before_max)
    if heal:
        middle["player"] = copy.deepcopy(before["player"])
    picked = {"c": 10, "id": chosen["kind"].split(".", 1)[1], "up": chosen["upgrade"]}
    events = [
        {
            "t": "header",
            "replay_version": version,
            "character": "IRONCLAD",
            "ascension": 0,
            "seed": "rest",
            **({"starting_deck": starting_deck} if starting_deck is not None else {}),
        },
        {"t": "room", **location, "kind": "restsite"},
        *[
            {"t": "pick", **location, "n_picked": 0, "selector": "human", "cards": []}
            for _ in range(cancels)
        ],
        *(
            []
            if heal
            else [
                {"t": "pick", **location, "n_picked": 1, "selector": "human", "cards": [picked]},
                {"t": "upgrade", **location, "c": picked["c"], "id": picked["id"]},
            ]
        ),
        *(
            [{"t": "hp", **location, "src": "heal", "d": 10, "hp": after["player"]["hp"]}]
            if heal
            else []
        ),
        {"t": "rest", **location, "option": "heal" if heal else "smith"},
    ]
    if offered:
        deck = [c for c in middle["autospire"]["cards"] if c["zone"] == "deck"]
        candidates = {c["ref"] for c in middle["autospire"]["prompt"]["candidates"]}
        options = [
            {
                "option_index": i,
                "instance_id": 10 if c["ref"] == chosen["ref"] else i + 100,
                "option_id": c["kind"].split(".", 1)[1],
                "up": c["upgrade"],
                "presented": True,
                "selectable": c["ref"] in candidates,
            }
            for i, c in enumerate(deck)
        ]
        expanded = [
            *events[:2],
            {"t": "decision", **location, "decision_id": 1, "decision_type": "rest"},
        ]
        rest_decision_id = 1
        for event in events[2:]:
            if event["t"] == "pick":
                decision_id = len(expanded) + 1
                expanded.append(
                    {
                        "t": "decision",
                        **location,
                        "decision_id": decision_id,
                        "decision_type": "deck_select_upgrade",
                        "options": options,
                        "min_select": 1,
                        "max_select": 1,
                        "n_presented": len(options),
                        "n_selectable": len(candidates),
                    }
                )
                event.update(decision_id=decision_id, decision_type="deck_select_upgrade")
                for card in event["cards"]:
                    card["option_index"] = next(
                        o["option_index"] for o in options if o["instance_id"] == card["c"]
                    )
            elif event["t"] == "hp":
                if cancels:
                    rest_decision_id = len(expanded) + 1
                    expanded.append(
                        {
                            "t": "decision",
                            **location,
                            "decision_id": rest_decision_id,
                            "decision_type": "rest",
                        }
                    )
                event["dst"] = "player"
            elif event["t"] == "rest":
                event["decision_id"] = rest_decision_id
            expanded.append(event)
        events = expanded
    if native_heal:
        events[-2].update(d=source_heal_delta, hp=heal_before_hp + source_heal_delta)
        if later_damage:
            events.append({"t": "hp", **location, "src": "damage", "d": -5, "hp": final_hp})
        events.append({"t": "replay_pause", **location})
    if fault == "missing_completion":
        events.pop()
    elif fault == "wrong_floor":
        events[-1]["floor"] += 1
    elif fault == "mimicked":
        events[-1]["mimicked"] = True
    elif fault in {"room", "room_exit", "replay_resume", "header", "act", "end"}:
        events.insert(-1, {"t": fault, **location})
    elif fault == "wrong_upgrade":
        events[-2]["id"] = "OTHER"
    elif fault == "missing_upgrade":
        events.pop(-2)
    elif fault == "native_upgrade":
        after_card["upgrade"] -= 1
    elif fault == "disabled":
        before["autospire"]["choices"][1]["enabled"] = False
    elif fault == "cancel_options":
        before["autospire"]["choices"][0]["kind"] = "COOK"
    elif fault == "heal_hp":
        events[-2]["hp"] += 1
    elif fault == "duplicate_completion":
        events.append(copy.deepcopy(events[-1]))
    for seq, event in enumerate(events):
        event["s"] = seq
    submitted, selections = [], []
    # These fake input responses advertise the simulator's operation journals
    # explicitly. No request is inferred from the UI preview or final HP.
    base = {
        "player_ref": "player",
        "player_kind": "CHARACTER.IRONCLAD",
        **location,
        "act_floor": 4,
        "room_type": "RestSite",
        "room_kind": None,
        "round": None,
    }
    initial_hp = before["player"]["hp"]
    maximum = before["player"]["max_hp"]
    old = (
        [{**base, "cursor": 0, "before": initial_hp + 1, "after": initial_hp, "delta": -1}]
        if native_heal
        else []
    )
    before["replay_evidence"] = {
        "selections": [],
        "energy_player_ref": "player",
        "player_hp_history_version": 1,
        "player_hp_changes": old,
        "player_heal_history_version": 1,
        "player_heals": [],
        "player_max_hp_history_version": 1,
        "player_max_hp_changes": [],
    }
    middle["replay_evidence"] = copy.deepcopy(before["replay_evidence"])
    after["replay_evidence"] = copy.deepcopy(before["replay_evidence"])
    if heal:
        request = native_heal_amount if native_heal else "10"
        healed_hp = first_healed_hp if native_heal else after["player"]["hp"]
        new = after["replay_evidence"]["player_hp_changes"]
        write_cursor = None
        if healed_hp != initial_hp:
            write_cursor = len(old)
            new.append(
                {
                    **base,
                    "cursor": write_cursor,
                    "before": initial_hp,
                    "after": healed_hp,
                    "delta": healed_hp - initial_hp,
                }
            )
        receipt = {
            **base,
            "cursor": 0,
            "operation": "heal_internal",
            "status": "completed",
            "requested": request,
            "before": initial_hp,
            "after": healed_hp,
            "max_hp": maximum,
            "hp_cursor": len(old),
            "max_hp_cursor": 0,
            "entered_setter": True,
            "write_cursor": write_cursor,
        }
        after["replay_evidence"]["player_heals"].append(receipt)
        if native_heal and later_damage:
            new.append(
                {**base, "cursor": len(new), "before": healed_hp, "after": final_hp, "delta": -5}
            )
    if native_heal:
        if fault == "native_max":
            before["player"]["max_hp"] = 75
        elif fault == "native_first":
            new[1].update(after=69, delta=14)
            if later_damage:
                new[2].update(before=69, delta=final_hp - 69)
        elif fault == "native_empty":
            new[:] = copy.deepcopy(old)
        elif fault == "native_prefix":
            new[0]["after"] = 54
        elif fault == "native_cursor":
            new[1]["cursor"] = 0
        elif fault == "native_location":
            new[1]["floor"] += 1
        elif fault == "native_kind":
            new[1]["player_kind"] = "CHARACTER.SILENT"
        elif fault == "native_player":
            new[1]["player_ref"] = "other"
        elif fault == "native_unknown_version":
            after["replay_evidence"]["player_hp_history_version"] = 2
        elif fault == "native_wrong_proposal":
            events[2].update(d=22, hp=77)
        elif fault == "native_round_up":
            events[2].update(d=source_heal_delta + 1, hp=heal_before_hp + source_heal_delta + 1)
        elif fault in {"NaN", "Infinity", "-Infinity", "-1", "not-a-number"}:
            receipt["requested"] = fault
        elif fault == "native_max_roundtrip":
            after["replay_evidence"]["player_max_hp_changes"] = [
                {
                    **base,
                    "cursor": 0,
                    "before": maximum,
                    "after": maximum + 5,
                    "delta": 5,
                    "hp_cursor": len(old),
                },
                {
                    **base,
                    "cursor": 1,
                    "before": maximum + 5,
                    "after": maximum,
                    "delta": -5,
                    "hp_cursor": len(old),
                },
            ]
            receipt["max_hp_cursor"] = 2
        elif fault == "native_max_version":
            after["replay_evidence"]["player_max_hp_history_version"] = True
        elif fault == "native_missing_heal":
            after["replay_evidence"]["player_heals"] = []
        elif fault == "native_noop_without_setter":
            receipt["entered_setter"] = False
        elif fault == "native_noop_wrong_result":
            receipt["after"] -= 1
        elif fault == "native_raw_hp":
            events[2]["hp"] = 75
        elif fault == "native_later_hp":
            events[-2]["hp"] = 74
    if fault == "missing_history":
        before.pop("replay_evidence")
    original = copy.deepcopy(events)

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return before

        def submit(self, prefix, *, revision):
            submitted.append(prefix)
            if prefix[0] == "choose_option":
                state = after if prefix[1] == before["autospire"]["choices"][0]["ref"] else middle
            elif len(prefix) == 2:
                selections.append([])
                state = copy.deepcopy(before)
                if fault == "cancel_resource":
                    state["player"]["gold"] -= 1
            else:
                selections.append([{k: chosen[k] for k in ("ref", "kind", "upgrade")}])
                state = after
            state = copy.deepcopy(state)
            state.setdefault("replay_evidence", {})["selections"] = copy.deepcopy(selections)
            if fault == "cancel_history" and len(prefix) == 2:
                state["replay_evidence"]["generated_cards"] = [{"ref": "unexpected"}]
            if fault == "wrong_history" and selections:
                state["replay_evidence"]["selections"][-1] = []
            return state

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    result, samples = execution_segment._convert_segment(events, ROOT, include_noncombat=True)
    assert events == original
    return result, samples, submitted


@pytest.mark.parametrize("cancels", [0, 1, 2])
def test_v6_smith_executes_before_unoffered_pick_once(monkeypatch, cancels):
    result, samples, submitted = rest_run(monkeypatch, cancels=cancels)
    assert result["error"] == "missing terminal", result
    assert [a[0] for a in submitted] == ["choose_option", "select_cards"] * (cancels + 1)
    assert result["checks"]["native_selection"] == cancels + 1
    assert result["checks"]["v6_rest_smith_selection"] == 1
    assert len(result["normalized_rest"]) == cancels + 1
    assert samples == []


@pytest.mark.parametrize("cancels", [0, 1, 2])
def test_v6_cancel_then_heal_executes_before_hp_effect(monkeypatch, cancels):
    result, _, submitted = rest_run(monkeypatch, cancels=cancels, heal=True)
    assert result["error"] == "missing terminal", result
    assert [a[0] for a in submitted] == ["choose_option", "select_cards"] * cancels + [
        "choose_option"
    ]
    assert result["checks"]["v6_rest_heal_before_effect"] == 1


@pytest.mark.parametrize("version", [6, 7])
@pytest.mark.parametrize("heal,cancels", [(False, 0), (False, 1), (True, 0), (True, 1)])
def test_explicit_rest_offers_share_selection_and_cancellation(monkeypatch, version, heal, cancels):
    result, _, submitted = rest_run(
        monkeypatch, version=version, heal=heal, cancels=cancels, offered=True
    )
    assert result["error"] == "missing terminal", result
    assert [a[0] for a in submitted] == ["choose_option", "select_cards"] * cancels + (
        ["choose_option"] if heal else ["choose_option", "select_cards"]
    )
    assert result["checks"].get("native_selection", 0) == cancels + int(not heal)
    assert result["checks"].get("rest_before_effects", 0) == int(heal)
    assert result["normalized_rest"] == []


@pytest.mark.parametrize("offered", [False, True])
@pytest.mark.parametrize("snapshot", ["matching", "unknown_kind", "missing_card"])
def test_legacy_rest_cancel_does_not_bind_unselected_deck_instances(monkeypatch, offered, snapshot):
    steps = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"]
    source_deck = [
        {"c": i + 1, "id": c["kind"].split(".", 1)[1], "up": c["upgrade"]}
        for i, c in enumerate(steps[1]["before"]["autospire"]["cards"])
        if c["zone"] == "deck"
    ]
    if snapshot == "unknown_kind":
        source_deck[0]["id"] = "UNKNOWN_CARD"
    elif snapshot == "missing_card":
        source_deck.pop()
    result, _, submitted = rest_run(
        monkeypatch, cancels=1, heal=True, offered=offered, starting_deck=source_deck
    )
    # Legacy cancellation proves only the empty selection and unchanged rest
    # resources. Explicit offers retain their existing full-deck binding gate.
    if offered and snapshot != "matching":
        assert result["error"] == {
            "unknown_kind": "ordered deck metadata mismatch",
            "missing_card": "ordered deck size mismatch",
        }[snapshot], result
        assert [a[0] for a in submitted] == ["choose_option"]
    else:
        assert result["error"] == "missing terminal", result
        assert [a[0] for a in submitted] == ["choose_option", "select_cards", "choose_option"]
        assert len(result["validated_deck_bindings"]) == int(offered)
        assert result["checks"].get("v6_ordered_deck_binding", 0) == int(offered)


@pytest.mark.parametrize(
    "fault",
    [
        "missing_completion",
        "wrong_floor",
        "mimicked",
        "room",
        "room_exit",
        "replay_resume",
        "header",
        "act",
        "end",
        "wrong_upgrade",
        "missing_upgrade",
        "native_upgrade",
        "duplicate",
        "missing_history",
        "wrong_history",
        "disabled",
        "duplicate_completion",
    ],
)
def test_v6_rest_rejects_missing_or_conflicting_evidence(monkeypatch, fault):
    result, samples, _ = rest_run(monkeypatch, fault=fault)
    assert result["error"] != "missing terminal", result
    assert samples == []


@pytest.mark.parametrize("fault", ["cancel_options", "cancel_resource", "cancel_history"])
def test_cancelled_rest_requires_unique_selector_and_unchanged_state(monkeypatch, fault):
    result, _, _ = rest_run(monkeypatch, cancels=1, fault=fault)
    assert result["error"] in {
        "ambiguous cancelled legacy rest selection",
        "cancelled legacy rest changed native state",
        "cancelled legacy rest changed native history",
    }, result


def test_heal_requires_recorded_native_hp(monkeypatch):
    result, _, _ = rest_run(monkeypatch, heal=True, fault="heal_hp")
    assert result["error"] == "native player healing: source request mismatch", result


def test_v7_unoffered_rest_pick_stays_rejected(monkeypatch):
    result, _, submitted = rest_run(monkeypatch, version=7)
    assert result["error"] == "recorded selection absent from native history", result
    assert submitted == []


@pytest.mark.parametrize("later_damage", [False, True])
def test_v6_prefix_overheal_uses_first_write_and_pre_action_max(monkeypatch, later_damage):
    result, _, submitted = rest_run(
        monkeypatch, heal=True, native_heal=True, later_damage=later_damage
    )
    assert result["error"] == "validated reload boundary", result
    assert len(submitted) == 1
    proof = result["normalized_rest"][0]
    assert {
        key: proof[key]
        for key in (
            "source_hp",
            "source_delta",
            "hp_before",
            "max_hp_before",
            "native_hp",
            "native_delta",
            "native_hp_cursor",
        )
    } == {
        "source_hp": 76,
        "source_delta": 21,
        "hp_before": 55,
        "max_hp_before": 70,
        "native_hp": 70,
        "native_delta": 15,
        "native_hp_cursor": 1,
    }


@pytest.mark.parametrize(
    "fault",
    [
        "native_max",
        "native_first",
        "native_empty",
        "native_prefix",
        "native_cursor",
        "native_location",
        "native_kind",
        "native_player",
        "native_unknown_version",
        "native_wrong_proposal",
        "native_raw_hp",
        "native_later_hp",
        "native_max_roundtrip",
        "native_max_version",
        "native_missing_heal",
    ],
)
def test_v6_prefix_overheal_rejects_conflicts_even_with_matching_final_hp(monkeypatch, fault):
    result, _, _ = rest_run(monkeypatch, heal=True, native_heal=True, fault=fault)
    assert result["error"] != "validated reload boundary", result
    assert result["error"] != "missing terminal", result


@pytest.mark.parametrize("heal_before_hp", [19, 47])
def test_v6_fractional_rest_heal_recovers_75_max_hp_regressions(monkeypatch, heal_before_hp):
    result, _, _ = rest_run(
        monkeypatch,
        heal=True,
        native_heal=True,
        later_damage=False,
        native_heal_amount="22.5",
        heal_before_hp=heal_before_hp,
        heal_before_max=75,
    )
    assert result["error"] == "validated reload boundary", result
    proof = result["normalized_rest"][0]
    assert proof["source_delta"] == proof["native_delta"] == 22
    assert proof["native_hp"] == heal_before_hp + 22
    assert proof["native_heal_amount"] == "22.5"
    assert proof["heal_amount_rounding"] == "truncate_toward_zero"


def test_unclamped_modified_heal_is_proved_by_actual_request_and_owned_write(monkeypatch):
    result, _, _ = rest_run(
        monkeypatch,
        heal=True,
        native_heal=True,
        later_damage=False,
        native_heal_amount="36",
        display_heal_amount="21",
        heal_before_hp=30,
        heal_before_max=70,
    )
    assert result["error"] == "validated reload boundary", result
    proof = result["normalized_rest"][0]
    assert proof["native_hp"] == 66 and proof["native_delta"] == proof["source_delta"] == 36
    assert proof["native_heal_amount"] == "36"
    assert proof["heal_proposal_basis"] == "native_heal_request_and_owned_setter"


@pytest.mark.parametrize(
    "fault",
    [
        "native_first",
        "native_empty",
        "native_prefix",
        "native_cursor",
        "native_location",
        "native_kind",
        "native_player",
    ],
)
def test_modified_heal_still_requires_exact_owned_first_write(monkeypatch, fault):
    result, _, _ = rest_run(
        monkeypatch,
        heal=True,
        native_heal=True,
        later_damage=False,
        native_heal_amount="36",
        display_heal_amount="21",
        heal_before_hp=30,
        heal_before_max=70,
        fault=fault,
    )
    assert result["error"] != "validated reload boundary", result


def test_clamped_modified_heal_is_proved_by_actual_request(monkeypatch):
    result, _, _ = rest_run(
        monkeypatch,
        heal=True,
        native_heal=True,
        later_damage=False,
        native_heal_amount="36",
        display_heal_amount="21",
        heal_before_hp=55,
        heal_before_max=70,
    )
    assert result["error"] == "validated reload boundary", result
    assert result["normalized_rest"][0]["source_delta"] == 36
    assert result["normalized_rest"][0]["native_delta"] == 15


@pytest.mark.parametrize("amount", ["22.9", "23.5"])
@pytest.mark.parametrize("wrong_proposal", [False, True])
def test_fractional_overheal_truncates_and_rejects_round_up_even_with_same_clamp(
    monkeypatch,
    amount,
    wrong_proposal,
):
    result, _, _ = rest_run(
        monkeypatch,
        heal=True,
        native_heal=True,
        native_heal_amount=amount,
        fault="native_round_up" if wrong_proposal else None,
    )
    if wrong_proposal:
        assert result["error"] == "native player healing: source request mismatch", result
    else:
        assert result["error"] == "validated reload boundary", result
        proof = result["normalized_rest"][0]
        assert proof["source_delta"] == int(Decimal(amount))
        assert proof["native_hp"] == 70


@pytest.mark.parametrize("amount", ["NaN", "Infinity", "-Infinity", "-1", "not-a-number"])
def test_native_rest_heal_rejects_invalid_decimal_amount_without_crashing(monkeypatch, amount):
    result, _, _ = rest_run(monkeypatch, heal=True, native_heal=True, fault=amount)
    assert result["error"] in {
        "native player healing: invalid native request",
    }, result


def test_full_hp_rest_has_a_proved_request_without_a_field_write(monkeypatch):
    result, _, submitted = rest_run(
        monkeypatch,
        heal=True,
        native_heal=True,
        later_damage=False,
        heal_before_hp=70,
        heal_before_max=70,
    )
    assert result["error"] == "validated reload boundary", result
    assert len(submitted) == 1
    proof = result["normalized_rest"][0]
    assert proof["source_hp"] == 91 and proof["source_delta"] == 21
    assert proof["native_hp"] == 70 and proof["native_delta"] == 0
    assert proof["native_hp_cursor"] is None
    assert proof["native_heal_cursor"] == 0


@pytest.mark.parametrize(
    "fault", ["native_missing_heal", "native_noop_without_setter", "native_noop_wrong_result"]
)
def test_full_hp_rest_cannot_borrow_snapshot_equality_as_a_heal_receipt(monkeypatch, fault):
    result, _, _ = rest_run(
        monkeypatch,
        heal=True,
        native_heal=True,
        later_damage=False,
        heal_before_hp=70,
        heal_before_max=70,
        fault=fault,
    )
    assert result["error"].startswith("native player healing:"), result
    assert result["normalized_rest"] == []


def test_rest_rejects_maximum_hp_roundtrip_despite_unchanged_final_maximum(monkeypatch):
    result, _, _ = rest_run(
        monkeypatch,
        heal=True,
        native_heal=True,
        later_damage=False,
        fault="native_max_roundtrip",
    )
    assert (
        result["error"] == "native player healing: unsupported maximum HP changes during Heal input"
    ), result
    assert result["normalized_rest"] == []


@pytest.mark.parametrize("display", ["0", "1", "21", "999"])
def test_display_preview_is_not_a_native_heal_request(monkeypatch, display):
    result, _, _ = rest_run(
        monkeypatch,
        heal=True,
        native_heal=True,
        later_damage=False,
        native_heal_amount="36",
        display_heal_amount=display,
        heal_before_hp=55,
        heal_before_max=70,
    )
    assert result["error"] == "validated reload boundary", result
    proof = result["normalized_rest"][0]
    assert proof["native_heal_amount"] == "36"
    assert proof["source_delta"] == 36 and proof["native_delta"] == 15

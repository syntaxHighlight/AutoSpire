"""Recognize recorded turn boundaries without executing game rules."""

from copy import deepcopy


def source_combat_round(event, recorder_version):
    """v7's explicit round is distinct from its local player turn counter n."""
    if type(event.get("n")) is not int or event["n"] <= 0:
        return None
    value = event.get("round") if recorder_version == 7 and "round" in event else event.get("n")
    return value if type(value) is int and value > 0 else None


def auto_play_turn_end(events, index):
    """Find a recorded player end-turn through passive effects only."""
    start = events[index]
    for event in events[index + 1 :]:
        if any(event.get(key) != start[key] for key in ("act", "floor") if key in start):
            return None
        if event["t"] == "end_turn":
            return event["s"] if event["side"] == "player" else None
        if event["t"] == "play" and event.get("auto") is True:
            continue
        if event["t"] == "intent" and event.get("at") in {"turn_end", "set"}:
            continue
        if event["t"] not in {
            "block",
            "power",
            "hit",
            "hp",
            "death",
            "power_lost",
            "power_negated",
            "energy",
            "exhaust",
            "discard",
            "flush",
            "draw",
            "generate",
            "upgrade",
            "deck",
            "play_blocked",
        }:
            return None
    return None


def lightning_turn_end_boundary(events, index, round_number):
    """Locate a recorded end-turn input behind a cardless passive hit suffix."""
    first = events[index]
    if (
        first.get("t") != "hit"
        or first.get("src") != "player"
        or first.get("card") is not None
        or type(first.get("dmg")) is not int
        or first["dmg"] < 0
    ):
        return None
    for event in events[index + 1 :]:
        if any(event.get(k) != first.get(k) for k in ("act", "floor")):
            return None
        if event["t"] == "end_turn":
            return (
                event["s"]
                if event.get("side") == "player" and event.get("n") == round_number
                else None
            )
        if event["t"] not in {"hit", "power", "block", "energy", "exhaust", "discard", "flush"}:
            return None
    return None


def regen_turn_end_boundary(events, index, round_number, character):
    """Bind the recorder's adjacent Heal proposal/callback to a future input."""
    if index + 2 >= len(events):
        return None
    proposal, callback, power = events[index : index + 3]
    if not (
        proposal.get("t") == callback.get("t") == "hp"
        and proposal.get("src") == "heal"
        and callback.get("src") is None
        and all(
            event.get("dst") == "player"
            and "dst_cid" not in event
            and type(event.get("d")) is int
            and event["d"] > 0
            and type(event.get("hp")) is int
            and event["hp"] >= 0
            for event in (proposal, callback)
        )
        and proposal["d"] == callback["d"]
        and power.get("t") == "power"
        and power.get("src") == "effect"
        and power.get("id") == "REGEN_POWER"
        and type(power.get("n")) is int
        and power["n"] == -1
        and power.get("tgt") == character
        and "tgt_cid" not in power
        and power.get("card") is None
    ):
        return None
    first = proposal
    for offset, event in enumerate(events[index:]):
        if (
            any(type(event.get(k)) is not int or event[k] != first.get(k) for k in ("act", "floor"))
            or type(event.get("s")) is not int
            or event["s"] != first.get("s", -1) + offset
        ):
            return None
        if event["t"] == "end_turn":
            return (
                index + offset
                if event.get("side") == "player"
                and type(event.get("n")) is int
                and event["n"] == round_number
                else None
            )
        if offset >= 2 and event["t"] not in {
            "hit",
            "power",
            "block",
            "energy",
            "exhaust",
            "discard",
            "flush",
        }:
            return None
    return None


def legacy_passive_turn_end_plan(events, index, *, round_number, hand, orbs, room):
    """Bind effects preceding an explicitly recorded v6 end-turn input."""
    first = events[index]
    anchor = first
    if first.get("t") == "hp":
        if (
            first.get("dst") != "player"
            or type(first.get("d")) is not int
            or first["d"] >= 0
            or index + 1 >= len(events)
        ):
            return None
        anchor = events[index + 1]
    if (
        anchor.get("t") != "hit"
        or anchor.get("src") != "player"
        or type(anchor.get("dmg")) is not int
        or anchor["dmg"] < 0
    ):
        return None
    status = anchor.get("card")
    damage_cards = {"INFECTION", "BURN", "BECKON"}
    card_anchor = (
        status in damage_cards
        and anchor.get("dst") == "player"
        and any(c["kind"] == "CARD." + status for c in hand)
    )
    orb_anchor = (
        status is None
        and anchor.get("dst_cid") is not None
        and any(o["kind"] in {"ORB.LIGHTNING_ORB", "ORB.GLASS_ORB"} for o in orbs)
    )
    if not (card_anchor or orb_anchor) or room is None or type(round_number) is not int:
        return None
    allowed = {
        "hp",
        "hit",
        "power",
        "block",
        "exhaust",
        "discard",
        "flush",
        "energy",
        "draw",
        "generate",
        "orb_passive",
        "orb_evoke",
        "death",
        "power_lost",
        "play_blocked",
    }
    for offset, event in enumerate(events[index:]):
        if (
            type(event.get("s")) is not int
            or event["s"] != first.get("s", -1) + offset
            or any(
                type(event.get(k)) is not int or event[k] != room.get(k) for k in ("act", "floor")
            )
        ):
            return None
        if event["t"] == "end_turn":
            if (
                event.get("side") != "player"
                or type(event.get("n")) is not int
                or event["n"] != round_number
            ):
                return None
            return {
                "source_index": index,
                "completion_index": index + offset,
                "trace": deepcopy(events[index : index + offset + 1]),
            }
        if event["t"] not in allowed:
            return None
    return None


def play_energy_payment(events, index):
    """A payment may precede star payment and resource-triggered passive hooks."""
    for previous_index in range(index - 1, -1, -1):
        previous = events[previous_index]
        if previous["t"] == "energy":
            return previous
        if previous["t"] not in {"stars", "power", "power_lost", "relic_counter"}:
            break
    return None

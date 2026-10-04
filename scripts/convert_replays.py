"""Conservative replay conversion with optional checked noncombat demonstrations.

Unsupported mechanics stop a run. Pending combat samples are discarded on failure.
This extends the pinned feasibility probe; checks are partial, not full engine-state equality.
"""

import argparse
import collections
import concurrent.futures
import functools
import gzip
import hashlib
import json
import os
import signal
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

from autospire.actions import ActionSpace
from autospire.engine import EngineClient
from autospire.observation import ObservationAdapter
from autospire.replay_compatibility import game_version_matches


def architect_ending_dialogues(logs):
    """Recognize only a linear cosmetic ending followed by native run cleanup.

    The pinned Architect selects dialogue length from account wins, absent from
    journals. This does not reconstruct that account state or accept gameplay
    effects/branches between dialogue and victory. Native WinRun and final state
    checks remain mandatory; RUN_MANAGER death alone is never proof of victory.
    """
    start = next(
        (
            i
            for i, e in enumerate(logs)
            if e.get("t") == "outcome" and e.get("option_id") == "THE_ARCHITECT.dialogue.0"
        ),
        None,
    )
    if start is None:
        return set()
    tail = logs[start:]
    if len(tail) < 5 or [e.get("t") for e in tail[-2:]] != ["death", "end"]:
        return set()
    death, end = tail[-2:]
    if (
        death.get("tgt") != "player"
        or death.get("killed_by") != "RUN_MANAGER"
        or death.get("removal_prevented") is not False
        or end.get("capture_status") != "complete"
        or end.get("hp", 0) <= 0
    ):
        return set()
    offers = {e.get("decision_id"): e for e in logs[:start] if e.get("t") == "decision"}
    dialogues = set()
    expect_outcome = True
    proceeded = False
    for e in tail[:-2]:
        if proceeded:
            return set()
        if not expect_outcome:
            if e.get("t") != "decision":
                return set()
            offers[e.get("decision_id")] = e
        else:
            key = e.get("option_id")
            offer = offers.get(e.get("decision_id"), {})
            options = offer.get("options", [])
            if (
                e.get("t") != "outcome"
                or e.get("outcome") != "chosen"
                or e.get("decision_type") != "event"
                or e.get("option_index") != 0
                or offer.get("event_id") != "THE_ARCHITECT"
                or offer.get("decision_type") != "event"
                or len(options) != 1
                or options[0].get("option_id") != key
                or options[0].get("option_index") != 0
                or options[0].get("selectable") is not True
            ):
                return set()
            if key == "PROCEED":
                proceeded = True
            elif key == f"THE_ARCHITECT.dialogue.{len(dialogues)}" and len(dialogues) < 3:
                dialogues.add(e["s"])
            else:
                return set()
        expect_outcome = not expect_outcome
    return dialogues if proceeded else set()


def equivalent_potion_choices(choices, action):
    """Only the two duplicate cases verified on the pinned native build.

    Identity and list position may differ; every exposed property must agree.
    Other potion kinds remain ambiguous until their native behavior is verified.
    """
    field, kind = {
        "take_reward": ("model_id", "POTION.WEAK_POTION"),
        "use_potion": ("kind", "POTION.DEXTERITY_POTION"),
    }[action]
    if len(choices) != 2 or any(c.get(field) != kind for c in choices):
        return False
    if action == "take_reward" and not all(c.get("enabled") for c in choices):
        return False
    if len({c["ref"] for c in choices}) != 2 or len({c["index"] for c in choices}) != 2:
        return False
    return all(
        {k: v for k, v in c.items() if k not in {"ref", "index"}}
        == {k: v for k, v in choices[0].items() if k not in {"ref", "index"}}
        for c in choices[1:]
    )


def retained_hand(event, previous_hand, card_refs):
    """AfterFlush describes all retained cards, not all earlier hand departures."""
    groups = []
    for field in ("flushed_c", "retained_c"):
        values = event.get(field)
        if (
            not isinstance(values, list)
            or any(type(cid) is not int for cid in values)
            or len(set(values)) != len(values)
            or any(cid not in card_refs or cid not in previous_hand for cid in values)
        ):
            raise ValueError(f"invalid flush boundary: {field}")
        groups.append(set(values))
    if groups[0] & groups[1]:
        raise ValueError("overlapping flush boundary")
    return list(event["retained_c"])


def deck_pick_indices(pick, offer, candidates, observed_cards):
    """Use recorded indices only after validating the complete native selection surface."""

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    require(
        offer is not None
        and offer.get("decision_id") == pick.get("decision_id")
        and offer.get("decision_type") == pick.get("decision_type"),
        "missing deck selection offer",
    )
    options = offer.get("options", [])
    deck = [c for c in observed_cards if c.get("zone") == "deck"]
    require(len(options) == offer.get("n_presented"), "deck selection offer count mismatch")
    if len(options) != len(deck):
        # Some recorder hooks capture only the filtered selector candidates;
        # others capture the full deck including disabled cards.
        require(
            len(options) == len(candidates) and all(o.get("selectable") is True for o in options),
            "deck selection offer count mismatch",
        )
        by_ref = {c["ref"]: c for c in observed_cards}
        deck = [by_ref[ref] for ref, _ in sorted(candidates.items(), key=lambda item: item[1])]
    require(
        {o.get("option_index") for o in options} == set(range(len(deck))),
        "invalid deck selection option index",
    )
    offered = {}
    instances = set()
    selectable_refs = set()
    for option in options:
        i = option["option_index"]
        require(type(i) is int and i not in offered, "invalid deck selection option index")
        require(
            option.get("presented") is True and type(option.get("selectable")) is bool,
            "unsupported deck selection availability",
        )
        card = deck[i]
        require(
            card["kind"] == "CARD." + option["option_id"]
            and card["upgrade"] == option.get("up", 0),
            "deck selection offer mismatch",
        )
        cid = option.get("instance_id")
        require(type(cid) is int and cid not in instances, "invalid deck selection instance")
        instances.add(cid)
        offered[i] = option
        if option["selectable"]:
            selectable_refs.add(card["ref"])
    require(
        selectable_refs == set(candidates) and len(candidates) == offer.get("n_selectable"),
        "deck selection availability mismatch",
    )
    indices = []
    picked_options = set()
    for card in pick["cards"]:
        i = card.get("option_index")
        require(
            type(i) is int and i in offered and i not in picked_options,
            "invalid picked option index",
        )
        option = offered[i]
        require(
            card["c"] == option["instance_id"]
            and card["id"] == option["option_id"]
            and card.get("up", 0) == option.get("up", 0),
            "picked option identity mismatch",
        )
        require(option["selectable"], "picked disabled deck option")
        picked_options.add(i)
        indices.append(candidates[deck[i]["ref"]])
    require(
        len(indices) == pick["n_picked"]
        and offer["min_select"] <= len(indices) <= offer["max_select"],
        "pick count mismatch",
    )
    return indices


def opening_card_refs(event, deck, native, upgrades=None):
    """Bind the recorder's ordered combat handles at the same native hook boundary."""
    ids, origins = event["order_c"], event["order_deck_c"]
    if len(ids) != len(origins) or len(ids) != len(native):
        raise ValueError("opening card count mismatch")
    if (
        any(type(cid) is not int or cid <= 0 for cid in ids + origins)
        or len(set(ids)) != len(ids)
        or len(set(origins)) != len(origins)
        or len({c["ref"] for c in native}) != len(native)
    ):
        raise ValueError("opening card identity mismatch")
    result = {}
    for cid, origin, card in zip(ids, origins, native):
        recorded = deck.get(origin)
        upgraded = (upgrades or {}).get(cid, {"count": 0})
        if (
            recorded is None
            or card["kind"] != "CARD." + recorded["id"]
            or card["upgrade"] != recorded.get("up", 0) + upgraded["count"]
            or (upgraded["count"] and upgraded["id"] != recorded["id"])
        ):
            raise ValueError("opening card metadata mismatch")
        result[cid] = card["ref"]
    return result


def track_selected_combat_cards(selected, after_cards, card_refs, hand):
    """A recorded pick can move its existing instance without a draw/discard event."""
    actual_hand = {c["ref"] for c in after_cards if c["zone"] == "hand"}
    for cid, before in selected:
        if before["zone"] not in {"hand", "draw", "discard", "exhaust", "play"}:
            continue  # Generated offers are bound by their separate generate record.
        ref = before["ref"]
        if (cid in card_refs and card_refs[cid] != ref) or any(
            other != cid and value == ref for other, value in card_refs.items()
        ):
            raise ValueError("selected card identity mismatch")
        card_refs[cid] = ref
        if ref in actual_hand:
            if cid not in hand:
                hand.append(cid)
        elif cid in hand:
            hand.remove(cid)


def terminal_ethereal_tail(events, index):
    """Require recorded ethereal exhausts and their passive damage in a terminal tail."""
    if events[index]["t"] not in {"block", "hit", "exhaust"}:
        return None
    exhausted = []
    killer = None
    for following in events[index:]:
        if following["t"] == "combat_end":
            return (
                (exhausted, killer)
                if exhausted and killer and following["result"] == "victory"
                else None
            )
        if following["t"] not in {"block", "hit", "exhaust", "death", "power", "power_lost"}:
            return None
        if following["t"] == "exhaust":
            if not following.get("ethereal"):
                return None
            exhausted.append(following)
        if following["t"] == "death" and following.get("killed_by") in {
            "CHARONS_ASHES",
            "JUGGERNAUT_POWER",
        }:
            killer = following["killed_by"]
    return None


def terminal_turn_end_effect(events, index):
    """Recognize a terminal passive-effect suffix with no recorded command boundary."""
    if terminal_ethereal_tail(events, index):
        return "ETHEREAL_EXHAUST"
    event = events[index]
    damage_orbs = {"LIGHTNING_ORB", "GLASS_ORB"}
    if event["t"] == "orb_passive" and event.get("id") in damage_orbs | {"DARK_ORB", "FROST_ORB"}:
        cause = "ORB_PASSIVES"
    elif event["t"] == "block" and event.get("src") == "player":
        cause = "PLATING_JUGGERNAUT"
    elif event["t"] == "hit" and event.get("src") == "player" and "card" not in event:
        cause = "THE_BOMB_POWER"
    else:
        return None
    matching_death = False
    seen_damage_orbs = set()
    for following in events[index:]:
        if following["t"] == "combat_end":
            return cause if matching_death and following["result"] == "victory" else None
        if following["t"] not in {"orb_passive", "hit", "death", "power_lost", "block", "power"}:
            return None
        if following["t"] == "orb_passive" and following.get("id") in damage_orbs:
            seen_damage_orbs.add(following["id"])
        if following["t"] == "death":
            killed_by = following.get("killed_by")
            if cause == "ORB_PASSIVES" and killed_by in seen_damage_orbs:
                cause = killed_by
            if (
                killed_by == cause
                or (cause in damage_orbs and killed_by in seen_damage_orbs)
                or (cause == "PLATING_JUGGERNAUT" and killed_by == "JUGGERNAUT_POWER")
            ):
                matching_death = True
    return None


def auto_play_turn_end(events, index):
    """Find a recorded player end-turn through passive effects only."""
    for event in events[index + 1 :]:
        if event["t"] == "end_turn":
            return event["s"] if event["side"] == "player" else None
        if event["t"] == "play" and event.get("auto"):
            continue
        if event["t"] == "intent" and event.get("at") == "turn_end":
            continue
        if event["t"] not in {
            "block",
            "power",
            "hit",
            "energy",
            "exhaust",
            "discard",
            "flush",
            "draw",
            "generate",
            "upgrade",
            "deck",
        }:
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


class RestartPlanError(ValueError):
    def __init__(self, message, branches, canonical):
        super().__init__("restart: " + message)
        self.branches = branches
        self.canonical = canonical


def checkpoint_card_mapping(previous, deck, remap):
    """Match a saved ordered deck, never search permutations of duplicate cards."""

    def require(ok, message):
        if not ok:
            raise ValueError("restart: " + message)

    require(
        len(previous) == len(deck)
        and len({c["c"] for c in previous}) == len(previous)
        and len({c["c"] for c in deck}) == len(deck),
        "checkpoint deck size or identities differ",
    )
    require(
        [{k: v for k, v in c.items() if k != "c"} for c in previous]
        == [{k: v for k, v in c.items() if k != "c"} for c in deck],
        "saved deck differs from room entry",
    )
    mapping = {old["c"]: new["c"] for old, new in zip(previous, deck)}
    pairs = remap.get("cards", [])
    require(
        len({p["from"] for p in pairs}) == len(pairs) == len({p["to"] for p in pairs}),
        "duplicate remap identities",
    )
    require(
        all(p["from"] not in mapping or mapping[p["from"]] == p["to"] for p in pairs),
        "recorded remap contradicts checkpoint order",
    )
    if remap.get("exact") is True:
        require(
            {p["from"]: p["to"] for p in pairs} == mapping, "exact remap does not cover entry deck"
        )
    else:
        require(remap.get("exact") is False, "missing remap precision")
    return mapping


def in_process_restart(canonical, logs, index):
    """Plan a recorded room-entry rewind without importing runtime state."""
    event = logs[index]

    def require(ok, message):
        if not ok:
            raise ValueError("restart: " + message)

    require(index + 1 < len(logs) and logs[index + 1]["t"] == "deck", "missing saved deck")
    floor = (event.get("act"), event.get("floor"))
    require(None not in floor, "missing room location")
    boundary = next(
        (i for i, e in enumerate(canonical) if (e.get("act"), e.get("floor")) == floor), None
    )
    require(boundary is not None, "room entry was not recorded")
    old_tail = canonical[boundary:]
    old_room = next((e for e in old_tail if e["t"] == "room"), {})
    new_tail = []
    for e in logs[index + 1 :]:
        if (
            e["t"] == "outcome"
            and e.get("outcome") in {"cancelled", "decline"}
            and e.get("n_selected", 0) == 0
            and not e.get("selected_option_indices")
            and any(
                old.get("decision_id") == e.get("decision_id")
                and old.get("decision_type", "").startswith("deck_select")
                and old.get("decision_type") == e.get("decision_type")
                and old["t"] == "decision"
                for old in old_tail
            )
        ):
            new_tail.append(e)
            continue
        if e["t"] in {
            "outcome",
            "play",
            "pick",
            "potion_start",
            "end_turn",
            "end",
            "header",
            "remap",
            "resume",
            "console",
            "gap",
        }:
            break
        new_tail.append(e)
    new_room = next((e for e in new_tail if e["t"] == "room"), {})
    require(
        old_room.get("kind") == new_room.get("kind")
        and old_room.get("kind") in {"combat", "event"}
        and old_room.get("depth") == new_room.get("depth") == 1
        and all(
            old_room.get(k) == new_room.get(k) for k in ("id", "coord", "room_type", "act", "floor")
        ),
        "unsupported or changed in-process room",
    )
    require(
        not any(
            e["t"] in {"combat_end", "event_proceed", "room_exit", "header", "end"}
            for e in old_tail
        ),
        "combat already finished or boundary changed",
    )
    if old_room["kind"] == "combat":
        old = next((e for e in old_tail if e["t"] == "combat_start"), {})
        new = next((e for e in new_tail if e["t"] == "combat_start"), {})
        old_id, new_id = old.get("combat_id", ""), new.get("combat_id", "")
        base, separator, attempt = new_id.rpartition("#")
        require(
            bool(old_id)
            and separator
            and attempt.isdigit()
            and base == old_id.split("#")[0]
            and int(attempt) > (int(old_id.split("#")[1]) if "#" in old_id else 0),
            "combat attempt identity changed",
        )
        require(
            old.get("rng_state") is not None and old["rng_state"] == new.get("rng_state"),
            "combat checkpoint RNG counters changed",
        )
        require(
            old.get("enemies")
            and [{k: v for k, v in e.items() if k != "cid"} for e in old["enemies"]]
            == [{k: v for k, v in e.items() if k != "cid"} for e in new.get("enemies", [])],
            "combat checkpoint enemies changed",
        )
    else:
        require(old_room.get("id") != "CRYSTAL_SPHERE", "crystal sphere recovery abandoned")
        old_offer = next(
            (e for e in old_tail if e["t"] == "decision" and e.get("decision_type") == "event"), {}
        )
        new_offer = next(
            (e for e in new_tail if e["t"] == "decision" and e.get("decision_type") == "event"), {}
        )
        require(
            old_offer.get("event_id") == new_offer.get("event_id") == old_room.get("id")
            and old_offer.get("options")
            and old_offer["options"] == new_offer.get("options"),
            "event entry options changed or missing",
        )
    previous = logs[0].get("starting_deck", [])
    for e in canonical[:boundary]:
        if e["t"] == "deck":
            previous = e["cards"]
    for e in old_tail:
        if e["t"] == "room":
            break
        if e["t"] == "deck":
            previous = e["cards"]
        elif e["t"] == "replay_resume":
            previous = e["header"]["starting_deck"]
    deck = logs[index + 1]["cards"]
    mapping = checkpoint_card_mapping(previous, deck, event)
    metadata = {
        "resume_sequence": event["s"],
        "discard_from_sequence": canonical[boundary]["s"],
        "exit_sequence": event["s"],
        "room": new_room["id"],
        "mode": "in_process_" + old_room["kind"],
        "expected_stop": "validated reload boundary",
        "mapping_origin": "recorded" if event.get("exact") else "checkpoint_order",
        "card_mapping": mapping,
    }
    # This marker validates the abandoned prefix, never executes a game command.
    prefix = canonical + [{"t": "replay_pause", "s": event["s"]}]
    return prefix, metadata, canonical[:boundary]


def replay_restarts(logs):
    """Plan exact room-entry rewinds; callers must validate abandoned attempts.

    This reconstructs the accepted timeline by re-executing its prefix. It never
    imports HP, cards, RNG values, or enemies into a running engine.
    """
    canonical, branches = [], []
    skip = set()

    def require(ok, message):
        if not ok:
            raise RestartPlanError(message, branches, canonical + logs[index:])

    for index, event in enumerate(logs):
        if index in skip:
            continue
        if event["t"] == "remap" and event.get("in_process") is True:
            try:
                prefix, metadata, remaining = in_process_restart(canonical, logs, index)
            except (ValueError, KeyError, TypeError) as error:
                raise RestartPlanError(str(error), branches, canonical + logs[index:]) from error
            canonical = remaining
            branches.append((prefix, metadata))
            continue
        if event["t"] != "resume":
            canonical.append(event)
            continue
        require(
            len(canonical) >= 2
            and canonical[-1]["t"] == "header"
            and canonical[-2]["t"] == "end"
            and canonical[-2].get("terminal_reason") == "left_run"
            and canonical[-2].get("is_game_over") is False,
            "missing exit/header boundary",
        )
        header, original = canonical[-1], logs[0]
        require(
            all(
                header.get(key) == original.get(key)
                for key in (
                    "seed",
                    "character",
                    "ascension",
                    "build_id_full",
                    "replay_version",
                    "player_count",
                    "game_mode",
                    "modifiers",
                    "mods",
                )
            ),
            "run identity or environment changed",
        )
        require(index + 1 < len(logs), "missing remap")
        remap = logs[index + 1]
        require(remap["t"] == "remap", "missing remap")
        deck = header.get("starting_deck", [])
        floor = (event.get("act"), event.get("floor"))
        require(None not in floor, "missing room location")
        boundary = next(
            (i for i, e in enumerate(canonical[:-2]) if (e.get("act"), e.get("floor")) == floor),
            None,
        )
        require(boundary is not None, "room entry was not recorded")
        old_tail = canonical[boundary:-2]
        old_room = next((e for e in old_tail if e["t"] == "room"), None)
        new_tail = []
        for following in logs[index + 2 :]:
            if following["t"] in {
                "outcome",
                "play",
                "pick",
                "potion_start",
                "end_turn",
                "end",
                "header",
            }:
                break
            new_tail.append(following)
        new_room = next((e for e in new_tail if e["t"] == "room"), None)
        require(
            old_room is not None
            and new_room is not None
            and (new_room.get("act"), new_room.get("floor")) == floor
            and new_room.get("depth") == 1
            and all(
                old_room.get(k) == new_room.get(k)
                for k in ("id", "kind", "coord", "room_type", "depth")
            ),
            "room identity changed",
        )
        require(new_room["kind"] == "combat" or new_room.get("id") == "NEOW", "unsupported room")
        require(not any(e["t"] == "combat_end" for e in old_tail), "combat already finished")
        if new_room["kind"] == "combat":
            old_start = next((e for e in old_tail if e["t"] == "combat_start"), None)
            new_start = next((e for e in new_tail if e["t"] == "combat_start"), None)
            require(
                old_start is not None
                and new_start is not None
                and old_start.get("combat_id")
                == new_start.get("combat_id")
                == event.get("combat_id")
                and old_start.get("rng_state") is not None
                and old_start["rng_state"] == new_start.get("rng_state"),
                "combat checkpoint or RNG counters changed",
            )
        mode = "restart_room"
        if (
            new_room.get("id") == "NEOW"
            and any(e["t"] == "event_proceed" and e.get("event_id") == "NEOW" for e in old_tail)
            and any(e["t"] == "event_proceed" and e.get("event_id") == "NEOW" for e in new_tail)
            and not any(e.get("decision_type") == "event" for e in new_tail)
        ):
            # The save is after the completed event, so its selected relic and
            # other native effects must survive the reload.
            boundary = len(canonical) - 2
            mode = "continue_finished_event"
        previous_deck = original.get("starting_deck", [])
        for earlier in canonical[:boundary]:
            if earlier["t"] == "deck":
                previous_deck = earlier["cards"]
        # A second reload of this same room remaps the identities assigned by
        # the first load, even though replay starts again from the earlier entry.
        for earlier in old_tail if mode == "restart_room" else ():
            if earlier["t"] == "replay_resume":
                previous_deck = earlier["header"]["starting_deck"]
            if earlier["t"] == "room":
                break
        try:
            mapping = checkpoint_card_mapping(previous_deck, deck, remap)
        except ValueError as error:
            require(False, str(error))
        metadata = {
            "resume_sequence": event["s"],
            "discard_from_sequence": canonical[boundary]["s"],
            "exit_sequence": canonical[-2]["s"],
            "room": new_room["id"],
            "mode": mode,
            "mapping_origin": "recorded" if remap.get("exact") else "checkpoint_order",
            "card_mapping": mapping,
        }
        branches.append((canonical[:-1], metadata))
        canonical = canonical[:boundary] + [
            {
                **event,
                "t": "replay_resume",
                "header": header,
                "room_kind": new_room["kind"],
                "resume_mode": mode,
            }
        ]
        skip.add(index + 1)
    return branches, canonical


def reward_completion(logs, index, kind, decision_id, model_id=None):
    """Bind an input to its completion within this room, including nested rewards."""
    if decision_id is None:
        return None
    for event in logs[index + 1 :]:
        if event["t"] in {
            "room",
            "room_exit",
            "header",
            "resume",
            "gap",
            "console",
            "end",
            "replay_pause",
        }:
            break
        if (
            event["t"] == "resolve"
            and event.get("reward_kind") == kind
            and event.get("decision_id") == decision_id
            and (model_id is None or event.get("id") == model_id)
        ):
            return event["s"]
    return None


def convert(logs, engine, *, unlock_profile="all", include_noncombat=False):
    if unlock_profile not in {"all", "ironclad3_locked", "ironclad6_locked"}:
        raise ValueError("Unsupported unlock profile")
    segment = (
        _convert_segment
        if unlock_profile == "all"
        else functools.partial(_convert_segment, unlock_profile=unlock_profile)
    )
    if include_noncombat:
        segment = functools.partial(segment, include_noncombat=True)
    # Eligibility is a whole-source decision, before retaining any prefix.
    console = next((e for e in logs if e.get("t") == "console"), None)
    first = logs[0] if logs else {}
    initial_resume = next((e for e in logs[1:] if e.get("t") not in {"deck", "map"}), {})
    reason = None
    if console is not None:
        reason = "excluded_console_commands"
    elif first.get("floor", 0) > 0 or initial_resume.get("t") == "resume":
        reason = "excluded_missing_run_start"
    if reason:
        return {
            "success": False,
            "error": reason,
            "excluded": True,
            "samples": 0,
            "completed_combats": 0,
            "actions": [],
            "last_sequence": (console if console is not None else first).get("s", -1),
        }, []
    planning_error = None
    try:
        branches, canonical = replay_restarts(logs)
    except RestartPlanError as error:
        branches, canonical = error.branches, error.canonical
        planning_error = str(error)
    except (ValueError, KeyError, TypeError) as error:
        result, samples = segment(logs, engine)
        result["restart_error"] = str(error)
        return result, samples
    validated = []
    for prefix, metadata in branches:
        result, samples = segment(prefix, engine)
        if (
            result.get("error") != metadata.get("expected_stop", "not terminal")
            or result.get("last_sequence") != metadata["exit_sequence"]
        ):
            result["restart_error"] = "abandoned attempt failed validation"
            return result, samples
        validated.append(
            {
                **metadata,
                "validated_prefix_actions": len(result["actions"]),
                "abandoned_actions": sum(
                    action["sequence"] >= metadata["discard_from_sequence"]
                    for action in result["actions"]
                ),
            }
        )
    result, samples = segment(canonical, engine)
    if planning_error:
        result["restart_error"] = planning_error
    if validated:
        result["restarts"] = validated
        for sample in samples:
            previous = [
                r["resume_sequence"] for r in validated if r["resume_sequence"] < sample["sequence"]
            ]
            if previous:
                sample["replay_resume_sequence"] = max(previous)
    return result, samples


def _convert_segment(logs, engine, *, unlock_profile="all", include_noncombat=False):
    h = logs[0]
    history = []
    samples = []
    pending = []
    noncombat = []
    noncombat_at_combat_start = 0
    accepted_noncombat = 0
    completed_combats = 0
    combat_finished = False
    current_coord = None
    result = {"success": False, "error": "missing terminal"}
    cm = {}
    logged_deck = {}
    recorded_upgrades = {}
    em = {}
    expected_hand = []
    selection_offers = {}
    started_rewards = {}
    started_rest = None
    removal_cost = None
    awaiting_flush_check = False
    pending_flush_checkpoint = False
    seq = -1
    expected_hp = None
    enemy_hp = {}
    expected_energy = None
    unresolved_turn_energy = False
    pending_turn_checkpoint = False
    generated_cursor = 0
    drawn_cursor = 0
    played_cursor = 0
    spawned_cursor = 0
    submitted_turn_end = None
    recorded_side = None
    selection_cursor = 0
    created_refs = set()
    last_action_prefix = None
    forced_pick_consumed = False
    transition_cards = {}
    forged_damage = {}
    checks = collections.Counter()
    architect_dialogues = architect_ending_dialogues(logs)
    normalized_dialogue_sequences = []
    expected_gold = None
    expected_potions = collections.Counter(p["id"] for p in h.get("potions", []) if "id" in p)
    pending_resume_checkpoint = False
    resumed_room = None
    resume_hp_updated = False
    resume_gold_updated = False
    adapter = ObservationAdapter(game_build="24724944", ascension=h["ascension"])

    def check(ok, message):
        if not ok:
            raise ValueError(message)

    def cards(zone):
        return [v for v in state["autospire"]["cards"] if v["zone"] == zone]

    def commit_noncombat(count, scope):
        nonlocal accepted_noncombat
        for sample in noncombat[:count]:
            sample["validation_scope"] = scope
            sample["validated_at_sequence"] = seq
            samples.append(sample)
        accepted_noncombat += count
        del noncombat[:count]

    def hand_matches():
        return collections.Counter(c["ref"] for c in cards("hand")) == collections.Counter(
            cm[cid] for cid in expected_hand
        )

    def check_flush_hand():
        nonlocal pending_flush_checkpoint, awaiting_flush_check
        if pending_flush_checkpoint and "round" in state:
            check(hand_matches(), "post-flush hand mismatch")
            checks["post_flush_hand"] += 1
            pending_flush_checkpoint = False
            awaiting_flush_check = False

    def passive_command_ready():
        # A terminal suffix can begin inside the preceding action's effects.
        # Infer a new input only after the recorded state has caught up with
        # that already-completed native action.
        if unresolved_turn_energy or not hand_matches():
            return False
        if expected_hp is not None and state["player"]["hp"] != expected_hp:
            return False
        if expected_gold is not None and state["player"]["gold"] != expected_gold:
            return False
        by_ref = {ref: cid for cid, ref in em.items()}
        if any(
            local["ref"] not in by_ref or stats["hp"] != enemy_hp[by_ref[local["ref"]]]
            for local, stats in zip(state["autospire"]["enemies"], state["enemies"])
        ):
            return False
        evidence = state.get("replay_evidence", {})
        return all(
            key not in evidence or cursor == len(evidence[key])
            for key, cursor in (
                ("generated_cards", generated_cursor),
                ("drawn_cards", drawn_cursor),
                ("played_cards", played_cursor),
                ("selections", selection_cursor),
                ("spawned_enemies", spawned_cursor),
            )
        )

    def checkpoint():
        nonlocal pending_turn_checkpoint
        check_flush_hand()
        for cid, damage in forged_damage.items() if "round" in state else ():
            matches = [c for c in state["autospire"]["cards"] if c["ref"] == cm[cid]]
            check(len(matches) == 1, "forged card instance absent")
            check(
                Decimal(matches[0]["stats"]["damage"]) == Decimal(str(damage)),
                "forged damage mismatch",
            )
            checks["forged_damage"] += 1
        if expected_gold is not None:
            check(state["player"]["gold"] == expected_gold, "gold mismatch")
            checks["gold"] += 1
        if expected_hp is not None:
            check(
                state["player"]["hp"] == expected_hp,
                f"player HP mismatch local={state['player']['hp']} expected={expected_hp}",
            )
            checks["player_hp"] += 1
        if state["decision"] == "combat_play":
            for local, stats in zip(state["autospire"]["enemies"], state["enemies"]):
                cid = next((k for k, v in em.items() if v == local["ref"]), None)
                check(cid is not None, "unmapped spawned enemy")
                check(
                    stats["hp"] == enemy_hp[cid],
                    f"enemy HP mismatch cid={cid} local={stats['hp']} expected={enemy_hp[cid]}",
                )
                checks["enemy_hp"] += 1
        pending_turn_checkpoint = False

    def act(prefix, *, energy_neutral=False, action_origin=None):
        nonlocal state, created_refs, transition_cards, last_action_prefix, forced_pick_consumed
        nonlocal pending_resume_checkpoint
        if pending_turn_checkpoint or pending_resume_checkpoint:
            checkpoint()
        if pending_resume_checkpoint:
            check(
                collections.Counter(
                    p["kind"].split(".", 1)[1] for p in state["autospire"]["potions"]
                )
                == expected_potions,
                "resumed potion inventory mismatch",
            )
            pending_resume_checkpoint = False
            checks["restarted_room_checkpoint"] += 1
        check(not unresolved_turn_energy or energy_neutral, "unresolved turn energy mismatch")
        if "spawned_enemies" in state.get("replay_evidence", {}):
            check(
                spawned_cursor == len(state["replay_evidence"]["spawned_enemies"]),
                "unmatched native enemy spawn",
            )
        if "selections" in state.get("replay_evidence", {}):
            check(
                selection_cursor == len(state["replay_evidence"]["selections"]),
                "unmatched native selection",
            )
        if "round" in state and "replay_evidence" in state:
            check(
                generated_cursor == len(state["replay_evidence"]["generated_cards"]),
                "unmatched native card generation",
            )
            if "drawn_cards" in state["replay_evidence"]:
                check(
                    drawn_cursor == len(state["replay_evidence"]["drawn_cards"]),
                    "unmatched native card draw",
                )
            if "played_cards" in state["replay_evidence"]:
                check(
                    played_cursor == len(state["replay_evidence"]["played_cards"]),
                    "unmatched native card play",
                )
        space = ActionSpace.from_response(state)
        adapter.encode(state)
        before = state["decision"]
        snapshot = state
        state = client.submit(tuple(prefix), revision=space.revision)
        if unresolved_turn_energy:
            check(
                state.get("energy") is not None and state["energy"] == snapshot.get("energy"),
                "unverified action changed energy",
            )
            checks["deferred_energy_neutral_action"] += 1
        last_action_prefix = tuple(prefix)
        forced_pick_consumed = False
        transition_cards = {c["ref"]: c for c in snapshot["autospire"]["cards"]}
        if (
            "round" in snapshot
            and "round" in state
            and "drawn_cards" in state.get("replay_evidence", {})
        ):
            # Preserve known instances returned by native hooks (e.g. Make It So).
            # Actual draws have their own history entries and must still match log records.
            drawn_refs = {c["ref"] for c in state["replay_evidence"]["drawn_cards"][drawn_cursor:]}
            known = {ref: cid for cid, ref in cm.items()}
            for c in state["autospire"]["cards"]:
                before_card = transition_cards.get(c["ref"])
                if (
                    c["zone"] == "hand"
                    and before_card is not None
                    and before_card["zone"] in {"draw", "discard", "exhaust", "play"}
                    and c["ref"] in known
                    and c["ref"] not in drawn_refs
                    and known[c["ref"]] not in expected_hand
                ):
                    expected_hand.append(known[c["ref"]])
                    checks["native_non_draw_return"] += 1
        created_refs = {c["ref"] for c in state["autospire"]["cards"]} - {
            c["ref"] for c in snapshot["autospire"]["cards"]
        }
        if before == "combat_play" or (before == "card_select" and "round" in snapshot):
            pending.append(
                {
                    "sequence": seq,
                    "observation": {k: v for k, v in snapshot.items() if k != "replay_evidence"},
                    "action": list(prefix),
                    **({"action_origin": action_origin} if action_origin else {}),
                }
            )
        elif (
            include_noncombat
            and prefix[0] not in {"skip_reward", "leave_rewards", "leave_room"}
            and action_origin != "replay_navigation"
            and seq not in architect_dialogues
        ):
            # These labels reconstruct logged choices, not exact UI click order.
            # Keep them provisional until a later combat or terminal check validates the path.
            noncombat.append(
                {
                    "sequence": seq,
                    "observation": {k: v for k, v in snapshot.items() if k != "replay_evidence"},
                    "action": list(prefix),
                    "sample_scope": "noncombat",
                    "action_origin": action_origin or "reconstructed_log_choice",
                }
            )
        history.append(
            {
                "sequence": seq,
                "phase": before,
                "action": prefix[0],
                "next_phase": state["decision"],
                "hp": state["player"]["hp"],
                "energy": state.get("energy"),
                **({"action_origin": action_origin} if action_origin else {}),
            }
        )

    def consume_pick(event):
        nonlocal selection_cursor
        choices = state.get("replay_evidence", {}).get("selections")
        if choices is None:
            return
        check(selection_cursor < len(choices), "recorded selection absent from native history")
        selected = choices[selection_cursor]
        check(
            len(selected) == event["n_picked"] == len(event["cards"]),
            "native selection count mismatch",
        )
        for card, actual in zip(event["cards"], selected):
            check(
                actual["kind"] == "CARD." + card["id"] and actual["upgrade"] == card.get("up", 0),
                "native selection metadata mismatch",
            )
            check(
                card["c"] not in cm or cm[card["c"]] == actual["ref"],
                "native selection identity mismatch",
            )
        selection_cursor += 1
        if "round" in state:
            track_selected_combat_cards(
                [(c["c"], actual) for c, actual in zip(event["cards"], selected)],
                state["autospire"]["cards"],
                cm,
                expected_hand,
            )
        checks["native_selection"] += 1

    def consume_play(event):
        nonlocal played_cursor
        entries = state.get("replay_evidence", {}).get("played_cards")
        if entries is None:
            check(
                not event.get("auto") and event.get("play_index", 0) == 0,
                "automatic play without native history",
            )
            return
        check(played_cursor < len(entries), "recorded play absent from native history")
        native = entries[played_cursor]
        check(
            native["kind"] == "CARD." + event["id"]
            and native["auto"] == event.get("auto", False)
            and native["play_index"] == event.get("play_index", 0)
            and native["play_count"] == event.get("play_count", 1),
            "native play mismatch",
        )
        check(
            (event["c"] not in cm or cm[event["c"]] == native["ref"])
            and all(cid == event["c"] or ref != native["ref"] for cid, ref in cm.items()),
            "native play identity mismatch",
        )
        if "target_cid" in event:
            check(em.get(event["target_cid"]) == native["target"], "native play target mismatch")
        if "result_pile" in event and "result_pile" in native:
            check(event["result_pile"] == native["result_pile"], "native play destination mismatch")
        cm[event["c"]] = native["ref"]
        played_cursor += 1
        checks["native_card_play"] += 1
        return native.get("result_pile")

    def command(name, args):
        nonlocal current_coord
        space = ActionSpace.from_response(state)
        act(
            space.tokens({"cmd": "action", "action": name, "args": args}, revision=space.revision),
            energy_neutral=name == "select_cards",
        )
        if name == "select_map_node":
            current_coord = f"{args['col']},{args['row']}"

    def leave_to_map():
        if state["decision"] == "reward_screen":
            act(("leave_rewards",))
        if state["decision"] == "shop":
            command("leave_room", {})
        if state["decision"] in ("event_choice", "rest_site"):
            space = ActionSpace.from_response(state)
            check(len(space.commands) == 1, "ambiguous proceed")
            act(next(iter(space.commands)), action_origin="replay_navigation")
        check(state["decision"] == "map_select", "expected map")

    try:
        with EngineClient(engine) as client:
            state = client.request(
                {
                    "cmd": "start_run",
                    "character": h["character"].title(),
                    "ascension": h["ascension"],
                    "seed": h["seed"],
                    "replay_evidence": True,
                    **({"unlock_profile": unlock_profile} if unlock_profile != "all" else {}),
                    **(
                        {"first_act": first_act}
                        if (
                            first_act := next(
                                (
                                    event.get("name")
                                    for event in logs
                                    if event["t"] == "act" and event.get("act") == 1
                                ),
                                None,
                            )
                        )
                        is not None
                        else {}
                    ),
                }
            )
            for index, e in enumerate(logs):
                seq = e["s"]
                t = e["t"]
                if t == "replay_pause":
                    checkpoint()
                    check(not unresolved_turn_energy, "unresolved reload energy")
                    if "round" in state:
                        check(hand_matches(), "reload hand mismatch")
                    result = {
                        "success": False,
                        "error": "validated reload boundary",
                        "last_sequence": seq,
                    }
                    break
                if t == "deck":
                    logged_deck = {c["c"]: c for c in e["cards"]}
                if t == "upgrade":
                    previous = recorded_upgrades.get(e["c"], {"count": 0, "id": e["id"]})
                    check(previous["id"] == e["id"], "upgraded instance kind mismatch")
                    recorded_upgrades[e["c"]] = {"id": e["id"], "count": previous["count"] + 1}
                if t == "decision":
                    selection_offers[e["decision_id"]] = e
                    # The recorder emits relic_reward when selection starts, whereas
                    # resolve follows all nested effects (including card selection).
                    if (
                        e.get("decision_type") == "relic_reward"
                        and state["decision"] == "reward_screen"
                    ):
                        options = e.get("options", [])
                        check(
                            len(options) == e.get("n_presented") == e.get("n_selectable") == 1
                            and options[0].get("option_kind") == "relic"
                            and options[0].get("presented") is True
                            and options[0].get("selectable") is True,
                            "invalid relic reward offer",
                        )
                        model_id = options[0]["option_id"]
                        completion = reward_completion(
                            logs, index, "RelicReward", e["decision_id"], model_id
                        )
                        check(completion is not None, "missing relic reward completion")
                        matches = [
                            r
                            for r in state["autospire"]["rewards"]
                            if r["kind"] == "relic" and r["model_id"] == "RELIC." + model_id
                        ]
                        check(len(matches) == 1, "relic reward offer mismatch")
                        check(completion not in started_rewards, "duplicate reward start")
                        started_rewards[completion] = matches[0]
                        act(("take_reward", matches[0]["ref"]))
                        checks["early_relic_reward"] += 1
                    if (
                        e.get("decision_type") == "rest"
                        and state["decision"] == "rest_site"
                        and index + 1 < len(logs)
                        and logs[index + 1].get("t") == "hp"
                        and logs[index + 1].get("src") == "heal"
                        and logs[index + 1].get("dst") == "player"
                    ):
                        # Rest is logged after its rewards finish. The immediate heal
                        # and matching completion identify the input before that effect.
                        for later in logs[index + 1 :]:
                            if later["t"] in (
                                "room",
                                "room_exit",
                                "header",
                                "resume",
                                "gap",
                                "console",
                                "end",
                            ):
                                break
                            if later["t"] == "rest":
                                if (
                                    later.get("decision_id") == e["decision_id"]
                                    and later["option"] == "heal"
                                    and not later.get("mimicked")
                                ):
                                    choices = [
                                        c
                                        for c in state["autospire"]["choices"]
                                        if c["kind"].lower() == "heal"
                                    ]
                                    check(
                                        len(choices) == 1,
                                        "missing rest action before healing effects",
                                    )
                                    act(("choose_option", choices[0]["ref"]))
                                    started_rest = "heal"
                                    checks["rest_before_effects"] += 1
                                break
                    if (
                        e.get("decision_type") == "deck_select_upgrade"
                        and state["decision"] == "rest_site"
                    ):
                        choices = [
                            c
                            for c in state["autospire"].get("choices", [])
                            if c["kind"].lower() == "smith"
                        ]
                        check(len(choices) == 1, "missing smith action for deck selection")
                        act(("choose_option", choices[0]["ref"]))
                        started_rest = "smith"
                    elif (
                        e.get("decision_type") == "deck_select_remove"
                        and state["decision"] == "rest_site"
                    ):
                        choices = [
                            c
                            for c in state["autospire"].get("choices", [])
                            if c["kind"].lower() == "cook"
                            and c["enabled"]
                            and Decimal(c["stats"].get("cards", "0"))
                            == e.get("min_select")
                            == e.get("max_select")
                        ]
                        check(len(choices) == 1, "missing rest removal action")
                        act(("choose_option", choices[0]["ref"]))
                        started_rest = "cook"
                    elif (
                        e.get("decision_type") == "deck_select_remove"
                        and state["decision"] == "shop"
                    ):
                        removal_choices = [
                            c
                            for c in state["autospire"].get("choices", [])
                            if c["action"] == "remove_card"
                        ]
                        check(len(removal_choices) == 1, "missing shop removal service")
                        removal_cost = removal_choices[0]["price"]
                        command("remove_card", {})
                if t == "act":
                    current_coord = None
                if combat_finished and t in ("decision", "resolve", "outcome", "room", "end"):
                    checkpoint()
                    samples.extend(pending)
                    pending.clear()
                    completed_combats += 1
                    commit_noncombat(noncombat_at_combat_start, "following_checked_combat")
                    noncombat_at_combat_start = 0
                    combat_finished = False
                if t == "turn":
                    recorded_side = e["side"]
                if (
                    recorded_side == "player"
                    and state["decision"] == "combat_play"
                    and (cause := terminal_turn_end_effect(logs, index)) is not None
                ):
                    if cause in {"LIGHTNING_ORB", "GLASS_ORB"}:
                        recorded_orbs = []
                        for following in logs[index:]:
                            if following["t"] == "combat_end":
                                break
                            if following["t"] == "orb_passive":
                                recorded_orbs.append(("ORB." + following["id"], following["val"]))
                        available = (
                            recorded_orbs
                            == [
                                (orb["kind"], orb["passive"])
                                for orb in state["autospire"].get("orbs", [])
                                # Plasma's passive runs at turn start, not turn end.
                                if orb["kind"] != "ORB.PLASMA_ORB"
                            ][: len(recorded_orbs)]
                        )
                    elif cause == "PLATING_JUGGERNAUT":
                        effects = {
                            effect["kind"]: effect["amount"]
                            for effect in state["autospire"].get("effects", [])
                            if effect["owner"] == "player"
                        }
                        available = (
                            effects.get("POWER.PLATING_POWER", 0) > 0
                            and effects["POWER.PLATING_POWER"] == e.get("n")
                            and effects.get("POWER.JUGGERNAUT_POWER", 0) > 0
                            and state["player"]["block"] + e["n"] == e.get("left")
                        )
                    elif cause == "ETHEREAL_EXHAUST":
                        exhausted, killer = terminal_ethereal_tail(logs, index)
                        hand_by_ref = {c["ref"]: c for c in cards("hand")}
                        effects = {
                            effect["kind"]: effect["amount"]
                            for effect in state["autospire"].get("effects", [])
                            if effect["owner"] == "player"
                        }
                        damage_source = (
                            any(
                                relic["kind"] == "RELIC.CHARONS_ASHES"
                                for relic in state["autospire"].get("relics", [])
                            )
                            if killer == "CHARONS_ASHES"
                            else effects.get("POWER.JUGGERNAUT_POWER", 0) > 0
                            and effects.get("POWER.FEEL_NO_PAIN_POWER", 0) > 0
                        )
                        available = (
                            damage_source
                            and len({event["c"] for event in exhausted}) == len(exhausted)
                            and all(
                                (card := hand_by_ref.get(cm.get(event["c"]))) is not None
                                and card["kind"] == "CARD." + event["id"]
                                and "Ethereal" in card["keywords"]
                                for event in exhausted
                            )
                        )
                    else:
                        available = any(
                            effect["kind"] == "POWER.THE_BOMB_POWER"
                            and effect["owner"] == "player"
                            and effect["amount"] == 1
                            for effect in state["autospire"].get("effects", [])
                        )
                    if available and passive_command_ready():
                        # Victory can interrupt BeforeSideTurnEnd before the recorder
                        # emits end_turn. Validate the state before that passive suffix,
                        # then let the native end-turn hooks prove the recorded victory.
                        checkpoint()
                        check(
                            collections.Counter(c["ref"] for c in cards("hand"))
                            == collections.Counter(cm[cid] for cid in expected_hand),
                            "terminal turn-end hand mismatch",
                        )
                        act(("end_turn",))
                        check(
                            state["decision"] == "reward_screen",
                            "terminal turn-end result mismatch",
                        )
                        checks["inferred_terminal_turn_end"] += 1
                if t in ("hp", "max_hp") and e.get("dst") == "player":
                    expected_hp = e["hp"]
                    if resumed_room is not None:
                        resume_hp_updated = True
                if t == "hit":
                    if e.get("dst") in ("player", h["character"]):
                        expected_hp = max(0, expected_hp - e["dmg"])
                    elif e.get("dst_cid") in enemy_hp:
                        enemy_hp[e["dst_cid"]] = max(0, enemy_hp[e["dst_cid"]] - e["dmg"])
                if t == "hp_loss":
                    previous = logs[index - 1]
                    check(
                        previous["t"] == "hp"
                        and previous.get("dst") == "player"
                        and previous["d"] == -e["dmg"],
                        "unpaired hp loss",
                    )
                if t == "hp" and e.get("dst_cid") in enemy_hp:
                    enemy_hp[e["dst_cid"]] = e["hp"]
                if t == "energy":
                    expected_energy = e["energy"]
                    if (
                        unresolved_turn_energy
                        and e.get("d", 0) > 0
                        and state.get("energy") == expected_energy
                    ):
                        unresolved_turn_energy = False
                        checks["post_turn_energy"] += 1
                if t == "turn" and e["side"] == "player" and "round" in state:
                    # AfterPlayerTurnStart is recorded before relic hooks finish.
                    # Validate their recorded effects before the next submitted input.
                    pending_turn_checkpoint = True
                    pending_flush_checkpoint = awaiting_flush_check
                    if pending_flush_checkpoint and hand_matches():
                        check_flush_hand()
                    # A turn-reset event may precede start-of-turn powers. Keep
                    # any discrepancy unresolved until an independent payment
                    # event verifies the actual pre-decision energy; never force it.
                    unresolved_turn_energy = state["energy"] != expected_energy
                    checks["deferred_turn_energy" if unresolved_turn_energy else "turn_energy"] += 1

                if t == "replay_resume":
                    recorded_potions = collections.Counter(
                        p["id"] for p in e["header"].get("potions", []) if "id" in p
                    )
                    check(recorded_potions == expected_potions, "saved potion inventory changed")
                    resumed_room = e
                    resume_hp_updated = resume_gold_updated = False
                if t == "gold":
                    expected_gold = e["gold"]
                    if resumed_room is not None:
                        resume_gold_updated = True
                if t == "potion_got":
                    expected_potions[e["id"]] += 1
                if t in ("resume", "remap", "gap", "console") or (t == "header" and index > 0):
                    raise ValueError("unsupported reload/gap")
                if t == "outcome" and e.get("outcome") == "chosen":
                    if e["decision_type"] == "event":
                        if state["decision"] == "reward_screen" and e["option_id"].startswith(
                            "THE_ARCHITECT."
                        ):
                            # The recorder omits the reward-screen proceed input.
                            # Let the native final-boss transition choose the event;
                            # the recorded option must still match below.
                            act(("leave_rewards",))
                            checks["inferred_architect_proceed"] += 1
                        opts = [
                            c
                            for c in state["autospire"].get("choices", [])
                            if c["kind"] == e["option_id"]
                        ]
                        if not opts and seq in architect_dialogues:
                            choices = state["autospire"].get("choices", [])
                            if (
                                state["decision"] == "event_choice"
                                and len(choices) == 1
                                and choices[0]["kind"] == "PROCEED"
                                and choices[0]["enabled"]
                                and choices[0].get("context", "").startswith("EVENT.THE_ARCHITECT:")
                            ):
                                # Keep the native PROCEED pending until its recorded
                                # input. No synthetic command or training sample.
                                normalized_dialogue_sequences.append(seq)
                                checks["architect_dialogue_normalized"] += 1
                                continue
                        if len(opts) > 1:
                            offer = selection_offers.get(e.get("decision_id"))
                            choices = state["autospire"].get("choices", [])
                            check(
                                offer is not None
                                and offer.get("decision_type") == "event"
                                and len(offer["options"]) == len(choices),
                                "event offer mismatch",
                            )
                            for option, choice in zip(offer["options"], choices):
                                check(
                                    option["option_index"] == choice["index"]
                                    and option["option_id"] == choice["kind"]
                                    and option["selectable"] == choice["enabled"],
                                    "event offer mismatch",
                                )
                            opts = [c for c in opts if c["index"] == e["option_index"]]
                        check(len(opts) == 1, "event option mismatch")
                        check(
                            e["option_id"]
                            not in {
                                "CRYSTAL_SPHERE.pages.INITIAL.options.UNCOVER_FUTURE",
                                "CRYSTAL_SPHERE.pages.INITIAL.options.PAYMENT_PLAN",
                            },
                            "missing crystal sphere cell/tool input trace",
                        )
                        act(("choose_option", opts[0]["ref"]))
                    elif e["decision_type"] == "map_node":
                        leave_to_map()
                        col, row = map(int, e["option_id"].split(","))
                        command("select_map_node", {"col": col, "row": row})
                elif t == "room":
                    if (
                        e.get("coord")
                        and e["coord"] != current_coord
                        and state["decision"] in ("reward_screen", "map_select", "shop")
                        and not (
                            resumed_room
                            and resumed_room.get("resume_mode") == "continue_finished_event"
                        )
                    ):
                        leave_to_map()
                        col, row = map(int, e["coord"].split(","))
                        command("select_map_node", {"col": col, "row": row})
                    if resumed_room is not None:
                        check(
                            state["decision"]
                            in (
                                {"event_choice", "map_select"}
                                if resumed_room.get("resume_mode") == "continue_finished_event"
                                else {
                                    "combat_play"
                                    if resumed_room["room_kind"] == "combat"
                                    else "event_choice"
                                }
                            ),
                            "resumed room phase mismatch",
                        )
                        check(
                            sorted(r["kind"].split(".", 1)[1] for r in state["autospire"]["relics"])
                            == sorted(resumed_room["header"]["starting_relics"]),
                            "resumed relic inventory mismatch",
                        )
                        if not resume_hp_updated:
                            expected_hp = resumed_room["hp"]
                        if not resume_gold_updated:
                            expected_gold = resumed_room["gold"]
                        pending_resume_checkpoint = True
                        resumed_room = None
                elif t == "combat_start":
                    pending.clear()
                    check(state["decision"] == "combat_play", "expected combat start")
                    cm = {}
                    em = {}
                    expected_hand = []
                    awaiting_flush_check = False
                    pending_flush_checkpoint = False
                    forged_damage = {}
                    generated_cursor = 0
                    drawn_cursor = 0
                    played_cursor = 0
                    spawned_cursor = 0
                    recorded_side = None
                    local = state["autospire"]["enemies"]
                    initial = state.get("replay_evidence", {}).get("opening_enemies")
                    if initial is not None:
                        local = initial
                    stats_at_start = initial if initial is not None else state["enemies"]
                    check(len(local) == len(e["enemies"]), "enemy count mismatch")
                    for enemy, actual, stats in zip(e["enemies"], local, stats_at_start):
                        check(
                            actual["kind"] == "MONSTER." + enemy["id"]
                            and stats["hp"] == enemy["hp"]
                            and stats["max_hp"] == enemy["max_hp"],
                            "initial enemy mismatch",
                        )
                        em[enemy["cid"]] = actual["ref"]
                        enemy_hp[enemy["cid"]] = enemy["hp"]
                        checks["initial_enemy"] += 1
                    noncombat_at_combat_start = len(noncombat)
                elif (
                    t == "draw_order"
                    and logged_deck
                    and e.get("order_deck_c") is not None
                    and "opening_draw_order" in state.get("replay_evidence", {})
                ):
                    bound = opening_card_refs(
                        e,
                        logged_deck,
                        state["replay_evidence"]["opening_draw_order"],
                        recorded_upgrades,
                    )
                    check(
                        all(cid not in cm or cm[cid] == ref for cid, ref in bound.items()),
                        "opening card binding mismatch",
                    )
                    cm.update(bound)
                    checks["opening_card_identity"] += len(bound)
                elif t == "spawn" and e.get("side") == "enemy":
                    spawns = state.get("replay_evidence", {}).get("spawned_enemies")
                    if spawns is not None:
                        check(
                            spawned_cursor < len(spawns),
                            "recorded spawn absent from native history",
                        )
                        native = spawns[spawned_cursor]
                        check(
                            native["kind"] == "MONSTER." + e["id"]
                            and native["slot"] == e.get("slot")
                            and native["hp"] == e["hp"]
                            and native["max_hp"] == e["max_hp"],
                            "native enemy spawn mismatch",
                        )
                        check(
                            e["cid"] not in em and native["ref"] not in em.values(),
                            "native enemy spawn identity reused",
                        )
                        em[e["cid"]] = native["ref"]
                        enemy_hp[e["cid"]] = e["hp"]
                        spawned_cursor += 1
                        checks["native_enemy_spawn"] += 1
                        continue
                    matches = [
                        (local, stats)
                        for local, stats in zip(
                            state["autospire"].get("enemies") or [], state.get("enemies", [])
                        )
                        if local["kind"] == "MONSTER." + e["id"]
                        and local.get("slot") == e.get("slot")
                        and (
                            local["ref"] == em[e["cid"]]
                            if e["cid"] in em
                            else local["ref"] not in em.values()
                        )
                    ]
                    check(len(matches) == 1, "spawned enemy identity mismatch")
                    local, stats = matches[0]
                    check(
                        stats["hp"] == e["hp"] and stats["max_hp"] == e["max_hp"],
                        "spawned enemy HP mismatch",
                    )
                    em[e["cid"]] = local["ref"]
                    enemy_hp[e["cid"]] = e["hp"]
                    checks["spawned_enemy"] += 1
                elif t == "shuffle" and "order_c" in e:
                    # Reboot also moves the hand into this shuffled draw pile.
                    # Only explicitly listed identities leave the expected hand;
                    # subsequent native draw evidence must add them back.
                    shuffled = e["order_c"]
                    check(
                        len(shuffled) == e["n_draw"] == len(set(shuffled)),
                        "invalid shuffle identities",
                    )
                    expected_hand = [cid for cid in expected_hand if cid not in shuffled]
                elif t == "draw":
                    if "drawn_cards" in state.get("replay_evidence", {}):
                        drawn = state["replay_evidence"]["drawn_cards"]
                        check(drawn_cursor < len(drawn), "recorded draw absent from native history")
                        entry = drawn[drawn_cursor]
                        check(
                            entry["kind"] == "CARD." + e["id"]
                            and ("turn_start" not in e or entry["turn_start"] == e["turn_start"]),
                            "native draw order mismatch",
                        )
                        check(
                            (e["c"] not in cm or cm[e["c"]] == entry["ref"])
                            and all(
                                cid == e["c"] or ref != entry["ref"] for cid, ref in cm.items()
                            ),
                            "native draw identity mismatch",
                        )
                        cm[e["c"]] = entry["ref"]
                        drawn_cursor += 1
                        if e["c"] not in expected_hand:
                            expected_hand.append(e["c"])
                        checks["native_drawn_instance"] += 1
                        continue
                    hand = cards("hand")
                    ref = cm.get(e["c"])
                    if ref is None:
                        free = [v for v in hand if v["ref"] not in cm.values()]
                        check(bool(free), f"new draw absent {e['id']}")
                        actual = free[0]
                        check(
                            actual["kind"] == "CARD." + e["id"],
                            f"draw order mismatch expected {e['id']} actual {actual['kind']}",
                        )
                        cm[e["c"]] = actual["ref"]
                    else:
                        check(any(v["ref"] == ref for v in hand), "redrawn card absent")
                    # The engine snapshot already includes the entire command's
                    # effects: a generate followed by draw describes one instance.
                    if e["c"] not in expected_hand:
                        expected_hand.append(e["c"])
                elif t == "play" and (e.get("auto") or e.get("play_index", 0) > 0):
                    entries = state.get("replay_evidence", {}).get("played_cards")
                    if (
                        e.get("auto")
                        and entries is not None
                        and played_cursor == len(entries)
                        and state["decision"] == "combat_play"
                        and submitted_turn_end is None
                    ):
                        # The recorder writes end_turn after native turn-end effects.
                        # Look only through passive effects, never across another input
                        # or a combat/turn boundary, and still verify every native play.
                        boundary = auto_play_turn_end(logs, index)
                        if boundary is not None:
                            act(("end_turn",))
                            submitted_turn_end = boundary
                            checks["early_turn_end"] += 1
                    destination = consume_play(e)
                    if e["c"] in expected_hand and destination != "hand":
                        expected_hand.remove(e["c"])
                elif t == "play":
                    previous = play_energy_payment(logs, index)
                    paid = e.get("cost_paid")
                    if (
                        previous is not None
                        and type(paid) is int
                        and paid > 0
                        and previous.get("d") == -paid
                    ):
                        check(
                            state["energy"] == previous["energy"] + paid,
                            "pre-action energy mismatch",
                        )
                        unresolved_turn_energy = False
                        checks["pre_action_energy"] += 1
                    checkpoint()
                    hand = cards("hand")
                    check(
                        collections.Counter(v["ref"] for v in hand)
                        == collections.Counter(cm[c] for c in expected_hand),
                        "pre-action hand mismatch",
                    )
                    card = next(v for v in hand if v["ref"] == cm[e["c"]])
                    check(
                        card["kind"] == "CARD." + e["id"] and card["upgrade"] == e["up"],
                        "played card mismatch",
                    )
                    prefix = ["play_card", card["ref"]]
                    if "target_cid" in e:
                        prefix.append(em[e["target_cid"]])
                    before_round = state.get("round")
                    act(prefix, energy_neutral=paid == 0)
                    if before_round is not None and state.get("round", before_round) > before_round:
                        # Cards such as Void Form end the turn inside their native
                        # play operation. The recorder's end_turn is its effect.
                        boundary = auto_play_turn_end(logs, index)
                        check(boundary is not None, "native turn advance without recorded end turn")
                        check(submitted_turn_end is None, "overlapping native turn end")
                        submitted_turn_end = boundary
                        checks["native_card_turn_end"] += 1
                    destination = consume_play(e)
                    if destination != "hand":
                        expected_hand.remove(e["c"])
                    checks["pre_action_hand"] += 1
                elif t == "pick" and e.get("selector") == "human":
                    if state["decision"] == "bundle_select":
                        observed = {c["ref"]: c for c in state["autospire"]["cards"]}
                        signature = [("CARD." + c["id"], c.get("up", 0)) for c in e["cards"]]
                        bundles = [
                            b
                            for b in state["autospire"]["prompt"]["candidates"]
                            if [(observed[r]["kind"], observed[r]["upgrade"]) for r in b["cards"]]
                            == signature
                        ]
                        check(
                            len(bundles) == 1 and e["n_picked"] == len(signature),
                            "bundle selection mismatch",
                        )
                        command("select_bundle", {"bundle_index": bundles[0]["index"]})
                        consume_pick(e)
                        check(
                            all(
                                any(c["ref"] == ref for c in cards("deck"))
                                for ref in bundles[0]["cards"]
                            ),
                            "selected bundle not added to deck",
                        )
                        checks["bundle_selection"] += 1
                        continue
                    if (
                        state["decision"] == "reward_screen"
                        and e.get("decision_type") == "deck_select_remove"
                    ):
                        rewards = [
                            r for r in state["autospire"]["rewards"] if r["kind"] == "card_removal"
                        ]
                        completion = reward_completion(
                            logs, index, "CardRemovalReward", e.get("decision_id")
                        )
                        check(
                            len(rewards) == 1 and completion is not None,
                            "card removal reward mismatch",
                        )
                        check(completion not in started_rewards, "duplicate reward start")
                        started_rewards[completion] = rewards[0]
                        act(("take_reward", rewards[0]["ref"]))
                        checks["card_removal_reward"] += 1
                    space = ActionSpace.from_response(state)
                    if space.selection is None:
                        if "selections" in state.get("replay_evidence", {}):
                            consume_pick(e)
                            checks["automatic_native_selection"] += 1
                            continue
                        check(
                            last_action_prefix is not None
                            and last_action_prefix[0] == "play_card"
                            and not forced_pick_consumed
                            and not e.get("decision_type"),
                            "pick without pending card selection",
                        )
                        available = {
                            ref: c
                            for ref, c in transition_cards.items()
                            if c["zone"] == "hand" and ref != last_action_prefix[1]
                        }
                        picked_refs = [cm.get(c["c"]) for c in e["cards"]]
                        check(
                            e["n_picked"] == len(picked_refs) == len(available)
                            and set(picked_refs) == set(available),
                            "unverified automatic hand selection",
                        )
                        for picked, ref in zip(e["cards"], picked_refs):
                            check(
                                available[ref]["kind"] == "CARD." + picked["id"]
                                and available[ref]["upgrade"] == picked.get("up", 0),
                                "automatic selection card mismatch",
                            )
                        forced_pick_consumed = True
                        checks["forced_hand_selection"] += 1
                        continue
                    check(space.selection is not None, "pick without pending card selection")
                    check(e["n_picked"] == len(e["cards"]), "pick count mismatch")
                    if e["n_picked"] == 0 and space.selection.cancelable:
                        command("select_cards", {"indices": ""})
                        consume_pick(e)
                        if started_rest is not None:
                            check(state["decision"] == "rest_site", "rest cancellation mismatch")
                            started_rest = None
                        if removal_cost is not None:
                            check(state["decision"] == "shop", "removal cancellation mismatch")
                            removal_cost = None
                        checks["cancelled_selection"] += 1
                        continue
                    if e.get("decision_type", "").startswith("deck_select_"):
                        indices = deck_pick_indices(
                            e,
                            selection_offers.pop(e.get("decision_id"), None),
                            space.selection.candidates,
                            state["autospire"]["cards"],
                        )
                        command("select_cards", {"indices": ",".join(map(str, indices))})
                        consume_pick(e)
                        checks["deck_selection_offer"] += 1
                        continue
                    indices = []
                    selected = []
                    for picked in e["cards"]:
                        known = cm.get(picked["c"])
                        candidates = [
                            c
                            for c in state["autospire"]["cards"]
                            if c["ref"] in space.selection.candidates
                            and c["kind"] == "CARD." + picked["id"]
                            and c["upgrade"] == picked.get("up", 0)
                            and (known is None or c["ref"] == known)
                        ]
                        check(len(candidates) == 1, "ambiguous picked card instance")
                        indices.append(space.selection.candidates[candidates[0]["ref"]])
                        selected.append((picked["c"], candidates[0]))
                    command("select_cards", {"indices": ",".join(map(str, indices))})
                    consume_pick(e)
                    if "round" in state:
                        track_selected_combat_cards(
                            selected, state["autospire"]["cards"], cm, expected_hand
                        )
                        checks["selected_combat_card_transfer"] += len(selected)
                elif t == "discard":
                    if e["c"] in expected_hand:
                        expected_hand.remove(e["c"])
                elif t == "flush":
                    check_flush_hand()
                    expected_hand = retained_hand(e, expected_hand, cm)
                    awaiting_flush_check = True
                    checks["flush_boundary"] += 1
                elif t == "end_turn" and e["side"] == "player":
                    if submitted_turn_end is not None:
                        check(submitted_turn_end == seq, "end turn boundary mismatch")
                        submitted_turn_end = None
                    else:
                        act(("end_turn",))
                elif t == "exhaust":
                    if e["c"] in expected_hand:
                        expected_hand.remove(e["c"])
                elif t == "transform" and "round" in state:
                    old_cid, new_cid = e["from_c"], e["to_c"]
                    old_ref = cm.get(old_cid)
                    old = transition_cards.get(old_ref)
                    check(
                        old is not None and old["kind"] == "CARD." + e["from_id"],
                        "transform source mismatch",
                    )
                    check(new_cid not in cm, "transform destination already bound")
                    check(
                        not any(c["ref"] == old_ref for c in state["autospire"]["cards"]),
                        "transform source still present",
                    )
                    matches = [
                        c
                        for c in state["autospire"]["cards"]
                        if c["ref"] in created_refs
                        and c["ref"] not in cm.values()
                        and c["kind"] == "CARD." + e["to_id"]
                        and c["zone"] == old["zone"]
                    ]
                    generated = state.get("replay_evidence", {}).get("generated_cards")
                    following = logs[index + 1] if index + 1 < len(logs) else {}
                    if (
                        generated is not None
                        and following.get("t") == "generate"
                        and following.get("c") == new_cid
                        and following.get("id") == e["to_id"]
                    ):
                        check(generated_cursor < len(generated), "transform generation missing")
                        native = generated[generated_cursor]
                        check(
                            native["kind"] == "CARD." + e["to_id"],
                            "transform generation kind mismatch",
                        )
                        matches = [c for c in matches if c["ref"] == native["ref"]]
                        # The following generate record still consumes this history entry.
                    check(len(matches) == 1, "ambiguous transform destination")
                    del cm[old_cid]
                    forged_damage.pop(old_cid, None)
                    if old_cid in expected_hand:
                        expected_hand.remove(old_cid)
                    cm[new_cid] = matches[0]["ref"]
                    if matches[0]["zone"] == "hand":
                        expected_hand.append(new_cid)
                    checks["transformed_instance"] += 1
                elif t == "generate":
                    if "round" not in state:
                        continue  # Out-of-combat generated offers are not combat instances.
                    if "replay_evidence" in state:
                        generated = state["replay_evidence"]["generated_cards"]
                        check(
                            generated_cursor < len(generated),
                            "recorded generation absent from native history",
                        )
                        entry = generated[generated_cursor]
                        check(
                            entry["kind"] == "CARD." + e["id"], "native generation order mismatch"
                        )
                        check(
                            (e["c"] not in cm or cm[e["c"]] == entry["ref"])
                            and all(
                                cid == e["c"] or ref != entry["ref"] for cid, ref in cm.items()
                            ),
                            "duplicate generated identity",
                        )
                        cm[e["c"]] = entry["ref"]
                        generated_cursor += 1
                        if e["c"] not in expected_hand and any(
                            c["ref"] == entry["ref"] for c in cards("hand")
                        ):
                            expected_hand.append(e["c"])
                        checks["native_generated_instance"] += 1
                        continue
                    # Bind only actual new instances, never an arbitrary same-name card.
                    known = cm.get(e["c"])
                    matches = [
                        c
                        for c in state["autospire"]["cards"]
                        if c["kind"] == "CARD." + e["id"]
                        and (
                            c["ref"] == known
                            if known is not None
                            else c["ref"] in created_refs and c["ref"] not in cm.values()
                        )
                    ]
                    if len(matches) > 1:
                        # A whole enemy turn may also shuffle and draw the new
                        # cards before this snapshot. Leave duplicate identities
                        # unresolved; only a later ordered draw can bind them.
                        # Generated hand cards without such evidence still fail
                        # the pre-action hand check, rather than guessing a match.
                        checks["deferred_generated_instance"] += 1
                        continue
                    check(len(matches) == 1, "ambiguous generated card instance")
                    card = matches[0]
                    cm[e["c"]] = card["ref"]
                    if card["zone"] == "hand" and e["c"] not in expected_hand:
                        expected_hand.append(e["c"])
                    checks["generated_instance"] += 1
                elif t == "forge":
                    for blade in e["blades"]:
                        check(blade["c"] in cm, "unmapped forged card")
                        forged_damage[blade["c"]] = blade["dmg"]
                elif t == "combat_end":
                    check(not unresolved_turn_energy, "unresolved terminal energy")
                    check(
                        state["decision"]
                        == ("game_over" if e["result"] == "loss" else "reward_screen"),
                        "combat result mismatch",
                    )
                    combat_finished = True
                elif t == "potion_start":
                    candidates = [
                        p for p in state["autospire"]["potions"] if p["kind"] == "POTION." + e["id"]
                    ]
                    equivalent = equivalent_potion_choices(candidates, "use_potion")
                    check(len(candidates) == 1 or equivalent, "ambiguous potion instance")
                    chosen = (
                        min(candidates, key=lambda p: p["index"]) if equivalent else candidates[0]
                    )
                    prefix = ["use_potion", chosen["ref"]]
                    if "target_cid" in e:
                        prefix.append(em[e["target_cid"]])
                    act(
                        prefix,
                        energy_neutral=True,
                        action_origin="equivalent_potion_instance" if equivalent else None,
                    )
                    if equivalent:
                        checks["equivalent_potion_use"] += 1
                    expected_potions[e["id"]] -= 1
                elif t == "potion_dropped":
                    candidates = [
                        p for p in state["autospire"]["potions"] if p["kind"] == "POTION." + e["id"]
                    ]
                    # Native event effects may already have consumed this potion.
                    before_count = expected_potions[e["id"]]
                    check(before_count > 0, "unexpected potion discard")
                    if len(candidates) == before_count:
                        check(len(candidates) == 1, "ambiguous potion discard")
                        act(("discard_potion", candidates[0]["ref"]))
                    else:
                        check(len(candidates) == before_count - 1, "potion removal effect mismatch")
                        checks["potion_removal_effect"] += 1
                    expected_potions[e["id"]] -= 1
                elif t == "buy":
                    check(e.get("cost_resource") == "gold", "unsupported shop currency")
                    if e["kind"] == "removal_service":
                        check(
                            removal_cost is not None and removal_cost == e["cost_current"],
                            "removal service price mismatch",
                        )
                        check(state["player"]["gold"] == e["gold_on_hand"], "shop payment mismatch")
                        expected_gold = e["gold_on_hand"]
                        removal_cost = None
                        checks["shop_payment"] += 1
                        continue
                    choices = [
                        c
                        for c in state["autospire"].get("choices", [])
                        if c["action"] == "buy_" + e["kind"]
                        and c["kind"].split(".", 1)[-1] == e["id"]
                    ]
                    check(len(choices) == 1, "shop choice mismatch")
                    check(choices[0]["price"] == e["cost_current"], "shop price mismatch")
                    act((choices[0]["action"], choices[0]["ref"]))
                    check(state["player"]["gold"] == e["gold_on_hand"], "shop payment mismatch")
                    expected_gold = e["gold_on_hand"]
                    checks["shop_payment"] += 1
                elif t == "rest":
                    if e.get("mimicked"):
                        check(
                            e["option"] == "heal"
                            and state["decision"] == "event_choice"
                            and last_action_prefix is not None
                            and last_action_prefix[0] == "choose_option",
                            "unverified mimicked rest",
                        )
                        checkpoint()
                        checks["native_mimicked_rest"] += 1
                        continue
                    if started_rest is not None:
                        check(e["option"] == started_rest, "rest selection mismatch")
                        started_rest = None
                        continue
                    choices = [
                        c
                        for c in state["autospire"].get("choices", [])
                        if c["kind"].lower() == e["option"]
                    ]
                    check(len(choices) == 1, "rest choice mismatch")
                    act(("choose_option", choices[0]["ref"]))
                elif t == "resolve" and e.get("reward_kind") == "SpecialCardReward":
                    acquired = logs[index - 1]
                    check(
                        acquired["t"] == "acquire" and acquired.get("source") == "granted",
                        "special card reward without recorded acquisition",
                    )
                    rewards = [
                        r
                        for r in state["autospire"].get("rewards", [])
                        if r["kind"] == "special_card" and r["model_id"] == "CARD." + acquired["id"]
                    ]
                    check(len(rewards) == 1, "special card reward mismatch")
                    reward = rewards[0]
                    offered = next(c for c in cards("offer") if c["ref"] == reward["card"])
                    if "up" in acquired:
                        check(
                            offered["upgrade"] == acquired["up"],
                            "special card reward upgrade mismatch",
                        )
                    act(("take_reward", reward["ref"]))
                    check(
                        any(c["ref"] == offered["ref"] for c in cards("deck")),
                        "special card reward not added to deck",
                    )
                    checks["special_card_reward"] += 1
                elif t == "resolve" and e.get("reward_kind") in (
                    "GoldReward",
                    "PotionReward",
                    "RelicReward",
                    "CardRemovalReward",
                ):
                    if seq in started_rewards:
                        reward = started_rewards.pop(seq)
                        check(
                            not any(
                                r["ref"] == reward["ref"]
                                for r in state["autospire"].get("rewards", [])
                            ),
                            "reward still pending at completion",
                        )
                        if reward["kind"] == "relic":
                            check(
                                any(
                                    r["kind"] == reward["model_id"]
                                    for r in state["autospire"]["relics"]
                                ),
                                "completed relic reward not owned",
                            )
                        checks["reward_completion"] += 1
                        continue
                    check(
                        e["reward_kind"] != "CardRemovalReward",
                        "card removal without recorded selection",
                    )
                    kind = {"GoldReward": "gold", "PotionReward": "potion", "RelicReward": "relic"}[
                        e["reward_kind"]
                    ]
                    rewards = [
                        r
                        for r in state["autospire"].get("rewards", [])
                        if r["kind"] == kind
                        and (
                            r["amount"] == e["gold"]
                            if kind == "gold"
                            else r["model_id"].split(".", 1)[1] == e["id"]
                        )
                    ]
                    equivalent = kind == "potion" and equivalent_potion_choices(
                        rewards, "take_reward"
                    )
                    check(len(rewards) == 1 or equivalent, "reward mismatch")
                    chosen = min(rewards, key=lambda r: r["index"]) if equivalent else rewards[0]
                    act(
                        ("take_reward", chosen["ref"]),
                        action_origin="equivalent_potion_reward" if equivalent else None,
                    )
                    if equivalent:
                        checks["equivalent_potion_reward"] += 1
                elif t == "acquire" and (
                    e.get("source") == "reward"
                    or (
                        state["decision"] == "reward_screen"
                        and index + 1 < len(logs)
                        and logs[index + 1].get("reward_kind") == "CardReward"
                    )
                ):
                    offer = selection_offers.get(e.get("decision_id"))
                    if offer is not None and "options" not in offer:
                        offer = None
                    if offer is None:
                        matches = [
                            o
                            for o in selection_offers.values()
                            if o.get("decision_type") == "card_reward"
                            and "c" in e
                            and any(c.get("instance_id") == e["c"] for c in o.get("options", []))
                        ]
                        check(len(matches) <= 1, "ambiguous card reward offer identity")
                        offer = matches[0] if matches else None
                    offered_cards = (
                        [o for o in offer["options"] if o["option_kind"] == "card"] if offer else []
                    )
                    signature = [("CARD." + o["option_id"], o.get("up", 0)) for o in offered_cards]
                    if state["decision"] == "reward_screen":
                        matches = [
                            r
                            for r in state.get("replay_evidence", {}).get("reward_offers", [])
                            if [(c["kind"], c["upgrade"]) for c in r["cards"]] == signature
                        ]
                        if offer is None:
                            matches = [
                                r for r in state["autospire"]["rewards"] if r["kind"] == "card"
                            ]
                        check(len(matches) == 1, "card reward offer mismatch or ambiguity")
                        act(("take_reward", matches[0]["ref"]))
                    check(state["decision"] == "card_reward", "acquire without pending card reward")
                    options = state["autospire"]["prompt"]["candidates"]
                    actual = [
                        next(c for c in cards("offer") if c["ref"] == o["ref"]) for o in options
                    ]
                    if offer is not None:
                        check(
                            [(c["kind"], c["upgrade"]) for c in actual] == signature,
                            "card reward offer mismatch",
                        )
                        choice = [o for o in offered_cards if o.get("instance_id") == e["c"]]
                        check(len(choice) == 1, "card reward instance mismatch")
                        option_index = choice[0]["option_index"]
                    else:
                        option_index = e["option_index"]
                    check(
                        e.get("option_index", option_index) == option_index,
                        "card reward index mismatch",
                    )
                    candidate = next(v for v in options if v["index"] == option_index)
                    card = next(
                        v for v in state["autospire"]["cards"] if v["ref"] == candidate["ref"]
                    )
                    check(card["kind"] == "CARD." + e["id"], "card reward mismatch")
                    act(("select_card_reward", candidate["ref"]))
                elif t == "end":
                    check(state["decision"] == "game_over", "not terminal")
                    if normalized_dialogue_sequences:
                        check(state.get("victory") is True, "native Architect victory missing")
                        checks["native_architect_victory"] += 1
                    checkpoint()
                    check(
                        state["player"]["hp"] == e["hp"]
                        and state["player"]["max_hp"] == e["max_hp"],
                        "terminal HP mismatch",
                    )
                    check(
                        collections.Counter(
                            (c["kind"].split(".", 1)[1], c["upgrade"]) for c in cards("deck")
                        )
                        == collections.Counter((c["id"], c.get("up", 0)) for c in e["final_deck"]),
                        "final deck mismatch",
                    )
                    check(
                        sorted(r["kind"].split(".", 1)[1] for r in state["autospire"]["relics"])
                        == sorted(e["final_relics"]),
                        "final relic mismatch",
                    )
                    check(state["player"]["gold"] == expected_gold, "final gold mismatch")
                    check(
                        collections.Counter(
                            p["kind"].split(".", 1)[1] for p in state["autospire"]["potions"]
                        )
                        == expected_potions,
                        "final potion mismatch",
                    )
                    checks["terminal_hp_deck_relics_gold_potions"] += 1
                    result = {
                        "success": True,
                        "victory": state.get("victory"),
                        "last_sequence": seq,
                        "checks": dict(checks),
                        "actions": history,
                    }
    except Exception as exc:
        result = {
            "success": False,
            "last_sequence": seq,
            "error": str(exc) or type(exc).__name__,
            "actions": history,
        }

    if include_noncombat:
        if result.get("success"):
            commit_noncombat(len(noncombat), "full_run")
        samples.sort(key=lambda sample: sample["sequence"])
        result["noncombat_samples"] = accepted_noncombat
        result["discarded_noncombat"] = len(noncombat)
    result.update(
        {
            "actions": history,
            "samples": len(samples),
            "completed_combats": completed_combats,
            "checks": dict(checks),
            "discarded_pending": len(pending),
            "normalized_dialogue_sequences": normalized_dialogue_sequences,
        }
    )
    return result, samples


def replay_profile(row):
    profile = row.get("replay_profile", {"unlock_profile": "all", "origin": "default"})
    if profile.get("unlock_profile") not in {"all", "ironclad3_locked", "ironclad6_locked"}:
        raise ValueError("Unsupported unlock profile")
    if profile["unlock_profile"] != "all":
        if profile.get("origin") != "inferred" or profile.get("source_sha256") != row["sha256"]:
            raise ValueError("Inferred profile must be bound to the source hash")
    return profile


def engine_fingerprint(engine):
    binary = engine / "src/Sts2Headless/bin/Debug/net9.0"
    return {
        name: hashlib.sha256(
            ((engine / "lib" if name == "sts2.dll" else binary) / name).read_bytes()
        ).hexdigest()
        for name in ("Sts2Headless.dll", "GodotSharp.dll", "sts2.dll")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--run-hash")
    parser.add_argument(
        "--include-noncombat", action="store_true",
        help="Export noncombat choices validated by a later completed combat or terminal check",
    )
    parser.add_argument(
        "--profiles", type=Path, help="Source-hash-bound replay profile assignments"
    )
    parser.add_argument(
        "--reuse", action="store_true", help="Reuse results from this converter revision"
    )
    args = parser.parse_args()
    output = args.dataset / "converted"
    output.mkdir(exist_ok=True)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    if args.profiles:
        profiles = json.loads(args.profiles.read_text())
        for row in manifest["runs"]:
            if row["run_hash"] in profiles:
                row["replay_profile"] = profiles[row["run_hash"]]
    keys = [r["run_hash"] for r in manifest["runs"]]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate source runs in manifest")
    fingerprint = engine_fingerprint(args.engine)
    if args.run_hash:
        row = next(r for r in manifest["runs"] if r["run_hash"] == args.run_hash)
        profile = replay_profile(row)
        data = gzip.decompress(Path(row["path"]).read_bytes())
        assert hashlib.sha256(data).hexdigest() == row["sha256"]
        logs = [json.loads(line) for line in data.splitlines() if line.strip()]
        header = logs[0]
        reason = None
        if (
            not game_version_matches(header, row.get("build_id"))
            or header.get("replay_version") != 7
        ):
            reason = "unsupported_version"
        elif header.get("player_count") != 1:
            reason = "multiplayer"
        elif any(m.get("affects_gameplay") for m in header.get("mods", [])):
            reason = "declared_gameplay_mod"
        elif header.get("modifiers") or header.get("game_mode") == "daily":
            reason = "unsupported_run_modifiers"
        elif logs[-1].get("capture_status") != "complete":
            reason = "incomplete_capture"
        if reason:
            result, samples = (
                {"success": False, "error": reason, "samples": 0, "completed_combats": 0},
                [],
            )
        else:
            result, samples = convert(
                logs, args.engine, unlock_profile=profile["unlock_profile"],
                include_noncombat=args.include_noncombat,
            )
        result.update(
            {
                "run_hash": row["run_hash"],
                "character": header["character"],
                "ascension": header["ascension"],
                "listed_win": row["win"],
                "seed_hash": hashlib.sha256(header["seed"].encode()).hexdigest(),
                "player_group": hashlib.sha256(
                    str(row.get("player_token") or row["run_hash"]).encode()
                ).hexdigest(),
                "source_sha256": row["sha256"],
                "source_build_id_full": header.get("build_id_full"),
                "source_replay_version": header.get("replay_version"),
                "game_version_admission": "v0.111.0-any-build-suffix",
                "converter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "replay_eligibility_version": 1,
                "sample_scope": "combat_and_checked_noncombat_v1" if args.include_noncombat else "combat",
                "replay_profile": profile,
                "engine_fingerprint": fingerprint,
            }
        )
        # Hidden replay fields and account metadata do not enter model observations.
        with gzip.open(output / (row["run_hash"] + ".samples.jsonl.gz"), "wt") as target:
            for sample in samples:
                sample["replay_profile"] = profile
                target.write(json.dumps(sample) + "\n")
        (output / (row["run_hash"] + ".result.json")).write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print(row["run_hash"], result["samples"], result.get("error", "complete"), flush=True)
    else:

        def one(row):
            result_path = output / (row["run_hash"] + ".result.json")
            if args.reuse and result_path.exists():
                previous = json.loads(result_path.read_text())
                if (
                    previous.get("source_sha256") == row["sha256"]
                    and previous.get("sample_scope", "combat")
                    == ("combat_and_checked_noncombat_v1" if args.include_noncombat else "combat")
                    and previous.get("replay_profile") == replay_profile(row)
                    and previous.get("engine_fingerprint") == fingerprint
                    and previous.get("converter_sha256")
                    == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
                ):
                    return previous
            command = [
                sys.executable,
                __file__,
                "--dataset",
                str(args.dataset),
                "--engine",
                str(args.engine),
                "--run-hash",
                row["run_hash"],
            ]
            if args.profiles:
                command.extend(["--profiles", str(args.profiles)])
            if args.include_noncombat:
                command.append("--include-noncombat")
            try:
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                _, stderr = process.communicate(timeout=180)
                if process.returncode:
                    return {
                        "run_hash": row["run_hash"],
                        "samples": 0,
                        "error": "worker_error: " + stderr[-400:],
                    }
                return json.loads((output / (row["run_hash"] + ".result.json")).read_text())
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.communicate()
                return {"run_hash": row["run_hash"], "samples": 0, "error": "worker_timeout"}

        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for result in pool.map(one, [r for r in manifest["runs"] if "path" in r]):
                results.append(result)
                print(
                    len(results),
                    result["run_hash"],
                    result["samples"],
                    result.get("error", "complete"),
                    flush=True,
                )
                (args.dataset / "conversion-summary.json").write_text(
                    json.dumps(results, indent=2) + "\n"
                )


if __name__ == "__main__":
    main()

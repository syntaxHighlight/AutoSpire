"""Reconstruct and validate recorded restart lineage before executing it."""

from copy import deepcopy
from decimal import Decimal

import autospire.replay.evidence.deck_identity as deck_identity_adapter


class RestartPlanError(ValueError):
    def __init__(self, message, branches, canonical):
        super().__init__("restart: " + message)
        self.branches = branches
        self.canonical = canonical


def ordered_deck_bindings(source, native, previous):
    """Bind permanent objects by proven recorder/native Deck.Cards order.

    Keep departed objects as tombstones: a later snapshot must not silently
    reuse their source identities or assign their native refs to another cid.
    Combat clones belong to a separate ledger and never enter this mapping.
    """

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    require(len(source) == len(native), "ordered deck size mismatch")
    require(
        all(type(c.get("c")) is int and c["c"] > 0 for c in source)
        and len({c["c"] for c in source}) == len(source),
        "invalid ordered deck identities",
    )
    require(
        all(c.get("ref") for c in native) and len({c["ref"] for c in native}) == len(native),
        "invalid native deck identities",
    )
    reverse = {ref: cid for cid, ref in previous.items()}
    require(len(reverse) == len(previous), "duplicate persistent deck binding")
    bound = dict(previous)
    for recorded, actual in zip(source, native):
        enchantment = actual.get("enchantment") or {}
        require(
            actual["kind"] == "CARD." + recorded["id"]
            and actual["upgrade"] == recorded.get("up", 0)
            and (enchantment.get("kind", "").split(".", 1)[-1] or None)
            == recorded.get("enchantment")
            and Decimal(str(enchantment.get("amount", 0)))
            == Decimal(str(recorded.get("amount", 0))),
            "ordered deck metadata mismatch",
        )
        cid, ref = recorded["c"], actual["ref"]
        require(previous.get(cid, ref) == ref, "persistent deck instance changed native ref")
        require(reverse.get(ref, cid) == cid, "persistent native deck ref changed source identity")
        bound[cid] = ref
    return bound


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


def normalize_legacy_rooms(logs):
    """Recover only v6 direct map entries; omitted nested depth stays unknown.

    The map identifies native top-level combat/ancient nodes. A second room at
    the same location is not a new map entry, unless a recorded reload begins a
    new segment. Keep originals immutable and retain the source sequence.
    """
    normalized = []
    version = None
    complete_start = bool(logs and logs[0].get("floor") == 0)
    maps = {}
    previous_location = None
    for event in logs:
        kind = event.get("t")
        if kind == "header":
            version = event.get("replay_version")
            previous_location = None
        elif kind in {"gap", "console"}:
            complete_start = False
        elif kind == "map":
            maps[event.get("act")] = event
        elif kind == "remap" and event.get("in_process") is True:
            previous_location = None
        elif kind == "room":
            location = (event.get("act"), event.get("floor"))
            map_event = maps.get(event.get("act"), {})
            nodes = [n for n in map_event.get("nodes", []) if n.get("coord") == event.get("coord")]
            direct = len(nodes) == 1 and (
                (
                    event.get("kind") == "combat"
                    and nodes[0].get("kind") in {"monster", "elite", "boss"}
                )
                or (
                    event.get("kind") == "event"
                    and event.get("id") == map_event.get("ancient") == "NEOW"
                    and nodes[0].get("kind") == "ancient"
                )
            )
            advancing = previous_location is None or (
                None not in location
                and None not in previous_location
                and location[0] == previous_location[0]
                and location[1] > previous_location[1]
            )
            if version == 6 and complete_start and "depth" not in event and direct and advancing:
                event = {**event, "depth": 1, "replay_depth_origin": "v6_direct_map_entry"}
            previous_location = location
        normalized.append(event)
    return normalized


def _replay_restarts(logs, *, identity_transport=None):
    """Plan exact room-entry rewinds; callers must validate abandoned attempts.

    This reconstructs the accepted timeline by re-executing its prefix. It never
    imports HP, cards, RNG values, or enemies into a running engine.
    """
    logs = normalize_legacy_rooms(logs)
    first_act = next((e for e in logs if e.get("t") == "act" and e.get("act") == 1), None)
    if first_act is not None:
        # NEOW can be rewound before the sole initial act record. Preserve
        # source initialization evidence independently of that discarded path.
        logs = [{**logs[0], "replay_first_act": first_act.get("name")}, *logs[1:]]
    if identity_transport is not None:
        identity_transport["normalized"] = logs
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
                if identity_transport is not None:
                    boundary = len(remaining)
                    schedule = identity_transport["schedule"]
                    # An external marker changes more than deck identity. Do
                    # not erase its state semantics when retaining a chain.
                    require(
                        not any(row["t"] == "replay_resume" for row in canonical[boundary:]),
                        "in-process rewind would erase external resume semantics",
                    )
                    proof = _in_process_deck_proof(identity_transport, canonical, boundary, index)
                    carried = []
                    for anchor, chain in schedule:
                        if anchor >= boundary:
                            require(anchor == boundary, "rewind crossed another identity boundary")
                            carried.extend(chain)
                    identity_transport["branch_schedules"].append(list(schedule))
                    identity_transport["schedule"] = [
                        entry for entry in schedule if entry[0] < boundary
                    ]
                    identity_transport["schedule"].append((boundary, tuple((*carried, proof))))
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
                    "player_count",
                    "game_mode",
                    "modifiers",
                )
            ),
            "run identity or environment changed",
        )
        # Recorder upgrades add fields; they do not establish a new game
        # identity. Preserve v7's exact environment comparison, and reject
        # declared mods when the previous recorder omitted that evidence.
        versions = (original.get("replay_version"), header.get("replay_version"))
        require(versions[0] == versions[1] or versions == (6, 7), "recorder version changed")
        require(
            original.get("mods") == header.get("mods")
            or (versions == (6, 7) and "mods" not in original and header.get("mods") == []),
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
        if identity_transport is not None:
            require(
                not any(anchor >= boundary for anchor, _ in identity_transport["schedule"]),
                "external rewind would erase in-process identity lineage",
            )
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
        require(new_room["kind"] in {"combat", "event", "restsite", "merchant"}, "unsupported room")
        entry_surface = None
        if new_room["kind"] in {"restsite", "merchant"}:
            require(
                not any(e["t"] in {"room_exit", "event_proceed"} for e in old_tail)
                and sum(e["t"] == "room" for e in old_tail) == 1,
                "noncombat checkpoint crossed room boundary",
            )
            require(
                all(type(event.get(k)) is int and event[k] >= 0 for k in ("hp", "gold"))
                and type(event.get("deck_size")) is int
                and event["deck_size"] == len(deck)
                and sorted(r["id"] for r in event.get("relics", []))
                == sorted(header.get("starting_relics", []))
                and isinstance(event.get("potions"), list)
                and event["potions"] == header.get("potions")
                and all(
                    type(p.get("slot")) is int and p["slot"] >= 0 and isinstance(p.get("id"), str)
                    for p in event["potions"]
                )
                and len({p["slot"] for p in event["potions"]}) == len(event["potions"]),
                "noncombat saved inventory missing or inconsistent",
            )
        if new_room["kind"] == "restsite":
            # Save/load restores the entry, even after a completed heal/smith.
            # Prove that entry from both offers; never import the exit effects.
            old_offer = next(
                (e for e in old_tail if e["t"] == "decision" and e.get("decision_type") == "rest"),
                {},
            )
            new_offer = next(
                (e for e in new_tail if e["t"] == "decision" and e.get("decision_type") == "rest"),
                {},
            )
            options = old_offer.get("options", [])
            require(
                bool(options)
                and old_offer.get("source") == new_offer.get("source") == "rest_site"
                and all((o.get("act"), o.get("floor")) == floor for o in (old_offer, new_offer))
                and old_offer.get("choice_index") == new_offer.get("choice_index") == 0
                and all(
                    old_offer.get(k) == new_offer.get(k)
                    for k in ("options", "n_presented", "n_selectable", "decline_available")
                )
                and old_offer.get("n_presented") == len(options)
                and old_offer.get("n_selectable")
                == sum(o.get("selectable") is True for o in options)
                and type(old_offer.get("n_presented")) is type(old_offer.get("n_selectable")) is int
                and all(
                    o.get("option_index") == i
                    and o.get("option_kind") == "rest_option"
                    and o.get("presented") is True
                    and type(o.get("selectable")) is bool
                    and isinstance(o.get("option_id"), str)
                    for i, o in enumerate(options)
                ),
                "rest entry options changed or missing",
            )
            entry_surface = new_offer
        elif new_room["kind"] == "merchant":
            old_shop = next((e for e in old_tail if e["t"] == "shop"), {})
            new_shop = next((e for e in new_tail if e["t"] == "shop"), {})
            keys = ("gold", "removal_cost", "removal_stocked", "cards", "relics", "potions")
            require(
                all(k in old_shop and k in new_shop and old_shop[k] == new_shop[k] for k in keys)
                and new_shop["gold"] == event["gold"]
                and all((s.get("act"), s.get("floor")) == floor for s in (old_shop, new_shop))
                and new_shop["removal_stocked"] is True
                and type(new_shop["removal_cost"]) is int
                and new_shop["removal_cost"] >= 0,
                "merchant entry inventory changed or missing",
            )
            for category in ("cards", "relics", "potions"):
                items = new_shop[category]
                require(
                    isinstance(items, list)
                    and len({item.get("slot") for item in items}) == len(items)
                    and all(
                        type(item.get("slot")) is int
                        and item["slot"] >= 0
                        and type(item.get("cost")) is int
                        and item["cost"] >= 0
                        and type(item.get("stocked")) is bool
                        and (not item["stocked"] or isinstance(item.get("id"), str))
                        for item in items
                    ),
                    "invalid merchant entry inventory",
                )
            entry_surface = new_shop
        if new_room["kind"] == "event" and new_room.get("id") != "NEOW":
            require(new_room.get("id") != "CRYSTAL_SPHERE", "crystal sphere recovery abandoned")
            old_offer = next(
                (e for e in old_tail if e["t"] == "decision" and e.get("decision_type") == "event"),
                {},
            )
            new_offer = next(
                (e for e in new_tail if e["t"] == "decision" and e.get("decision_type") == "event"),
                {},
            )
            # A saved event may rewind an already chosen option. Require the
            # same entry page and complete offer before replaying that branch;
            # the abandoned attempt and resumed state are still checked below.
            require(
                bool(new_room.get("id"))
                and old_offer.get("event_id") == new_offer.get("event_id") == new_room["id"]
                and old_offer.get("options")
                and old_offer["options"] == new_offer.get("options")
                and old_offer.get("page_key") == new_offer.get("page_key")
                and old_offer.get("page_index") == new_offer.get("page_index"),
                "event entry options changed or missing",
            )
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
            "room": new_room.get("id") or new_room["kind"],
            "mode": mode,
            "mapping_origin": "recorded" if remap.get("exact") else "checkpoint_order",
            "card_mapping": mapping,
            **(
                {
                    "checkpoint_origin": "matching_rest_entry_offer"
                    if new_room["kind"] == "restsite"
                    else "matching_merchant_entry_inventory",
                    "entry_source_sequences": [
                        old_offer["s"] if new_room["kind"] == "restsite" else old_shop["s"],
                        entry_surface["s"],
                    ],
                }
                if entry_surface is not None
                else {}
            ),
        }
        if identity_transport is not None:
            schedule = identity_transport["schedule"]
            identity_transport["branch_schedules"].append(list(schedule))
        branches.append((canonical[:-1], metadata))
        canonical = canonical[:boundary] + [
            {
                **event,
                "t": "replay_resume",
                "header": header,
                "room_kind": new_room["kind"],
                "resume_mode": mode,
                **({"replay_entry_surface": entry_surface} if entry_surface is not None else {}),
            }
        ]
        skip.add(index + 1)
    return branches, canonical


def replay_restarts(logs):
    """Keep the established two-value planner interface for existing callers."""
    return _replay_restarts(logs)


def _in_process_deck_proof(transport, canonical, boundary, index):
    """Bind planner identities back to complete original array rows."""
    normalized, source = transport["normalized"], transport["source"]

    def source_index(row):
        matches = [i for i, value in enumerate(normalized) if value is row]
        deck_identity_adapter.require(len(matches) == 1, "planner row has no unique raw index")
        return matches[0]

    previous = normalized[0]
    for row in canonical[:boundary]:
        if row["t"] == "deck":
            previous = row
        elif row["t"] == "replay_resume":
            previous = row["header"]
    old_room = next(row for row in canonical[boundary:] if row["t"] == "room")
    for row in canonical[boundary:]:
        if row["t"] == "room":
            break
        if row["t"] == "deck":
            previous = row
    new_room = next(row for row in normalized[index + 2 :] if row["t"] == "room")
    old_index, new_index, prior_index = map(source_index, (old_room, new_room, previous))
    field = "starting_deck" if source[prior_index]["t"] == "header" else "cards"
    proof = deck_identity_adapter.DeckIdentityTransition(
        index,
        deck_identity_adapter.frozen(source[index]),
        deck_identity_adapter.DeckSource(
            prior_index, field, deck_identity_adapter.frozen(source[prior_index])
        ),
        deck_identity_adapter.DeckSource(
            index + 1, "cards", deck_identity_adapter.frozen(source[index + 1])
        ),
        old_index,
        deck_identity_adapter.frozen(source[old_index]),
        new_index,
        deck_identity_adapter.frozen(source[new_index]),
        deck_identity_adapter.frozen(new_room),
    )
    proof.verify(source)
    return proof


def _replay_restart_plan(logs):
    """Private source-owned identity transport, separate from recorder rows."""
    deck_identity_adapter.require(
        not any(row.get("t") in deck_identity_adapter.RESERVED_MARKERS for row in logs),
        "raw internal marker",
    )
    transport = {"source": deepcopy(logs), "schedule": [], "branch_schedules": []}
    planning_error = None
    try:
        branches, canonical = _replay_restarts(logs, identity_transport=transport)
    except RestartPlanError as error:
        branches, canonical, planning_error = error.branches, error.canonical, error
    plans = [
        deck_identity_adapter.DeckIdentityPlan.create(transport["source"], prefix, schedule)
        for (prefix, _), schedule in zip(branches, transport["branch_schedules"], strict=True)
    ]
    final = deck_identity_adapter.DeckIdentityPlan.create(
        transport["source"], canonical, transport["schedule"]
    )
    if planning_error is not None:
        planning_error.identity_plans, planning_error.identity_plan = plans, final
        raise planning_error
    return branches, canonical, plans, final

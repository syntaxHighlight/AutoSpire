"""Immutable saved-source assertions shared by reward and external combat recovery.

These assertions bind recorder snapshots to one native save. They never certify
capture causality, branch teardown, input ownership or restored object identity.
"""

import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, cast

from autospire.replay.evidence.saved_properties import validate_source_relics
from autospire.replay.evidence.source_rng import (
    PLAYER_RNG_STREAMS,
    RUN_RNG_STREAMS,
    SOURCE_RNG_STREAMS,
)

_ID = re.compile(r"[A-Z][A-Z0-9_]*\Z")


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError("saved snapshot: " + message)


def _dict(value: object, label: str) -> dict[str, Any]:
    _require(type(value) is dict and all(type(k) is str for k in value), label + " object")
    return cast(dict[str, Any], value)


def _list(value: object, label: str) -> list[Any]:
    _require(type(value) is list, label + " list")
    return cast(list[Any], value)


def _int(value: object, label: str, minimum: int = 0) -> int:
    _require(type(value) is int and value >= minimum, label + " integer")
    return cast(int, value)


def _str(value: object, label: str) -> str:
    _require(type(value) is str and bool(value), label + " string")
    return cast(str, value)


def _json(value: object) -> str:
    def valid(v: object) -> bool:
        if v is None or type(v) in (str, bool, int):
            return True
        if type(v) is float:
            return math.isfinite(v)
        if type(v) is list:
            return all(valid(x) for x in v)
        if type(v) is dict:
            return all(type(k) is str and valid(x) for k, x in v.items())
        return False
    _require(valid(value), "non-JSON or nonfinite projection")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _kind(value: object, prefix: str) -> str:
    result = _str(value, "kind")
    _require(result.startswith(prefix + ".")
             and _ID.fullmatch(result[len(prefix) + 1:]) is not None, "invalid model kind")
    return result


def _amount(value: object) -> Decimal:
    _require(type(value) in (int, float), "enchantment amount numeric type")
    number = Decimal(str(value))
    _require(number.is_finite() and number >= 0, "nonfinite or negative enchantment amount")
    return number


def _source_rng(source: object, saved: dict[str, Any], player: dict[str, Any]) -> tuple[tuple[str, int], ...]:
    counters = _dict(source, "source RNG")
    _require(counters.keys() == set(SOURCE_RNG_STREAMS), "missing or unsupported source RNG streams")
    run_rng = _dict(_dict(saved.get("rng"), "saved RNG").get("rngs"), "saved run RNG streams")
    player_rng = _dict(_dict(player.get("rng"), "saved player RNG").get("rngs"), "saved player RNG streams")
    _require(run_rng.keys() == set(RUN_RNG_STREAMS)
             and player_rng.keys() == set(PLAYER_RNG_STREAMS), "unsupported native RNG streams")
    result = []
    for name in SOURCE_RNG_STREAMS:
        table, key = (player_rng, name.removeprefix("player_")) if name.startswith("player_") else (run_rng, name)
        native = _dict(table[key], "native RNG stream")
        _require(native.keys() == {"counter", "s0", "s1", "s2", "s3"}, "native RNG state fields")
        for word in ("s0", "s1", "s2", "s3"):
            _require(_int(native[word], "native RNG word") < 2**64, "native RNG word overflow")
        counter = _int(counters[name], "source RNG counter")
        _require(counter == _int(native["counter"], "native RNG counter"), "saved RNG mismatch: " + name)
        result.append((name, counter))
    return tuple(result)



def validate_saved_deck(source: object, native: object, *, added_floor: bool = False) -> tuple[int, ...]:
    src, dst = _list(source, "source deck"), _list(native, "native deck")
    _require(len(src) == len(dst) and bool(src), "saved deck size mismatch")
    cids = []
    for a, b in zip(src, dst):
        s, n = _dict(a, "source card"), _dict(b, "native card")
        fields = {"c", "id", "up", "enchantment", "amount"}
        if added_floor:
            fields.add("added_floor")
        _require(not s.keys() - fields,
                 "unsupported source card fields")
        if added_floor:
            _require(_int(s.get("added_floor"), "source added floor", 1)
                     == _int(n.get("floor_added_to_deck"), "native added floor", 1),
                     "saved card added floor mismatch")
        cids.append(_int(s.get("c"), "source card CID", 1))
        _require(_kind("CARD." + _str(s.get("id"), "source card"), "CARD") == n.get("id")
                 and _int(s.get("up"), "source upgrade")
                 == _int(n.get("current_upgrade_level", 0), "native upgrade"),
                 "saved card kind/upgrade mismatch")
        if "enchantment" not in s:
            _require("amount" not in s and n.get("enchantment") is None,
                     "saved card enchantment mismatch")
        else:
            en = _dict(n.get("enchantment"), "native enchantment")
            _require(en.get("id") == _kind("ENCHANTMENT." + _str(s["enchantment"], "enchant"),
                                           "ENCHANTMENT")
                     and _amount(s.get("amount")) == _amount(en.get("amount")),
                     "saved card enchantment mismatch")
    _require(len(set(cids)) == len(cids), "duplicate source card CID")
    return tuple(cids)


def validate_saved_projection(saved: object) -> tuple[dict[str, Any], dict[str, Any]]:
    s = _dict(saved, "native save")
    _json(s)  # Preserve *all* fields and reject nonfinite opaque state as well.
    _require(_int(s.get("schema_version"), "native schema") == 20, "unsupported native schema")
    players = _list(s.get("players"), "native players")
    _require(len(players) == 1, "multiplayer native save")
    p = _dict(players[0], "native player")
    _kind(p.get("character_id"), "CHARACTER")
    _require(s.get("game_mode") == "standard" and _list(s.get("modifiers"), "modifiers") == [],
             "unsupported native environment")
    _int(s.get("num_reloads"), "native reloads")
    _int(s.get("ascension"), "native ascension")
    _int(s.get("current_act_index"), "native act")
    hp, maximum = _int(p.get("current_hp"), "native HP", 1), _int(p.get("max_hp"), "max HP", 1)
    _require(hp <= maximum, "native HP exceeds maximum")
    _int(p.get("gold"), "native gold")
    for owner, keys in ((s, ("odds", "shared_relic_grab_bag")),
                        (p, ("odds", "relic_grab_bag", "unlock_state"))):
        for key in keys:
            _dict(owner.get(key), "hidden state " + key)
    _list(s.get("acts"), "acts")
    _list(s.get("map_point_history"), "map point history")
    _list(s.get("visited_map_coords"), "visited coordinates")
    _list(p.get("deck"), "native deck")
    for relic in _list(p.get("relics"), "native relics"):
        _kind(_dict(relic, "relic").get("id"), "RELIC")
    slots = _int(p.get("max_potion_slot_count"), "potion capacity")
    occupied = []
    for potion in _list(p.get("potions", []), "native potions"):
        po = _dict(potion, "native potion")
        _kind(po.get("id"), "POTION")
        slot = _int(po.get("slot_index"), "potion slot")
        _require(slot < slots, "potion slot overflow")
        occupied.append(slot)
    _require(len(set(occupied)) == len(occupied), "duplicate potion slot")
    run = _dict(_dict(s.get("rng"), "native RNG").get("rngs"), "native RNG streams")
    player = _dict(_dict(p.get("rng"), "player RNG").get("rngs"), "player RNG streams")
    counters = {**{k: _dict(v, "RNG").get("counter") for k, v in run.items()},
                **{"player_" + k: _dict(v, "RNG").get("counter") for k, v in player.items()}}
    _source_rng(counters, s, p)  # Exact existing 15-stream arithmetic/uint64 contract.
    return s, p


@dataclass(frozen=True, slots=True)
class SavedSourceSnapshotProof:
    """Canonical owned snapshots; mutable access always returns fresh copies."""

    header_json: str
    resume_json: str
    source_deck_json: str
    saved_projection_json: str
    source_card_ids: tuple[int, ...]
    rng_counters: tuple[tuple[str, int], ...]
    expected_reload_count: int
    source_potions_verified: bool

    @property
    def saved_projection(self) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(self.saved_projection_json))


def prove_saved_source_snapshot(
    header: object, resume: object, source_deck: object, saved_projection: object,
    *, version: int, expected_reload_count: int | None = None,
    source_potions: list[dict[str, Any]] | None = None,
) -> SavedSourceSnapshotProof:
    """Prove resources, ordered cards, relics, all 15 RNG counters and reloads.

    Omitted v6 potion telemetry stays unknown; v7 must describe every slot.
    Native fields absent from the recorder remain frozen without source claims.
    """
    _require(type(version) is int and version in (6, 7), "unsupported recorder version")
    h, r = _dict(header, "source header"), _dict(resume, "source resume")
    saved, player = validate_saved_projection(saved_projection)
    _require(_dict(saved["rng"], "RNG").get("seed") == h["seed"]
             and player["character_id"] == "CHARACTER." + h["character"]
             and _int(saved["ascension"], "ascension") == _int(h["ascension"], "source ascension"),
             "source run identity mismatch")
    _require(_int(h["starting_max_hp"], "source max HP", 1) == player["max_hp"]
             and _int(r["hp"], "source HP", 1) == player["current_hp"]
             and _int(r["gold"], "source gold") == player["gold"],
             "saved source resources mismatch")
    cids = validate_saved_deck(h["starting_deck"], player["deck"], added_floor=version == 7)
    _require(validate_saved_deck(source_deck, player["deck"], added_floor=version == 7) == cids
             and _int(r["deck_size"], "source deck size") == len(cids), "source saved deck mismatch")
    relics = [_kind("RELIC." + _str(x, "source relic"), "RELIC")
              for x in _list(h["starting_relics"], "source relics")]
    _require(relics == [_dict(x, "native relic")["id"] for x in player["relics"]], "saved relics mismatch")
    if version == 7:
        for row in (h, r):
            validate_source_relics(row.get("relics"), player["relics"])
    counters = _source_rng(h["rng_state"], saved, player)
    _require(counters == _source_rng(r["rng_state"], saved, player), "saved RNG mismatch")
    reloads = _int(h["reloads"], "source reloads", 1)
    _require(_int(saved["num_reloads"], "saved reloads") + 1 == reloads
             and _int(r["reloads"], "resume reloads", 1) == reloads, "saved reload mismatch")
    _require(expected_reload_count is None or reloads == expected_reload_count,
             "saved reload count differs from owned prior restore")
    if version == 7:
        _require(source_potions is not None and "potions" in h and "potions" in r,
                 "v7 missing saved potion inventory")
        _require(_json(h["potions"]) == _json(r["potions"]) == _json(source_potions),
                 "source potion snapshots differ")
    if source_potions is not None:
        capacity = _int(player["max_potion_slot_count"], "native capacity")
        _require(len(source_potions) == capacity and all(
            type(x) is dict and x.keys() in ({"slot"}, {"slot", "id"})
            and type(x.get("slot")) is int and x["slot"] == slot
            and ("id" not in x or type(x["id"]) is str and bool(x["id"]))
            for slot, x in enumerate(source_potions)), "source potion inventory shape")
        native = {_int(x["slot_index"], "native slot"): _kind(x["id"], "POTION")
                  for x in _list(player.get("potions", []), "native potions")}
        _require(all(native.get(x["slot"]) == ("POTION." + x["id"] if "id" in x else None)
                     for x in source_potions), "saved potion inventory mismatch")
    return SavedSourceSnapshotProof(_json(h), _json(r), _json(source_deck), _json(saved),
                                    cids, counters, reloads, source_potions is not None)

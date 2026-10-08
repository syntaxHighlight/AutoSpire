"""Pure saved-stage assertions for engine-owned replay checkpoints.

These records are NOT EntryProofs or permission to discard a source branch.
The caller must prove the original entry, source/remap continuity, consumed
callbacks, quiescence, profile/admission, and stage-exact native opening RNG.
No function here initializes game state, consumes histories, or proves that a
restored combat can be committed. All retained JSON is immutable text; decoded
properties return independent copies.
"""

import json
import math
import re
from dataclasses import dataclass
from typing import Any

from autospire.replay.evidence.opening_rng import (
    PLAYER_RNG_STREAMS,
    RUN_RNG_STREAMS,
    SOURCE_RNG_STREAMS,
)

_HEX = re.compile(r"[0-9a-f]{64}\Z")
_ID = re.compile(r"[A-Z][A-Z0-9_]*\Z")
_CAPTURE_KEYS = frozenset({
    "id", "epoch", "capture_action_ordinal", "save_generation", "stage", "build_sha256",
    "save_sha256", "schema_version", "act", "floor", "act_floor", "coord", "point_type",
    "entry_room_kind", "entry_room_depth", "entry_act", "entry_floor", "entry_act_floor",
    "saved_projection",
})


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError("checkpoint: " + message)


def _dict(value: object, label: str) -> dict[str, Any]:
    _require(type(value) is dict and all(type(k) is str for k in value), label + " object")
    return value  # type: ignore[return-value]


def _list(value: object, label: str) -> list[Any]:
    _require(type(value) is list, label + " list")
    return value  # type: ignore[return-value]


def _int(value: object, label: str, minimum: int = 0) -> int:
    _require(type(value) is int and value >= minimum, label + " integer")
    return value  # type: ignore[return-value]


def _str(value: object, label: str) -> str:
    _require(type(value) is str and bool(value), label + " string")
    return value  # type: ignore[return-value]


def _bare(value: object, label: str) -> str:
    result = _str(value, label)
    _require(_ID.fullmatch(result) is not None, label + " model id")
    return result


def _sha(value: object, label: str) -> str:
    result = _str(value, label)
    _require(_HEX.fullmatch(result) is not None, label + " sha256")
    return result


def _json(value: object) -> str:
    def valid(item: object) -> bool:
        if item is None or type(item) in (str, bool, int):
            return True
        if type(item) is float:
            return math.isfinite(item)
        if type(item) is list:
            return all(valid(v) for v in item)
        if type(item) is dict:
            return all(type(k) is str and valid(v) for k, v in item.items())
        return False

    _require(valid(value), "non-JSON or non-finite snapshot")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _keys(row: dict[str, Any], allowed: set[str] | frozenset[str], label: str) -> None:
    _require(not row.keys() - allowed, "unsupported " + label + " fields")


@dataclass(frozen=True, slots=True)
class CheckpointCapture:
    """Immutable native metadata, not a certificate of source entry validation."""

    checkpoint_id: str
    epoch: int
    action_ordinal: int
    save_generation: int
    build_sha256: str
    save_sha256: str
    schema_version: int
    act: int
    capture_floor: int
    entry_floor: int
    act_floor: int
    coordinate: tuple[int, int]  # col, row
    encounter: str
    metadata_json: str

    @property
    def metadata(self) -> dict[str, Any]:
        return json.loads(self.metadata_json)  # type: ignore[no-any-return]

    @property
    def saved_projection(self) -> dict[str, Any]:
        return self.metadata["saved_projection"]  # type: ignore[no-any-return]


@dataclass(frozen=True, slots=True)
class SavedCheckpointValidation:
    """Only saved source fields matched; opening/callback proof is still required."""

    capture: CheckpointCapture
    header_json: str
    resume_json: str
    room_json: str
    source_card_ids: tuple[int, ...]
    rng_counters: tuple[tuple[str, int], ...]
    expected_reload_count: int

    @property
    def requires_native_opening_rng(self) -> bool:
        # No native opening RNG capability is implemented/accepted by this helper.
        return True


@dataclass(frozen=True, slots=True)
class RestoredCheckpointValidation:
    """Receipt/domain result; opening source histories remain unconsumed."""

    saved: SavedCheckpointValidation
    epoch: int
    revision: str
    player_ref: str
    combat_ref: str
    pcs_ref: str
    native_reload_count: int
    receipt_json: str


def validate_checkpoint_capture(
    evidence: object, *, expected_build_sha256: str, expected_capture_action_ordinal: int,
) -> CheckpointCapture:
    """Parse the current native capability and exact caller-owned map action."""
    ev = _dict(evidence, "evidence")
    _require(_int(ev.get("checkpoint_version"), "capability") == 1, "unsupported capability")
    row = _dict(ev.get("checkpoint"), "capture")
    _require(row.keys() == _CAPTURE_KEYS, "missing or unsupported capture fields")
    epoch = _int(row["epoch"], "epoch", 1)
    generation = _int(row["save_generation"], "save generation", 1)
    _require(_int(ev.get("checkpoint_epoch"), "current epoch", 1) == epoch
             and _int(ev.get("checkpoint_save_generation"), "current generation", 1) == generation,
             "stale capture epoch or generation")
    action = _int(row["capture_action_ordinal"], "capture action", 1)
    _require(action == _int(expected_capture_action_ordinal, "expected capture action", 1),
             "capture action mismatch")
    build = _sha(row["build_sha256"], "build")
    _require(build == _sha(expected_build_sha256, "expected build"), "build mismatch")
    _require(row["stage"] == "pre_room", "unsupported capture stage")
    _require(_int(row["schema_version"], "native schema") == 20, "unsupported native schema")
    _require(_int(row["entry_room_depth"], "room depth") == 1, "nested capture")
    _require(row["point_type"] in ("Monster", "Elite", "Unknown"), "unsupported map point")
    act = _int(row["act"], "capture act", 1)
    _require(act <= 3 and _int(row["entry_act"], "entry act", 1) == act, "act mismatch")
    floor = _int(row["floor"], "capture floor", 1)
    entry_floor = _int(row["entry_floor"], "entry floor", 1)
    act_floor = _int(row["act_floor"], "act floor", 1)
    _require(entry_floor == floor + 1 and entry_floor >= act_floor
             and _int(row["entry_act_floor"], "entry act floor", 1) == act_floor,
             "capture/entry floor mismatch")
    coord = _dict(row["coord"], "coordinate")
    _require(coord.keys() == {"col", "row"}, "coordinate fields")
    col, coordinate_row = (_int(coord[k], "coordinate " + k) for k in ("col", "row"))
    _require(col <= 255 and coordinate_row <= 255 and coordinate_row + 1 == act_floor,
             "coordinate/act floor mismatch")
    encounter = _str(row["entry_room_kind"], "encounter")
    _require(encounter.startswith("ENCOUNTER."), "unsupported encounter domain")
    _bare(encounter.removeprefix("ENCOUNTER."), "encounter")
    saved = _dict(row["saved_projection"], "saved projection")
    _require(_int(saved.get("schema_version"), "saved native schema") == 20,
             "saved native schema mismatch")
    _require("pre_finished_room" in saved and saved["pre_finished_room"] is None,
             "finished-room checkpoint")
    _require(_int(saved.get("current_act_index"), "saved act") + 1 == act, "saved act mismatch")
    visited = _list(saved.get("visited_map_coords"), "visited coordinates")
    _require(bool(visited) and _json(visited[-1]) == _json(coord), "saved coordinate mismatch")
    return CheckpointCapture(
        _str(row["id"], "checkpoint id"), epoch, action, generation, build,
        _sha(row["save_sha256"], "save"), 20, act, floor, entry_floor, act_floor,
        (col, coordinate_row), encounter, _json(row),
    )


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


def _deck(source: object, native: object) -> tuple[int, ...]:
    source_cards, native_cards = _list(source, "source deck"), _list(native, "native deck")
    _require(len(source_cards) == len(native_cards), "saved deck size mismatch")
    ids = []
    for supplied, actual in zip(source_cards, native_cards):
        s, n = _dict(supplied, "source card"), _dict(actual, "native card")
        _keys(s, {"c", "id", "up", "enchantment", "amount"}, "source card")
        _keys(n, {"id", "current_upgrade_level", "enchantment", "props", "floor_added_to_deck"}, "native card")
        ids.append(_int(s.get("c"), "source card id", 1))
        _require(n.get("id") == "CARD." + _bare(s.get("id"), "source card kind"), "saved card kind mismatch")
        # Native schema 20 omits its int default; v6 explicitly emits source up=0.
        _require(_int(s.get("up"), "source upgrade") == _int(n.get("current_upgrade_level", 0), "native upgrade"),
                 "saved card upgrade mismatch")
        enchantment = s.get("enchantment")
        if enchantment is None:
            _require(s.get("amount") is None and n.get("enchantment") is None,
                     "saved card enchantment mismatch")
        else:
            en = _dict(n.get("enchantment"), "native enchantment")
            _keys(en, {"id", "amount", "props"}, "native enchantment")
            source_amount = _int(s.get("amount"), "source enchantment amount")
            native_amount = _int(en.get("amount"), "native enchantment amount")
            _require(en.get("id") == "ENCHANTMENT." + _bare(enchantment, "source enchantment")
                     and source_amount == native_amount, "saved card enchantment mismatch")
    _require(len(set(ids)) == len(ids), "duplicate source card identity")
    return tuple(ids)


def validate_saved_checkpoint(
    header: object, resume: object, room: object, evidence: object, *,
    expected_build_sha256: str, expected_capture_action_ordinal: int, expected_reload_count: int,
) -> SavedCheckpointValidation:
    """Validate v6 saved assertions only; caller owns source/entry/remap proofs.

    Detailed v7 relic/potion snapshots and modified/custom runs are intentionally
    unsupported. Source omission of v6 potion telemetry is not empty inventory.
    The complete native projection (including hidden state) is retained unchanged.
    Native card/enchantment/relic props absent from v6 are preserved, not claimed
    to have been independently checked against source telemetry.
    """
    capture = validate_checkpoint_capture(evidence, expected_build_sha256=expected_build_sha256,
                                          expected_capture_action_ordinal=expected_capture_action_ordinal)
    h, r, location = _dict(header, "header"), _dict(resume, "resume"), _dict(room, "room")
    _keys(h, {"t", "s", "ms", "floor", "act", "replay_version", "run_schema_version", "seed",
              "build_id", "build_id_full", "mod_version", "character", "ascension", "starting_max_hp",
              "game_mode", "modifiers", "start_time", "platform_type", "player_count", "reloads",
              "starting_deck", "starting_relics", "rng_state", "mods"}, "source header")
    _keys(r, {"t", "s", "ms", "floor", "act", "reloads", "combat_id", "wall_clock", "run_time",
              "hp", "gold", "deck_size", "rng_state"}, "source resume")
    _keys(location, {"t", "s", "ms", "floor", "act", "kind", "coord", "id", "depth", "room_type",
                     "replay_depth_origin"}, "source room")
    _require(h.get("t") == "header" and r.get("t") == "resume" and location.get("t") == "room",
             "source record types")
    _require(_int(h.get("s"), "header sequence") < _int(r.get("s"), "resume sequence")
             < _int(location.get("s"), "room sequence"), "source sequence order")
    for row in (h, r, location):
        _require(_int(row.get("act"), "source act", 1) == capture.act
                 and _int(row.get("floor"), "source floor", 1) == capture.entry_floor,
                 "source entry location mismatch")
        if "ms" in row:
            _int(row["ms"], "source timestamp")
    for key in ("mod_version", "platform_type"):
        if key in h:
            _str(h[key], "source " + key)
    if "start_time" in h:
        _int(h["start_time"], "source start time")
    for key in ("wall_clock", "run_time"):
        if key in r:
            _int(r[key], "source " + key)
    if "replay_depth_origin" in location:
        _str(location["replay_depth_origin"], "source depth provenance")
    _require(_int(h.get("replay_version"), "recorder version") == 6, "unsupported recorder version")
    _require(_int(h.get("run_schema_version"), "source schema") == 9, "unsupported source schema")
    _require(h.get("build_id") == "v0.111.0" and h.get("build_id_full") == "v0.111.0+41cef1ea",
             "unsupported source build")
    _require(h.get("game_mode") == "standard" and _list(h.get("modifiers"), "source modifiers") == [],
             "unsupported source game mode or modifiers")
    if "mods" in h:
        _require(_list(h["mods"], "source mods") == [], "declared mods require separate support")
    _require(_int(h.get("player_count"), "player count") == 1, "multiplayer source")
    _require(location.get("kind") == "combat"
             and "ENCOUNTER." + _bare(location.get("id"), "source encounter") == capture.encounter,
             "source encounter mismatch")
    _require(location.get("coord") == f"{capture.coordinate[0]},{capture.coordinate[1]}", "source coordinate mismatch")
    if "depth" in location:
        _require(_int(location["depth"], "source depth") == 1, "nested source room")
    if "room_type" in location:
        # Unknown map nodes can resolve into combat, but the v1 capture lacks an
        # independent final RoomType field. Do not guess an explicit assertion.
        _require(location["room_type"] in ("Monster", "Elite")
                 and location["room_type"] == capture.metadata["point_type"],
                 "unsupported or mismatched source room type")
    _require(r.get("combat_id") == f"{capture.act}.{capture.entry_floor}:{location['id']}",
             "source combat identity mismatch")
    saved = capture.saved_projection
    players = _list(saved.get("players"), "saved players")
    _require(len(players) == 1, "multiplayer checkpoint")
    player = _dict(players[0], "saved player")
    _require(saved.get("game_mode") == "standard" and _list(saved.get("modifiers"), "saved modifiers") == [],
             "unsupported saved game mode or modifiers")
    _require(_str(h.get("seed"), "source seed") == _dict(saved.get("rng"), "saved RNG").get("seed"),
             "saved seed mismatch")
    _require(player.get("character_id") == "CHARACTER." + _bare(h.get("character"), "source character"),
             "saved character mismatch")
    _require(_int(h.get("ascension"), "source ascension") == _int(saved.get("ascension"), "saved ascension"),
             "saved ascension mismatch")
    maximum = _int(player.get("max_hp"), "saved max HP", 1)
    hp = _int(player.get("current_hp"), "saved HP", 1)
    _require(hp <= maximum and _int(h.get("starting_max_hp"), "source max HP", 1) == maximum
             and _int(r.get("hp"), "resume HP", 1) == hp, "saved HP mismatch")
    _require(_int(r.get("gold"), "resume gold") == _int(player.get("gold"), "saved gold"), "saved gold mismatch")
    cards = _deck(h.get("starting_deck"), player.get("deck"))
    _require(_int(r.get("deck_size"), "resume deck size") == len(cards), "resume deck size mismatch")
    relics = _list(h.get("starting_relics"), "source relics")
    native_relics = _list(player.get("relics"), "saved relics")
    _require(["RELIC." + _bare(value, "source relic") for value in relics]
             == [_dict(value, "saved relic").get("id") for value in native_relics], "saved relics mismatch")
    reloads = _int(expected_reload_count, "expected reload count", 1)
    _require(_int(saved.get("num_reloads"), "saved reloads") + 1 == reloads
             and _int(h.get("reloads"), "header reloads") == reloads
             and _int(r.get("reloads"), "resume reloads") == reloads, "saved/source reload mismatch")
    counters = _source_rng(h.get("rng_state"), saved, player)
    _require(_source_rng(r.get("rng_state"), saved, player) == counters, "source RNG snapshots differ")
    # These are opaque native state, never reconstructed from source counters.
    for owner, names in ((saved, ("odds", "shared_relic_grab_bag")),
                         (player, ("odds", "relic_grab_bag", "unlock_state"))):
        _require(all(name in owner for name in names), "missing native hidden save state")
        for name in names:
            _dict(owner[name], "native hidden save state " + name)
    return SavedCheckpointValidation(capture, _json(h), _json(r), _json(location), cards, counters, reloads)


def _decision_domain(state: object, capture: CheckpointCapture) -> tuple[str, str, str, str]:
    row = _dict(state, "decision")
    _require(row.get("type") == "decision" and row.get("decision") == "combat_play"
             and _int(row.get("round"), "entry round", 1) == 1, "unsupported restore decision")
    context = _dict(row.get("context"), "decision context")
    _require(_int(context.get("act"), "decision act", 1) == capture.act
             and _int(context.get("floor"), "decision act floor", 1) == capture.act_floor,
             "restore decision location mismatch")
    ev = _dict(row.get("replay_evidence"), "decision evidence")
    player = _str(ev.get("energy_player_ref"), "player ref")
    combat = _str(ev.get("creature_combat_ref"), "combat ref")
    pcs = _str(ev.get("energy_pcs_ref"), "PCS ref")
    _require(ev.get("energy_combat_ref") == combat, "restore combat domain mismatch")
    _require(_list(ev.get("pending_energy_sets"), "pending energy sets") == [], "pending energy restore")
    revision = _str(_dict(row.get("autospire"), "observation").get("revision"), "revision")
    return revision, player, combat, pcs


def validate_restored_checkpoint(
    validation: SavedCheckpointValidation, before: object, after: object,
) -> RestoredCheckpointValidation:
    """Check the exact one-shot receipt and fresh decision identity, not effects.

    The caller must still establish native ownership, initial history origins and
    consume every resumed opening record. This helper never sets a history cursor.
    """
    _require(type(validation) is SavedCheckpointValidation, "missing saved validation")
    cap = validation.capture
    old = _dict(_dict(before, "before").get("replay_evidence"), "before evidence")
    checked = validate_checkpoint_capture(old, expected_build_sha256=cap.build_sha256,
                                         expected_capture_action_ordinal=cap.action_ordinal)
    _require(checked == cap, "capture changed before restore")
    previous = _decision_domain(before, cap)
    current = _decision_domain(after, cap)
    _require(all(a != b for a, b in zip(previous, current)), "restore reused revision or native domain")
    new = _dict(_dict(after, "after").get("replay_evidence"), "after evidence")
    _require(_int(new.get("checkpoint_version"), "restored capability") == 1
             and _int(new.get("checkpoint_epoch"), "restored epoch", 1) == cap.epoch + 1,
             "restored capability or epoch mismatch")
    _require("checkpoint" in new and new["checkpoint"] is None, "restore did not consume checkpoint")
    _require(_int(new.get("checkpoint_save_generation"), "restored generation", 1) >= cap.save_generation,
             "restore save generation regressed")
    receipt = _dict(new.get("restored_checkpoint"), "restore receipt")
    _require(receipt.keys() == {"id", "save_sha256", "old_epoch", "epoch", "stage", "saved_projection", "native_reload_count"},
             "missing or unsupported restore receipt fields")
    _require(receipt["id"] == cap.checkpoint_id and receipt["save_sha256"] == cap.save_sha256
             and receipt["stage"] == "pre_room", "restore receipt identity mismatch")
    _require(_int(receipt["old_epoch"], "receipt old epoch", 1) == cap.epoch
             and _int(receipt["epoch"], "receipt epoch", 1) == cap.epoch + 1, "receipt epoch mismatch")
    _require(_json(receipt["saved_projection"]) == _json(cap.saved_projection), "restored saved projection changed")
    reloads = _int(receipt["native_reload_count"], "native reload count", 1)
    _require(reloads == validation.expected_reload_count, "native reload count mismatch")
    return RestoredCheckpointValidation(validation, cap.epoch + 1, *current, reloads, _json(receipt))

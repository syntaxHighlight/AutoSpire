"""Immutable raw-source plans for ordinary combat save/load.

A plan is not an EntryProof, an InterruptedCommandTail, or evidence of a native
load. The caller must validate source admission, execute every earlier load,
prove the original opening/idle consumers and saved stage, and consume the
resumed opening with fresh native references. No engine is used here.
"""

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, NoReturn, cast

from autospire.replay.evidence.opening_rng import SOURCE_RNG_STREAMS

JsonRow = dict[str, Any]
CardMapper = Callable[[list[JsonRow], list[JsonRow], JsonRow], dict[int, int]]

_SHA = re.compile(r"[0-9a-f]{64}\Z")
_ID = re.compile(r"[A-Z][A-Z0-9_]*\Z")
_META = {
    "resume_sequence",
    "discard_from_sequence",
    "exit_sequence",
    "room",
    "mode",
    "mapping_origin",
    "card_mapping",
}
_OPENING = {"combat_start", "power", "draw", "turn"}
_TAIL = {
    "turn",
    "end_turn",
    "move",
    "hit",
    "power",
    "hp",
    "max_hp",
    "block",
    "generate",
    "draw",
    "discard",
    "exhaust",
    "shuffle",
    "energy",
    "gold",
    "orb_passive",
    "orb_evoke",
    "spawn",
}
_FORBIDDEN = {
    "combat_end",
    "death",
    "room_exit",
    "event_proceed",
    "act",
    "console",
    "gap",
    "replay_pause",
    "replay_resume",
    "resume",
    "remap",
    "header",
    "end",
    "room",
}


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError("checkpoint plan: " + message)


def _integer(value: object, label: str, minimum: int = 0) -> int:
    _require(type(value) is int and value >= minimum, label + " must be an integer")
    return value  # type: ignore[return-value]


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _decode(raw: bytes) -> list[dict[str, Any]]:
    _require(type(raw) is bytes and bool(raw), "raw source bytes required")

    def pairs(items: list[tuple[str, Any]]) -> JsonRow:
        result = {}
        for key, value in items:
            _require(key not in result, "duplicate JSON field")
            result[key] = value
        return result

    def constant(value: str) -> NoReturn:
        raise ValueError("checkpoint plan: nonfinite JSON value " + value)

    try:
        rows = [
            json.loads(line, object_pairs_hook=pairs, parse_constant=constant)
            for line in raw.splitlines()
            if line.strip()
        ]
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("checkpoint plan: invalid source JSON") from exc
    _require(bool(rows) and all(type(row) is dict for row in rows), "source rows required")
    for index, row in enumerate(rows):
        # First-domain sources are complete, dense recorder arrays. Retain the
        # actual index separately; never locate or authorize a row by s alone.
        _require(
            _integer(row.get("s"), "source sequence") == index,
            "missing, duplicate or reordered source sequence",
        )
        _require(type(row.get("t")) is str and bool(row["t"]), "source record type")
    return cast(list[JsonRow], rows)


@dataclass(frozen=True, slots=True)
class SourceRange:
    """Half-open positions in the original recorder array, never canonical rows."""

    start: int
    stop: int


@dataclass(frozen=True, slots=True)
class ReloadLineage:
    """Required source load operation; does not attest that it was executed."""

    original_room_index: int
    original_combat_start_index: int
    original_first_input_index: int
    entry_deck_index: int
    exit_index: int
    saved_header_index: int
    resume_index: int
    remap_index: int
    saved_deck_index: int
    resumed_room_index: int
    resumed_combat_start_index: int
    resumed_first_input_index: int
    last_input_index: int
    interrupted_end_turn_index: int | None
    original_opening: SourceRange
    abandoned_branch: SourceRange
    saved_boundary: SourceRange
    resumed_opening: SourceRange
    interrupted_tail: SourceRange | None
    previous_reload_count: int
    expected_reload_count: int
    card_mapping: tuple[tuple[int, int], ...]
    validated_metadata_json: str

    @property
    def metadata(self) -> dict[str, Any]:
        value = json.loads(self.validated_metadata_json)
        value["card_mapping"] = {int(k): v for k, v in value["card_mapping"].items()}
        return value  # type: ignore[no-any-return]


@dataclass(frozen=True, slots=True)
class CombatRestartPlan:
    """Source structure only; native admission/entry/callback proofs are separate."""

    source_sha256: str
    source_rows_json: tuple[str, ...]
    restart: ReloadLineage
    earlier_reloads: tuple[ReloadLineage, ...]
    original_prefix: SourceRange

    def row(self, index: int) -> dict[str, Any]:
        _integer(index, "row index")
        _require(index < len(self.source_rows_json), "row index outside source")
        return json.loads(self.source_rows_json[index])  # type: ignore[no-any-return]

    def rows(self, span: SourceRange) -> list[dict[str, Any]]:
        _require(
            type(span) is SourceRange
            and type(span.start) is int
            and type(span.stop) is int
            and 0 <= span.start <= span.stop <= len(self.source_rows_json),
            "invalid source range",
        )
        return [self.row(i) for i in range(span.start, span.stop)]

    def require_source(self, raw: bytes) -> None:
        _require(
            type(raw) is bytes and hashlib.sha256(raw).hexdigest() == self.source_sha256,
            "source digest changed",
        )
        _require(
            tuple(_json(row) for row in _decode(raw)) == self.source_rows_json,
            "frozen source rows changed",
        )

    @property
    def original_room(self) -> dict[str, Any]:
        return self.row(self.restart.original_room_index)

    @property
    def saved_header(self) -> dict[str, Any]:
        return self.row(self.restart.saved_header_index)

    @property
    def resume(self) -> dict[str, Any]:
        return self.row(self.restart.resume_index)

    @property
    def remap(self) -> dict[str, Any]:
        return self.row(self.restart.remap_index)

    @property
    def saved_deck(self) -> dict[str, Any]:
        return self.row(self.restart.saved_deck_index)

    @property
    def resumed_room(self) -> dict[str, Any]:
        return self.row(self.restart.resumed_room_index)


def _header(row: dict[str, Any]) -> None:
    _require(
        row.get("t") == "header"
        and type(row.get("replay_version")) is int
        and row["replay_version"] == 6
        and type(row.get("run_schema_version")) is int
        and row["run_schema_version"] == 9,
        "unsupported source header/schema",
    )
    _require(
        row.get("build_id") == "v0.111.0" and row.get("build_id_full") == "v0.111.0+41cef1ea",
        "unsupported source build",
    )
    _require(
        row.get("game_mode") == "standard"
        and row.get("modifiers") == []
        and type(row.get("player_count")) is int
        and row["player_count"] == 1
        and ("mods" not in row or row["mods"] == []),
        "unsupported source environment",
    )
    _require(
        type(row.get("seed")) is str
        and bool(row["seed"])
        and row.get("character") in {"IRONCLAD", "SILENT", "DEFECT", "NECROBINDER", "REGENT"},
        "unsupported source run identity",
    )
    _integer(row.get("ascension"), "ascension")
    _integer(row.get("reloads"), "header reload count")


def _rng(row: dict[str, Any]) -> dict[str, int]:
    rng = row.get("rng_state")
    _require(
        type(rng) is dict and rng.keys() == set(SOURCE_RNG_STREAMS),
        "missing or unsupported RNG streams",
    )
    _require(
        all(type(n) is int and 0 <= n <= 2**31 - 1 for n in cast(dict[str, Any], rng).values()),
        "invalid RNG counter",
    )
    return cast(dict[str, int], rng)


def _deck(row: object) -> list[dict[str, Any]]:
    _require(type(row) is list and bool(row), "missing source deck")
    ids = []
    for card in cast(list[JsonRow], row):
        _require(type(card) is dict, "invalid source card")
        ids.append(_integer(card.get("c"), "card CID", 1))
        _require(
            type(card.get("id")) is str and _ID.fullmatch(card["id"]) is not None,
            "invalid source card kind",
        )
        _integer(card.get("up", 0), "card upgrade")
    _require(len(set(ids)) == len(ids), "duplicate source card CID")
    return row  # type: ignore[return-value]


def _manual(row: dict[str, Any]) -> bool:
    return (
        (
            row["t"] == "play"
            and row.get("auto") is False
            and type(row.get("play_index")) is int
            and row["play_index"] == 0
        )
        or row["t"] == "potion_start"
        or (row["t"] == "end_turn" and row.get("side") == "player")
    )


def _room(row: dict[str, Any], location: tuple[int, int]) -> None:
    _require(
        row.get("t") == "room"
        and row.get("kind") == "combat"
        and type(row.get("id")) is str
        and _ID.fullmatch(row["id"]) is not None,
        "ordinary combat room required",
    )
    _require(
        all(
            type(row.get(k)) is int and row[k] == value
            for k, value in zip(("act", "floor"), location)
        ),
        "room location changed",
    )
    coord = row.get("coord")
    _require(
        type(coord) is str
        and re.fullmatch(r"(?:0|[1-9][0-9]*),(?:0|[1-9][0-9]*)", coord) is not None,
        "invalid room coordinate",
    )
    _require(all(int(n) <= 255 for n in cast(str, coord).split(",")), "room coordinate overflow")
    if "depth" in row:
        _require(type(row["depth"]) is int and row["depth"] == 1, "nested source room")


def _map_room(rows: list[JsonRow], room_index: int, location: tuple[int, int]) -> None:
    """Raw direct-map geometry only; actual native selection/depth is unproved."""
    map_index = next(
        (
            i
            for i in range(room_index - 1, -1, -1)
            if rows[i]["t"] == "map"
            and type(rows[i].get("act")) is int
            and rows[i]["act"] == location[0]
        ),
        None,
    )
    _require(map_index is not None, "room map not recorded")
    map_index = _integer(map_index, "source map index")
    nodes = rows[map_index].get("nodes")
    _require(type(nodes) is list, "invalid source map nodes")
    room = rows[room_index]
    matches = [
        node
        for node in cast(list[JsonRow], nodes)
        if type(node) is dict and node.get("coord") == room["coord"]
    ]
    _require(
        len(matches) == 1 and matches[0].get("kind") in {"monster", "elite", "unknown"},
        "unsupported or missing ordinary combat map point",
    )
    if "depth" not in room:
        _require(matches[0]["kind"] in {"monster", "elite"}, "unproved omitted room depth")
    act_floor = int(room["coord"].split(",")[1]) + 1
    _require(
        location[1] >= act_floor and (location[0] != 1 or location[1] == act_floor),
        "source coordinate/floor mismatch",
    )


def _opening(
    rows: list[JsonRow], room_index: int, stop: int, location: tuple[int, int], deck: list[JsonRow]
) -> tuple[int, int]:
    first = next(
        (
            i
            for i in range(room_index + 1, stop)
            if rows[i]["t"]
            in {"play", "pick", "potion_start", "potion_used", "end_turn", "outcome"}
        ),
        None,
    )
    _require(
        first is not None and _manual(rows[first]), "missing or unsupported first combat input"
    )
    first = _integer(first, "first input index")
    opening = rows[room_index + 1 : first]
    _require(all(row["t"] in _OPENING for row in opening), "unsupported opening boundary")
    _require(
        all(
            type(row.get(k)) is int and row[k] == value
            for row in opening
            for k, value in zip(("act", "floor"), location)
        ),
        "opening location changed",
    )
    starts = [i for i in range(room_index + 1, first) if rows[i]["t"] == "combat_start"]
    _require(len(starts) == 1, "missing or duplicate combat start")
    start = rows[starts[0]]
    combat = f"{location[0]}.{location[1]}:{rows[room_index]['id']}"
    _require(
        start.get("combat_id") == combat and start.get("encounter") == rows[room_index]["id"],
        "opening combat identity changed",
    )
    attempt = _integer(start.get("attempt_id"), "combat attempt")
    _rng(start)
    enemies = start.get("enemies")
    _require(type(enemies) is list and bool(enemies), "missing opening enemies")
    enemies = cast(list[JsonRow], enemies)
    ids = [_integer(e.get("cid"), "enemy CID", 1) for e in enemies if type(e) is dict]
    for enemy in enemies:
        _require(
            type(enemy) is dict
            and type(enemy.get("id")) is str
            and _ID.fullmatch(enemy["id"]) is not None,
            "invalid opening enemy",
        )
        _require(
            _integer(enemy.get("hp"), "opening enemy HP", 1)
            <= _integer(enemy.get("max_hp"), "opening enemy max HP", 1),
            "invalid opening enemy HP",
        )
    _require(len(ids) == len(enemies) == len(set(ids)), "invalid or duplicate opening enemy CID")
    turns = [row for row in opening if row["t"] == "turn"]
    _require(
        len(turns) == 1
        and type(turns[0].get("n")) is int
        and turns[0]["n"] == 1
        and turns[0].get("side") == "player"
        and turns[0].get("combat_id") == combat
        and type(turns[0].get("attempt_id")) is int
        and turns[0]["attempt_id"] == attempt
        and rows[first - 1] is turns[0],
        "opening first-player-turn changed",
    )
    draws = [row for row in opening if row["t"] == "draw"]
    cids = [_integer(row.get("c"), "draw CID", 1) for row in draws]
    _require(bool(draws) and len(cids) == len(set(cids)), "missing or duplicate opening draw CID")
    by_cid = {card["c"]: card for card in deck}
    for draw in draws:
        if "deck_c" in draw:
            card = by_cid.get(_integer(draw["deck_c"], "draw deck CID", 1))
            _require(
                card is not None and card["id"] == draw.get("id"),
                "opening draw deck mapping changed",
            )
    _require(
        all(
            type(rows[first].get(k)) is int and rows[first][k] == value
            for k, value in zip(("act", "floor"), location)
        ),
        "first input location changed",
    )
    return starts[0], first


def _lineage(
    rows: list[JsonRow], resume_index: int, metadata: JsonRow, mapper: CardMapper
) -> ReloadLineage:
    _integer(resume_index, "resume index", 2)
    _require(resume_index + 4 < len(rows), "incomplete saved boundary")
    _require(type(metadata) is dict and metadata.keys() == _META, "unsupported restart metadata")
    exit_index, header_index, remap_index, deck_index = (
        resume_index - 2,
        resume_index - 1,
        resume_index + 1,
        resume_index + 2,
    )
    exit, header, resume, remap, deck_row = (
        rows[i] for i in (exit_index, header_index, resume_index, remap_index, deck_index)
    )
    _require(
        [row["t"] for row in (exit, header, resume, remap, deck_row)]
        == ["end", "header", "resume", "remap", "deck"],
        "saved boundary not contiguous",
    )
    _require(
        exit.get("terminal_reason") == "left_run"
        and exit.get("is_game_over") is False
        and _integer(exit.get("hp"), "exit HP", 1)
        <= _integer(exit.get("max_hp"), "exit max HP", 1),
        "not an explicit living left_run",
    )
    _header(header)
    identity = (
        "seed",
        "character",
        "ascension",
        "build_id",
        "build_id_full",
        "player_count",
        "game_mode",
        "modifiers",
        "start_time",
        "platform_type",
        "mods",
    )
    _require(
        all(_json(header.get(k)) == _json(rows[0].get(k)) for k in identity),
        "run identity/environment changed",
    )
    location = (
        _integer(resume.get("act"), "resume act", 1),
        _integer(resume.get("floor"), "resume floor", 1),
    )
    _require(location[0] <= 3, "unsupported act")
    _require(
        all(
            type(row.get(k)) is int and row[k] == value
            for row in (header, remap, deck_row)
            for k, value in zip(("act", "floor"), location)
        ),
        "saved boundary location changed",
    )
    if "floors" in exit:
        _require(
            type(exit["floors"]) is int and exit["floors"] == location[1], "exit floor changed"
        )
    _require(
        remap.get("exact") is True and not remap.get("in_process"), "exact saved remap required"
    )
    old_room = next((i for i in range(exit_index - 1, -1, -1) if rows[i]["t"] == "room"), None)
    _require(old_room is not None, "original room not recorded")
    old_room = _integer(old_room, "original room index")
    new_room = deck_index + 1
    _room(rows[old_room], location)
    _room(rows[new_room], location)
    _map_room(rows, old_room, location)
    _map_room(rows, new_room, location)
    _require(
        all(
            _json(rows[old_room].get(k)) == _json(rows[new_room].get(k))
            for k in ("kind", "id", "coord", "room_type", "depth")
        ),
        "room identity changed",
    )
    # A legacy omitted depth must have been independently normalized by the
    # caller's restart planner/native entry proof; this plan never inserts it.
    _require(
        metadata["mode"] == "restart_room"
        and metadata["mapping_origin"] == "recorded"
        and metadata["room"] == rows[old_room]["id"],
        "unsupported restart metadata mode",
    )
    for key, index in (
        ("resume_sequence", resume_index),
        ("exit_sequence", exit_index),
        ("discard_from_sequence", old_room),
    ):
        _require(
            type(metadata[key]) is int and metadata[key] == rows[index]["s"],
            "restart metadata raw association changed",
        )
    entry_deck = next((i for i in range(old_room - 1, -1, -1) if rows[i]["t"] == "deck"), None)
    _require(entry_deck is not None, "entry deck snapshot missing")
    entry_deck = _integer(entry_deck, "entry deck index")
    prior_cards, saved_cards = (
        _deck(rows[entry_deck].get("cards")),
        _deck(header.get("starting_deck")),
    )
    _require(
        _json(saved_cards) == _json(_deck(deck_row.get("cards"))), "saved header/deck rows disagree"
    )
    pairs = remap.get("cards")
    _require(
        type(pairs) is list and all(type(p) is dict and p.keys() == {"from", "to"} for p in pairs),
        "invalid exact remap pairs",
    )
    pair_values = [
        (_integer(p["from"], "remap from CID", 1), _integer(p["to"], "remap to CID", 1))
        for p in cast(list[JsonRow], pairs)
    ]
    _require(
        len(pair_values) == len({a for a, _ in pair_values}) == len({b for _, b in pair_values}),
        "duplicate remap CID",
    )
    recorded = dict(pair_values)
    supplied = metadata["card_mapping"]
    _require(
        type(supplied) is dict
        and all(type(k) is type(v) is int and k > 0 and v > 0 for k, v in supplied.items()),
        "invalid metadata CID mapping",
    )
    # Reuse the existing ordered-deck/remap contract, not a second interpreter.
    mapped = mapper(prior_cards, saved_cards, remap)
    _require(
        type(mapped) is dict
        and all(type(k) is type(v) is int and k > 0 and v > 0 for k, v in mapped.items())
        and mapped == recorded == supplied,
        "raw/validated card mapping disagrees",
    )
    _require(
        set(mapped) == {c["c"] for c in prior_cards}
        and set(mapped.values()) == {c["c"] for c in saved_cards},
        "mapping does not cover both decks",
    )
    _require(
        _integer(resume.get("deck_size"), "saved deck size", 1) == len(saved_cards),
        "saved deck size changed",
    )
    old_start, old_first = _opening(rows, old_room, exit_index, location, prior_cards)
    new_start, new_first = _opening(rows, new_room, len(rows), location, saved_cards)
    _require(
        resume.get("combat_id") == rows[old_start]["combat_id"] == rows[new_start]["combat_id"],
        "saved combat identity changed",
    )
    _require(_rng(rows[old_start]) == _rng(rows[new_start]), "opening source RNG changed")
    _require(
        [{k: v for k, v in e.items() if k != "cid"} for e in rows[old_start]["enemies"]]
        == [{k: v for k, v in e.items() if k != "cid"} for e in rows[new_start]["enemies"]],
        "opening source enemies changed",
    )
    _require(_rng(header) == _rng(resume), "saved header/resume RNG changed")
    previous_header = next(i for i in range(old_room - 1, -1, -1) if rows[i]["t"] == "header")
    previous = _integer(rows[previous_header].get("reloads"), "previous reload count")
    _require(
        _integer(resume.get("hp"), "saved source HP", 1)
        <= _integer(header.get("starting_max_hp"), "saved source max HP", 1),
        "invalid saved source HP",
    )
    _integer(resume.get("gold"), "saved source gold")
    reloads = _integer(resume.get("reloads"), "resume reload count", 1)
    _require(
        _integer(header.get("reloads"), "saved header reload count") == reloads == previous + 1
        and rows[old_start]["attempt_id"] == previous
        and rows[new_start]["attempt_id"] == reloads,
        "reload/attempt lineage changed",
    )
    branch = rows[old_first:exit_index]
    _require(
        not any(row["t"] in _FORBIDDEN for row in branch),
        "abandoned branch crossed unsupported boundary",
    )
    _require(
        all(
            type(row.get(k)) is int and row[k] == value
            for row in branch
            for k, value in zip(("act", "floor"), location)
        ),
        "abandoned branch location changed",
    )
    last_input = max(i for i in range(old_first, exit_index) if _manual(rows[i]))
    interrupted = last_input if rows[last_input]["t"] == "end_turn" else None
    if interrupted is not None:
        turn = rows[interrupted]
        number = _integer(turn.get("n"), "last end-turn round", 1)
        tail = rows[interrupted + 1 : exit_index]
        _require(
            bool(tail)
            and tail[0]["t"] == "turn"
            and tail[0].get("side") == "enemy"
            and type(tail[0].get("n")) is int
            and tail[0]["n"] == number,
            "interruption is not a recorded enemy-turn prefix",
        )
        _require(all(row["t"] in _TAIL for row in tail), "unsupported interruption callback/input")
        for row in tail:
            if row["t"] in {"turn", "end_turn"}:
                _require(
                    row.get("side") == "enemy" and type(row.get("n")) is int and row["n"] == number,
                    "interruption crossed player turn or round",
                )
            if "combat_id" in row:
                _require(
                    row["combat_id"] == rows[old_start]["combat_id"],
                    "interruption combat domain changed",
                )
            if "attempt_id" in row:
                _require(
                    type(row["attempt_id"]) is int
                    and row["attempt_id"] == rows[old_start]["attempt_id"],
                    "interruption attempt changed",
                )
    return ReloadLineage(
        old_room,
        old_start,
        old_first,
        entry_deck,
        exit_index,
        header_index,
        resume_index,
        remap_index,
        deck_index,
        new_room,
        new_start,
        new_first,
        last_input,
        interrupted,
        SourceRange(old_room, old_first),
        SourceRange(old_first, exit_index),
        SourceRange(exit_index, new_room),
        SourceRange(new_room, new_first),
        SourceRange(interrupted + 1, exit_index) if interrupted is not None else None,
        previous,
        reloads,
        tuple(mapped.items()),
        _json(metadata),
    )


def build_combat_restart_plan(
    source_raw: bytes,
    *,
    expected_source_sha256: str,
    resume_index: int,
    restart_metadata: dict[str, Any],
    earlier_restart_metadata: Sequence[dict[str, Any]] = (),
    checkpoint_card_mapper: CardMapper,
) -> CombatRestartPlan:
    """Bind caller-validated replay_restarts metadata to exact raw source rows.

    Pass the existing checkpoint_card_mapping function as checkpoint_card_mapper.
    Metadata provenance/admission remains the trusted caller's obligation; its
    actual raw associations, exact ordered mapping and structural lineage are
    independently checked here. Earlier loads are required operations, not proofs
    of execution. Opening/callback values must later pass ordinary native consumers.
    """
    _require(
        type(expected_source_sha256) is str and _SHA.fullmatch(expected_source_sha256) is not None,
        "expected source SHA required",
    )
    _require(
        type(source_raw) is bytes
        and hashlib.sha256(source_raw).hexdigest() == expected_source_sha256,
        "source SHA mismatch",
    )
    rows = _decode(source_raw)
    _header(rows[0])
    _require(
        type(rows[0].get("floor")) is int
        and rows[0]["floor"] == 0
        and type(rows[0].get("act")) is int
        and rows[0]["act"] == 1
        and rows[0]["reloads"] == 0,
        "complete initial run header required",
    )
    _integer(resume_index, "resume index", 2)
    _require(resume_index < len(rows), "resume index outside source")
    _require(callable(checkpoint_card_mapper), "ordered checkpoint card mapper required")
    _require(
        not any(
            row["t"] in {"gap", "console"} or (row["t"] == "remap" and row.get("in_process"))
            for row in rows[:resume_index]
        ),
        "unsupported earlier source boundary",
    )
    prior_indices = [i for i, row in enumerate(rows[:resume_index]) if row["t"] == "resume"]
    expected_headers = {0, resume_index - 1, *(i - 1 for i in prior_indices)}
    expected_exits = {resume_index - 2, *(i - 2 for i in prior_indices)}
    expected_remaps = {i + 1 for i in prior_indices}
    _require(
        all(
            (row["t"] != "header" or i in expected_headers)
            and (row["t"] != "end" or i in expected_exits)
            and (row["t"] != "remap" or i in expected_remaps)
            and row["t"] not in {"replay_pause", "replay_resume"}
            for i, row in enumerate(rows[:resume_index])
        ),
        "unsupported earlier control boundary",
    )
    _require(
        type(earlier_restart_metadata) in (list, tuple)
        and len(earlier_restart_metadata) == len(prior_indices),
        "earlier reload lineage missing or duplicated",
    )
    earlier = tuple(
        _lineage(rows, i, metadata, checkpoint_card_mapper)
        for i, metadata in zip(prior_indices, earlier_restart_metadata)
    )
    current = _lineage(rows, resume_index, restart_metadata, checkpoint_card_mapper)
    _require(
        current.interrupted_end_turn_index is not None,
        "target has no actual end-turn interruption candidate",
    )
    for ordinal, lineage in enumerate((*earlier, current), 1):
        _require(
            lineage.expected_reload_count == ordinal
            and lineage.previous_reload_count == ordinal - 1,
            "earlier native reload operations cannot be omitted",
        )
        if ordinal > 1:
            prior = earlier[ordinal - 2]
            _require(
                prior.resumed_first_input_index < lineage.original_room_index,
                "overlapping reload lineage",
            )
    return CombatRestartPlan(
        expected_source_sha256,
        tuple(_json(row) for row in rows),
        current,
        earlier,
        SourceRange(0, current.original_first_input_index),
    )

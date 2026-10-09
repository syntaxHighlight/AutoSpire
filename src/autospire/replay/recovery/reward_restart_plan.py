"""Immutable source lineage for a completed-combat reward save/load.

This proves recorder structure, never an owned native save, load, EntryProof or
RNG equivalence. Earlier callbacks and the complete abandoned reward branch
remain caller obligations. No game input or source resource injection occurs.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from typing import Any, NoReturn, cast

from autospire.replay.evidence.source_rng import SOURCE_RNG_STREAMS
from autospire.replay.validation.admission import admit_replay

_SHA = re.compile(r"[0-9a-f]{64}\Z")
_ID = re.compile(r"[A-Z][A-Z0-9_]*\Z")
_REWARD_ROWS = frozenset(
    {
        "decision",
        "gold",
        "resolve",
        "relic",
        "potion_got",
        "acquire",
        "deck",
        "pick",
        "remove",
        "upgrade",
        "enchant",
        "power",
        "power_lost",
        "hp",
        "max_hp",
        "block",
        "relic_counter",
        "potion_dropped",
    }
)
_CLEANUP_ROWS = frozenset(
    {"power", "power_lost", "hp", "max_hp", "block", "enchant", "upgrade", "deck", "relic_counter"}
)


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError("reward restart plan: " + message)


def _integer(value: Any, label: str, minimum: int = 0) -> int:
    _require(type(value) is int and value >= minimum, label + " must be an integer")
    return int(value)


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _decode(raw: bytes) -> list[dict[str, Any]]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        row: dict[str, Any] = {}
        for key, value in items:
            _require(key not in row, "duplicate JSON field")
            row[key] = value
        return row

    def constant(value: str) -> NoReturn:
        raise ValueError("reward restart plan: nonfinite JSON " + value)

    _require(type(raw) is bytes and bool(raw), "raw bytes required")
    try:
        rows = [
            json.loads(line, object_pairs_hook=pairs, parse_constant=constant)
            for line in raw.splitlines()
            if line.strip()
        ]
    except (ValueError, UnicodeError) as exc:
        raise ValueError("reward restart plan: invalid source JSON: " + str(exc)) from exc
    _require(bool(rows), "source rows required")
    for index, row in enumerate(rows):
        _require(
            type(row) is dict and _integer(row.get("s"), "sequence") == index,
            "missing, duplicate or reordered sequence",
        )
        _require(type(row.get("t")) is str and bool(row["t"]), "invalid record type")
    return rows


@lru_cache(maxsize=2)
def _source_rows(raw: bytes) -> tuple[str, ...]:
    """Retain only immutable, strictly decoded source rows for recent recordings."""
    return tuple(_json(row) for row in _decode(raw))


@dataclass(frozen=True, slots=True)
class RewardSourceRange:
    """Half-open array positions; raw recorder sequence is retained separately."""

    start: int
    stop: int


@dataclass(frozen=True, slots=True)
class RewardRestartPlan:
    source_sha256: str
    source_rows_json: tuple[str, ...]
    original_room_index: int
    combat_start_index: int
    combat_end_index: int
    entry_deck_index: int
    old_offer_index: int
    exit_index: int
    saved_header_index: int
    resume_index: int
    remap_index: int
    saved_deck_index: int
    new_offer_index: int
    earlier_resume_indices: tuple[int, ...]
    # Ordered saved-deck correspondence; a partial recorder remap does not
    # certify physical identity across the abandoned and restored epochs.
    card_mapping: tuple[tuple[int, int], ...]
    environment: str
    eligibility_version: int
    potions_json: str | None
    listed_build: str | None = None

    def row(self, index: int) -> dict[str, Any]:
        _integer(index, "row index")
        _require(index < len(self.source_rows_json), "row index outside source")
        value: dict[str, Any] = json.loads(self.source_rows_json[index])
        return value

    def rows(self, span: RewardSourceRange) -> list[dict[str, Any]]:
        _require(
            type(span) is RewardSourceRange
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
            _source_rows(raw) == self.source_rows_json,
            "source rows changed",
        )

    @property
    def original_prefix(self) -> RewardSourceRange:
        return RewardSourceRange(0, self.old_offer_index)

    @property
    def completed_combat_end(self) -> dict[str, Any]:
        return self.row(self.combat_end_index)

    @property
    def original_room(self) -> dict[str, Any]:
        return self.row(self.original_room_index)

    @property
    def saved_header(self) -> dict[str, Any]:
        return self.row(self.saved_header_index)

    @property
    def resume(self) -> dict[str, Any]:
        return self.row(self.resume_index)

    @property
    def saved_deck(self) -> dict[str, Any]:
        return self.row(self.saved_deck_index)

    @property
    def old_offer(self) -> dict[str, Any]:
        return self.row(self.old_offer_index)

    @property
    def new_offer(self) -> dict[str, Any]:
        return self.row(self.new_offer_index)

    @property
    def abandoned_rewards(self) -> RewardSourceRange:
        # Includes the original offer and every actual input/effect until exit;
        # none is transplanted into the saved stage or silently discarded.
        return RewardSourceRange(self.old_offer_index, self.exit_index)

    @property
    def completed_callbacks(self) -> RewardSourceRange:
        return RewardSourceRange(self.combat_end_index + 1, self.old_offer_index)

    @property
    def restored_callbacks(self) -> RewardSourceRange:
        return RewardSourceRange(self.saved_deck_index + 1, self.new_offer_index)

    @property
    def saved_boundary(self) -> RewardSourceRange:
        return RewardSourceRange(self.saved_header_index, self.saved_deck_index + 1)

    @property
    def potions(self) -> list[dict[str, Any]] | None:
        return None if self.potions_json is None else json.loads(self.potions_json)


def _location(row: dict[str, Any], location: tuple[int, int]) -> None:
    _require(
        all(type(row.get(k)) is int and row[k] == v for k, v in zip(("act", "floor"), location)),
        "source location changed",
    )


def _deck(value: Any) -> list[dict[str, Any]]:
    _require(type(value) is list and bool(value), "missing deck")
    ids = []
    for card in value:
        _require(type(card) is dict, "invalid card")
        ids.append(_integer(card.get("c"), "card CID", 1))
        _require(
            type(card.get("id")) is str and _ID.fullmatch(card["id"]) is not None,
            "invalid card kind",
        )
        _integer(card.get("up"), "card upgrade")
        _require(("enchantment" in card) == ("amount" in card), "incomplete enchantment")
        if "enchantment" in card:
            _require(
                type(card["enchantment"]) is str
                and _ID.fullmatch(card["enchantment"]) is not None
                and type(card["amount"]) in (int, float)
                and Decimal(str(card["amount"])).is_finite()
                and card["amount"] >= 0,
                "invalid enchantment",
            )
    _require(len(ids) == len(set(ids)), "duplicate card CID")
    result: list[dict[str, Any]] = value
    return result


def _offer(row: dict[str, Any]) -> str:
    _require(
        row.get("t") == "decision"
        and row.get("decision_type") == "card_reward"
        and row.get("source") == "reward",
        "missing reward offer",
    )
    _integer(row.get("decision_id"), "decision ID", 1)
    _require(
        type(row.get("offer_generation")) is int and row["offer_generation"] == 0,
        "unsupported regenerated offer generation",
    )
    options = row.get("options")
    _require(type(options) is list and bool(options), "missing offer options")
    options = cast(list[dict[str, Any]], options)
    cids = []
    for i, option in enumerate(options):
        _require(
            type(option) is dict
            and type(option.get("option_index")) is int
            and option["option_index"] == i
            and option.get("option_kind") == "card",
            "invalid offer order/kind",
        )
        cids.append(_integer(option.get("instance_id"), "offer CID", 1))
        _require(
            type(option.get("option_id")) is str and _ID.fullmatch(option["option_id"]) is not None,
            "invalid offer card kind",
        )
        _integer(option.get("up"), "offer upgrade")
        _require(
            type(option.get("presented")) is bool and type(option.get("selectable")) is bool,
            "untyped offer availability",
        )
    _require(len(cids) == len(set(cids)), "duplicate offer instance")
    _require(
        type(row.get("n_presented")) is int
        and row["n_presented"] == sum(o["presented"] for o in options)
        and type(row.get("n_selectable")) is int
        and row["n_selectable"] == sum(o["selectable"] for o in options)
        and type(row.get("decline_available")) is bool
        and type(row.get("can_reroll")) is bool,
        "offer counts/availability mismatch",
    )
    body = {k: v for k, v in row.items() if k not in {"s", "ms", "decision_id", "options"}}
    body["options"] = [{k: v for k, v in o.items() if k != "instance_id"} for o in options]
    return _json(body)


def plan_reward_restart(
    raw_source: bytes,
    *,
    source_sha256: str,
    resume_sequence: int,
    listed_build: object = None,
    allow_unknown_environment: bool = False,
) -> RewardRestartPlan:
    """Bind one exact same-room reward reload in an immutable full raw source."""
    _require(
        type(source_sha256) is str
        and _SHA.fullmatch(source_sha256) is not None
        and type(raw_source) is bytes
        and hashlib.sha256(raw_source).hexdigest() == source_sha256,
        "source digest mismatch",
    )
    # Cache immutable plans only. Unsupported argument types still pass through
    # the normal validators rather than failing while hashing a cache key.
    planner = (
        _cached_plan_reward_restart
        if type(resume_sequence) is int and type(listed_build) in (str, type(None))
        and type(allow_unknown_environment) is bool
        else _plan_reward_restart
    )
    return planner(raw_source, source_sha256, resume_sequence, listed_build,
                   allow_unknown_environment)


def _plan_reward_restart(
    raw_source: bytes, source_sha256: str, resume_sequence: int,
    listed_build: object, allow_unknown_environment: bool,
) -> RewardRestartPlan:
    source_rows = _source_rows(raw_source)
    rows = [json.loads(row) for row in source_rows]
    admission = admit_replay(
        rows, listed_build, allow_unknown_environment=allow_unknown_environment
    )
    _require(admission.reason is None, "source admission: " + str(admission.reason))
    for header in (r for r in rows if r["t"] == "header"):
        _require(
            type(header.get("run_schema_version")) is int and header["run_schema_version"] == 9,
            "unsupported run schema",
        )
        _require(
            header["replay_version"] != 7 or type(header.get("mods")) is list,
            "v7 missing mod metadata",
        )
        _require(header.get("game_mode") == "standard", "unsupported reward environment")
    ri = _integer(resume_sequence, "resume sequence", 2)
    _require(
        ri + 3 < len(rows)
        and rows[ri]["t"] == "resume"
        and rows[ri - 1]["t"] == "header"
        and rows[ri - 2]["t"] == "end",
        "missing left-run/header/resume boundary",
    )
    exit_index, hi = ri - 2, ri - 1
    old_end, header, resume = rows[exit_index], rows[hi], rows[ri]
    _require(
        old_end.get("terminal_reason") == "left_run"
        and old_end.get("is_game_over") is False
        and old_end.get("capture_status") == "complete",
        "abandoned exit not nonterminal left_run",
    )
    prior_hi = max(i for i in range(hi) if rows[i]["t"] == "header")
    prior = rows[prior_hi]
    identity = ("seed", "character", "ascension", "game_mode", "modifiers", "player_count")
    _require(
        all(
            _json(h.get(k)) == _json(rows[0].get(k))
            for h in rows
            if h["t"] == "header"
            for k in identity
        ),
        "run identity changed",
    )
    _require(type(header.get("seed")) is str and bool(header["seed"]), "missing run seed")
    _integer(header.get("ascension"), "ascension")
    reloads = _integer(header.get("reloads"), "reload count", 1)
    _require(
        reloads == _integer(prior.get("reloads"), "previous reload count") + 1
        and type(resume.get("reloads")) is int
        and resume["reloads"] == reloads,
        "reload count changed",
    )
    location = (_integer(resume.get("act"), "act", 1), _integer(resume.get("floor"), "floor", 1))
    _location(header, location)
    _require(
        type(old_end.get("floors")) is int and old_end["floors"] == location[1],
        "exit floor changed",
    )
    ce = next(
        (i for i in range(exit_index - 1, prior_hi, -1) if rows[i]["t"] == "combat_end"), None
    )
    _require(ce is not None, "missing completed combat")
    assert ce is not None
    end = rows[ce]
    _location(end, location)
    _require(
        end.get("result") == "victory"
        and type(end.get("combat_id")) is str
        and end["combat_id"] == resume.get("combat_id"),
        "combat not completed victory in saved domain",
    )
    room_i = next((i for i in range(ce - 1, prior_hi, -1) if rows[i]["t"] == "room"), None)
    _require(room_i is not None, "missing original combat room")
    assert room_i is not None
    room = rows[room_i]
    _location(room, location)
    _require(
        room.get("kind") == "combat"
        and type(room.get("id")) is str
        and _ID.fullmatch(room["id"]) is not None
        and not room["id"].endswith("_BOSS")
        and type(room.get("coord")) is str
        and re.fullmatch(r"(?:0|[1-9][0-9]*),(?:0|[1-9][0-9]*)", room["coord"]) is not None
        and all(int(n) <= 255 for n in room["coord"].split(",")),
        "unsupported original combat room",
    )
    _require(
        "depth" not in room or type(room["depth"]) is int and room["depth"] == 1,
        "nested original room",
    )
    _require(
        end["combat_id"] == f"{location[0]}.{location[1]}:{room['id']}",
        "combat identity differs from room",
    )
    map_i = next(
        (
            i
            for i in range(room_i - 1, -1, -1)
            if rows[i]["t"] == "map"
            and type(rows[i].get("act")) is int
            and rows[i]["act"] == location[0]
        ),
        None,
    )
    _require(map_i is not None, "missing source map")
    assert map_i is not None
    nodes = rows[map_i].get("nodes")
    _require(type(nodes) is list, "invalid source map")
    nodes = cast(list[dict[str, Any]], nodes)
    points = [n for n in nodes if type(n) is dict and n.get("coord") == room["coord"]]
    _require(
        len(points) == 1 and points[0].get("kind") in {"monster", "elite", "unknown"},
        "unproved combat map point",
    )
    _require(
        "depth" in room or points[0]["kind"] in {"monster", "elite"}, "unproved omitted room depth"
    )
    _require(
        not any(
            r["t"]
            in {
                "room",
                "room_exit",
                "combat_start",
                "act",
                "gap",
                "replay_pause",
                "header",
                "resume",
            }
            for r in rows[ce + 1 : exit_index]
        ),
        "reward save returned to earlier room",
    )
    starts = [i for i in range(room_i + 1, ce) if rows[i]["t"] == "combat_start"]
    _require(len(starts) == 1, "ambiguous original combat start")
    start_i = starts[0]
    _location(rows[start_i], location)
    _require(rows[start_i].get("combat_id") == end["combat_id"], "combat start identity changed")
    deck_i = next((i for i in range(room_i - 1, prior_hi - 1, -1) if rows[i]["t"] == "deck"), None)
    _require(deck_i is not None, "missing entry deck")
    assert deck_i is not None
    old_deck = _deck(rows[deck_i].get("cards"))
    offer_i = next((i for i in range(ce + 1, exit_index) if rows[i]["t"] == "decision"), None)
    _require(offer_i is not None, "missing original offer")
    assert offer_i is not None
    _require(
        all(r["t"] in _CLEANUP_ROWS for r in rows[ce + 1 : offer_i]),
        "unsupported completed callback",
    )
    _location(rows[offer_i], location)
    old_signature = _offer(rows[offer_i])
    latest_deck_i = max(i for i in range(deck_i, offer_i) if rows[i]["t"] == "deck")
    _require(
        _json(_deck(rows[latest_deck_i].get("cards"))) == _json(old_deck),
        "entry deck changed before saved reward boundary",
    )
    for row in rows[ce + 1 : exit_index]:
        _location(row, location)
        _require(row["t"] in _REWARD_ROWS, "unsupported abandoned reward input/effect")
    remap_i, deck_new_i = ri + 1, ri + 2
    remap, deck_new = rows[remap_i], rows[deck_new_i]
    _require(
        remap["t"] == "remap" and type(remap.get("exact")) is bool,
        "invalid remap exact flag",
    )
    if "ambiguous" in remap:
        _integer(remap["ambiguous"], "ambiguous remap count", 1)
    _require(not remap["exact"] or "ambiguous" not in remap, "contradictory exact remap")
    _require(deck_new["t"] == "deck", "missing saved deck")
    _location(remap, location)
    _location(deck_new, location)
    saved_cards = _deck(header.get("starting_deck"))
    # Recorder IDs are minted across load epochs. A newly recorded saved
    # instance must not borrow any earlier card or reward identity.
    prior_cids = set()
    for row in rows[:hi]:
        if type(row.get("c")) is int:
            prior_cids.add(row["c"])
        for field in ("cards", "starting_deck", "options"):
            entries = row.get(field)
            if type(entries) is list:
                for entry in entries:
                    if type(entry) is dict:
                        cid = entry.get("instance_id" if field == "options" else "c")
                        if type(cid) is int:
                            prior_cids.add(cid)
    _require(
        not (prior_cids & {c["c"] for c in saved_cards}), "saved deck reuses earlier source CID"
    )
    _require(
        _json(saved_cards) == _json(_deck(deck_new.get("cards"))), "saved header/deck mismatch"
    )
    _require(
        len(saved_cards) == len(old_deck)
        and _json([{k: v for k, v in c.items() if k != "c"} for c in old_deck])
        == _json([{k: v for k, v in c.items() if k != "c"} for c in saved_cards]),
        "ordered entry/saved deck metadata mismatch",
    )
    mapping = tuple((o["c"], n["c"]) for o, n in zip(old_deck, saved_cards))
    pairs = remap.get("cards", [])
    _require(type(pairs) is list, "invalid remap pairs")
    _require(not remap["exact"] or len(pairs) == len(mapping), "incomplete remap")
    pairs = cast(list[dict[str, Any]], pairs)
    actual = []
    for pair in pairs:
        _require(type(pair) is dict and set(pair) == {"from", "to"}, "invalid remap pair")
        actual.append(
            (_integer(pair["from"], "remap from", 1), _integer(pair["to"], "remap to", 1))
        )
    _require(
        len(set(actual)) == len(actual)
        and set(actual).issubset(mapping)
        and not ({a for a, b in mapping} & {b for a, b in mapping}),
        "remap does not bind ordered deck",
    )
    _require(
        type(resume.get("deck_size")) is int and resume["deck_size"] == len(saved_cards),
        "saved deck size mismatch",
    )
    _integer(resume.get("hp"), "saved HP")
    _integer(resume.get("gold"), "saved gold")
    _integer(header.get("starting_max_hp"), "saved max HP", 1)
    _require(resume["hp"] <= header["starting_max_hp"], "saved HP exceeds max")
    rng = header.get("rng_state")
    _require(
        type(rng) is dict
        and set(rng) == set(SOURCE_RNG_STREAMS)
        and all(type(v) is int and 0 <= v <= 2**31 - 1 for v in rng.values())
        and _json(rng) == _json(resume.get("rng_state")),
        "saved RNG snapshot mismatch",
    )
    relics = header.get("starting_relics")
    _require(
        type(relics) is list
        and all(type(k) is str and _ID.fullmatch(k) is not None for k in relics)
        and len(set(relics)) == len(relics),
        "invalid saved relics",
    )
    potions = header.get("potions", resume.get("potions"))
    if header["replay_version"] == 7:
        _require("potions" in header and "potions" in resume, "v7 missing saved potion inventory")
    if "potions" in header or "potions" in resume:
        _require(type(potions) is list, "invalid saved potion inventory")
        potions = cast(list[dict[str, Any]], potions)
        for i, potion in enumerate(potions):
            _require(
                type(potion) is dict
                and type(potion.get("slot")) is int
                and potion["slot"] == i
                and (
                    "id" not in potion
                    or type(potion["id"]) is str
                    and _ID.fullmatch(potion["id"]) is not None
                ),
                "invalid saved potion slot",
            )
        _require(
            all(
                _json(row["potions"]) == _json(potions)
                for row in (header, resume)
                if "potions" in row
            ),
            "saved potion snapshots disagree",
        )
    new_i = deck_new_i + 1
    while new_i < len(rows) and rows[new_i]["t"] == "enchant":
        _location(rows[new_i], location)
        new_i += 1
    _require(new_i < len(rows), "missing regenerated offer")
    _location(rows[new_i], location)
    _require(_offer(rows[new_i]) == old_signature, "regenerated offer contents changed")
    _require(rows[new_i]["decision_id"] > rows[offer_i]["decision_id"], "reused reward decision ID")
    # These are source callbacks on newly generated offer instances, not deck
    # acquisitions. Retain every row for later native consumption; CID/kind
    # binding here does not prove the actual enchant amount or a consumed FIFO.
    targets = {c["c"]: c["id"] for c in saved_cards}
    for option in rows[new_i]["options"]:
        _require(
            option["instance_id"] not in targets and option["instance_id"] not in prior_cids,
            "offer instance aliases earlier source identity",
        )
        targets[option["instance_id"]] = option["option_id"]
    for row in rows[deck_new_i + 1 : new_i]:
        _require(
            type(row.get("c")) is int
            and row["c"] in targets
            and row.get("id") == targets[row["c"]]
            and type(row.get("enchantment")) is str
            and _ID.fullmatch(row["enchantment"]) is not None
            and all(
                type(row.get(k)) in (int, float)
                and Decimal(str(row[k])).is_finite()
                and row[k] >= 0
                for k in ("amount", "amount_total")
            ),
            "restored enchant callback lacks source instance binding",
        )
    return RewardRestartPlan(
        source_sha256,
        source_rows,
        room_i,
        start_i,
        ce,
        deck_i,
        offer_i,
        exit_index,
        hi,
        ri,
        remap_i,
        deck_new_i,
        new_i,
        tuple(i for i in range(ri) if rows[i]["t"] == "resume"),
        mapping,
        admission.environment,
        admission.eligibility_version,
        None if potions is None else _json(potions),
        listed_build if isinstance(listed_build, str) else None,
    )


_cached_plan_reward_restart = lru_cache(maxsize=4, typed=True)(_plan_reward_restart)

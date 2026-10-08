"""Recover player-HP semantics explicitly recorded by the v6 recorder."""

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from decimal import Decimal
from typing import Any, cast

from autospire.game.actions import ActionSpace

HP_ORIGIN = "v6_player_only_hp_hook"


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError("Book shop heal: " + message)


def _frozen(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class BookShopHeal:
    """One owned acquire/Heal-prefix/buy window, completed by a real purchase."""

    def __init__(self, trace: Sequence[Mapping[str, Any]], state: dict[str, Any], room: Mapping[str, Any]):
        self.trace_json = _frozen(trace)
        self.before_json = _frozen(state)
        self.room_json = _frozen(room)
        self.started = False
        self.attempted = False
        acquire, hp, buy = trace
        _require(acquire.get("t") == "acquire" and acquire.get("source") == "shop"
                 and buy.get("t") == "buy" and buy.get("kind") == "card"
                 and acquire.get("id") == buy.get("id") and type(acquire.get("c")) is int and acquire["c"] > 0
                 and all(type(e.get("s")) is int for e in trace)
                 and acquire["s"] + 1 == hp["s"] and hp["s"] + 1 == buy["s"]
                 and all(type(e.get(k)) is int and e[k] == room.get(k) for e in trace for k in ("act", "floor")),
                 "unowned acquire/hp/buy trace")
        books = [r for r in state["autospire"]["relics"] if r["kind"] == "RELIC.BOOK_OF_FIVE_RINGS"]
        _require(len(books) == 1, "ambiguous Book")
        book = books[0]
        _require(book.get("counter") == 4 and book.get("stack_count") == 1 and book.get("status") == "Normal"
                 and book.get("stats") == {"cards": "5", "heal": "20"} and bool(book.get("ref"))
                 and type(hp.get("d")) is int and hp["d"] == int(Decimal(book["stats"]["heal"]))
                 and type(hp.get("hp")) is int and hp["hp"] == state["player"]["hp"] + hp["d"],
                 "source request differs from native Book proposal")
        choices = [c for c in state["autospire"].get("choices", [])
                   if c.get("action") == "buy_card" and c.get("kind") == "CARD." + buy["id"]]
        _require(len(choices) == 1 and type(buy.get("slot")) is int and choices[0].get("index") == buy["slot"]
                 and type(buy.get("cost_current")) is int and choices[0].get("price") == buy["cost_current"]
                 and buy.get("cost_resource") == "gold"
                 and type(buy.get("gold_on_hand")) is int
                 and state["player"]["gold"] - buy["cost_current"] == buy["gold_on_hand"], "source purchase differs")
        self.card_ref = choices[0].get("card")
        offered = [c for c in state["autospire"]["cards"] if c["ref"] == self.card_ref]
        _require(isinstance(self.card_ref, str) and bool(self.card_ref) and len(offered) == 1
                 and offered[0]["zone"] != "deck" and offered[0]["kind"] == "CARD." + acquire["id"]
                 and offered[0]["upgrade"] == acquire.get("up", 0), "source acquisition lacks exact shop card")
        space = ActionSpace.from_response(state)
        self.command = space.tokens({"cmd": "action", "action": "buy_card", "args": {"card_index": buy["slot"]}},
                                    revision=space.revision)

    @property
    def hp_event(self) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(self.trace_json)[1])

    @property
    def buy_event(self) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(self.trace_json)[2])

    def require_source(self, source: Mapping[str, Any]) -> None:
        _require(_frozen(source) == _frozen(self.buy_event), "pending source is not owned buy completion")

    def begin(self, command: tuple[str, ...], sequence: int, state: dict[str, Any]) -> None:
        _require(not self.started and not self.attempted, "actual input already started")
        _require(type(sequence) is int and sequence == self.buy_event["s"] and tuple(command) == self.command
                 and _frozen(state) == self.before_json, "actual input differs from owned purchase")
        space = ActionSpace.from_response(state)
        space.command(command, revision=space.revision)
        self.started = True

    def complete(self, state: dict[str, Any]) -> dict[str, Any]:
        _require(self.started, "missing actual input")
        _require(not self.attempted, "actual response already checked")
        self.attempted = True  # A failed real response cannot be retried.
        before, trace, room = json.loads(self.before_json), json.loads(self.trace_json), json.loads(self.room_json)
        acquire, hp, buy = trace
        old, new = before["replay_evidence"], state["replay_evidence"]
        _require(state.get("decision") == before.get("decision") == "shop" and "round" not in state
                 and state.get("context") == before.get("context")
                 and state["player"]["max_hp"] == before["player"]["max_hp"]
                 and state["player"]["gold"] == buy["gold_on_hand"]
                 and all(old.get(k) and old.get(k) == new.get(k) for k in ("energy_player_ref", "potion_use_run_ref")),
                 "actual purchase changed domain or maximum HP")
        expected_relics = deepcopy(before["autospire"]["relics"])
        book = next(r for r in expected_relics if r["kind"] == "RELIC.BOOK_OF_FIVE_RINGS")
        book["counter"] = 0
        _require(state["autospire"]["relics"] == expected_relics, "actual Book trigger or relic identity differs")
        prior_deck = [c for c in before["autospire"]["cards"] if c["zone"] == "deck"]
        deck = [c for c in state["autospire"]["cards"] if c["zone"] == "deck"]
        _require(len({c["ref"] for c in deck}) == len(deck) == len(prior_deck) + 1
                 and deck[:-1] == prior_deck and deck[-1]["ref"] not in {c["ref"] for c in prior_deck}
                 and deck[-1]["ref"] == self.card_ref
                 and deck[-1]["kind"] == "CARD." + acquire["id"]
                 and deck[-1]["upgrade"] == acquire.get("up", 0)
                 and deck[-1].get("enchantment") is None and deck[-1].get("affliction") is None,
                 "actual purchase did not add the one owned permanent card")
        prior, history = old.get("player_hp_changes"), new.get("player_hp_changes")
        _require(old.get("player_hp_history_version") == new.get("player_hp_history_version") == 1
                 and isinstance(prior, list) and isinstance(history, list)
                 and history[:-1] == prior and len(history) == len(prior) + 1, "not one append-only actual HP write")
        row = history[-1]
        native_hp = min(hp["hp"], before["player"]["max_hp"])
        _require(all(type(row.get(k)) is int for k in ("cursor", "before", "after", "delta", "act", "floor"))
                 and row["cursor"] == len(prior) and row["before"] == before["player"]["hp"]
                 and row["after"] == native_hp == state["player"]["hp"]
                 and row["delta"] == native_hp - row["before"] > 0
                 and row.get("player_ref") == new["energy_player_ref"]
                 and all(e.get("player_ref") == row["player_ref"] and e.get("player_kind") == row.get("player_kind") for e in prior)
                 and row.get("room_type") == "Shop" and row.get("room_kind") is None and row.get("round") is None
                 and all(row[k] == room[k] for k in ("act", "floor")), "actual clamped HP write differs")
        return {"origin": "v6_native_book_shop_heal_request", "sequence": hp["s"],
                "purchase_sequence": buy["s"], "source_hp": hp["hp"], "source_delta": hp["d"],
                "hp_before": row["before"], "max_hp_before": before["player"]["max_hp"],
                "native_hp": native_hp, "native_delta": row["delta"], "native_hp_cursor": row["cursor"],
                "source_card_id": acquire["c"], "permanent_card_ref": deck[-1]["ref"],
                "book_ref": book["ref"], "book_before_counter": 4, "book_after_counter": 0}


def plan_book_shop_heal(logs: Sequence[Mapping[str, Any]], index: int, *, recorder_version: int,
                        state: dict[str, Any], room: Mapping[str, Any] | None,
                        expected_hp: int | None) -> BookShopHeal | None:
    event = logs[index]
    if not (recorder_version == 6 and event.get("t") == "hp" and event.get("src") == "heal"
            and event.get("dst") == "player" and event.get("replay_hp_origin") == HP_ORIGIN
            and state.get("decision") == "shop" and room is not None and room.get("kind") == "merchant"
            and any(r["kind"] == "RELIC.BOOK_OF_FIVE_RINGS" for r in state["autospire"]["relics"])
            and type(event.get("hp")) is int and event["hp"] > state["player"]["max_hp"]):
        return None
    _require(type(expected_hp) is int and type(state["player"]["hp"]) is int
             and type(state["player"]["max_hp"]) is int
             and expected_hp == state["player"]["hp"] and 0 <= expected_hp <= state["player"]["max_hp"]
             and "round" not in state and 0 < index < len(logs) - 1, "missing prior HP or source boundary")
    return BookShopHeal(logs[index - 1:index + 2], state, room)


def normalize_legacy_hp(logs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Add only the omitted player destination; never derive HP from the engine."""
    version = None
    result = []
    for source in logs:
        event = dict(source)
        if event.get("t") == "header":
            version = event.get("replay_version")
        elif event.get("t") == "replay_resume":
            version = event.get("header", {}).get("replay_version")
        if (
            version == 6
            and event.get("t") == "hp"
            and "dst" not in event
            and "dst_cid" not in event
        ):
            # Pinned v6 Healed/HpChanged both return unless IsPlayer is true.
            event.update(dst="player", replay_hp_origin=HP_ORIGIN)
        result.append(event)
    return result


def paired_legacy_damage(
    event: Mapping[str, Any],
    previous_event: Mapping[str, Any],
    hp_before_previous: int | None,
    current_expected_hp: int | None,
    *,
    character: str,
) -> dict[str, Any] | None:
    """Bind one adjacent HP delta to a player hit/loss, or refuse ambiguous damage.

    Called only for v6 player hits. Zero damage needs no HP delta. Positive
    damage requires both the prior recorded baseline and the recorded result;
    it cannot silently subtract again after an intervening effect.
    """
    player_hit = event.get("t") == "hit" and event.get("dst") in ("player", character)
    player_loss = (
        event.get("t") == "hp_loss"
        and "dst_cid" not in event
        and ("dst" not in event or event.get("dst") in ("player", character))
    )
    if not (player_hit or player_loss):
        raise ValueError("invalid legacy player hit")
    damage = event.get("dmg")
    if type(damage) is not int or damage < 0:
        raise ValueError("invalid legacy player damage")
    if damage == 0:
        return None
    if not (
        previous_event.get("t") == "hp"
        and previous_event.get("dst") == "player"
        and previous_event.get("replay_hp_origin") == HP_ORIGIN
        and all(
            event.get(k) is not None and event.get(k) == previous_event.get(k)
            for k in ("act", "floor")
        )
        and type(event.get("s")) is int
        and type(previous_event.get("s")) is int
        and event["s"] == previous_event["s"] + 1
    ):
        raise ValueError("unpaired v6 player hit")
    hp, delta = previous_event.get("hp"), previous_event.get("d")
    if not (
        type(hp_before_previous) is int
        and hp_before_previous >= 0
        and type(hp) is int
        and hp >= 0
        and type(delta) is int
        and delta == -damage
        and hp == max(0, hp_before_previous + delta)
        and current_expected_hp == hp
    ):
        raise ValueError("v6 player HP delta mismatch")
    return {
        "sequence": event["s"],
        "hp_sequence": previous_event["s"],
        "hp_before": hp_before_previous,
        "hp_after": hp,
        "origin": "v6_hp_before_" + event["t"],
    }

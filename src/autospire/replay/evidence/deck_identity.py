"""Source-owned, deck-only identity transitions for recorded in-process rewinds.

These proofs travel beside the canonical rows. They are not recorder events,
native save/load commands, or permission to discard unconsumed effects.
"""

import hashlib
import json
from dataclasses import dataclass

from autospire.game.actions import ActionSpace

RESERVED_MARKERS = frozenset({"deck_identity_transition", "replay_deck_identity"})


def require(ok, message):
    if not ok:
        raise ValueError("deck identity: " + message)


def frozen(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def require_pre_navigation_boundary(state, following, recovered_room_json):
    """Prove a stable old-room exit without submitting it or consuming effects.

    The caller owns the immutable next-room proof and still checks every
    existing pending obligation and consumer before committing the identity.
    """
    require("round" not in state and state.get("decision") in {"reward_screen", "shop"},
            "invalid pre-navigation surface")
    require(type(following) is dict and following.get("t") == "room"
            and type(following.get("coord")) is str and bool(following["coord"])
            and frozen(following) == recovered_room_json,
            "pre-navigation lacks owned next room")
    space = ActionSpace.from_response(state)
    require(space.selection is None and not space.terminal, "pre-navigation has unresolved prompt")
    action = "leave_rewards" if state["decision"] == "reward_screen" else "leave_room"
    space.tokens({"cmd": "action", "action": action, "args": {}}, revision=space.revision)


def valid_cards(cards):
    require(type(cards) is list and bool(cards), "missing complete deck")
    require(all(type(card) is dict and type(card.get("c")) is int and card["c"] > 0
                and type(card.get("id")) is str and bool(card["id"])
                and type(card.get("up", 0)) is int and card.get("up", 0) >= 0
                for card in cards), "invalid typed deck identities or upgrades")
    require(len({card["c"] for card in cards}) == len(cards), "duplicate deck identities")


def card_mapping(previous, saved, remap):
    """Recompute the complete ordered map from immutable recorder evidence."""
    valid_cards(previous)
    valid_cards(saved)
    require(len(previous) == len(saved)
            and frozen([{k: v for k, v in card.items() if k != "c"} for card in previous])
            == frozen([{k: v for k, v in card.items() if k != "c"} for card in saved]),
            "saved deck metadata or order changed")
    pairs = remap.get("cards")
    require(type(pairs) is list and all(type(p) is dict and set(p) == {"from", "to"}
            and all(type(p.get(k)) is int and p[k] > 0 for k in ("from", "to")) for p in pairs),
            "invalid typed remap")
    require(len({p["from"] for p in pairs}) == len(pairs) == len({p["to"] for p in pairs}),
            "duplicate remap identities")
    mapping = {old["c"]: new["c"] for old, new in zip(previous, saved)}
    require(all(p["from"] not in mapping or mapping[p["from"]] == p["to"] for p in pairs),
            "remap contradicts ordered deck")
    require(type(remap.get("exact")) is bool, "missing remap precision")
    if remap["exact"]:
        require({p["from"]: p["to"] for p in pairs} == mapping, "incomplete exact remap")
    return mapping


@dataclass(frozen=True)
class DeckSource:
    index: int
    field: str
    row_json: str

    @property
    def cards(self):
        return json.loads(self.row_json)[self.field]

    def verify(self, rows):
        require(type(self.index) is int and 0 <= self.index < len(rows)
                and frozen(rows[self.index]) == self.row_json, "deck raw index or row changed")
        require((rows[self.index].get("t"), self.field) in {
            ("header", "starting_deck"), ("deck", "cards")}, "invalid source deck field")
        require(type(rows[self.index].get("s")) is int and rows[self.index]["s"] >= 0,
                "invalid source deck sequence")
        valid_cards(self.cards)


@dataclass(frozen=True)
class DeckIdentityTransition:
    remap_index: int
    remap_json: str
    previous: DeckSource
    saved: DeckSource
    old_room_index: int
    old_room_json: str
    new_room_index: int
    new_room_json: str
    room_json: str

    def verify(self, rows):
        for index, payload in ((self.remap_index, self.remap_json),
                               (self.old_room_index, self.old_room_json),
                               (self.new_room_index, self.new_room_json)):
            require(type(index) is int and 0 <= index < len(rows) and frozen(rows[index]) == payload,
                    "transition raw index or row changed")
            require(type(rows[index].get("s")) is int and rows[index]["s"] >= 0,
                    "invalid source sequence")
        self.previous.verify(rows)
        self.saved.verify(rows)
        require(self.previous.index < self.remap_index and self.old_room_index < self.remap_index
                and self.saved.index == self.remap_index + 1 < self.new_room_index,
                "transition source order changed")
        remap = json.loads(self.remap_json)
        require(remap.get("t") == "remap" and remap.get("in_process") is True,
                "not an in-process remap")
        require(all(type(remap.get(k)) is int and remap[k] > 0 for k in ("act", "floor")),
                "invalid remap location")
        saved_row = rows[self.saved.index]
        require(all(type(saved_row.get(k)) is int and saved_row[k] == remap[k] for k in ("act", "floor")),
                "saved deck location changed")
        room = json.loads(self.room_json)
        old, new = rows[self.old_room_index], rows[self.new_room_index]
        require(all(row.get("t") == "room" and row.get("kind") in {"combat", "event"}
                    and all(type(row.get(k)) is int and row[k] == remap[k] for k in ("act", "floor"))
                    and ("depth" not in row or type(row["depth"]) is int and row["depth"] == 1)
                    for row in (old, new)), "transition room location changed")
        require(all(frozen(old.get(k)) == frozen(new.get(k)) == frozen(room.get(k))
                    for k in ("act", "floor", "kind", "id", "coord", "room_type")),
                "transition room identity changed")
        require(room.get("depth") == 1 and type(room.get("depth")) is int,
                "unproved top-level transition room")
        return card_mapping(self.previous.cards, self.saved.cards, remap)


@dataclass(frozen=True)
class DeckIdentityPlan:
    """An owned segment schedule; every anchor is an exact canonical row."""
    source_json: str
    canonical_json: str
    schedule: tuple

    @classmethod
    def create(cls, source, canonical, schedule):
        require(not any(row.get("t") in RESERVED_MARKERS for row in source), "raw internal marker")
        rows = json.loads(frozen(source))
        entries = []
        for index, chain in schedule:
            require(type(index) is int and 0 <= index < len(canonical) and bool(chain),
                    "invalid canonical transition anchor")
            require(canonical[index].get("t") == "deck", "transition anchor is not saved deck")
            for proof in chain:
                require(type(proof) is DeckIdentityTransition, "foreign transition proof")
                proof.verify(rows)
            require(frozen(canonical[index]) == chain[-1].saved.row_json,
                    "canonical saved deck anchor changed")
            entries.append((index, frozen(canonical[index]), tuple(chain)))
        require(len({index for index, _, _ in entries}) == len(entries), "duplicate transition anchor")
        ids = [proof.remap_index for _, _, chain in entries for proof in chain]
        require(len(set(ids)) == len(ids), "repeated transition")
        return cls(frozen(source), frozen(canonical), tuple(entries))

    def require_logs(self, logs):
        require(frozen(logs) == self.canonical_json, "canonical segment changed")

    def chain_at(self, index, row):
        matches = [(payload, chain) for anchor, payload, chain in self.schedule if anchor == index]
        if not matches:
            return ()
        payload, chain = matches[0]
        require(frozen(row) == payload, "canonical anchor index or row changed")
        return chain

    def before_navigation(self, index, coordinate):
        """Locate an owned deck anchor immediately after a recorded map input.

        V7 records the map outcome before room_exit and the new room. The
        engine enters the room when that outcome is submitted, so permanent
        identity must move before that input, while the old room is still idle.
        Only the adjacent entry boundary can be moved across. A delayed receipt
        for an already consumed deck selection is checked against its pick;
        effects or other inputs forbid this early consumption.
        """
        rows = json.loads(self.canonical_json)
        require(type(index) is int and 0 <= index < len(rows), "invalid navigation index")
        outcome = rows[index]
        if not (outcome.get("t") == "outcome" and outcome.get("decision_type") == "map_node"
                and outcome.get("outcome") == "chosen" and outcome.get("option_id") == coordinate):
            return None

        def completed_selection_receipt(row):
            kind = row.get("decision_type", "")
            if not (row.get("t") == "outcome" and kind.startswith("deck_select_")
                    and row.get("outcome") == "select" and "option_id" not in row
                    and type(row.get("decision_id")) is int):
                return False
            picks = [pick for pick in rows[:index] if pick.get("t") == "pick"
                     and pick.get("selector") == "human" and pick.get("decision_type") == kind
                     and type(pick.get("decision_id")) is int
                     and pick.get("decision_id") == row["decision_id"]
                     and all(type(pick.get(k)) is int and type(row.get(k)) is int
                             and pick[k] == row[k] for k in ("act", "floor"))]
            if len(picks) != 1:
                return False
            pick = picks[0]
            cards = pick.get("cards")
            selected = row.get("selected_option_indices")
            return (type(cards) is list and type(selected) is list
                    and all(type(card.get("option_index")) is int for card in cards)
                    and all(type(value) is int for value in selected)
                    and [card["option_index"] for card in cards] == selected
                    and type(row.get("n_selected")) is int
                    and type(pick.get("n_picked")) is int
                    and row["n_selected"] == pick["n_picked"] == len(cards))

        for anchor, payload, chain in self.schedule:
            if anchor <= index:
                continue
            following = rows[anchor + 1] if anchor + 1 < len(rows) else None
            if (all(row.get("t") == "room_exit" or completed_selection_receipt(row)
                    for row in rows[index + 1:anchor])
                    and frozen(following) == chain[-1].room_json
                    and following.get("coord") == coordinate):
                require(frozen(rows[anchor]) == payload, "canonical navigation anchor changed")
                return anchor, rows[anchor]
        return None

    @property
    def source_rows_sha256(self):
        return hashlib.sha256(self.source_json.encode()).hexdigest()


@dataclass(frozen=True)
class DeckIdentityCandidate:
    bindings: dict
    retired: frozenset
    snapshot: list
    epoch: int
    provenance: tuple


def transition_candidate(plan, chain, native, bindings, retired, epoch, *, ordered_bind):
    """Validate a complete chain off to the side; caller publishes only on success."""
    require(type(plan) is DeckIdentityPlan and chain and any(chain is owned for _, _, owned in plan.schedule),
            "unowned transition chain")
    require(type(epoch) is int and epoch >= 0, "invalid ledger epoch")
    require(type(native) is list and all(type(card) is dict
            and type(card.get("ref")) is str and bool(card["ref"])
            and type(card.get("kind")) is str and bool(card["kind"])
            and type(card.get("upgrade")) is int and card["upgrade"] >= 0 for card in native),
            "invalid typed native permanent deck")
    rows = json.loads(plan.source_json)
    candidate = dict(bindings)
    retired = set(retired)
    audits = []
    last_deck = None
    for proof in chain:
        mapping = proof.verify(rows)
        previous, saved = proof.previous.cards, proof.saved.cards
        require(last_deck is None or frozen(last_deck) == frozen(previous), "broken identity lineage")
        require(not (set(mapping) & retired), "retired source identity used as live deck")
        candidate = ordered_bind(previous, native, candidate)
        known = set(candidate) | retired
        require(all(old == new or new not in known for old, new in mapping.items()),
                "remap destination reuses live, departed or retired identity")
        moved = {new: candidate[old] for old, new in mapping.items()}
        next_candidate = {cid: ref for cid, ref in candidate.items() if cid not in mapping}
        next_candidate.update(moved)
        next_retired = retired | {old for old, new in mapping.items() if old != new}
        require(not (set(c["c"] for c in saved) & next_retired), "saved deck resurrects retired identity")
        next_candidate = ordered_bind(saved, native, next_candidate)
        require(all(next_candidate[new] == candidate[old] for old, new in mapping.items()),
                "native object changed during transition")
        candidate, retired, last_deck = next_candidate, next_retired, saved
        epoch += 1
        audits.append({"raw_remap_index": proof.remap_index, "sequence": rows[proof.remap_index]["s"],
                       "previous_deck_index": proof.previous.index, "saved_deck_index": proof.saved.index,
                       "epoch": epoch, "card_mapping": mapping,
                       "native_refs": {old: moved[new] for old, new in mapping.items()},
                       "source_rows_sha256": plan.source_rows_sha256,
                       "raw_remap_row_sha256": hashlib.sha256(proof.remap_json.encode()).hexdigest(),
                       "origin": "verified_in_process_permanent_deck_identity"})
    return DeckIdentityCandidate(candidate, frozenset(retired), last_deck, epoch, tuple(audits))


def require_live_cid(cid, retired):
    require(type(cid) is int and cid > 0 and cid not in retired, "invalid or retired permanent identity")


def is_returned_permanent_card(event, snapshot, bindings, native_deck, rewards):
    """A departed object may return only through its exact native reward ref.

    This is only an admission check. The existing reward consumer must still
    validate its offer, input, completion and subsequent complete deck.
    """
    ref = bindings.get(event.get("c"))
    return (ref is not None and event.get("source") == "granted" and snapshot is not None
            and all(card["c"] != event["c"] for card in snapshot)
            and all(card["ref"] != ref for card in native_deck)
            and sum(r.get("kind") == "special_card" and r.get("card") == ref
                    and r.get("model_id") == "CARD." + event["id"] for r in rewards) == 1)

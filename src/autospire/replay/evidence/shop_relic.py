"""A narrowly proved merchant input whose recorder completion follows its effect."""

from copy import deepcopy
from decimal import Decimal, InvalidOperation


def require(ok, message):
    if not ok:
        raise ValueError("PUNCH_DAGGER " + message)


def number(value):
    require(not isinstance(value, bool) and isinstance(value, (int, float, str, Decimal)), "invalid amount")
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("PUNCH_DAGGER invalid amount") from exc
    require(result.is_finite(), "invalid amount")
    return result


def _same_typed(left, right):
    """Compare frozen JSON structures without bool/int/float coercion."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return (left.keys() == right.keys()
                and all(any(type(key) is type(other) and key == other for other in right)
                        and _same_typed(value, right[key]) for key, value in left.items()))
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_same_typed(a, b) for a, b in zip(left, right))
    return left == right


def deck(state):
    cards = [c for c in state["autospire"]["cards"] if c["zone"] == "deck"]
    require(all(isinstance(c.get("ref"), str) for c in cards)
            and len({c["ref"] for c in cards}) == len(cards), "invalid native deck")
    return {c["ref"]: c for c in cards}


class PunchDaggerPurchase:
    """Freeze one source receipt, actual buy, native selection and exact deck mutation.

    This never changes the source or native state. The caller submits the legal
    purchase at relic acquisition, keeps ordinary pick/history checks, and uses
    the recorded buy as a completion check instead of submitting it twice.
    """

    def __init__(self, logs, index, state, room, shop, shop_room_sequence):
        require(room is not None and room.get("kind") == "merchant" and shop is not None
                and shop_room_sequence == room["s"] and state["decision"] == "shop",
                "unbound merchant room")
        trace = logs[index:index + 6]
        require([e.get("t") for e in trace] == ["relic", "decision", "pick", "enchant", "buy", "deck"],
                "missing adjacent purchase effect/receipt/deck")
        relic, offer, pick, enchant, buy, snapshot = trace
        require(all(type(room.get(k)) is int and all(e.get(k) == room[k] for e in trace + [shop])
                    for k in ("act", "floor"))
                and all(type(e.get("s")) is int for e in trace)
                and all(a["s"] < b["s"] for a, b in zip(trace, trace[1:])), "source location/order mismatch")
        require(relic.get("id") == buy.get("id") == "PUNCH_DAGGER"
                and buy.get("kind") == "relic" and buy.get("cost_resource") == "gold"
                and type(buy.get("slot")) is int and buy["slot"] >= 0
                and type(buy.get("cost_current")) is int and buy["cost_current"] > 0
                and type(buy.get("gold_on_hand")) is int and buy["gold_on_hand"] >= 0,
                "invalid purchase receipt")
        for later in logs[index + 6:]:
            if later.get("t") in {"room", "room_exit", "act", "header", "replay_resume", "replay_pause", "end"}:
                break
            require(not (later.get("t") == "buy" and later.get("kind") == "relic"
                         and later.get("id") == "PUNCH_DAGGER"), "duplicate purchase receipt")
        choices = [c for c in state["autospire"].get("choices", [])
                   if c.get("action") == "buy_relic" and c.get("kind") == "RELIC.PUNCH_DAGGER"]
        entries = [r for r in shop.get("relics", []) if r.get("slot") == buy["slot"]]
        require(len(choices) == len(entries) == 1, "ambiguous merchant entry")
        choice, entry = choices[0], entries[0]
        require(choice.get("context") == "shop" and choice.get("enabled") is True
                and choice.get("index") == buy["slot"] and choice.get("price") == buy["cost_current"]
                and entry.get("id") == buy["id"] and entry.get("stocked") is True
                and entry.get("cost") == buy["cost_current"]
                and number(choice.get("stats", {}).get("momentum")) == 5,
                "merchant slot/price/effect mismatch")
        source_gold = shop.get("gold")
        for earlier in logs[:index]:
            if earlier.get("s", -1) < shop["s"]:
                continue
            if earlier.get("t") == "gold":
                source_gold = earlier.get("gold")
            elif earlier.get("t") in {"buy", "decision"} and "gold_on_hand" in earlier:
                source_gold = earlier["gold_on_hand"]
        require(type(source_gold) is int and state["player"].get("gold") == source_gold,
                "source pre-purchase gold mismatch")
        require(type(state["player"].get("gold")) is int
                and state["player"]["gold"] - buy["cost_current"] == buy["gold_on_hand"],
                "purchase balance mismatch")
        require(type(offer.get("decision_id")) is int and offer["decision_id"] > 0
                and offer.get("decision_type") == pick.get("decision_type") == "deck_select_enchant"
                and offer.get("source") == "deck_select" and offer.get("select_kind") == "enchant"
                and all(type(offer.get(k)) is int and offer[k] == 1 for k in ("min_select", "max_select"))
                and offer.get("decline_available") is False
                and offer.get("gold_on_hand") == buy["gold_on_hand"]
                and offer.get("enchantment") == enchant.get("enchantment") == "MOMENTUM"
                and number(offer.get("amount")) == number(enchant.get("amount"))
                == number(enchant.get("amount_total")) == 5,
                "source enchant offer mismatch")
        require(pick.get("selector") == "human" and pick.get("n_picked") == 1
                and len(pick.get("cards", [])) == 1, "source pick count mismatch")
        selected = pick["cards"][0]
        require(type(selected.get("c")) is int and selected["c"] > 0
                and isinstance(selected.get("id"), str) and bool(selected["id"])
                and type(selected.get("up", 0)) is int and selected.get("up", 0) >= 0
                and type(selected.get("option_index")) is int and selected["option_index"] >= 0
                and pick.get("decision_id") == enchant.get("decision_id") == offer["decision_id"]
                and enchant.get("c") == selected["c"] and enchant.get("id") == selected.get("id")
                and enchant.get("option_index") == selected.get("option_index")
                and enchant.get("pile") == "deck", "source enchant identity mismatch")
        self.trace = deepcopy(trace)
        self.before = deepcopy(state)
        self.choice_ref = choice["ref"]
        self.room_sequence = room["s"]
        self.cost = buy["cost_current"]
        self.buy_sequence = buy["s"]
        self.deck_sequence = snapshot["s"]
        self.pending = None
        self.selected_ref = None

    def observe_purchase(self, state):
        before = self.before
        evidence, old = state.get("replay_evidence", {}), before.get("replay_evidence", {})
        rows, prior = evidence.get("gold_changes"), old.get("gold_changes")
        require(evidence.get("gold_history_version") == old.get("gold_history_version") == 1
                and isinstance(rows, list) and isinstance(prior, list)
                and rows[:len(prior)] == prior and len(rows) == len(prior) + 1,
                "missing exact native purchase debit")
        row = rows[-1]
        require(row.get("cursor") == len(prior) and row.get("operation") == "lose_gold"
                and row.get("loss_type") == "Spent" and number(row.get("requested")) == self.cost
                and row.get("before") == before["player"]["gold"]
                and row.get("after") == self.trace[4]["gold_on_hand"] and row.get("delta") == -self.cost
                and row.get("player_ref") == old.get("energy_player_ref")
                and isinstance(row.get("player_ref"), str) and bool(row["player_ref"])
                and row.get("player_kind") == before["autospire"].get("character")
                and all(row.get(k) == self.trace[0][k] for k in ("act", "floor"))
                and row.get("act") == before.get("context", {}).get("act")
                and row.get("act_floor") == before.get("context", {}).get("floor")
                and row.get("room_type") == "Shop" and row.get("room_kind") is None
                and all(row.get(k) is None for k in ("actor_ref", "actor_kind", "cause_ref", "cause_kind")),
                "native purchase debit provenance mismatch")
        prompt = state["autospire"].get("prompt", {})
        require(state["decision"] == "card_select" and prompt.get("kind") == "card_select"
                and prompt.get("source") == "buy_relic"
                and prompt.get("min_select") == prompt.get("max_select") == 1
                and prompt.get("cancelable") is False, "native purchase selection mismatch")
        require(deck(state) == deck(before), "purchase changed deck before selection")
        previous = before["autospire"]["relics"]
        added = [r for r in state["autospire"]["relics"] if r["ref"] not in {r["ref"] for r in previous}]
        require(len(added) == 1 and added[0]["kind"] == "RELIC.PUNCH_DAGGER"
                and number(added[0].get("stats", {}).get("momentum")) == 5
                and state["autospire"]["relics"] == previous + added, "native relic acquisition mismatch")
        require(state["player"]["gold"] == self.trace[4]["gold_on_hand"]
                and {k: v for k, v in before["player"].items() if k not in {"gold", "relics"}}
                == {k: v for k, v in state["player"].items() if k not in {"gold", "relics"}}
                and all(before["autospire"].get(k) == state["autospire"].get(k)
                        for k in ("potions", "effects", "enemies", "rewards", "pets", "orbs", "stars"))
                and {k: v for k, v in evidence.items() if k != "gold_changes"}
                == {k: v for k, v in old.items() if k != "gold_changes"}, "unrecorded purchase side effect")
        self.pending = deepcopy(state)

    def observe_completion(self, state, selection_cursor):
        require(self.pending is not None and state["decision"] == "shop", "purchase did not finish in shop")
        prior = self.pending.get("replay_evidence", {})
        evidence = state.get("replay_evidence", {})
        old, choices = prior.get("selections"), evidence.get("selections")
        require(isinstance(old, list) and isinstance(choices, list) and choices[:len(old)] == old
                and len(choices) == selection_cursor == len(old) + 1
                and len(choices[-1]) == 1, "missing exact native enchant selection")
        selected = choices[-1][0]
        recorded = self.trace[2]["cards"][0]
        before, after = deck(self.pending), deck(state)
        ref = selected.get("ref")
        require(ref in before and selected.get("kind") == "CARD." + recorded["id"]
                and selected.get("upgrade") == recorded.get("up", 0) and selected.get("zone") == "deck"
                and set(before) == set(after), "native enchant selection identity mismatch")
        enchantment = after[ref].get("enchantment") or {}
        require(before[ref].get("enchantment") is None
                and enchantment.get("kind") == "ENCHANTMENT.MOMENTUM"
                and number(enchantment.get("amount")) == 5
                and {k: v for k, v in before[ref].items() if k != "enchantment"}
                == {k: v for k, v in after[ref].items() if k != "enchantment"}
                and all(before[r] == after[r] for r in before if r != ref), "native enchant mutation mismatch")
        require(state["player"] == {**self.pending["player"], "deck": state["player"].get("deck")}
                and all(self.pending["autospire"].get(k) == state["autospire"].get(k)
                        for k in ("potions", "relics", "effects", "enemies", "rewards", "pets", "orbs", "stars"))
                and {k: v for k, v in evidence.items() if k != "selections"}
                == {k: v for k, v in prior.items() if k != "selections"}
                and not any(c.get("ref") == self.choice_ref or (c.get("action") == "buy_relic"
                            and c.get("index") == self.trace[4]["slot"])
                            for c in state["autospire"].get("choices", [])), "unrecorded completion side effect")
        self.selected_ref = ref

    def finish(self, bindings):
        require(self.selected_ref is not None and bindings.get(self.trace[2]["cards"][0]["c"]) == self.selected_ref,
                "post-purchase deck CID mismatch")
        return {"sequence": self.trace[0]["s"], "buy_sequence": self.buy_sequence,
                "deck_sequence": self.deck_sequence, "room_sequence": self.room_sequence,
                "decision_id": self.trace[1]["decision_id"], "selected_cid": self.trace[2]["cards"][0]["c"],
                "selected_ref": self.selected_ref, "cost": self.cost,
                "gold_cursor": len(self.before["replay_evidence"]["gold_changes"]),
                "selection_cursor": len(self.pending["replay_evidence"]["selections"]),
                "gold_before": self.before["player"]["gold"], "gold_after": self.trace[4]["gold_on_hand"],
                "origin": "native_punch_dagger_purchase_before_recorded_effect"}


class MembershipCardPurchase:
    """Bind a post-acquisition displayed price to the original purchase debit."""

    @staticmethod
    def check(ok, message):
        if not ok:
            raise ValueError("MEMBERSHIP_CARD " + message)

    @classmethod
    def merchant_context(cls, state):
        context = state.get("context")
        cls.check(state.get("decision") == "shop" and "round" not in state
                  and not state["autospire"].get("prompt")
                  and type(state["autospire"].get("character")) is str and bool(state["autospire"]["character"])
                  and type(context) is dict and context.get("room_type") == "Shop"
                  and all(type(context.get(k)) is int and context[k] > 0 for k in ("act", "floor")),
                  "invalid native noncombat merchant context")
        return context

    def __init__(self, logs, index, state, room, shop, shop_room_sequence):
        check = self.check
        context = self.merchant_context(state)
        check(type(index) is int and 2 <= index < len(logs) - 1, "missing purchase window")
        trace = logs[index - 2:index + 2]
        stock_before_entry = trace[0].get("t") == "room"
        if stock_before_entry:
            check(index >= 3, "missing pre-entry stock")
            trace = logs[index - 3:index + 2]
            check([row.get("t") for row in trace] == ["shop", "room", "relic", "buy", "shop"]
                  and _same_typed(trace[1], room) and room.get("room_type") == "shop"
                  and room.get("point_type") == "shop" and type(room.get("depth")) is int
                  and room["depth"] == 1 and type(room.get("coord")) is str and bool(room["coord"]),
                  "unbound adjacent merchant entry")
            before_shop, _, relic, buy, after_shop = trace
        else:
            check([row.get("t") for row in trace] == ["shop", "relic", "buy", "shop"],
                  "missing adjacent stock/acquisition/receipt/stock")
            before_shop, relic, buy, after_shop = trace
        check(room is not None and room.get("kind") == "merchant"
              and type(room.get("s")) is int and type(shop_room_sequence) is int
              and shop_room_sequence == room.get("s") and _same_typed(shop, before_shop)
              and state.get("decision") == "shop" and "round" not in state
              and not state["autospire"].get("prompt"), "unbound merchant boundary")
        check(all(type(row.get("s")) is int for row in trace)
              and (stock_before_entry or room["s"] < before_shop["s"])
              and all(a["s"] < b["s"] for a, b in zip(trace, trace[1:]))
              and all(type(room.get(k)) is int and room[k] > 0
                      and all(type(row.get(k)) is int and row[k] == room[k] for row in trace)
                      for k in ("act", "floor")), "source location/order mismatch")
        check(room["act"] == context["act"], "source/native merchant act mismatch")
        check(relic.get("id") == buy.get("id") == "MEMBERSHIP_CARD"
              and buy.get("kind") == "relic" and buy.get("cost_resource") == "gold"
              and type(buy.get("slot")) is int and buy["slot"] >= 0,
              "invalid purchase identity")
        entries = [r for r in before_shop.get("relics", []) if r.get("slot") == buy["slot"]]
        completed = [r for r in after_shop.get("relics", []) if r.get("slot") == buy["slot"]]
        choices = [c for c in state["autospire"].get("choices", [])
                   if c.get("action") == "buy_relic" and c.get("kind") == "RELIC.MEMBERSHIP_CARD"]
        check(len(entries) == len(completed) == len(choices) == 1, "ambiguous merchant entry")
        entry, end, choice = entries[0], completed[0], choices[0]
        cost = entry.get("cost")
        check(type(cost) is int and cost > 0 and entry.get("id") == "MEMBERSHIP_CARD"
              and entry.get("stocked") is True and type(entry.get("slot")) is int
              and type(choice.get("price")) is int and choice["price"] == cost
              and type(choice.get("index")) is int and choice["index"] == buy["slot"]
              and choice.get("context") == "shop" and choice.get("enabled") is True
              and type(choice.get("ref")) is str and bool(choice["ref"]), "native/source stock mismatch")
        check(type(buy.get("cost_current")) is int and buy["cost_current"] == cost // 2
              and buy["cost_current"] != cost
              and end.get("stocked") is False and type(end.get("slot")) is int
              and end.get("id") in (None, "MEMBERSHIP_CARD")
              and type(end.get("cost")) is int and end["cost"] == buy["cost_current"],
              "post-acquisition discount mismatch")
        check(type(before_shop.get("gold")) is int and before_shop["gold"] >= cost
              and type(state["player"].get("gold")) is int
              and state["player"]["gold"] == before_shop["gold"]
              and type(buy.get("gold_on_hand")) is int
              and buy["gold_on_hand"] == before_shop["gold"] - cost
              and type(after_shop.get("gold")) is int and after_shop["gold"] == buy["gold_on_hand"],
              "purchase balance mismatch")
        check(not any(r.get("kind") == "RELIC.MEMBERSHIP_CARD"
                      for r in state["autospire"].get("relics", [])), "relic already owned")
        evidence = state.get("replay_evidence", {})
        check(type(evidence.get("gold_history_version")) is int and evidence["gold_history_version"] == 1
              and type(evidence.get("gold_changes")) is list
              and type(evidence.get("energy_player_ref")) is str and bool(evidence["energy_player_ref"]),
              "missing native payment history")
        self.before = deepcopy(state)
        self.trace = deepcopy(trace)
        self.buy = deepcopy(buy)
        self.choice_ref, self.cost = choice["ref"], cost
        self.room_sequence = room["s"]

    def require_input(self, prefix, event):
        self.check(tuple(prefix) == ("buy_relic", self.choice_ref) and _same_typed(event, self.buy),
                   "unbound payment input")

    def observe_completion(self, state):
        check = self.check
        before, buy = self.before, self.buy
        context = self.merchant_context(state)
        check(_same_typed(context, before["context"]), "native merchant context changed")
        old, evidence = before["replay_evidence"], state.get("replay_evidence", {})
        prior, rows = old["gold_changes"], evidence.get("gold_changes")
        check(type(evidence.get("gold_history_version")) is int and evidence["gold_history_version"] == 1
              and type(rows) is list and _same_typed(rows[:len(prior)], prior) and len(rows) == len(prior) + 1,
              "missing exact native debit")
        row = rows[-1]
        check(type(row) is dict, "invalid native debit")
        check(type(row.get("cursor")) is int and row["cursor"] == len(prior)
              and row.get("operation") == "lose_gold" and row.get("loss_type") == "Spent"
              and number(row.get("requested")) == self.cost
              and number(row.get("before")) == before["player"]["gold"]
              and number(row.get("after")) == buy["gold_on_hand"] and number(row.get("delta")) == -self.cost
              and row.get("player_ref") == old["energy_player_ref"]
              and type(row.get("player_ref")) is str and bool(row["player_ref"])
              and type(row.get("player_kind")) is str and bool(row["player_kind"])
              and row.get("player_kind") == before["autospire"].get("character")
              and all(type(row.get(k)) is int and row[k] == buy[k] for k in ("act", "floor"))
              and row["act"] == context["act"]
              and type(row.get("act_floor")) is int and row["act_floor"] == context["floor"]
              and "round" in row and row["round"] is None
              and row.get("room_type") == "Shop" and "room_kind" in row and row["room_kind"] is None
              # LoseGold's pinned cause is nullable; only GainGold has a bool.
              and "was_stolen_back" in row and row["was_stolen_back"] is None
              and all(k in row and row[k] is None for k in ("actor_ref", "actor_kind", "actor_slot",
                                                          "cause_ref", "cause_kind")),
              "native debit provenance mismatch")
        old_relics = before["autospire"]["relics"]
        relics = state["autospire"].get("relics", [])
        check(len(relics) == len(old_relics) + 1 and _same_typed(relics[:-1], old_relics)
              and relics[-1].get("kind") == "RELIC.MEMBERSHIP_CARD"
              and type(relics[-1].get("ref")) is str and bool(relics[-1]["ref"])
              and relics[-1]["ref"] not in {r["ref"] for r in old_relics}, "native relic acquisition mismatch")
        check(state.get("decision") == "shop" and not state["autospire"].get("prompt")
              and state["player"]["gold"] == buy["gold_on_hand"]
              and not any(c.get("ref") == self.choice_ref for c in state["autospire"].get("choices", [])),
              "native purchase did not complete")
        check(type(state["player"].get("gold")) is int
              and _same_typed({k: v for k, v in before["player"].items() if k not in {"gold", "relics"}},
                              {k: v for k, v in state["player"].items() if k not in {"gold", "relics"}})
              and all(_same_typed(before["autospire"].get(k), state["autospire"].get(k))
                      for k in ("character", "cards", "potions", "effects", "enemies", "rewards", "pets", "orbs", "stars",
                                "orb_slots", "player_turn"))
              and _same_typed({k: v for k, v in evidence.items() if k != "gold_changes"},
                              {k: v for k, v in old.items() if k != "gold_changes"}),
              "unrecorded purchase side effect")
        return {"sequence": buy["s"], "room_sequence": self.room_sequence, "choice_ref": self.choice_ref,
                "cost": self.cost, "recorded_cost_current": buy["cost_current"],
                "gold_before": before["player"]["gold"], "gold_after": buy["gold_on_hand"],
                "gold_cursor": len(prior), "relic_ref": relics[-1]["ref"],
                "origin": "native_membership_purchase_before_discounted_receipt"}

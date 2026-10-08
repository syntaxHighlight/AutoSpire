"""Bounded native-game diagnostics for visible-only crystal sphere control."""

from collections import Counter
from typing import Any

from autospire.game.wire import ProtocolError


def crystal_budget(state: dict[str, Any]) -> int:
    values = [choice.get("stats", {}).get("divinations_remaining")
              for choice in state["autospire"].get("choices", [])]
    if not values or any(type(value) not in (int, str) for value in values):
        raise ProtocolError("missing crystal sphere budget")
    try:
        budgets = {int(value) for value in values}
    except ValueError as error:
        raise ProtocolError("invalid crystal sphere budget") from error
    if len(budgets) != 1 or not 1 <= next(iter(budgets)) <= 6:
        raise ProtocolError("invalid or inconsistent crystal sphere budget")
    return next(iter(budgets))


def room_identity(state: dict[str, Any]) -> tuple[Any, ...]:
    context = state["context"]
    return context.get("act"), context.get("floor"), context.get("room_type")


def visible_inventory(state: dict[str, Any]) -> dict[str, Any]:
    """Read held inventory, never offered rewards or hidden grid items."""
    extension = state["autospire"]
    cards = Counter((card["kind"], card.get("upgrade", 0))
                    for card in extension.get("cards", []) if card.get("zone") == "deck")
    return {
        "gold": state["player"]["gold"], "hp": state["player"]["hp"],
        "cards": cards,
        "relics": Counter(relic["kind"] for relic in extension.get("relics", [])),
        "potions": Counter(potion["kind"] for potion in extension.get("potions", [])),
    }


def inventory_delta(before: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    current = visible_inventory(state)
    summary: dict[str, Any] = {
        "measurement": "net_visible_inventory_delta",
        "gold_delta": current["gold"] - before["gold"],
        "hp_delta": current["hp"] - before["hp"],
    }
    for kind in ("cards", "relics", "potions"):
        old, new = before[kind], current[kind]
        changes = []
        for key in sorted(old.keys() | new.keys()):
            delta = new[key] - old[key]
            if delta:
                entry = ({"kind": key[0], "upgrade": key[1]} if kind == "cards"
                         else {"kind": key})
                changes.append({**entry, "delta": delta})
        summary[kind + "_delta"] = changes
        summary[kind + "_added"] = sum(max(0, entry["delta"]) for entry in changes)
        summary[kind + "_removed"] = sum(max(0, -entry["delta"]) for entry in changes)
    return summary

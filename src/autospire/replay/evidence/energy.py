"""Prove reversible native energy changes while a source balance is unanchored.

This validates evidence only. It never supplies a balance to the engine or
clears the caller's unresolved flag; a later source anchor must do that.
"""

from collections.abc import Mapping
from decimal import Decimal, InvalidOperation, localcontext
from typing import Any

# PlayerCombatState.GainEnergy/LoseEnergy limits on the pinned native build.
_MAX_ENERGY = 999_999_999


def require_energy_idle(state: Mapping[str, Any]) -> None:
    """An absolute energy operation cannot still be waiting on a choice."""
    evidence = state.get("replay_evidence", {})
    if evidence.get("energy_history_version") != 1:
        raise ValueError("missing native energy history evidence")
    if evidence.get("pending_energy_sets") != []:
        raise ValueError("pending native absolute energy operation")


def _integer(value: Any, description: str) -> int:
    if type(value) is not int or not 0 <= value <= _MAX_ENERGY:
        raise ValueError(f"invalid native energy {description}")
    return value


def validate_source_energy_change(
    state: Mapping[str, Any], event: Mapping[str, Any], *, start_cursor: int,
) -> int:
    """Bind each explicit source change to one observed write, in source order.

    Native changes may be missing from older recorder builds. Explicit changes
    may not be invented, repeated, or contradicted and then hidden by a later
    absolute payment anchor. A source write can precede the final native state.
    """
    require_energy_idle(state)
    evidence = state["replay_evidence"]
    history = evidence.get("energy_changes")
    if (not isinstance(history, list) or type(start_cursor) is not int
            or not 0 <= start_cursor < len(history)):
        raise ValueError("missing native energy anchor write")
    if (type(event.get("d")) is not int or event["d"] == 0
            or type(event.get("energy")) is not int or event.get("mine", True) is not True
            or event.get("src") is not None):
        raise ValueError("invalid source energy change")
    matches = []
    for cursor, entry in enumerate(history[start_cursor:], start=start_cursor):
        if (not isinstance(entry, dict) or entry.get("cursor") != cursor
                or entry.get("operation") not in {"gain_energy", "lose_energy"}):
            raise ValueError("non-additive native energy anchor window")
        if (entry.get("delta") == event["d"] and entry.get("after") == event["energy"]
                and entry.get("before") == event["energy"] - event["d"]
                and all(entry.get(k) == event.get(k) for k in ("act", "floor"))):
            matches.append(cursor)
    if len(matches) != 1:
        raise ValueError("source energy change absent or ambiguous in native history")
    return matches[0] + 1


def validate_energy_translation(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    character: str,
    act: int,
    floor: int,
) -> dict[str, int]:
    """Accept only a sequence with a unique inverse on integer energy balances.

    In particular, a native loss landing exactly on zero is not sufficient:
    several smaller source balances could clamp to that same future anchor.
    Setter attempts and explicit set/reset barriers are therefore significant
    even when no value changes. Async absolute setters must also be idle.
    """
    require_energy_idle(before)
    require_energy_idle(after)
    a, b = before["replay_evidence"], after["replay_evidence"]
    old, new = a.get("energy_changes"), b.get("energy_changes")
    player_ref = a.get("energy_player_ref")
    if (
        not isinstance(player_ref, str)
        or not player_ref
        or b.get("energy_player_ref") != player_ref
    ):
        raise ValueError("native energy player identity changed")
    identities = {"player_ref": player_ref}
    for field in ("pcs_ref", "combat_ref"):
        identity = a.get("energy_" + field)
        if not isinstance(identity, str) or not identity or b.get("energy_" + field) != identity:
            raise ValueError("native energy combat identity changed")
        identities[field] = identity
    if not isinstance(old, list) or not isinstance(new, list) or new[: len(old)] != old:
        raise ValueError("native energy history changed")
    balance = initial = _integer(before.get("energy"), "initial balance")
    final = _integer(after.get("energy"), "final balance")
    round_number = before.get("round")
    if type(round_number) is not int or after.get("round") != round_number:
        raise ValueError("native energy action crossed round boundary")
    for cursor, entry in enumerate(new[len(old) :], start=len(old)):
        if not isinstance(entry, dict) or entry.get("operation") not in {
            "gain_energy",
            "lose_energy",
        }:
            raise ValueError("non-additive native energy operation")
        if (
            type(entry.get("cursor")) is not int
            or entry["cursor"] != cursor
            or any(entry.get(k) != v for k, v in identities.items())
            or entry.get("player_kind") != "CHARACTER." + character
            or any(
                type(entry.get(k)) is not int or entry[k] != v
                for k, v in (("act", act), ("floor", floor), ("round", round_number))
            )
        ):
            raise ValueError("unbound native energy change")
        if _integer(entry.get("before"), "write start") != balance:
            raise ValueError("native energy balance chain changed")
        value = entry.get("requested")
        if not isinstance(value, str):
            raise ValueError("invalid native energy requested amount")
        try:
            amount = Decimal(str(value))
        except InvalidOperation as error:
            raise ValueError("invalid native energy requested amount") from error
        if not amount.is_finite() or amount < 0:
            raise ValueError("invalid native energy requested amount")
        with localcontext() as context:
            context.prec = 60  # Mathematical sum; CLR rounding discrepancies reject below.
            raw = Decimal(balance) + (amount if entry["operation"] == "gain_energy" else -amount)
        # Integer truncation is a translation in the interior, but clamp edges
        # destroy uniqueness even when this native execution hit them exactly.
        if not 0 < raw < _MAX_ENERGY:
            raise ValueError("native energy operation reached clamp boundary")
        target = int(raw)
        if not 0 < target < _MAX_ENERGY:
            raise ValueError("native energy operation reached clamp boundary")
        if (
            _integer(entry.get("after"), "write end") != target
            or type(entry.get("delta")) is not int
            or entry["delta"] != target - balance
        ):
            raise ValueError("native energy operation differs from requested translation")
        balance = target
    if balance != final:
        raise ValueError("native energy changes do not explain final balance")
    return {
        "before": initial,
        "after": final,
        "delta": final - initial,
        "start_cursor": len(old),
        "end_cursor": len(new),
    }

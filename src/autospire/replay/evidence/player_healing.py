"""Match recorder Heal prefixes to native requests and their owned field writes."""

from decimal import Decimal, InvalidOperation

from autospire.replay.evidence.blocked_auto import _same


def _require(ok, message):
    if not ok:
        raise ValueError("native player healing: " + message)


def _suffix(before, after, version, history):
    old, new = before.get("replay_evidence", {}), after.get("replay_evidence", {})
    _require(type(old.get(version)) is int and old[version] == 1
             and type(new.get(version)) is int and new[version] == 1,
             "missing operation evidence")
    prior, rows = old.get(history), new.get(history)
    _require(type(prior) is list and type(rows) is list and len(rows) >= len(prior)
             and _same(rows[:len(prior)], prior), "operation history prefix changed")
    return prior, rows[len(prior):]


def prove_player_heal(before, after, source, *, player_kind, maximum=None, exact=False):
    """The first new Heal belongs to this input; listeners cannot lend a write.

    A native receipt carries the real decimal request. Integer serialization
    belongs to the recorder format adapter here, not the simulation engine.
    UI previews and conversion-side clamping do not participate in the proof.
    """
    prior, suffix = _suffix(before, after, "player_heal_history_version", "player_heals")
    _require(bool(suffix) and (not exact or len(suffix) == 1), "missing or extra Heal request")
    heal = suffix[0]
    _require(type(heal) is dict, "invalid Heal receipt")
    for key in ("cursor", "before", "after", "max_hp",
                "hp_cursor", "max_hp_cursor", "act", "floor", "act_floor"):
        _require(type(heal.get(key)) is int, "invalid Heal receipt field: " + key)
    _require(type(heal.get("requested")) is str, "invalid native request")
    try:
        requested = Decimal(heal["requested"])
    except InvalidOperation:
        requested = Decimal("NaN")
    _require(requested.is_finite() and requested > 0, "invalid native request")
    proposed_delta = int(requested)
    old_hp, writes = _suffix(before, after, "player_hp_history_version", "player_hp_changes")
    old_max, max_writes = _suffix(before, after, "player_max_hp_history_version", "player_max_hp_changes")
    player_ref = heal.get("player_ref")
    _require(type(player_ref) is str and bool(player_ref)
             and before.get("replay_evidence", {}).get("energy_player_ref") == player_ref
             and after.get("replay_evidence", {}).get("energy_player_ref") == player_ref
             and heal.get("player_kind") == player_kind
             and all(row.get("player_ref") == player_ref for row in old_hp)
             and heal["cursor"] == len(prior) and heal.get("operation") == "heal_internal"
             and heal.get("status") == "completed" and heal.get("entered_setter") is True
             and heal["before"] == before["player"]["hp"]
             and heal["hp_cursor"] == len(old_hp)
             and 0 <= heal["before"] <= heal["max_hp"]
             and 0 <= heal["after"] <= heal["max_hp"]
             and (maximum is None or heal["max_hp"] == maximum), "Heal request owner mismatch")
    if maximum is not None:
        _require(not max_writes and heal["max_hp_cursor"] == len(old_max),
                 "unsupported maximum HP changes during Heal input")
    _require(all(type(source.get(key)) is int for key in ("d", "hp", "act", "floor"))
             and source.get("src") == "heal" and source["d"] > 0
             and source["d"] == proposed_delta
             and source["hp"] == heal["before"] + source["d"]
             and all(source[key] == heal[key] for key in ("act", "floor")),
             "source request mismatch")
    _require("write_cursor" in heal, "missing setter receipt")
    if heal["write_cursor"] is None:
        _require(heal["after"] == heal["before"] and (not exact or not writes),
                 "unproved no-op Heal")
    else:
        _require(type(heal["write_cursor"]) is int and heal["write_cursor"] == len(old_hp)
                 and bool(writes) and (not exact or len(writes) == 1), "Heal write cursor mismatch")
        row = writes[0]
        _require(type(row) is dict
                 and all(type(row.get(k)) is int for k in ("cursor", "before", "after", "delta"))
                 and row["cursor"] == heal["write_cursor"]
                 and row["before"] == heal["before"] and row["after"] == heal["after"]
                 and row["delta"] == heal["after"] - heal["before"]
                 and row["delta"] > 0
                 and all(_same(row.get(k), heal.get(k)) for k in (
                     "player_ref", "player_kind", "act", "floor", "act_floor", "room_type", "room_kind", "round")),
                 "Heal field write mismatch")
    return heal


def prove_max_hp_change(before, after, heal, *, maximum):
    prior, suffix = _suffix(before, after, "player_max_hp_history_version", "player_max_hp_changes")
    _require(len(suffix) == 1 and type(suffix[0]) is dict, "missing or extra maximum HP write")
    row = suffix[0]
    _require(all(type(row.get(k)) is int for k in (
        "cursor", "before", "after", "delta", "hp_cursor", "act", "floor", "act_floor"))
        and row["cursor"] == len(prior) and heal["max_hp_cursor"] == len(prior) + 1
        and row["hp_cursor"] == heal["hp_cursor"]
        and row["before"] == maximum == before["player"]["max_hp"]
        and row["after"] == heal["max_hp"] == after["player"]["max_hp"]
        and row["delta"] == row["after"] - row["before"] and row["delta"] > 0
        and all(_same(row.get(k), heal.get(k)) for k in (
            "player_ref", "player_kind", "act", "floor", "act_floor", "room_type", "room_kind", "round")),
        "maximum HP write owner mismatch")
    return row["after"]

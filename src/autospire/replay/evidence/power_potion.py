"""Prove legacy player-buff potion input before its recorded power callbacks."""
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal

from autospire.replay.evidence.creatures import match_creature_event
from autospire.replay.evidence.potion_input import (
    resolve_potion_input,
    validate_potion_history_changes,
    validate_potion_removal,
    validate_potion_resources,
)
from autospire.replay.evidence.potion_marker import validate_simple_player_potion_marker

_POWERS = {
    "STRENGTH_POTION": ("STRENGTH_POWER",),
    "DEXTERITY_POTION": ("DEXTERITY_POWER",),
    "FLEX_POTION": ("STRENGTH_POWER", "FLEX_POTION_POWER"),
    "SPEED_POTION": ("DEXTERITY_POWER", "SPEED_POTION_POWER"),
    "REGEN_POTION": ("REGEN_POWER",),
    "RADIANT_TINCTURE": ("RADIANCE_POWER",),
    "HEART_OF_IRON": ("PLATING_POWER",),
    "LIQUID_BRONZE": ("THORNS_POWER",),
    "AMBERGRIS": ("AMBERGRIS_POWER",),
    "DUPLICATOR": ("DUPLICATION_POWER",),
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class LegacyPowerPotion:
    potion_ref: str
    potion_kind: str
    potion_index: int
    trace: tuple


def plan_legacy_power_potion(logs, index, *, recorder_version, character, state, room, expected_potions):
    """Caller must first prove all effects of the preceding native input consumed."""
    if recorder_version != 6 or state.get("decision") != "combat_play" or logs[index].get("t") != "power":
        return None
    matched = []
    for kind, powers in _POWERS.items():
        trace = logs[index:index + len(powers) + 1]
        if (len(trace) == len(powers) + 1 and trace[-1].get("t") == "potion_used"
                and trace[-1].get("id") == kind
                and tuple(e.get("id") for e in trace[:-1]) == powers
                and all(e.get("t") == "power" for e in trace[:-1])):
            matched.append((kind, trace))
    if not matched:
        return None
    _require(len(matched) == 1 and room is not None and room.get("kind") == "combat" and "round" in state,
             "ambiguous legacy power potion boundary")
    kind, trace = matched[0]
    _require(all(type(e.get("s")) is int and e["s"] == trace[0]["s"] + i
                 and all(type(e.get(k)) is int and e[k] == room.get(k) for k in ("act", "floor"))
                 for i, e in enumerate(trace)), "legacy power potion source order mismatch")
    _require(all(e.get("src") == "player" and e.get("tgt") == character
                 and e.get("src_cid") is None and e.get("tgt_cid") is None
                 and type(e.get("n")) is int and e["n"] > 0 for e in trace[:-1])
             and len({e["n"] for e in trace[:-1]}) == 1
             and not any(k in trace[-1] for k in ("target", "target_cid", "target_ref")),
             "legacy power potion source effects mismatch")
    potion = resolve_potion_input(state, kind="POTION." + kind, expected_potions=expected_potions,
                                 target_type="AnyPlayer", label="legacy power potion")
    return LegacyPowerPotion(potion.ref, potion.kind, potion.index, tuple(deepcopy(trace)))


def validate_legacy_power_potion(plan, before, after):
    """Validate effects without consuming the converter's source callback cursor."""
    old, new = before["replay_evidence"], after["replay_evidence"]
    version = old.get("creature_history_version")
    _require(type(version) is int and version in {1, 2, 3}
             and type(new.get("creature_history_version")) is int
             and new.get("creature_history_version") == version
             and isinstance(old.get("creature_combat_ref"), str)
             and old["creature_combat_ref"] == new.get("creature_combat_ref")
             and isinstance(old.get("energy_player_ref"), str), "missing native power potion domain")
    if version == 3:
        _require(all(type(e.get("creature_death_transition_version")) is int
                     and e["creature_death_transition_version"] == 1
                     and e.get("pending_creature_death_transitions") == [] for e in (old, new)),
                 "missing or busy native power potion transition domain")
    a, b = old.get("creature_events"), new.get("creature_events")
    _require(isinstance(a, list) and isinstance(b, list) and b[:len(a)] == a
             and len(b) == len(a) + len(plan.trace) - 1, "legacy power potion native callback count mismatch")
    allowed = {"creature_events"}
    if validate_simple_player_potion_marker(before, after, potion_ref=plan.potion_ref, potion_kind=plan.potion_kind):
        allowed.add("potion_uses")
    validate_potion_history_changes(before, after, allowed=allowed, label="legacy power potion")
    expected = {e["ref"]: deepcopy(e) for e in before["autospire"]["effects"]}
    actual = {e["ref"]: e for e in after["autospire"]["effects"]}
    _require(len(expected) == len(before["autospire"]["effects"])
             and len(actual) == len(after["autospire"]["effects"]), "duplicate native power identity")
    for cursor, (source, row) in enumerate(zip(plan.trace[:-1], b[len(a):]), len(a)):
        _require(type(row.get("cursor")) is int and row["cursor"] == cursor
                 and row.get("combat_ref") == old["creature_combat_ref"]
                 and row.get("player_ref") == row.get("actor_ref") == row.get("target_ref") == old["energy_player_ref"]
                 and row.get("actor_is_player") is True and row.get("target_is_player") is True
                 and row.get("round") == before.get("round"), "legacy power potion callback domain mismatch")
        match_creature_event(source, row, {})
        ref = row.get("power_ref")
        _require(isinstance(ref, str) and bool(ref), "missing native power identity")
        prior = expected.get(ref)
        _require(prior is None or (prior["kind"] == row["power_kind"] and prior["owner"] == "player"),
                 "legacy power potion changed power identity")
        amount = (prior["amount"] if prior else 0) + source["n"]
        _require(Decimal(row["delta"]) == source["n"] and Decimal(row["amount_after"]) == amount,
                 "legacy power potion amount mismatch")
        if amount == 0 and ref not in actual:
            expected.pop(ref, None)
        else:
            effect = actual.get(ref)
            _require(effect is not None and effect.get("kind") == row["power_kind"]
                     and effect.get("owner") == "player" and effect.get("amount") == amount,
                     "legacy power potion final effect mismatch")
            _require(prior is None or {k: v for k, v in prior.items() if k != "amount"}
                     == {k: v for k, v in effect.items() if k != "amount"},
                     "legacy power potion changed existing power metadata")
            expected[ref] = effect
    _require(expected == actual, "legacy power potion changed unrelated powers")
    validate_potion_removal(before, after, potion_ref=plan.potion_ref,
                           potion_kind=plan.potion_kind, potion_index=plan.potion_index,
                           label="legacy power potion")
    validate_potion_resources(before, after,
                             public_fields=("energy", "max_energy", "stars", "enemies"),
                             canonical_fields=("cards", "enemies", "relics", "stars"),
                             label="legacy power potion")
    _require(before.get("decision") == after.get("decision") == "combat_play"
             and before["autospire"].get("rewards") == after["autospire"].get("rewards"),
             "legacy power potion changed unrelated state")

"""Validate a legacy energy-potion completion as an actual native input.

The caller must establish that no potion_start already consumed this completion.
The native action remains the sole producer of energy and inventory changes.
"""
from dataclasses import dataclass

from autospire.replay.evidence.energy import validate_energy_translation
from autospire.replay.evidence.potion_input import (
    resolve_potion_input,
    validate_potion_history_changes,
    validate_potion_removal,
    validate_potion_resources,
)
from autospire.replay.evidence.potion_marker import validate_simple_player_potion_marker


def _require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class LegacyEnergyPotion:
    sequence: int
    act: int
    floor: int
    potion_ref: str
    potion_index: int


def plan_legacy_energy_potion(event, *, recorder_version, state, room, expected_potions):
    if recorder_version != 6 or event.get("t") != "potion_used" or event.get("id") != "ENERGY_POTION":
        return None
    _require(state.get("decision") == "combat_play" and "round" in state
             and room is not None and room.get("kind") == "combat",
             "legacy energy potion outside combat")
    _require(type(event.get("s")) is int
             and all(type(event.get(key)) is int and event[key] == room.get(key) for key in ("act", "floor"))
             and not any(key in event for key in ("target", "target_cid", "target_ref")),
             "legacy energy potion source mismatch")
    potion = resolve_potion_input(state, kind="POTION.ENERGY_POTION", expected_potions=expected_potions,
                                 target_type="AnyPlayer", label="legacy energy potion")
    return LegacyEnergyPotion(event["s"], event["act"], event["floor"], potion.ref, potion.index)


def validate_legacy_energy_potion(plan, before, after, *, character):
    required = {"cards", "enemies", "relics", "effects", "stars", "potions"}
    _require(all(required <= state["autospire"].keys() for state in (before, after)),
             "missing legacy energy potion canonical state")
    _require(before.get("decision") == after.get("decision") == "combat_play"
             and before.get("round") == after.get("round")
             and before.get("context") == after.get("context"), "legacy energy potion boundary changed")
    validate_potion_removal(before, after, potion_ref=plan.potion_ref,
                           potion_kind="POTION.ENERGY_POTION", potion_index=plan.potion_index,
                           label="legacy energy potion")
    validate_potion_resources(before, after,
                             public_fields=("enemies", "player_powers", "max_energy", "stars"),
                             canonical_fields=("enemies", "relics", "effects", "stars"),
                             label="legacy energy potion")
    _require(before["autospire"].get("rewards") == after["autospire"].get("rewards")
             and [{k: v for k, v in card.items() if k != "can_play"} for card in before["autospire"]["cards"]]
             == [{k: v for k, v in card.items() if k != "can_play"} for card in after["autospire"]["cards"]],
             "legacy energy potion changed unrelated state")
    validate_energy_translation(before, after, character=character, act=plan.act, floor=plan.floor)
    allowed = {"energy_changes"}
    if validate_simple_player_potion_marker(before, after, potion_ref=plan.potion_ref,
                                           potion_kind="POTION.ENERGY_POTION"):
        allowed.add("potion_uses")
    validate_potion_history_changes(before, after, allowed=allowed, label="legacy energy potion")
    old = before["replay_evidence"]["energy_changes"]
    new = after["replay_evidence"]["energy_changes"]
    _require(len(new) == len(old) + 1 and new[-1].get("operation") == "gain_energy"
             and new[-1].get("delta", 0) > 0, "legacy energy potion lacks one native gain")

"""Prove legacy potion inputs logged only after their card-selection effects.

The caller executes native actions and consumes ordinary selection/generation
histories. This adapter never supplies cards, RNG state, or invented observations.
"""
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from autospire.game.actions import ActionSpace
from autospire.replay.evidence.potion_input import (
    resolve_potion_input,
    validate_potion_history_changes,
    validate_potion_removal,
    validate_potion_resources,
)
from autospire.replay.evidence.potion_marker import validate_simple_player_potion_marker
from autospire.replay.evidence.source_inputs import classify_source

_SUPPORTED = {"ATTACK_POTION", "SKILL_POTION", "COLORLESS_POTION", "POWER_POTION"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def selection_potion_completion(logs, index, *, recorder_version, state, room):
    """Find a recorded use after this pick, without crossing another input.

    The marker identifies the potion; the native prompt and consumed histories
    must subsequently prove that this selection actually belongs to it.
    """
    if (recorder_version != 6 or state.get('decision') != 'combat_play'
            or 'round' not in state or room is None or room.get('kind') != 'combat'):
        return None
    pick = logs[index]
    if classify_source(pick, index).kind != 'selection':
        return None
    for position in range(index + 1, len(logs)):
        row = logs[position]
        record = classify_source(row, position)
        if (record.role != 'effect' or row.get('t') in {'turn', 'end_turn'}
                or any(type(row.get(k)) is not int or row[k] != room.get(k)
                       for k in ('act', 'floor'))):
            return None
        if row.get('t') == 'potion_used':
            _require(isinstance(row.get('id'), str) and bool(row['id']),
                     'missing recorded selection potion kind')
            _require(all(type(pick.get(k)) is int and pick[k] == room.get(k)
                         for k in ('act', 'floor')),
                     'recorded selection potion source location mismatch')
            return position
    return None


def validate_recorded_selection_potion(before, after, potion):
    """Normal consumers own the effects; prove their exact potion boundary."""
    validate_potion_removal(before, after, potion_ref=potion['ref'], potion_kind=potion['kind'],
                           potion_index=potion['index'], label='recorded selection potion')
    _require(validate_simple_player_potion_marker(
        before, after, potion_ref=potion['ref'], potion_kind=potion['kind']),
        'missing recorded selection potion native marker')
    validate_potion_history_changes(
        before, after,
        allowed={'potion_uses', 'selections', 'generated_cards', 'drawn_cards',
                 'played_cards', 'card_departures', 'creature_events'},
        label='recorded selection potion',
    )
    _require(len(after['replay_evidence']['selections'])
             == len(before['replay_evidence']['selections']) + 1,
             'recorded selection potion native selection count mismatch')


@dataclass(frozen=True)
class LegacyPotionSelection:
    source_sequence: int
    generate_sequence: int
    completion_sequence: int
    room_sequence: int
    act: int
    floor: int
    source_card_id: int
    card_kind: str
    upgrade: int
    potion_kind: str
    potion_ref: str
    potion_index: int

    def provenance(self) -> dict[str, Any]:
        return {**self.__dict__, "origin": "v6_potion_before_selection"}


def plan_legacy_potion_selection(
    logs: Sequence[Mapping[str, Any]], index: int, *, recorder_version: int,
    state: Mapping[str, Any], room: Mapping[str, Any] | None,
    expected_potions: Counter[str], known_card_ids: set[int],
) -> LegacyPotionSelection | None:
    if recorder_version != 6 or state.get("decision") != "combat_play" or index + 2 >= len(logs):
        return None
    pick, generated, used = logs[index:index + 3]
    if (pick.get("t") != "pick" or pick.get("selector") != "human"
            or generated.get("t") != "generate" or used.get("t") != "potion_used"
            or used.get("id") not in _SUPPORTED):
        return None
    _require(room is not None and room.get("kind") == "combat" and "round" in state,
             "legacy potion selection outside combat room")
    assert room is not None
    _require(all(type(event.get(k)) is int and event[k] == room.get(k)
                 for event in (pick, generated, used) for k in ("act", "floor")),
             "legacy potion selection crossed room location")
    _require(all(type(event.get("s")) is int for event in (pick, generated, used))
             and generated["s"] == pick["s"] + 1 and used["s"] == pick["s"] + 2,
             "legacy potion selection source order mismatch")
    cards = pick.get("cards", [])
    _require(type(pick.get("n_picked")) is int and pick["n_picked"] == len(cards) == 1,
             "legacy potion selection count mismatch")
    card = cards[0]
    _require(type(card.get("c")) is int and card["c"] > 0 and card["c"] not in known_card_ids
             and isinstance(card.get("id"), str) and bool(card["id"])
             and type(card.get("up", 0)) is int and card.get("up", 0) >= 0
             and generated.get("c") == card["c"] and generated.get("id") == card["id"],
             "legacy potion generated identity mismatch")
    _require(not any(key in event for event in (pick, generated, used)
                     for key in ("target", "target_cid", "target_ref")),
             "unsupported legacy potion selection target")
    potion = resolve_potion_input(state, kind="POTION." + used["id"], expected_potions=expected_potions,
                                 target_type="AnyPlayer", label="legacy potion selection")
    return LegacyPotionSelection(pick["s"], generated["s"], used["s"], room["s"], pick["act"], pick["floor"],
                                 card["c"], "CARD." + card["id"], card.get("up", 0), "POTION." + used["id"],
                                 potion.ref, potion.index)


def _same_resources(before: Mapping[str, Any], after: Mapping[str, Any]) -> None:
    _require("stars" in before["autospire"] and "stars" in after["autospire"]
             and before["autospire"]["stars"] == after["autospire"]["stars"],
             "legacy potion changed or missing canonical stars")
    validate_potion_resources(before, after,
                             public_fields=("energy", "max_energy", "enemies"),
                             canonical_fields=("relics", "effects", "enemies", "stars"),
                             label="legacy potion")
    _require(before["autospire"].get("rewards") == after["autospire"].get("rewards"),
             "legacy potion changed unrelated resources")
    # Native card_select omits the display-only player_powers field. The
    # canonical effects remain available and were compared above; explicit
    # display contradictions still fail, and combat_play restores this field.
    # The prompt omits Regent's stars too. This omission is provisional:
    # validate_legacy_potion_selection checks the restored combat response
    # against this same pre-use snapshot before accepting any source completion.
    _require((after.get("decision") == "card_select" and "stars" not in after)
             or before.get("stars") == after.get("stars"),
             "legacy potion changed stars")
    _require((after.get("decision") == "card_select" and "player_powers" not in after)
             or before.get("player_powers") == after.get("player_powers"),
             "legacy potion changed player powers")
    _require("effects" in before["autospire"] and "effects" in after["autospire"],
             "missing legacy potion native effects")
    after_cards = {c["ref"]: c for c in after["autospire"]["cards"]}
    _require(all(after_cards.get(c["ref"]) == c for c in before["autospire"]["cards"]),
             "legacy potion changed existing card")


def _removed_inventory(plan: LegacyPotionSelection, before: Mapping[str, Any], after: Mapping[str, Any]) -> None:
    validate_potion_removal(before, after, potion_ref=plan.potion_ref,
                           potion_kind=plan.potion_kind, potion_index=plan.potion_index,
                           label="legacy potion")


def _histories(state: Mapping[str, Any]) -> dict[str, list[Any]]:
    evidence = state.get("replay_evidence", {})
    _require(isinstance(evidence.get("selections"), list) and isinstance(evidence.get("generated_cards"), list),
             "missing legacy potion native histories")
    return {key: value for key, value in evidence.items() if isinstance(value, list)}


def validate_legacy_potion_prompt(
    plan: LegacyPotionSelection, before: Mapping[str, Any], after: Mapping[str, Any],
) -> str:
    _same_resources(before, after)
    _removed_inventory(plan, before, after)
    validate_potion_history_changes(before, after, allowed=set(), label="legacy potion")
    prompt = after["autospire"].get("prompt") or {}
    _require(after.get("decision") == "card_select" and prompt.get("kind") == "card_select"
             and prompt.get("source") == plan.potion_kind and prompt.get("min_select") in (0, 1)
             and type(prompt.get("min_select")) is int and prompt.get("max_select") == 1
             and type(prompt.get("max_select")) is int and prompt.get("cancelable") is False,
             "legacy potion native prompt mismatch")
    space = ActionSpace.from_response(dict(after))
    _require(space.selection is not None, "missing legacy potion native selection")
    assert space.selection is not None
    prior_refs = {c["ref"] for c in before["autospire"]["cards"]}
    added = [c for c in after["autospire"]["cards"] if c["ref"] not in prior_refs]
    _require({c["ref"] for c in added} == set(space.selection.candidates)
             and len(added) == len(space.selection.candidates)
             and all(c["zone"] == "offer" for c in added),
             "legacy potion unmatched offered instance")
    matches = [card for card in after["autospire"]["cards"]
               if card["ref"] in space.selection.candidates and card["kind"] == plan.card_kind
               and card["upgrade"] == plan.upgrade]
    _require(len(matches) == 1, "ambiguous legacy potion selected card")
    _require(matches[0]["ref"] not in {c["ref"] for c in before["autospire"]["cards"]},
             "legacy potion offered existing instance")
    return str(matches[0]["ref"])


def validate_legacy_potion_selection(
    plan: LegacyPotionSelection, before: Mapping[str, Any], after: Mapping[str, Any], *, selected_ref: str,
) -> None:
    _same_resources(before, after)
    _removed_inventory(plan, before, after)
    _require(after.get("decision") == "combat_play", "legacy potion selection unfinished")
    old, new = _histories(before), _histories(after)
    _require(set(old) == set(new), "legacy potion history capability changed")
    allowed = {"selections", "generated_cards"}
    if validate_simple_player_potion_marker(before, after, potion_ref=plan.potion_ref, potion_kind=plan.potion_kind):
        allowed.add("potion_uses")
    validate_potion_history_changes(before, after, allowed=allowed, label="legacy potion")
    selected = [{"ref": selected_ref, "kind": plan.card_kind, "upgrade": plan.upgrade}]
    choices = new["selections"]
    generated = new["generated_cards"]
    _require(choices[:len(old["selections"])] == old["selections"] and len(choices) == len(old["selections"]) + 1
             and [{k: card.get(k) for k in ("ref", "kind", "upgrade")} for card in choices[-1]] == selected,
             "legacy potion native selection mismatch")
    _require(generated[:len(old["generated_cards"])] == old["generated_cards"]
             and len(generated) == len(old["generated_cards"]) + 1
             and generated[-1].get("ref") == selected_ref and generated[-1].get("kind") == plan.card_kind,
             "legacy potion native generation mismatch")
    prior_refs = {c["ref"] for c in before["autospire"]["cards"]}
    _require([c["ref"] for c in after["autospire"]["cards"] if c["ref"] not in prior_refs] == [selected_ref],
             "legacy potion unmatched generated instance")
    actual = [c for c in after["autospire"]["cards"] if c["ref"] == selected_ref]
    _require(len(actual) == 1 and actual[0]["kind"] == plan.card_kind and actual[0]["upgrade"] == plan.upgrade
             and actual[0]["zone"] in {"hand", "discard"}, "legacy potion generated card missing")

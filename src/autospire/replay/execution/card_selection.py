"""Consume human card selections across combat and noncombat prompts.

Prompt identity and candidate matching belong to one local offer. Engine
commands, evidence consumption, and source adapters run in their original order;
completed native choices take precedence over a newer nested prompt.
"""

from dataclasses import dataclass
from typing import Any

from autospire.game.actions import ActionSpace
from autospire.replay.evidence.source_cards import (
    closed_deck_selection_decline,
    deck_pick_indices,
    track_selected_combat_cards,
    validate_declined_deck_offer,
)
from autospire.replay.evidence.source_rewards import reward_completion

from .boundaries import native_effects_drained
from .input_choices import CandidateEnumerationBudget, choose_input
from .noncombat_inputs import InputCommand
from .restart_planning import ordered_deck_bindings


@dataclass(frozen=True)
class SelectionOffer:
    candidates: dict[str, int]
    cards: tuple[dict[str, Any], ...]
    combat: bool
    deck: bool

    @classmethod
    def from_state(cls, state, selection):
        cards = tuple(state["autospire"]["cards"])
        deck_refs = {card["ref"] for card in cards if card["zone"] == "deck"}
        return cls(
            candidates=dict(selection.candidates),
            cards=cards,
            combat="round" in state,
            deck=all(ref in deck_refs for ref in selection.candidates),
        )

    def pick_combinations(self, picked_cards, resolve_card, check, bindings=None):
        groups = []
        source_ids = set()
        for picked in picked_cards:
            check(
                type(picked.get("c")) is int
                and picked["c"] > 0
                and isinstance(picked.get("id"), str)
                and bool(picked["id"])
                and type(picked.get("up", 0)) is int
                and picked.get("up", 0) >= 0,
                "invalid picked card identity",
            )
            check(picked["c"] not in source_ids, "duplicate source card selection")
            source_ids.add(picked["c"])
            known = resolve_card(picked)
            candidates = [
                card
                for card in self.cards
                if card["ref"] in self.candidates
                and card["kind"] == "CARD." + picked["id"]
                and card["upgrade"] == picked.get("up", 0)
                and (known is None or card["ref"] == known)
                and all(
                    cid == picked["c"] or ref != card["ref"]
                    for cid, ref in (bindings or {}).items()
                )
            ]
            check(candidates, "picked card instance absent")
            groups.append(
                (picked["c"], sorted(candidates, key=lambda c: self.candidates[c["ref"]]))
            )

        budget = CandidateEnumerationBudget()

        def combinations(index, selected, used):
            budget.visit()
            if index == len(groups):
                yield tuple(selected)
                return
            cid, candidates = groups[index]
            for card in candidates:
                if card["ref"] in used:
                    continue
                yield from combinations(index + 1, [*selected, (cid, card)], used | {card["ref"]})

        return combinations(0, [], set())

    def match_deck_offer(self, pick, recorded_offer, *, bindings=None):
        indices = deck_pick_indices(
            pick, recorded_offer, self.candidates, self.cards, bindings=bindings
        )
        by_index = {index: ref for ref, index in self.candidates.items()}
        by_ref = {card["ref"]: card for card in self.cards}
        return (
            (picked["c"], by_ref[by_index[index]]) for picked, index in zip(pick["cards"], indices)
        )


def selection_input(run):
    if _consume_closed_decline(run):
        return True
    selections = run.state.get("replay_evidence", {}).get("selections", [])
    potion_plan = run.potions.selection_plan
    if (
        run.state["decision"] == "card_select"
        and "round" in run.state
        and run.selection_cursor < len(selections)
    ):
        # An automatic choice may already have opened a nested
        # prompt (Decisions, Decisions -> Quasar). This source
        # pick belongs to the oldest completed native selection,
        # not to the still-pending prompt now on screen.
        run.consume_pick(run.e, combat=True)
        run.checks["automatic_native_selection"] += 1
        run.checks["native_selection_before_nested_prompt"] += 1
        return True
    legacy_rest = None
    if (
        run.recorder_version == 6
        and run.state["decision"] == "rest_site"
        and run.started_rest is None
    ):
        legacy_rest = yield from run.start_legacy_rest_selection()
    if run.state["decision"] == "bundle_select":
        return (yield from _select_bundle(run))
    yield from _start_removal_reward(run)
    space = ActionSpace.from_response(run.state)
    if space.selection is None:
        return _consume_unprompted_selection(run)
    run.check(space.selection is not None, "pick without pending card selection")
    offer = SelectionOffer.from_state(run.state, space.selection)
    if offer.deck and (legacy_rest is None or run.e["n_picked"] != 0):
        run.deck.bind_deck_selection(run)
    run.check(
        type(run.e.get("n_picked")) is int and run.e["n_picked"] == len(run.e["cards"]),
        "pick count mismatch",
    )
    cancelled = run.e["n_picked"] == 0 and space.selection.cancelable
    typed = run.e.get("decision_type", "").startswith("deck_select_")
    source_bindings = None
    if cancelled:
        selected = []
    elif typed:
        if offer.deck and not offer.combat and getattr(run.deck, 'snapshot', None) is not None:
            run.check(type(run.deck.snapshot_sequence) is int
                      and run.deck.snapshot_sequence <= run.seq,
                      'deck selection snapshot follows source pick')
            run.deck.require_live_deck(run.deck.snapshot)
            source_bindings = ordered_deck_bindings(
                run.deck.snapshot, [card for card in offer.cards if card['zone'] == 'deck'],
                run.deck.bindings,
            )
        selected = list(
            offer.match_deck_offer(
                run.e, run.selection_offers.pop(run.e.get("decision_id"), None),
                bindings=source_bindings,
            )
        )
    else:
        resolve_card = (
            (lambda card: run.deck.deck_pick_ref(run, card))
            if offer.deck
            else lambda card: run.cm.get(card["c"])
        )
        run.check(
            space.selection.minimum <= len(run.e["cards"]) <= space.selection.maximum,
            "illegal selection prefix",
        )
        bindings = dict(run.cm)
        if offer.deck:
            bindings.update(getattr(run.deck, "bindings", {}))
        combinations = offer.pick_combinations(run.e["cards"], resolve_card, run.check, bindings)

        def legal_combinations():
            for combination in combinations:
                space.command(
                    ("select_cards", *(card["ref"] for _, card in combination), "finish"),
                    revision=space.revision,
                )
                yield combination

        selected = choose_input(
            run,
            "select_cards",
            legal_combinations(),
            key=lambda combination: tuple(offer.candidates[card["ref"]] for _, card in combination),
            message="ambiguous picked card instance",
        )
    refs = [card["ref"] for _, card in selected]
    run.check(len(set(refs)) == len(refs), "duplicate card selection")
    space.command(("select_cards", *refs, "finish"), revision=space.revision)
    if typed and offer.deck:
        existing = (source_bindings if source_bindings is not None
                    else {**run.cm, **getattr(run.deck, "bindings", {})})
        for picked, (_, card) in zip(run.e["cards"], selected):
            known = (source_bindings[picked['c']] if source_bindings is not None
                     else run.deck.deck_pick_ref(run, picked))
            run.check(
                (known is None or known == card["ref"])
                and all(cid == picked["c"] or ref != card["ref"] for cid, ref in existing.items()),
                "native deck offer identity mismatch",
            )
    if offer.deck:
        for cid, card in selected:
            run.deck.remember_deck_pick(run, cid, card["ref"])
    yield InputCommand(
        ("select_cards", *refs, "finish"), energy_neutral=True, parent=run.potions.selection_parent
    )
    if source_bindings is None:
        run.consume_pick(run.e, combat=offer.combat)
    else:
        run.consume_pick(run.e, combat=offer.combat, bindings=source_bindings)
    if cancelled:
        _complete_cancelled_selection(run)
    else:
        if typed:
            run.checks["deck_selection_offer"] += 1
        if "round" in run.state:
            track_selected_combat_cards(
                selected, run.state["autospire"]["cards"], run.cm, run.expected_hand
            )
            run.checks["selected_combat_card_transfer"] += len(selected)
        if potion_plan is not None:
            run.potions.complete_selection_pick(run, potion_plan)
    if legacy_rest is not None:
        run.complete_legacy_rest_selection(legacy_rest, selected)
    return True


def _consume_closed_decline(run):
    if run.state['decision'] not in {'rest_site', 'reward_screen'}:
        return False
    closure = closed_deck_selection_decline(run.logs, run.index)
    if closure is None:
        return False
    evidence = run.state.get('replay_evidence', {})
    selections = evidence.get('selections')
    if (not isinstance(selections, list) or run.selection_cursor != len(selections)
            or not native_effects_drained(run, include_noncombat_selection=True)):
        return False
    offer_index, pick_index, decline_index = closure
    offer = run.logs[offer_index]
    extension = run.state['autospire']
    space = ActionSpace.from_response(run.state)
    run.check(space.selection is None and extension.get('prompt') is None,
              'declined selection has pending native prompt')
    if run.state['decision'] == 'rest_site':
        option = 'SMITH' if offer['decision_type'] == 'deck_select_upgrade' else 'COOK'
        run.check(run.current_room is not None and run.current_room.get('kind') == 'restsite'
                  and any(choice.get('kind') == option and choice.get('context') == 'rest_site'
                          and ('choose_option', choice['ref']) in space.commands
                          for choice in extension.get('choices', [])),
                  'declined selection has no matching rest action')
    else:
        run.check(offer['decision_type'] == 'deck_select_remove'
                  and any(reward.get('kind') == 'card_removal'
                          and ('take_reward', reward['ref']) in space.commands
                          for reward in extension.get('rewards', [])),
                  'declined selection has no matching removal reward')
    run.deck.bind_deck_selection(run)
    validate_declined_deck_offer(offer, extension['cards'], {**run.cm, **run.deck.bindings})
    run.check(not any(receipt['pick_index'] == pick_index
                      for receipt in run.validated_selection_declines),
              'duplicate declined selection source')
    run.validated_selection_declines.append(dict(
        offer_index=offer_index, pick_index=pick_index, decline_index=decline_index,
        offer_sequence=offer['s'], pick_sequence=run.e['s'],
        decline_sequence=run.logs[decline_index]['s'], decision_id=offer['decision_id'],
        decision_type=offer['decision_type'], origin='closed_unsubmitted_deck_selection_decline',
    ))
    run.checks['closed_selection_decline'] += 1
    return True


def _select_bundle(run):
    observed = {c["ref"]: c for c in run.state["autospire"]["cards"]}
    signature = [("CARD." + c["id"], c.get("up", 0)) for c in run.e["cards"]]
    bundles = [
        b
        for b in run.state["autospire"]["prompt"]["candidates"]
        if [(observed[r]["kind"], observed[r]["upgrade"]) for r in b["cards"]] == signature
    ]
    run.check(run.e["n_picked"] == len(signature), "bundle selection mismatch")
    space = ActionSpace.from_response(run.state)
    for bundle in bundles:
        space.command(("select_bundle", bundle["ref"]), revision=space.revision)
    chosen = choose_input(
        run,
        "select_bundle",
        bundles,
        key=lambda bundle: (bundle["index"], tuple(signature)),
        message="bundle selection mismatch",
    )
    yield InputCommand(("select_bundle", chosen["ref"]))
    run.consume_pick(run.e)
    run.check(
        all(any(c["ref"] == ref for c in run.cards("deck")) for ref in chosen["cards"]),
        "selected bundle not added to deck",
    )
    run.checks["bundle_selection"] += 1
    return True


def _start_removal_reward(run):
    if (
        run.state["decision"] == "reward_screen"
        and run.e.get("decision_type") == "deck_select_remove"
    ):
        rewards = [r for r in run.state["autospire"]["rewards"] if r["kind"] == "card_removal"]
        completion = reward_completion(
            run.logs, run.index, "CardRemovalReward", run.e.get("decision_id")
        )
        run.check(
            len(rewards) == 1 and completion is not None,
            "card removal reward mismatch",
        )
        run.check(completion not in run.started_rewards, "duplicate reward start")
        run.started_rewards[completion] = rewards[0]
        yield InputCommand(
            ("take_reward", rewards[0]["ref"]),
            completion_index=next(
                i for i in range(run.index + 1, len(run.logs)) if run.logs[i]["s"] == completion
            ),
        )
        run.checks["card_removal_reward"] += 1


def _consume_unprompted_selection(run):
    if "selections" in run.state.get("replay_evidence", {}):
        run.consume_pick(run.e, combat="round" in run.state or run.inputs.last_action_combat)
        run.checks["automatic_native_selection"] += 1
        return True
    run.check(
        run.inputs.last_action_prefix is not None
        and run.inputs.last_action_prefix[0] == "play_card"
        and not run.inputs.forced_pick_consumed
        and not run.e.get("decision_type"),
        "pick without pending card selection",
    )
    available = {
        ref: c
        for ref, c in run.inputs.transition_cards.items()
        if c["zone"] == "hand" and ref != run.inputs.last_action_prefix[1]
    }
    picked_refs = [run.cm.get(c["c"]) for c in run.e["cards"]]
    run.check(
        run.e["n_picked"] == len(picked_refs) == len(available)
        and set(picked_refs) == set(available),
        "unverified automatic hand selection",
    )
    for picked, ref in zip(run.e["cards"], picked_refs):
        run.check(
            available[ref]["kind"] == "CARD." + picked["id"]
            and available[ref]["upgrade"] == picked.get("up", 0),
            "automatic selection card mismatch",
        )
    run.inputs.forced_pick_consumed = True
    run.checks["forced_hand_selection"] += 1
    return True


def _complete_cancelled_selection(run):
    if run.started_rest is not None:
        run.check(run.state["decision"] == "rest_site", "rest cancellation mismatch")
        run.started_rest = None
    if run.resources.removal_cost is not None:
        run.check(run.state["decision"] == "shop", "removal cancellation mismatch")
        run.resources.removal_cost = None
    run.checks["cancelled_selection"] += 1
    run.noncombat_inputs.complete_effects(run)


def consume_selection(run):
    return run.noncombat_inputs.consume_selection(run)

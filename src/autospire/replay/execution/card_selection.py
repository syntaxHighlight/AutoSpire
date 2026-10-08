"""Consume human card selections across combat and noncombat prompts.

Prompt identity and candidate matching belong to one local offer. Engine
commands, evidence consumption, and source adapters run in their original order;
completed native choices take precedence over a newer nested prompt.
"""

from dataclasses import dataclass
from typing import Any

from autospire.game.actions import ActionSpace
from autospire.replay.evidence.source_cards import deck_pick_indices, track_selected_combat_cards
from autospire.replay.evidence.source_rewards import reward_completion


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

    def match_picks(self, picked_cards, resolve_card, check):
        for picked in picked_cards:
            known = resolve_card(picked)
            candidates = [
                card
                for card in self.cards
                if card["ref"] in self.candidates
                and card["kind"] == "CARD." + picked["id"]
                and card["upgrade"] == picked.get("up", 0)
                and (known is None or card["ref"] == known)
            ]
            check(len(candidates) == 1, "ambiguous picked card instance")
            # Yield each proven identity before examining the next one. Deck
            # binding of an earlier pick constrains repeated source ids.
            yield picked["c"], candidates[0]


def consume_selection(run):
    selections = run.state.get("replay_evidence", {}).get("selections", [])
    potion_plan = run.potions.prepare_selection(run, selections)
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
    if (
        run.recorder_version == 6
        and run.state["decision"] == "rest_site"
        and run.started_rest is None
    ):
        run.legacy_rest_pick(run.index)
        return True
    if run.state["decision"] == "bundle_select":
        return _select_bundle(run)
    _start_removal_reward(run)
    space = ActionSpace.from_response(run.state)
    if space.selection is None:
        return _consume_unprompted_selection(run)
    run.check(space.selection is not None, "pick without pending card selection")
    offer = SelectionOffer.from_state(run.state, space.selection)
    selection_combat = offer.combat
    selecting_deck = offer.deck
    if selecting_deck:
        run.deck.bind_deck_selection(run)
    run.check(run.e["n_picked"] == len(run.e["cards"]), "pick count mismatch")
    if run.e["n_picked"] == 0 and space.selection.cancelable:
        return _cancel_selection(run, selection_combat)
    if run.e.get("decision_type", "").startswith("deck_select_"):
        return _select_deck_offer(run, offer)
    _select_cards(run, offer, potion_plan)


def _select_bundle(run):
    observed = {c["ref"]: c for c in run.state["autospire"]["cards"]}
    signature = [("CARD." + c["id"], c.get("up", 0)) for c in run.e["cards"]]
    bundles = [
        b
        for b in run.state["autospire"]["prompt"]["candidates"]
        if [(observed[r]["kind"], observed[r]["upgrade"]) for r in b["cards"]] == signature
    ]
    run.check(
        len(bundles) == 1 and run.e["n_picked"] == len(signature),
        "bundle selection mismatch",
    )
    run.inputs.command(run, "select_bundle", {"bundle_index": bundles[0]["index"]})
    run.consume_pick(run.e)
    run.check(
        all(any(c["ref"] == ref for c in run.cards("deck")) for ref in bundles[0]["cards"]),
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
        run.inputs.act(run, ("take_reward", rewards[0]["ref"]))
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


def _cancel_selection(run, selection_combat):
    run.inputs.command(run, "select_cards", {"indices": ""})
    run.consume_pick(run.e, combat=selection_combat)
    if run.started_rest is not None:
        run.check(run.state["decision"] == "rest_site", "rest cancellation mismatch")
        run.started_rest = None
    if run.resources.removal_cost is not None:
        run.check(run.state["decision"] == "shop", "removal cancellation mismatch")
        run.resources.removal_cost = None
    run.checks["cancelled_selection"] += 1
    return True


def _select_deck_offer(run, offer):
    indices = deck_pick_indices(
        run.e,
        run.selection_offers.pop(run.e.get("decision_id"), None),
        offer.candidates,
        run.state["autospire"]["cards"],
    )
    if offer.deck:
        by_index = {index: ref for ref, index in offer.candidates.items()}
        for picked, selected_index in zip(run.e["cards"], indices):
            known = run.deck.deck_pick_ref(run, picked)
            ref = by_index[selected_index]
            run.check(known is None or known == ref, "native deck offer identity mismatch")
            run.deck.remember_deck_pick(run, picked["c"], ref)
    run.inputs.command(run, "select_cards", {"indices": ",".join(map(str, indices))})
    run.consume_pick(run.e, combat=offer.combat)
    run.checks["deck_selection_offer"] += 1
    return True


def _select_cards(run, offer, potion_plan):
    resolve_card = (
        (lambda card: run.deck.deck_pick_ref(run, card))
        if offer.deck
        else lambda card: run.cm.get(card["c"])
    )
    selected = []
    for cid, card in offer.match_picks(run.e["cards"], resolve_card, run.check):
        if offer.deck:
            run.deck.remember_deck_pick(run, cid, card["ref"])
        selected.append((cid, card))
    indices = [offer.candidates[card["ref"]] for _, card in selected]
    run.inputs.command(run, "select_cards", {"indices": ",".join(map(str, indices))})
    run.consume_pick(run.e, combat=offer.combat)
    if "round" in run.state:
        track_selected_combat_cards(
            selected, run.state["autospire"]["cards"], run.cm, run.expected_hand
        )
        run.checks["selected_combat_card_transfer"] += len(selected)
    if potion_plan is not None:
        run.potions.complete_selection_pick(run, potion_plan)

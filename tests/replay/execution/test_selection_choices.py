"""Search choices bind whole selections only after choosing a legal combination."""

import json
from collections import Counter
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import pytest

from autospire.game.actions import ActionSpace
from autospire.replay.execution import card_selection


def require(ok, message):
    if not ok:
        raise ValueError(message)


def offer(count=2):
    cards = tuple(
        {"ref": f"reverse-guid-{count - i}", "kind": "CARD.STRIKE", "upgrade": 0}
        for i in range(count)
    )
    return card_selection.SelectionOffer(
        {card["ref"]: i for i, card in enumerate(cards)}, cards, False, True
    )


def picks(count=2):
    return [{"c": i + 1, "id": "STRIKE", "up": 0} for i in range(count)]


def test_complete_combinations_use_native_indices_and_distinct_instances():
    selected_offer = offer()
    candidates = list(selected_offer.pick_combinations(picks(), lambda _: None, require))
    assert [
        tuple(selected_offer.candidates[card["ref"]] for _, card in candidate)
        for candidate in candidates
    ] == [(0, 1), (1, 0)]


def test_existing_identity_constrains_other_source_ids():
    selected_offer = offer()
    bound = {1: selected_offer.cards[1]["ref"]}
    candidates = list(
        selected_offer.pick_combinations(
            picks(), lambda picked: bound.get(picked["c"]), require, bound
        )
    )
    assert len(candidates) == 1
    assert [card["ref"] for _, card in candidates[0]] == [
        selected_offer.cards[1]["ref"],
        selected_offer.cards[0]["ref"],
    ]
    with pytest.raises(ValueError, match="picked card instance absent"):
        selected_offer.pick_combinations(picks(1), lambda _: "missing-ref", require)


@pytest.mark.parametrize("fault", ["duplicate_source", "missing_id", "missing_c", "invalid_up"])
def test_invalid_source_identity_is_not_a_search_branch(fault):
    recorded = picks()
    if fault == "duplicate_source":
        recorded[1]["c"] = recorded[0]["c"]
    elif fault == "invalid_up":
        recorded[0]["up"] = True
    else:
        recorded[0].pop("id" if fault == "missing_id" else "c")
    with pytest.raises(ValueError, match="duplicate source|invalid picked"):
        offer().pick_combinations(recorded, lambda _: None, require)


def test_large_selection_candidates_are_lazy_without_silent_truncation():
    selected_offer = offer(12)
    combinations = selected_offer.pick_combinations(picks(12), lambda _: None, require)
    first = list(islice(combinations, 3))
    assert len(first) == 3
    assert len(next(combinations)) == 12


def selection_run(count=2):
    state = json.loads(
        (Path(__file__).parents[2] / "fixtures/protocol/noncombat.json").read_text()
    )["steps"][6]["after"]
    selected_offer = offer(count)
    for card in selected_offer.cards:
        card.update(zone="deck")
    state["autospire"]["cards"] = list(selected_offer.cards)
    state["autospire"]["prompt"].update(
        min_select=count,
        max_select=count,
        candidates=[
            {"ref": ref, "index": index} for ref, index in selected_offer.candidates.items()
        ],
    )
    bindings = {}
    run = SimpleNamespace(
        state=state,
        e={"t": "pick", "s": 1, "selector": "human", "n_picked": count, "cards": picks(count)},
        recorder_version=7,
        selection_cursor=0,
        started_rest=None,
        cm={},
        check=require,
        potions=SimpleNamespace(selection_plan=None, selection_parent=None),
        deck=SimpleNamespace(
            bindings=bindings,
            bind_deck_selection=lambda run: None,
            deck_pick_ref=lambda run, picked: bindings.get(picked["c"]),
            remember_deck_pick=lambda run, cid, ref: bindings.__setitem__(cid, ref),
        ),
        consume_pick=lambda *args, **kwargs: None,
        checks=Counter(),
    )
    return run, bindings


def test_selected_whole_branch_binds_only_after_resolver_accepts(monkeypatch):
    run, bindings = selection_run()

    def choose(run, operation, candidates, *, key, message):
        assert operation == "select_cards" and bindings == {}
        candidates = list(candidates)
        assert [key(candidate) for candidate in candidates] == [(0, 1), (1, 0)]
        assert bindings == {}
        return candidates[1]

    monkeypatch.setattr(card_selection, "choose_input", choose)
    generator = card_selection.selection_input(run)
    command = next(generator)
    space = ActionSpace.from_response(run.state)
    space.command(command.prefix, revision=space.revision)
    assert list(bindings.values()) == ["reverse-guid-1", "reverse-guid-2"]
    with pytest.raises(StopIteration):
        next(generator)


def test_rejected_search_does_not_partially_bind_selection(monkeypatch):
    run, bindings = selection_run()

    def reject(*args, **kwargs):
        raise ValueError("search unfinished")

    monkeypatch.setattr(card_selection, "choose_input", reject)
    with pytest.raises(ValueError, match="search unfinished"):
        next(card_selection.selection_input(run))
    assert bindings == {}


def test_candidate_budget_exhaustion_does_not_choose_truncated_selection():
    from autospire.replay.recovery.input_search import SearchBudgetExceeded

    run, bindings = selection_run(6)
    with pytest.raises(SearchBudgetExceeded, match="candidate enumeration budget exhausted"):
        next(card_selection.selection_input(run))
    assert bindings == {}


def test_partial_search_budget_bounds_impossible_large_selection_without_binding():
    from autospire.replay.recovery.input_search import SearchBudgetExceeded

    run, bindings = selection_run(16)
    # The prompt has 16 candidates and allows 16 picks, but only 15 cards match
    # these 16 recorded STRIKEs. No complete candidate reaches choose_input's
    # complete-candidate counter; partial search must still stop safely.
    run.state["autospire"]["cards"][-1]["kind"] = "CARD.BASH"
    with pytest.raises(SearchBudgetExceeded, match="enumeration node budget exhausted"):
        next(card_selection.selection_input(run))
    assert bindings == {}


def test_partial_enumeration_budget_counts_root_and_branch_states():
    from autospire.replay.execution.input_choices import (
        MAX_INPUT_SEARCH_NODES,
        CandidateEnumerationBudget,
    )
    from autospire.replay.recovery.input_search import SearchBudgetExceeded

    budget = CandidateEnumerationBudget()
    for _ in range(MAX_INPUT_SEARCH_NODES):
        budget.visit()
    with pytest.raises(SearchBudgetExceeded, match="enumeration node budget exhausted"):
        budget.visit()
    assert budget.visited == MAX_INPUT_SEARCH_NODES + 1


def test_bundle_choice_uses_native_index_and_contents(monkeypatch):
    run, _ = selection_run()
    cards = run.state["autospire"]["cards"]
    run.state["decision"] = "bundle_select"
    run.state["autospire"]["prompt"] = {
        "kind": "bundle_select",
        "candidates": [
            {"ref": "bundle-z", "index": 0, "cards": [cards[0]["ref"], cards[1]["ref"]]},
            {"ref": "bundle-a", "index": 1, "cards": [cards[1]["ref"], cards[0]["ref"]]},
        ],
    }
    run.state["autospire"]["legal_actions"] = [
        {
            "tokens": ["select_bundle", candidate["ref"]],
            "command": {
                "cmd": "action",
                "action": "select_bundle",
                "args": {"bundle_index": candidate["index"]},
            },
        }
        for candidate in run.state["autospire"]["prompt"]["candidates"]
    ]
    run.cards = lambda zone: cards

    def choose(run, operation, candidates, *, key, message):
        assert operation == "select_bundle"
        assert [key(candidate) for candidate in candidates] == [
            (0, (("CARD.STRIKE", 0), ("CARD.STRIKE", 0))),
            (1, (("CARD.STRIKE", 0), ("CARD.STRIKE", 0))),
        ]
        return candidates[1]

    monkeypatch.setattr(card_selection, "choose_input", choose)
    generator = card_selection.selection_input(run)
    assert next(generator).prefix == ("select_bundle", "bundle-a")
    with pytest.raises(StopIteration):
        next(generator)

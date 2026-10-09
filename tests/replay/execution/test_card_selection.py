"""Selection identity must stay constrained within one submitted choice."""

import json
from pathlib import Path

import pytest

import autospire.replay.execution.converter as converter
import autospire.replay.execution.segment as segment


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "reverse",
        "reuse_source_id",
        "duplicate_pick",
        "below_minimum",
        "above_maximum",
    ],
)
def test_multi_pick_validates_source_identities_before_submission(monkeypatch, fault):
    steps = json.loads(
        (Path(__file__).parents[2] / "fixtures/protocol/noncombat.json").read_text()
    )["steps"]
    state = steps[6]["after"]
    # A two-card permanent-deck choice: each kind is unique in the offer, so
    # A repeated source id must fail before submitting or binding any pick.
    state["autospire"]["prompt"].update(min_select=2, max_select=2)
    cards = [
        next(card for card in state["autospire"]["cards"] if card["kind"] == kind)
        for kind in ("CARD.BASH", "CARD.THRASH")
    ]
    state["autospire"]["prompt"]["candidates"] = [
        {"ref": card["ref"], "index": i} for i, card in enumerate(cards)
    ]
    if fault == "duplicate_pick":
        cards[1] = cards[0]
    elif fault == "reverse":
        cards.reverse()
    elif fault == "below_minimum":
        cards = cards[:1]
    elif fault == "above_maximum":
        state["autospire"]["prompt"].update(min_select=1, max_select=1)
    submitted = []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return state

        def submit(self, action, *, revision):
            from autospire.game.actions import ActionSpace

            # Match EngineClient.submit's legality contract before the fake
            # accepts a selection or returns its synthetic next frame.
            ActionSpace.from_response(state).command(action, revision=revision)
            submitted.append(action)
            from copy import deepcopy

            after = deepcopy(state)
            after["decision"] = "rest_site"
            after["autospire"]["prompt"] = None
            after["autospire"]["legal_actions"] = []
            return after

    monkeypatch.setattr(segment, "EngineClient", Client)
    result, samples = converter.convert(
        [
            {
                "t": "header",
                "s": 0,
                "replay_version": 6,
                "character": "IRONCLAD",
                "ascension": 0,
                "seed": "fixture",
            },
            {
                "t": "pick",
                "s": 1,
                "selector": "human",
                "n_picked": len(cards),
                "cards": [
                    {
                        "c": 1 if fault in {"reuse_source_id", "duplicate_pick"} else i + 1,
                        "id": card["kind"].split(".", 1)[1],
                        "up": card["upgrade"],
                    }
                    for i, card in enumerate(cards)
                ],
            },
        ],
        Path("."),
    )
    assert (
        result["error"]
        == {
            None: "missing terminal",
            "reverse": "missing terminal",
            "reuse_source_id": "duplicate source card selection",
            "duplicate_pick": "duplicate source card selection",
            "below_minimum": "illegal selection prefix",
            "above_maximum": "illegal selection prefix",
        }[fault]
    ), result
    assert submitted == (
        [("select_cards", *(card["ref"] for card in cards), "finish")]
        if fault in {None, "reverse"}
        else []
    )
    assert samples == []


def typed_selection(*, empty=False, cancelable=False, conflict=False):
    from collections import Counter
    from types import SimpleNamespace

    state = json.loads(
        (Path(__file__).parents[2] / "fixtures/protocol/noncombat.json").read_text()
    )["steps"][6]["after"]
    state["autospire"]["prompt"].update(
        min_select=0 if empty and not cancelable else 1, cancelable=cancelable
    )
    cards = [card for card in state["autospire"]["cards"] if card["zone"] == "deck"]
    index = next(i for i, card in enumerate(cards) if card["kind"] == "CARD.BASH")
    options = [
        {
            "option_index": i,
            "option_id": card["kind"].split(".", 1)[1],
            "instance_id": i + 1,
            "up": card["upgrade"],
            "presented": True,
            "selectable": True,
        }
        for i, card in enumerate(cards)
    ]
    offered = {
        "decision_id": 1,
        "decision_type": "deck_select_remove",
        "options": options,
        "n_presented": len(cards),
        "n_selectable": len(cards),
        "min_select": 0 if empty else 1,
        "max_select": 1,
    }
    event = {
        "decision_id": 1,
        "decision_type": "deck_select_remove",
        "n_picked": 0 if empty else 1,
        "cards": []
        if empty
        else [{"c": index + 1, "id": "BASH", "up": cards[index]["upgrade"], "option_index": index}],
    }
    event.update(t="pick", s=1, selector="human")
    calls, bindings = [], {}
    if conflict:
        bindings[index + 1] = cards[0]["ref"]

    def check(ok, message):
        if not ok:
            raise ValueError(message)

    def act(run, prefix, **kwargs):
        from autospire.game.actions import ActionSpace

        space = ActionSpace.from_response(run.state)
        space.command(prefix, revision=space.revision)
        calls.append(("act", prefix))
        if cancelable:
            run.state["decision"] = "rest_site"

    run = SimpleNamespace(
        state=state,
        event_choice=None,
        e=event,
        logs=[event],
        index=0,
        seq=1,
        t="pick",
        recorder_version=7,
        selection_cursor=0,
        started_rest=None,
        resources=SimpleNamespace(removal_cost=None),
        checks=Counter(),
        cm={},
        selection_offers={1: offered},
        deck=SimpleNamespace(
            bind_deck_selection=lambda run: calls.append(("bind",)),
            deck_pick_ref=lambda run, picked: bindings.get(picked["c"]),
            remember_deck_pick=lambda run, cid, ref: bindings.__setitem__(cid, ref),
        ),
        inputs=SimpleNamespace(act=act),
        potions=SimpleNamespace(
            selection_plan="potion-choice",
            selection_parent=None,
            complete_selection_pick=lambda run, plan: calls.append(("potion", plan)),
        ),
        consume_pick=lambda event, **kwargs: calls.append(("consume", kwargs)),
        check=check,
    )
    from autospire.replay.execution.input_order import InputOrder
    from autospire.replay.execution.noncombat_inputs import NoncombatInputs

    run.input_order = InputOrder(run.logs)
    run.noncombat_inputs = NoncombatInputs(run.logs, run.input_order)
    return run, calls, bindings


@pytest.mark.parametrize("fault", [None, "unpicked_option", "identity"])
def test_typed_offer_validates_all_candidates_before_shared_submission(fault):
    from autospire.replay.execution.card_selection import consume_selection

    run, calls, bindings = typed_selection(conflict=fault == "identity")
    if fault == "unpicked_option":
        run.selection_offers[1]["options"][0]["option_id"] = "WRONG_CARD"
    if fault:
        with pytest.raises(
            ValueError,
            match={
                "unpicked_option": "deck selection offer mismatch",
                "identity": "native deck offer identity mismatch",
            }[fault],
        ):
            consume_selection(run)
        assert calls == [("bind",)]
    else:
        assert consume_selection(run) is True
        assert [call[0] for call in calls] == ["bind", "act", "consume", "potion"]
        assert run.checks["deck_selection_offer"] == 1 and len(bindings) == 1


def test_empty_non_cancelled_typed_choice_still_validates_complete_offer():
    from autospire.replay.execution.card_selection import consume_selection

    run, calls, _ = typed_selection(empty=True)
    run.selection_offers[1]["options"][0]["option_id"] = "WRONG_CARD"
    with pytest.raises(ValueError, match="deck selection offer mismatch"):
        consume_selection(run)
    assert calls == [("bind",)]


def test_cancelled_typed_choice_preserves_cancellation_cleanup_and_skips_completion():
    from autospire.replay.execution.card_selection import consume_selection

    run, calls, _ = typed_selection(empty=True, cancelable=True)
    run.started_rest = "smith"
    assert consume_selection(run) is True
    assert calls == [("bind",), ("act", ("select_cards", "finish")), ("consume", {"combat": False})]
    assert run.started_rest is None and run.checks["cancelled_selection"] == 1
    assert 1 in run.selection_offers and run.checks["deck_selection_offer"] == 0


def test_empty_optional_typed_choice_submits_finish_and_completes_normally():
    from autospire.replay.execution.card_selection import consume_selection

    run, calls, bindings = typed_selection(empty=True)
    assert consume_selection(run) is True
    assert calls == [
        ("bind",),
        ("act", ("select_cards", "finish")),
        ("consume", {"combat": False}),
        ("potion", "potion-choice"),
    ]
    assert bindings == {} and run.checks["deck_selection_offer"] == 1


def snapshot_selection():
    run, calls, bindings = typed_selection()
    cards = [card for card in run.state['autospire']['cards'] if card['zone'] == 'deck']
    run.deck.snapshot = [dict(c=i + 1, id=card['kind'].split('.', 1)[1], up=card['upgrade'])
                         for i, card in enumerate(cards)]
    run.deck.snapshot_sequence = 0
    run.deck.require_live_deck = lambda cards: None
    run.deck.bindings = bindings
    options = list(reversed(run.selection_offers[1]['options']))
    for index, option in enumerate(options):
        option['option_index'] = index
    run.selection_offers[1]['options'] = options
    picked = run.e['cards'][0]
    picked['option_index'] = next(i for i, option in enumerate(options)
                                  if option['instance_id'] == picked['c'])
    return run, calls, bindings


def test_shuffled_typed_selection_uses_whole_snapshot_proof_before_native_indices():
    from autospire.replay.execution.card_history import CardHistoryExecution
    from autospire.replay.execution.card_selection import consume_selection

    run, calls, bindings = snapshot_selection()
    picked = run.e['cards'][0]
    expected = run.state['autospire']['cards'][picked['c'] - 1]['ref']
    # Combat clone identities belong to a different domain from this snapshot.
    run.cm[picked['c']] = 'old-combat-clone'
    run.deck.uses_permanent_deck_ledger = lambda run: False
    original_act = run.inputs.act

    def act(actual, prefix, **kwargs):
        original_act(actual, prefix, **kwargs)
        card = next(card for card in actual.state['autospire']['cards'] if card['ref'] == prefix[1])
        actual.state['replay_evidence'] = {'selections': [[card]]}

    run.inputs.act = act
    run.consume_pick = lambda event, **kwargs: CardHistoryExecution.consume_pick(run, event, **kwargs)
    assert consume_selection(run) is True
    assert ('act', ('select_cards', expected, 'finish')) in calls
    assert bindings == {picked['c']: expected}
    assert run.cm[picked['c']] == 'old-combat-clone'
    assert run.selection_cursor == 1 and run.checks['native_selection'] == 1


@pytest.mark.parametrize('fault', ['metadata', 'enchantment', 'future_snapshot'])
def test_typed_selection_does_not_fallback_after_failed_snapshot_proof(fault):
    from autospire.replay.execution.card_selection import consume_selection

    run, calls, bindings = snapshot_selection()
    card = run.state['autospire']['cards'][0]
    if fault == 'metadata':
        card['upgrade'] += 1
    elif fault == 'enchantment':
        card['enchantment'] = dict(kind='ENCHANTMENT.MOMENTUM', amount=5)
    else:
        run.deck.snapshot_sequence = 2
    with pytest.raises(ValueError, match='ordered deck metadata mismatch|snapshot follows'):
        consume_selection(run)
    assert calls == [('bind',)] and bindings == {}


@pytest.mark.parametrize('fault', ['missing', 'wrong_ref', 'combat'])
def test_native_history_consumer_requires_complete_noncombat_identity_proof(fault):
    from autospire.replay.execution.card_history import CardHistoryExecution

    run, _, _ = snapshot_selection()
    picked = run.e['cards'][0]
    card = run.state['autospire']['cards'][picked['c'] - 1]
    run.state['replay_evidence'] = {'selections': [[card]]}
    run.deck.uses_permanent_deck_ledger = lambda run: False
    proof = {} if fault == 'missing' else {picked['c']: 'wrong' if fault == 'wrong_ref' else card['ref']}
    with pytest.raises(ValueError, match='native selection identity|bindings used in combat'):
        CardHistoryExecution.consume_pick(run, run.e, combat=fault == 'combat', bindings=proof)
    assert run.selection_cursor == 0 and run.cm == {} and run.deck.bindings == {}

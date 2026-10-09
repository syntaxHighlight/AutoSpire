"""Permanent deck identities use complete ordered recorder/native evidence."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

import autospire.replay.execution.converter as converter
import autospire.replay.execution.restart_planning as execution_restart_planning
import autospire.replay.execution.segment as execution_segment

ROOT = Path(__file__).parents[3]


def decks():
    source = [{"c": 1, "id": "STRIKE", "up": 0}, {"c": 2, "id": "STRIKE", "up": 0}]
    native = [{"ref": "card-a", "kind": "CARD.STRIKE", "upgrade": 0},
              {"ref": "card-b", "kind": "CARD.STRIKE", "upgrade": 0}]
    return source, native


def test_order_binds_duplicate_cards_without_permutation_search():
    source, native = decks()
    assert execution_restart_planning.ordered_deck_bindings(source, native, {}) == {1: "card-a", 2: "card-b"}


@pytest.mark.parametrize("fault", ["size", "kind", "upgrade", "enchantment", "amount", "cid", "ref"])
def test_complete_ordered_deck_rejects_conflicting_metadata(fault):
    source, native = decks()
    if fault == "size":
        source.pop()
    elif fault == "kind":
        source[0]["id"] = "DEFEND"
    elif fault == "upgrade":
        source[0]["up"] = 1
    elif fault == "enchantment":
        source[0]["enchantment"] = "NIMBLE"
    elif fault == "amount":
        source[0].update(enchantment="NIMBLE", amount=2)
        native[0]["enchantment"] = {"kind": "ENCHANTMENT.NIMBLE", "amount": "3"}
    elif fault == "cid":
        source[1]["c"] = 1
    else:
        native[1]["ref"] = native[0]["ref"]
    with pytest.raises(ValueError):
        execution_restart_planning.ordered_deck_bindings(source, native, {})


def test_decimal_enchantment_amount_is_exact():
    source, native = decks()
    source[0].update(enchantment="NIMBLE", amount=2)
    native[0]["enchantment"] = {"kind": "ENCHANTMENT.NIMBLE", "amount": "2.00"}
    assert execution_restart_planning.ordered_deck_bindings(source, native, {})[1] == "card-a"


@pytest.mark.parametrize("fault", ["source_swap", "native_swap", "retired_ref", "retired_cid"])
def test_persistent_and_departed_bindings_cannot_silently_change(fault):
    source, native = decks()
    known = execution_restart_planning.ordered_deck_bindings(source, native, {})
    if fault == "source_swap":
        source.reverse()
    elif fault == "native_swap":
        native.reverse()
    elif fault == "retired_ref":
        source = [{"c": 3, "id": "STRIKE", "up": 0}]
        native = native[:1]
    else:
        source = source[:1]
        native = [{**native[0], "ref": "new-card"}]
    with pytest.raises(ValueError, match="persistent"):
        execution_restart_planning.ordered_deck_bindings(source, native, known)


def test_removal_and_new_object_keep_survivor_binding_and_tombstone():
    source, native = decks()
    known = execution_restart_planning.ordered_deck_bindings(source, native, {})
    source = [source[1], {"c": 3, "id": "STRIKE", "up": 0}]
    native = [native[1], {**native[0], "ref": "card-c"}]
    assert execution_restart_planning.ordered_deck_bindings(source, native, known) == {1: "card-a", 2: "card-b", 3: "card-c"}


def selection_run(monkeypatch, *, version=6, initial=True, intervening=None, reload=False, typed=None):
    steps = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"]
    state = copy.deepcopy(steps[2]["before"])
    native = [c for c in state["autospire"]["cards"] if c["zone"] == "deck"]
    source = [{"c": i + 1, "id": c["kind"].split(".", 1)[1], "up": c["upgrade"]}
              for i, c in enumerate(native)]
    picked = source[1]
    event_page = steps[9]["before"]
    event_choice = event_page["autospire"]["choices"][0]
    reopen = {"t": "outcome", "decision_type": "event", "outcome": "chosen",
              "option_id": event_choice["kind"]}
    events = [{"t": "header", "replay_version": version, "character": "IRONCLAD", "ascension": 0,
               "seed": "deck", **({"starting_deck": source} if initial else {})},
              {"t": "pick", "selector": "human", "n_picked": 1, "cards": [picked]}]
    if typed is not None:
        options = [{"option_index": i, "option_kind": "card", "option_id": c["id"],
                    "instance_id": c["c"], "up": c["up"], "presented": True, "selectable": True}
                   for i, c in enumerate(source)]
        if typed == "unknown":
            options[1]["instance_id"] = 999
        elif typed == "swap":
            options[0]["instance_id"], options[1]["instance_id"] = options[1]["instance_id"], options[0]["instance_id"]
        elif typed == "duplicate":
            options[1]["instance_id"] = options[0]["instance_id"]
        events.insert(1, {"t": "decision", "decision_id": 1, "decision_type": "deck_select_upgrade",
                          "options": options, "n_presented": len(options), "n_selectable": len(options),
                          "min_select": 1, "max_select": 1})
        events[2].update(decision_id=1, decision_type="deck_select_upgrade",
                         cards=[{**picked, "c": options[1]["instance_id"], "option_index": 1}])
    if intervening is not None:
        events += [{"t": "deck", "cards": intervening}, {"t": "deck", "cards": source},
                   reopen.copy(), events[1].copy()]
    if reload:
        saved = [{**c, "c": c["c"] + 100} for c in source]
        events += [{"t": "replay_resume", "header": {"replay_version": version, "starting_deck": saved}},
                   reopen.copy(),
                   {"t": "pick", "selector": "human", "n_picked": 1, "cards": [saved[1]]}]
    for seq, event in enumerate(events):
        event["s"] = seq
    submitted, selections = [], []
    state["replay_evidence"] = {"selections": []}

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return copy.deepcopy(state)

        def submit(self, prefix, *, revision):
            submitted.append(prefix)
            response = copy.deepcopy(state)
            if prefix[0] == "select_cards":
                by_ref = {card["ref"]: card for card in native}
                selections.append([{k: by_ref[ref][k] for k in ("ref", "kind", "upgrade")}
                                   for ref in prefix[1:-1]])
                # Selection completed. A later explicit event choice opens
                # the next prompt; this response has no outstanding selection.
                response.update(decision="event_choice", event_name=event_page["event_name"],
                                options=copy.deepcopy(event_page["options"]))
                response["autospire"].update(prompt=None,
                    choices=copy.deepcopy(event_page["autospire"]["choices"]),
                    legal_actions=copy.deepcopy([
                        action for action in event_page["autospire"]["legal_actions"]
                        if action["tokens"][0] == "choose_option"
                    ]))
            else:
                assert prefix == ("choose_option", event_choice["ref"])
            response["replay_evidence"]["selections"] = copy.deepcopy(selections)
            return response

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    result, _ = execution_segment._convert_segment(events, ROOT)
    return result, submitted


def test_v6_noncombat_pick_uses_ordered_duplicate_instance(monkeypatch):
    result, commands = selection_run(monkeypatch)
    assert result["error"] == "missing terminal", result
    assert len(commands) == 1
    assert result["checks"]["v6_ordered_deck_binding"] == 1
    assert result["validated_deck_bindings"][0]["snapshot_sequence"] == 0


@pytest.mark.parametrize("version,initial", [(7, True), (6, False)])
def test_without_v6_order_evidence_duplicate_selection_stays_ambiguous(monkeypatch, version, initial):
    result, commands = selection_run(monkeypatch, version=version, initial=initial)
    assert result["error"] == "ambiguous picked card instance"
    assert commands == []


def test_only_latest_complete_snapshot_is_checked_at_stable_selection(monkeypatch):
    result, commands = selection_run(monkeypatch, intervening=[])
    assert result["error"] == "missing terminal", result
    assert [command[0] for command in commands] == ["select_cards", "choose_option", "select_cards"]
    assert [row["snapshot_sequence"] for row in result["validated_deck_bindings"]] == [0, 3]


def test_declared_resume_rebuilds_source_epoch_from_saved_full_deck(monkeypatch):
    result, commands = selection_run(monkeypatch, reload=True)
    assert result["error"] == "missing terminal", result
    assert [command[0] for command in commands] == ["select_cards", "choose_option", "select_cards"]
    assert [row["epoch"] for row in result["validated_deck_bindings"]] == [0, 1]


@pytest.mark.parametrize("typed,error", [("unknown", "native deck offer identity mismatch"),
                                         ("duplicate", "invalid deck selection instance")])
def test_typed_deck_offer_cannot_override_complete_persistent_identity(monkeypatch, typed, error):
    result, commands = selection_run(monkeypatch, typed=typed)
    assert result["error"] == error, result
    assert commands == []


@pytest.mark.parametrize("typed,native_index", [("valid", 1), ("swap", 0)])
def test_typed_deck_offer_preserves_ordered_instance_positive(monkeypatch, typed, native_index):
    result, commands = selection_run(monkeypatch, typed=typed)
    assert result["error"] == "missing terminal", result
    assert len(commands) == 1
    steps = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"]
    native = [card for card in steps[2]["before"]["autospire"]["cards"] if card["zone"] == "deck"]
    assert commands[0] == ("select_cards", native[native_index]["ref"], "finish")
    assert result["checks"]["native_selection"] == 1


@pytest.mark.parametrize("phase", ["starting", "ending"])
def test_automatic_combat_selection_keeps_origin_ledger_across_native_boundary(monkeypatch, phase):
    original_convert = converter.convert
    payment_spec = importlib.util.spec_from_file_location("payment_domain_fixture", ROOT / "tests/replay/evidence/test_v6.py")
    payment = importlib.util.module_from_spec(payment_spec)
    payment_spec.loader.exec_module(payment)

    def run(events, engine):
        original_client = payment.execution_segment.EngineClient
        played = next(e for e in events if e["t"] == "play")
        events.insert(-2 if phase == "ending" else next(i for i, e in enumerate(events) if e["t"] == "turn"),
                      {"t": "pick", "s": 103, "selector": "human", "n_picked": 1,
                           "cards": [{"c": played["c"], "id": played["id"], "up": played["up"]}]})

        class Client(original_client):
            def request(self, command):
                before = copy.deepcopy(super().request(command))
                if phase == "starting":
                    hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
                    wrong = next(c for c in before["autospire"]["cards"]
                                 if c["kind"] == hand[0]["kind"] and c["ref"] != hand[0]["ref"])
                    before["replay_evidence"]["selections"] = [[{k: wrong[k] for k in ("ref", "kind", "upgrade")}]]
                return before

            def submit(self, prefix, *, revision):
                after = copy.deepcopy(super().submit(prefix, revision=revision))
                actual_play = after["replay_evidence"]["played_cards"][0]
                wrong = next(c for c in after["autospire"]["cards"]
                             if c["kind"] == actual_play["kind"] and c["ref"] != actual_play["ref"])
                after["replay_evidence"]["selections"] = [[{k: wrong[k] for k in ("ref", "kind", "upgrade")}]]
                return after

        monkeypatch.setattr(execution_segment, "EngineClient", Client)
        return original_convert(events, engine)

    monkeypatch.setattr(payment.converter, "convert", run)
    (result, samples), _ = payment.payment_fixture(monkeypatch)
    assert result["error"] == "native selection identity mismatch", result
    assert samples == []

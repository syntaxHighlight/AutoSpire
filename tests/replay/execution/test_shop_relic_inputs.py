"""Shop relic ownership begins before its nested selection, ends at payment."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from autospire.replay.execution import segment

ROOT = Path(__file__).parents[3]


def replay_shop(monkeypatch, *, fault=None):
    before = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"][8]["before"]
    choice = next(choice for choice in before["autospire"]["choices"] if choice["action"] == "buy_relic")
    model = choice["kind"].split(".", 1)[1]
    before["player"]["gold"] = 500
    before["replay_evidence"] = dict(selections=[])
    card = next(card for card in before["autospire"]["cards"] if card["zone"] == "deck")
    selecting = deepcopy(before)
    selecting["player"]["gold"] -= choice["price"]
    selecting["decision"] = "card_select"
    prompt = deepcopy(json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"][6]["after"]
                      ["autospire"]["prompt"])
    prompt.update(min_select=1, max_select=1, candidates=[dict(ref=card["ref"], index=0)])
    selecting["autospire"].update(prompt=prompt, legal_actions=[])
    if fault != "not_owned":
        selecting["autospire"]["relics"].append(dict(selecting["autospire"]["relics"][0],
            ref="purchased", kind=choice["kind"], stats={}))
    after = deepcopy(selecting)
    after["decision"] = "shop"
    after["autospire"].update(prompt=None, legal_actions=[])
    after["replay_evidence"]["selections"] = [[dict(ref=card["ref"], kind=card["kind"], upgrade=card["upgrade"])]]
    calls, closed = [], []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append(True)

        def request(self, command):
            return deepcopy(before)

        def submit(self, prefix, *, revision):
            calls.append(prefix)
            return deepcopy(selecting if prefix[0] == "buy_relic" else after)

    monkeypatch.setattr(segment, "EngineClient", Client)
    rows = [dict(t="header", s=0, character="IRONCLAD", ascension=0, seed="shop-child", replay_version=7),
            dict(t="room", s=1, kind="merchant", act=1, floor=1),
            dict(t="relic", s=2, id=model, act=1, floor=1),
            dict(t="pick", s=3, selector="human", n_picked=1,
                 cards=[dict(c=1, id=card["kind"].split(".", 1)[1], up=card["upgrade"])], act=1, floor=1),
            dict(t="buy", s=4, kind="relic", id=model, cost_current=choice["price"], cost_resource="gold",
                 gold_on_hand=selecting["player"]["gold"], act=1, floor=1)]
    if fault == "price":
        rows[-1]["cost_current"] += 1
    elif fault == "payment":
        rows[-1]["gold_on_hand"] += 1
    elif fault == "cross_room":
        rows.insert(3, dict(t="room", s=3, kind="merchant", act=1, floor=2))
    original = deepcopy(rows)
    result, samples = segment._convert_segment(rows, ROOT, include_noncombat=True)
    assert rows == original and closed == [True]
    return result, samples, calls


def test_shop_purchase_opens_selection_before_source_pick(monkeypatch):
    result, samples, calls = replay_shop(monkeypatch)
    assert result["error"] == "missing terminal", result
    assert [call[0] for call in calls] == ["buy_relic", "select_cards"]
    action = result["actions"][0]
    assert action["submission_index"] == 2 and action["source_index"] == 4
    parent = next(entry for entry in result["input_order"] if entry["operation"] == "buy_relic")
    child = next(entry for entry in result["input_order"] if entry["operation"] == "select_cards")
    assert child["parent"] == (4, "buy_relic")
    assert parent["effects_complete"] and child["effects_complete"]
    assert result["checks"]["shop_payment"] == 1 and samples == []


@pytest.mark.parametrize("fault", ["price", "payment", "not_owned", "cross_room"])
def test_early_shop_purchase_keeps_price_payment_and_scope_proofs(monkeypatch, fault):
    result, samples, calls = replay_shop(monkeypatch, fault=fault)
    assert result["error"] != "missing terminal", result
    assert samples == []
    if fault in {"price", "cross_room"}:
        assert calls == []

"""PUNCH_DAGGER purchase must precede its recorded effect and execute exactly once."""

import copy
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

import autospire.replay.execution.artifacts as execution_artifacts
import autospire.replay.execution.command as execution_command
import autospire.replay.execution.converter as converter
import autospire.replay.execution.segment as execution_segment
import autospire.replay.execution.workers as execution_workers

ROOT = Path(__file__).parents[3]


def purchase_run(monkeypatch, fault=None, *, version=7):
    initial = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"][0]["before"]
    initial.update(decision="shop")
    initial["context"].update(act=1, floor=3, room_type="Shop")
    initial["autospire"].pop("prompt", None)
    choice = {"ref": "punch-entry", "kind": "RELIC.PUNCH_DAGGER", "action": "buy_relic", "context": "shop",
              "argument": "relic_index", "index": 2, "enabled": True, "price": 20, "card": None,
              "stats": {"momentum": "5"}}
    initial["autospire"].update(choices=[choice], rewards=[], legal_actions=[
        {"tokens": ["buy_relic", "punch-entry"], "command": {"cmd": "action", "action": "buy_relic",
                                                           "args": {"relic_index": 2}}}])
    evidence = {"gold_history_version": 1, "gold_changes": [], "energy_player_ref": "player",
                "selections": [], "generated_cards": [], "played_cards": [], "drawn_cards": [],
                "spawned_enemies": []}
    initial["replay_evidence"] = evidence
    pending = copy.deepcopy(initial)
    pending["decision"] = "card_select"
    pending["player"]["gold"] = 79
    relic = {"ref": "punch", "kind": "RELIC.PUNCH_DAGGER", "counter": None,
             "status": "Normal", "stack_count": 1, "stats": {"momentum": "5"}}
    pending["autospire"]["relics"].append(relic)
    pending["player"]["relics"].append({"name": "Punch Dagger", "description": "Enchant an attack.", "vars": {}})
    pending["autospire"].update(choices=[], legal_actions=[])
    candidates = [c for c in pending["autospire"]["cards"] if c["card_type"] == "Attack"]
    selected = candidates[-1]
    pending["autospire"]["prompt"] = {"kind": "card_select", "source": "buy_relic", "min_select": 1,
        "max_select": 1, "cancelable": False,
        "candidates": [{"ref": c["ref"], "index": i} for i, c in enumerate(candidates)]}
    loss = {"cursor": 0, "before": 99, "after": 79, "delta": -20, "requested": 20,
            "operation": "lose_gold", "loss_type": "Spent", "player_ref": "player",
            "player_kind": "CHARACTER.IRONCLAD", "act": 1, "floor": 3, "act_floor": 3,
            "room_type": "Shop", "room_kind": None, "actor_ref": None, "cause_ref": None,
            "actor_kind": None, "cause_kind": None, "actor_slot": None}
    pending["replay_evidence"]["gold_changes"] = [loss]
    after = copy.deepcopy(pending)
    after["decision"] = "shop"
    after["autospire"].pop("prompt")
    chosen = next(c for c in after["autospire"]["cards"] if c["ref"] == selected["ref"])
    chosen["enchantment"] = {"ref": "momentum", "kind": "ENCHANTMENT.MOMENTUM", "amount": 5}
    after["replay_evidence"]["selections"] = [[{"ref": selected["ref"], "kind": selected["kind"],
                                               "upgrade": selected["upgrade"], "zone": "deck"}]]
    by_ref = {c["ref"]: i + 1 for i, c in enumerate(initial["autospire"]["cards"])}
    source_deck = [{"c": by_ref[c["ref"]], "id": c["kind"].split(".")[1], "up": c["upgrade"]}
                   for c in initial["autospire"]["cards"]]
    final_deck = copy.deepcopy(source_deck)
    final_deck[by_ref[selected["ref"]] - 1].update(enchantment="MOMENTUM", amount=5)
    loc = {"act": 1, "floor": 3}
    did = 1
    events = [{"t": "header", "s": 0, "replay_version": version, "character": "IRONCLAD", "ascension": 0,
               "seed": "shop", "starting_deck": source_deck, "potions": []},
              {"t": "room", **loc, "kind": "merchant"},
              {"t": "shop", **loc, "gold": 99,
               "relics": [{"slot": 2, "id": "PUNCH_DAGGER", "cost": 20, "stocked": True}]},
              {"t": "relic", **loc, "id": "PUNCH_DAGGER"},
              {"t": "decision", **loc, "decision_id": did, "decision_type": "deck_select_enchant",
               "source": "deck_select", "select_kind": "enchant", "min_select": 1, "max_select": 1,
               "decline_available": False, "n_presented": len(candidates), "n_selectable": len(candidates),
               "gold_on_hand": 79, "enchantment": "MOMENTUM", "amount": 5,
               "options": [{"option_index": i, "option_kind": "enchant", "option_id": c["kind"].split(".")[1],
                            "instance_id": by_ref[c["ref"]], "up": c["upgrade"], "presented": True,
                            "selectable": True} for i, c in enumerate(candidates)]},
              {"t": "pick", **loc, "decision_id": did, "decision_type": "deck_select_enchant", "n_picked": 1,
               "selector": "human", "cards": [{"option_index": len(candidates)-1, "c": by_ref[selected["ref"]],
                                                 "id": selected["kind"].split(".")[1], "up": selected["upgrade"]}]},
              {"t": "enchant", **loc, "decision_id": did, "option_index": len(candidates)-1,
               "c": by_ref[selected["ref"]], "id": selected["kind"].split(".")[1],
               "enchantment": "MOMENTUM", "amount": 5, "amount_total": 5, "pile": "deck"},
              {"t": "buy", **loc, "kind": "relic", "slot": 2, "id": "PUNCH_DAGGER", "cost_current": 20,
               "cost_resource": "gold", "gold_on_hand": 79},
              {"t": "deck", **loc, "cards": final_deck}]
    if fault == "missing_buy":
        events.pop(7)
    elif fault == "duplicate_buy":
        events.append(copy.deepcopy(events[7]))
    elif fault == "cross_room":
        events.insert(6, {"t": "room", **loc, "kind": "merchant"})
    elif fault == "wrong_floor":
        events[7]["floor"] += 1
    elif fault in {"slot", "cost", "balance"}:
        events[7][{"slot": "slot", "cost": "cost_current", "balance": "gold_on_hand"}[fault]] += 1
    elif fault == "unstocked":
        events[2]["relics"][0]["stocked"] = False
    elif fault == "shop_balance":
        events[2]["gold"] += 1
    elif fault == "decision_id":
        events[6]["decision_id"] += 1
    elif fault == "source_card":
        events[6]["c"] -= 1
    elif fault == "source_amount":
        events[6]["amount_total"] = 4
    elif fault == "offer_amount":
        events[4]["amount"] = "NaN"
    elif fault == "offer_identity":
        events[4]["options"][-1]["option_id"] = "DEFEND_IRONCLAD"
    elif fault == "source_deck_cid":
        events[8]["cards"][-1]["c"] = 99
    elif fault == "source_deck_enchantment":
        events[8]["cards"][-1]["amount"] = 4
    elif fault == "native_enchant":
        chosen["enchantment"]["amount"] = 4
    elif fault == "native_other_card":
        after["autospire"]["cards"][0]["upgrade"] += 1
    elif fault == "native_other_resource":
        after["player"]["hp"] -= 1
    elif fault == "native_gain_refund":
        pending["replay_evidence"]["gold_changes"] += [{**loss, "cursor": 1, "before": 79, "after": 80, "delta": 1,
                                                       "requested": 1, "operation": "gain_gold"},
                                                      {**loss, "cursor": 2, "before": 80, "after": 79, "delta": -1,
                                                       "requested": 1}]
    elif fault == "native_gold_actor":
        loss["actor_ref"] = "foreign"
    elif fault == "native_gold_kind":
        loss["player_kind"] = "CHARACTER.SILENT"
    elif fault == "native_gold_assignment":
        loss["operation"] = "assignment"
    elif fault == "native_deck_before_pick":
        pending["autospire"]["cards"][0]["upgrade"] += 1
    elif fault == "native_gold_before":
        loss["before"] -= 1
    elif fault == "native_prompt_source":
        pending["autospire"]["prompt"]["source"] = "take_reward"
    elif fault == "native_prompt_offer":
        pending["autospire"]["prompt"]["candidates"].pop()
    elif fault == "native_selection":
        after["replay_evidence"]["selections"][0][0]["ref"] = candidates[0]["ref"]
    elif fault == "native_unconsumed_selection":
        pending["replay_evidence"]["selections"] = [[{}]]
    elif fault == "native_stock_not_removed":
        after["autospire"]["choices"] = [choice]
    elif fault == "native_history":
        after["replay_evidence"]["generated_cards"] = [{"ref": "extra", "kind": "CARD.BASH"}]
    elif fault == "missing_native_gold":
        pending["replay_evidence"].pop("gold_history_version")
    for i, event in enumerate(events):
        event["s"] = i
    original = copy.deepcopy(events)
    submitted = []

    class Client:
        def __init__(self, engine):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def request(self, command):
            return initial
        def submit(self, prefix, *, revision):
            submitted.append(prefix)
            return pending if prefix[0] == "buy_relic" else after
    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    result, samples = execution_segment._convert_segment(events, ROOT, include_noncombat=True)
    assert events == original
    return result, samples, submitted


@pytest.mark.parametrize("version", [6, 7])
def test_punch_dagger_buys_once_and_verifies_selection_enchantment_and_receipt(monkeypatch, version):
    result, samples, actions = purchase_run(monkeypatch, version=version)
    assert result["error"] == "missing terminal", result
    assert [a[0] for a in actions] == ["buy_relic", "select_cards"]
    assert result["checks"]["native_shop_relic_effect_completed"] == 1
    assert result["checks"]["native_selection"] == 1
    proof = result["normalized_shop_relic_purchases"][0]
    assert (proof["sequence"], proof["buy_sequence"], proof["deck_sequence"], proof["cost"]) == (3, 7, 8, 20)
    if version == 6:
        assert result["gold_evidence"][0]["origin"] == "recorded_native_shop_gold_loss"
    assert not samples


@pytest.mark.parametrize("fault", ["missing_buy", "duplicate_buy", "cross_room", "wrong_floor", "slot", "cost",
    "balance", "unstocked", "shop_balance", "decision_id", "source_card", "source_amount", "offer_amount", "offer_identity",
    "source_deck_cid", "source_deck_enchantment", "native_enchant", "native_other_card", "native_other_resource",
    "native_gain_refund", "native_gold_actor", "native_gold_kind", "native_gold_assignment", "native_deck_before_pick", "native_gold_before",
    "native_prompt_source", "native_prompt_offer", "native_selection", "native_unconsumed_selection",
    "native_stock_not_removed", "native_history", "missing_native_gold"])
def test_punch_dagger_rejects_unproved_purchase_or_effect(monkeypatch, fault):
    result, samples, _ = purchase_run(monkeypatch, fault)
    assert result["error"] != "missing terminal", result
    assert not result["normalized_shop_relic_purchases"]
    assert not samples


@pytest.mark.parametrize("fault", [None, "missing", "stale", "changed_helper"])
@pytest.mark.parametrize("component", ["shop_relic_adapter", "potion_selection_adapter"])
def test_cli_cache_requires_exact_replay_helper_fingerprint(tmp_path, monkeypatch, fault, component):
    helper = tmp_path / "helper.py"
    helper.write_text("version one\n")
    monkeypatch.setattr(getattr(execution_artifacts, component), "__file__", str(helper))
    field = component + "_sha256"
    header = {"t": "header", "replay_version": 7, "build_id_full": "v0.111.0+41cef1ea",
              "player_count": 1, "character": "IRONCLAD", "game_mode": "standard", "modifiers": [],
              "mods": [], "floor": 0, "ascension": 0, "seed": "fixture"}
    raw = json.dumps(header).encode()
    source = tmp_path / "source.gz"
    source.write_bytes(gzip.compress(raw))
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": [{"run_hash": "test", "path": str(source),
        "sha256": hashlib.sha256(raw).hexdigest(), "win": False}]}))
    monkeypatch.setattr(execution_artifacts, "engine_fingerprint", lambda _: {"engine": "test"})
    monkeypatch.setattr(converter, "convert", lambda *a, **kw: (
        {"samples": 0, "completed_combats": 0, "success": False, "error": "missing terminal"}, []))
    argv = ["convert", "--dataset", str(tmp_path), "--engine", "unused"]
    monkeypatch.setattr(sys, "argv", argv + ["--run-hash", "test"])
    execution_command.main()
    result_path = tmp_path / "converted/test.result.json"
    result = json.loads(result_path.read_text())
    expected = (execution_artifacts.potion_adapter_fingerprint(execution_artifacts.potion_selection_adapter)
                if component == "potion_selection_adapter"
                else hashlib.sha256(helper.read_bytes()).hexdigest())
    assert result[field] == expected
    if fault == "missing":
        result.pop(field)
    elif fault == "stale":
        result[field] = "old-helper"
    elif fault == "changed_helper":
        helper.write_text("version two\n")
    result_path.write_text(json.dumps(result))
    spawned = []

    class Worker:
        returncode = 1
        def __init__(self, command, **kwargs):
            spawned.append(command)
        def communicate(self, **kwargs):
            return "", "test worker"

    monkeypatch.setattr(execution_workers.subprocess, "Popen", Worker)
    monkeypatch.setattr(sys, "argv", argv + ["--reuse"])
    execution_command.main()
    assert len(spawned) == (0 if fault is None else 1)

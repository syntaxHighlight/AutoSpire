"""Noncombat labels require a checked downstream segment, not a successful whole replay."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("noncombat_converter", ROOT / "scripts/replays/convert_replays.py")
assert SPEC is not None and SPEC.loader is not None
converter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(converter)


@pytest.mark.parametrize("ending", ["valid", "missing", "wrong_deck"])
@pytest.mark.parametrize("enabled", [False, True])
def test_noncombat_export_requires_opt_in_and_valid_terminal(monkeypatch, ending, enabled):
    before = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"][0]["before"]
    before["replay_evidence"] = {"private": "must not reach training"}
    choice = before["autospire"]["choices"][0]
    terminal = copy.deepcopy(before)
    terminal.update(decision="game_over", victory=False)

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return before

        def submit(self, prefix, *, revision):
            assert prefix == ("choose_option", choice["ref"])
            return terminal

    monkeypatch.setattr(converter, "EngineClient", Client)
    events = [
        {"s": 0, "t": "header", "character": "IRONCLAD", "ascension": 0, "seed": "test"},
        {"s": 1, "t": "gold", "gold": before["player"]["gold"]},
        {"s": 2, "t": "outcome", "outcome": "chosen", "decision_type": "event",
         "option_id": choice["kind"]},
    ]
    if ending != "missing":
        events.append({
            "s": 3, "t": "end", "hp": terminal["player"]["hp"],
            "max_hp": terminal["player"]["max_hp"],
            "final_deck": [
                {"id": c["kind"].split(".", 1)[1], "up": c["upgrade"]}
                for c in terminal["autospire"]["cards"] if c["zone"] == "deck"
            ] if ending == "valid" else [],
            "final_relics": [r["kind"].split(".", 1)[1] for r in terminal["autospire"]["relics"]],
        })
    result, samples = converter.convert(events, ROOT, include_noncombat=enabled)
    assert result["success"] == (ending == "valid"), result
    assert len(samples) == int(enabled and ending == "valid")
    if samples:
        assert samples[0]["sample_scope"] == "noncombat"
        assert samples[0]["validation_scope"] == "full_run"
        assert "replay_evidence" not in samples[0]["observation"]
    if enabled:
        assert result["discarded_noncombat"] == int(ending != "valid")


@pytest.mark.parametrize("combat_valid", [False, True])
def test_failed_run_keeps_only_noncombat_prefix_with_checked_following_combat(monkeypatch, combat_valid):
    before = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"][0]["before"]
    combat = json.loads((ROOT / "tests/fixtures/replay/generated-card-states.json").read_text())["frames"]["before"]
    combat.pop("replay_evidence", None)
    after = copy.deepcopy(combat)
    if combat_valid:
        after["decision"] = "reward_screen"
        after.pop("round", None)
    choice = before["autospire"]["choices"][0]

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return before

        def submit(self, prefix, *, revision):
            return combat if prefix[0] == "choose_option" else after

    monkeypatch.setattr(converter, "EngineClient", Client)
    events = [
        {"s": 0, "t": "header", "character": "REGENT", "ascension": 10, "seed": "test"},
        {"s": 1, "t": "outcome", "outcome": "chosen", "decision_type": "event",
         "option_id": choice["kind"]},
        {"s": 2, "t": "combat_start", "enemies": [
            {"cid": i, "id": c["kind"].split(".", 1)[1],
             "hp": combat["enemies"][i]["hp"], "max_hp": combat["enemies"][i]["max_hp"]}
            for i, c in enumerate(combat["autospire"]["enemies"])
        ]},
        {"s": 3, "t": "end_turn", "side": "player"},
        {"s": 4, "t": "combat_end", "result": "victory"},
        {"s": 5, "t": "decision", "decision_id": 1},
        {"s": 6, "t": "end"},
    ]
    result, samples = converter.convert(events, ROOT, include_noncombat=True)
    assert not result["success"]
    assert result["error"] == ("not terminal" if combat_valid else "combat result mismatch")
    assert result["noncombat_samples"] == int(combat_valid)
    if combat_valid:
        assert [s["action"][0] for s in samples] == ["choose_option", "end_turn"]
        assert samples[0]["validation_scope"] == "following_checked_combat"
        assert samples[0]["validated_at_sequence"] == 5
    else:
        assert samples == []

"""Architect account-dependent dialogue must preserve the native victory boundary."""

import copy
import os
from pathlib import Path

import pytest

import autospire.replay.evidence.source_ending as source_ending
import autospire.replay.execution.converter as _module
import autospire.replay.execution.segment as execution_segment
from autospire.game.engine import EngineClient


def ending():
    events = []
    for i, key in enumerate(("THE_ARCHITECT.dialogue.0", "THE_ARCHITECT.dialogue.1", "PROCEED")):
        events.extend(
            [
                {
                    "t": "decision",
                    "decision_id": i,
                    "decision_type": "event",
                    "event_id": "THE_ARCHITECT",
                    "options": [{"option_index": 0, "option_id": key, "selectable": True}],
                },
                {
                    "t": "outcome",
                    "decision_id": i,
                    "decision_type": "event",
                    "outcome": "chosen",
                    "option_index": 0,
                    "option_id": key,
                },
            ]
        )
    events.extend(
        [
            {"t": "death", "tgt": "player", "killed_by": "RUN_MANAGER", "removal_prevented": False},
            {
                "t": "end",
                "is_game_over": False,
                "terminal_reason": "left_run",
                "capture_status": "complete",
                "hp": 45,
                "max_hp": 105,
            },
        ]
    )
    return events


@pytest.mark.parametrize("fault", [None, "killer", "order", "incomplete", "trailing_effect"])
def test_architect_ending_requires_a_closed_linear_suffix(fault):
    logs = ending()
    for i, event in enumerate(logs):
        event["s"] = i
    if fault == "killer":
        logs[-2]["killed_by"] = "MONSTER"
    elif fault == "order":
        logs[2]["options"][0]["option_id"] = "THE_ARCHITECT.dialogue.2"
        logs[3]["option_id"] = "THE_ARCHITECT.dialogue.2"
    elif fault == "incomplete":
        logs[-1]["capture_status"] = "incomplete"
    elif fault == "trailing_effect":
        logs.append({"t": "hp", "s": 8, "hp": 0})
    assert source_ending.architect_ending_dialogues(logs) == (set() if fault else {1, 3})


@pytest.mark.parametrize("fault", [None, "wrong_event", "wrong_location", "wrong_killer", "extra_effect", "branch"])
def test_direct_architect_proceed_requires_bound_closed_suffix(fault):
    logs = ending()[-4:]
    for i, event in enumerate(logs):
        event.update(s=i, act=3, floor=49)
    if fault == "wrong_event":
        logs[0]["event_id"] = "OTHER"
    elif fault == "wrong_location":
        logs[1]["floor"] = 48
    elif fault == "wrong_killer":
        logs[2]["killed_by"] = "MONSTER"
    elif fault == "extra_effect":
        logs.insert(2, {"t": "hp", "s": 4, "d": 0})
    elif fault == "branch":
        logs[0]["options"].append({"option_index": 1, "option_id": "OTHER", "selectable": True})
    assert source_ending.architect_direct_proceed(logs) == (set() if fault else {1})


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
@pytest.mark.parametrize("fault", [None, "wrong_native_event", "no_victory", "wrong_hp"])
def test_direct_proceed_leaves_rewards_then_requires_native_victory(monkeypatch, fault):
    engine = Path(os.environ["AUTOSPIRE_ENGINE"])
    with EngineClient(engine, allow_debug=True) as native:
        native.request({"cmd": "start_run", "character": "Silent", "seed": "architect-direct"})
        initial = native.request({"cmd": "enter_room", "type": "event", "event": "THE_ARCHITECT"})
        reward_screen = copy.deepcopy(initial)
        reward_screen["decision"] = reward_screen["autospire"]["state"]["decision"] = "reward_screen"
        reward_screen["autospire"].update(choices=[], rewards=[], legal_actions=[{
            "tokens": ["leave_rewards"], "command": {"cmd": "action", "action": "leave_rewards", "args": {}},
        }])
        submitted = []

        class Client:
            def __init__(self, engine):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def request(self, command):
                return reward_screen

            def submit(self, prefix, *, revision):
                submitted.append(prefix)
                if prefix == ("leave_rewards",):
                    state = copy.deepcopy(initial)
                    if fault == "wrong_native_event":
                        state["autospire"]["choices"][0]["context"] = "EVENT.OTHER:PROCEED"
                    return state
                state = native.submit(prefix, revision=revision)
                if fault == "no_victory":
                    state["victory"] = False
                return state

        monkeypatch.setattr(execution_segment, "EngineClient", Client)
        tail = ending()[-4:]
        tail[-1].update(
            hp=initial["player"]["hp"] - (1 if fault == "wrong_hp" else 0),
            max_hp=initial["player"]["max_hp"],
            final_deck=[{"id": c["kind"].split(".", 1)[1], "up": c["upgrade"]}
                        for c in initial["autospire"]["cards"] if c["zone"] == "deck"],
            final_relics=[r["kind"].split(".", 1)[1] for r in initial["autospire"]["relics"]],
        )
        for event in tail:
            event.update(act=3, floor=49)
        logs = [{"t": "header", "character": "SILENT", "ascension": 0, "seed": "architect-direct"},
                {"t": "gold", "gold": initial["player"]["gold"]}, *tail]
        for i, event in enumerate(logs):
            event["s"] = i
        result, samples = _module.convert(logs, engine, include_noncombat=True)
        assert submitted[0] == ("leave_rewards",)
        if fault:
            assert result["success"] is False
            assert result["error"] == {"wrong_native_event": "native Architect proceed missing",
                                       "no_victory": "native Architect victory missing",
                                       "wrong_hp": "terminal HP mismatch"}[fault]
            assert not samples
        else:
            assert result["success"] and result["victory"] is True
            assert result["checks"]["inferred_architect_direct_proceed"] == 1
            assert result["checks"]["native_architect_victory"] == 1
            assert len(samples) == 1 and samples[0]["action"][0] == "choose_option"


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "missing_death",
        "wrong_hp",
        "extra_effect",
        "wrong_event",
        "branch",
        "wrong_deck",
        "no_victory",
    ],
)
def test_architect_replay_dialogue_and_story_death(monkeypatch, fault):
    engine = Path(os.environ["AUTOSPIRE_ENGINE"])
    with EngineClient(engine, allow_debug=True) as native:
        native.request({"cmd": "start_run", "character": "Ironclad", "seed": "architect-replay"})
        native.request({"cmd": "set_player", "hp": 45, "max_hp": 105})
        initial = native.request({"cmd": "enter_room", "type": "event", "event": "THE_ARCHITECT"})

        class Client:
            def __init__(self, engine):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def request(self, command):
                assert command["cmd"] == "start_run"
                return initial

            def submit(self, *args, **kwargs):
                state = native.submit(*args, **kwargs)
                if fault == "no_victory" and state["decision"] == "game_over":
                    state["victory"] = False
                return state

        monkeypatch.setattr(execution_segment, "EngineClient", Client)
        tail = ending()
        tail[-1].update(
            final_deck=[
                {"id": c["kind"].split(".", 1)[1], "up": c["upgrade"]}
                for c in initial["autospire"]["cards"]
                if c["zone"] == "deck"
            ],
            final_relics=[r["kind"].split(".", 1)[1] for r in initial["autospire"]["relics"]],
        )
        if fault == "missing_death":
            del tail[-2]
        elif fault == "wrong_hp":
            tail[-1]["hp"] = 44
        elif fault == "extra_effect":
            tail.insert(4, {"t": "hp", "dst": "player", "hp": 45, "d": 0})
        elif fault == "wrong_event":
            tail[2]["event_id"] = "OTHER_EVENT"
        elif fault == "branch":
            tail[2]["options"].append({"option_index": 1, "option_id": "OTHER", "selectable": True})
        elif fault == "wrong_deck":
            tail[-1]["final_deck"].pop()
        logs = [
            {"t": "header", "character": "IRONCLAD", "ascension": 0, "seed": "architect-replay"},
            {"t": "gold", "gold": initial["player"]["gold"]},
            *tail,
        ]
        for i, event in enumerate(logs):
            event["s"] = i
        result, samples = _module.convert(logs, engine)
        assert not samples
        if fault:
            assert not result["success"], result
            assert result["error"] == {
                "wrong_hp": "terminal HP mismatch",
                "wrong_deck": "final deck mismatch",
                "no_victory": "native Architect victory missing",
            }.get(fault, "event option mismatch"), result
        else:
            assert result["success"], result
            assert result["victory"] is True
            assert result["checks"]["architect_dialogue_normalized"] == 1
            assert result["checks"]["native_architect_victory"] == 1
            assert result["checks"]["terminal_hp_deck_relics_gold_potions"] == 1

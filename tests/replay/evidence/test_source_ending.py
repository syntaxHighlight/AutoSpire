"""Architect account-dependent dialogue must preserve the native victory boundary."""


import pytest

import autospire.replay.evidence.source_ending as source_ending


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

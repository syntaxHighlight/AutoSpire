"""Relic choices execute before their effects and validate at completion."""

import copy
import json
from pathlib import Path

import pytest

import autospire.replay.execution.segment as execution_segment

ROOT = Path(__file__).parents[3]


def reward_run(
    monkeypatch,
    *,
    version=6,
    fault=None,
    nested=False,
    trailing=False,
    explicit=False,
    offered=False,
):
    before = json.loads((ROOT / "tests/fixtures/protocol/reward-screen.json").read_text())["steps"][
        0
    ]["before"]
    parent = next(r for r in before["autospire"]["rewards"] if r["kind"] == "relic")
    model_id = parent["model_id"].split(".", 1)[1]
    deck = [c for c in before["autospire"]["cards"] if c["zone"] == "deck"]
    source_deck = [
        {"c": i + 1, "id": c["kind"].split(".", 1)[1], "up": c["upgrade"]}
        for i, c in enumerate(deck)
    ]
    before["replay_evidence"] = {
        name: []
        for name in (
            "selections",
            "generated_cards",
            "drawn_cards",
            "played_cards",
            "spawned_enemies",
        )
    }
    after = copy.deepcopy(before)
    after["autospire"]["rewards"] = [
        r for r in after["autospire"]["rewards"] if r["ref"] != parent["ref"]
    ]
    added = {
        **after["autospire"]["relics"][0],
        "ref": "parent-relic",
        "kind": parent["model_id"],
        "stats": {},
    }
    after["autospire"]["relics"].append(added)
    location = {"act": 1, "floor": 4}
    acquisition = {"t": "relic", **location, "id": model_id, "decision_id": 1}
    completion = {"t": "resolve", **location, "reward_kind": "RelicReward", "decision_id": 1}
    events = [
        {
            "t": "header",
            "replay_version": version,
            "character": "IRONCLAD",
            "ascension": 0,
            "seed": "reward",
            "starting_deck": source_deck,
            "potions": [{"id": p["kind"].split(".", 1)[1]} for p in before["autospire"]["potions"]],
        },
        {"t": "room", **location, "kind": "combat", "id": "TEST"},
        acquisition,
    ]
    if nested:
        child = {"t": "relic", **location, "id": "WAR_PAINT", "decision_id": 1}
        upgraded = source_deck[-1]
        events += [child, {"t": "upgrade", **location, "c": upgraded["c"], "id": upgraded["id"]}]
        after["autospire"]["relics"].append(
            {**added, "ref": "child-relic", "kind": "RELIC.WAR_PAINT"}
        )
        next(c for c in after["autospire"]["cards"] if c["ref"] == deck[-1]["ref"])["upgrade"] += 1
    events.append(completion)
    if trailing:
        extra = {
            **copy.deepcopy(deck[0]),
            "ref": "new-permanent-card",
            "kind": "CARD.CLUMSY",
            "upgrade": 0,
        }
        after["autospire"]["cards"].append(extra)
        events += [
            {"t": "acquire", **location, "source": "event", "c": 101, "id": "CLUMSY"},
            {"t": "deck", **location, "cards": [*source_deck, {"c": 101, "id": "CLUMSY", "up": 0}]},
        ]
    if explicit:
        completion["id"] = model_id
    if offered:
        events.insert(
            2,
            {
                "t": "decision",
                **location,
                "decision_id": 1,
                "decision_type": "relic_reward",
                "n_presented": 1,
                "n_selectable": 1,
                "options": [
                    {
                        "option_kind": "relic",
                        "option_id": model_id,
                        "presented": True,
                        "selectable": True,
                    }
                ],
            },
        )
    if fault == "wrong_relic":
        acquisition["id"] = "OTHER"
    elif fault == "missing_acquisition":
        events.remove(acquisition)
    elif fault == "event_room":
        events[1]["kind"] = "event"
    elif fault == "unknown_room":
        events.pop(1)
    elif fault == "wrong_offer":
        events[2]["options"][0]["option_id"] = "OTHER"
    elif fault == "duplicate_source":
        events.insert(-1, copy.deepcopy(acquisition))
    elif fault == "duplicate_native":
        duplicate = {**parent, "ref": "duplicate-reward",
                     "index": max(reward["index"] for reward in before["autospire"]["rewards"]) + 1}
        before["autospire"]["rewards"].append(duplicate)
        before["autospire"]["legal_actions"].append({
            "tokens": ["take_reward", duplicate["ref"]],
            "command": {"cmd": "action", "action": "take_reward",
                        "args": {"reward_index": duplicate["index"]}},
        })
    elif fault == "wrong_decision":
        completion["decision_id"] = 99
    elif fault == "wrong_floor":
        completion["floor"] += 1
    elif fault in {"room", "room_exit", "act", "header", "replay_resume", "replay_pause", "end"}:
        marker = {"t": fault, **location}
        if fault == "room":
            marker.update(kind="combat", id="OTHER")
        elif fault == "replay_resume":
            marker["header"] = events[0]
        events.insert(-1, marker)
    elif fault == "unrelated_outcome":
        events.insert(
            -1, {"t": "outcome", **location, "decision_type": "event", "outcome": "chosen"}
        )
    elif fault == "not_owned":
        after["autospire"]["relics"].remove(added)
    elif fault == "still_pending":
        after["autospire"]["rewards"].append(copy.deepcopy(parent))
    elif fault == "wrong_nested_relic":
        child["id"] = "OTHER"
    elif fault == "wrong_upgrade":
        next(c for c in after["autospire"]["cards"] if c["ref"] == deck[-1]["ref"])["upgrade"] -= 1
    elif fault == "ordinary_upgrade":
        upgraded = source_deck[-1]
        events.insert(events.index(completion), {"t": "upgrade", **location,
                                               "c": upgraded["c"], "id": upgraded["id"]})
        next(c for c in after["autospire"]["cards"] if c["ref"] == deck[-1]["ref"])["upgrade"] += 1
    elif fault == "extra_upgrade":
        events.insert(-1, copy.deepcopy(events[-2]))
    elif fault == "deck_snapshot":
        events.insert(-1, {"t": "deck", **location, "cards": []})
    elif fault == "unrecorded_card":
        after["autospire"]["cards"].append({**deck[0], "ref": "unknown-new-card"})
    elif fault == "wrong_acquire":
        events[-2]["id"] = "INJURY"
    elif fault == "reused_tail_cid":
        events[-2]["c"] = source_deck[0]["c"]
        events.pop(-1)  # No later complete snapshot can supply the missing proof.
    elif fault == "masked_remove":
        events[-1:-1] = [
            {"t": "remove", **location, "c": source_deck[0]["c"], "id": source_deck[0]["id"]},
            {"t": "acquire", **location, "c": 101, "id": source_deck[0]["id"]},
        ]
    elif fault in {"reused_acquire", "duplicate_acquire"}:
        acquired = {
            "t": "acquire",
            **location,
            "c": source_deck[0]["c"] if fault == "reused_acquire" else 101,
            "id": source_deck[0]["id"],
        }
        for index in range(1 if fault == "reused_acquire" else 2):
            events.insert(-1, copy.deepcopy(acquired))
            after["autospire"]["cards"].append({**deck[0], "ref": "new-card-" + str(index)})
    elif fault in after["replay_evidence"]:
        after["replay_evidence"][fault] = [{}]
    events.append({"t": "decision", **location, "decision_id": 2})
    for seq, event in enumerate(events):
        event["s"] = seq
    original = copy.deepcopy(events)
    commands = []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return copy.deepcopy(before)

        def submit(self, prefix, *, revision):
            commands.append(prefix)
            return copy.deepcopy(after)

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    result, samples = execution_segment._convert_segment(events, ROOT, include_noncombat=True)
    assert events == original
    return result, samples, commands


@pytest.mark.parametrize("nested,trailing", [(False, False), (True, False), (False, True)])
def test_v6_legacy_relic_input_supports_only_one_effect_and_preserved_deck(monkeypatch, nested, trailing):
    result, samples, commands = reward_run(monkeypatch, nested=nested, trailing=trailing)
    expected = ("relic reward completion without recorded input" if nested
                else "legacy relic reward changed deck members" if trailing else "missing terminal")
    assert result["error"] == expected, result
    assert len(commands) == (0 if nested else 1)
    if not nested and not trailing:
        assert result["actions"][0]["submission_index"] == 2
        assert result["actions"][0]["source_index"] == 3
        assert result["checks"]["reward_completion"] == 1
    assert result["normalized_relic_rewards"] == []
    assert samples == []


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_relic",
        "missing_acquisition",
        "duplicate_native",
        "wrong_decision",
        "wrong_floor",
        "room",
        "room_exit",
        "act",
        "header",
        "replay_resume",
        "replay_pause",
        "end",
        "unrelated_outcome",
    ],
)
def test_legacy_reward_does_not_infer_from_unique_native_reward_alone(monkeypatch, fault):
    result, samples, commands = reward_run(monkeypatch, fault=fault)
    assert result["error"] != "missing terminal", result
    assert commands == []
    assert samples == []


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate_source",
        "not_owned",
        "still_pending",
        "wrong_nested_relic",
        "wrong_upgrade",
        "extra_upgrade",
        "deck_snapshot",
        "unrecorded_card",
        "selections",
        "generated_cards",
        "drawn_cards",
        "played_cards",
        "spawned_enemies",
    ],
)
def test_unrecorded_reward_never_runs_nested_effect_recovery(monkeypatch, fault):
    result, samples, commands = reward_run(monkeypatch, fault=fault, nested=True)
    assert result["error"] != "missing terminal", result
    assert commands == []
    assert result["normalized_relic_rewards"] == []
    assert samples == []


def test_trailing_acquisition_cannot_hide_wrong_explicit_card(monkeypatch):
    result, samples, _ = reward_run(monkeypatch, trailing=True, fault="wrong_acquire")
    assert result["error"] == "legacy relic reward changed deck members", result
    assert samples == []


def test_v7_missing_id_is_not_normalized(monkeypatch):
    result, _, commands = reward_run(monkeypatch, version=7)
    assert result["error"] == "relic reward completion without recorded input"
    assert commands == []


def test_legacy_relic_claim_precedes_upgrade_and_completes_at_resolve(monkeypatch):
    result, samples, commands = reward_run(monkeypatch, fault="ordinary_upgrade")
    assert result["error"] == "missing terminal", result
    assert len(commands) == 1
    action = result["actions"][0]
    assert action["submission_index"] == 2 and action["source_index"] == 4
    assert result["checks"]["reward_completion"] == 1
    assert all(entry["effects_complete"] for entry in result["input_order"])
    assert samples == []


@pytest.mark.parametrize("fault", ["event_room", "unknown_room", "wrong_offer"])
def test_legacy_relic_source_cannot_override_room_or_explicit_offer(monkeypatch, fault):
    result, samples, commands = reward_run(monkeypatch, fault=fault, offered=fault == "wrong_offer")
    assert result["error"] == "relic reward completion without recorded input", result
    assert commands == [] and samples == []


@pytest.mark.parametrize("fault,error", [("not_owned", "completed relic reward not owned"),
                                         ("still_pending", "reward still pending at completion")])
def test_legacy_relic_retains_existing_native_completion_proof(monkeypatch, fault, error):
    result, samples, commands = reward_run(monkeypatch, fault=fault)
    assert result["error"] == error, result
    assert len(commands) == 1 and samples == []


@pytest.mark.parametrize("version", [6, 7])
def test_v7_explicit_id_keeps_existing_reward_path(monkeypatch, version):
    result, _, commands = reward_run(monkeypatch, version=version, explicit=True)
    assert result["error"] == "missing terminal", result
    assert len(commands) == 1
    assert result["normalized_relic_rewards"] == []


@pytest.mark.parametrize("fault", ["masked_remove", "reused_acquire", "duplicate_acquire"])
def test_unrecorded_reward_cannot_mask_unremoved_or_reused_instance(monkeypatch, fault):
    result, samples, commands = reward_run(monkeypatch, fault=fault)
    assert result["error"] != "missing terminal", result
    assert commands == []
    assert result["normalized_relic_rewards"] == []
    assert samples == []


def test_reward_trailing_new_card_cannot_reuse_existing_cid_without_snapshot(monkeypatch):
    result, samples, _ = reward_run(monkeypatch, trailing=True, fault="reused_tail_cid")
    assert result["error"] == "legacy relic reward changed deck members", result
    assert result["normalized_relic_rewards"] == []
    assert samples == []


@pytest.mark.parametrize("version", [6, 7])
@pytest.mark.parametrize("nested,trailing", [(False, False), (True, False), (False, True)])
def test_explicit_relic_decision_claims_once_before_effects(monkeypatch, version, nested, trailing):
    result, samples, commands = reward_run(
        monkeypatch, version=version, explicit=True, offered=True, nested=nested, trailing=trailing
    )
    assert result["error"] == "missing terminal", result
    assert len(commands) == 1 and commands[0][0] == "take_reward"
    assert result["actions"][0]["sequence"] == 2
    assert result["checks"]["early_relic_reward"] == result["checks"]["reward_completion"] == 1
    assert result["normalized_relic_rewards"] == []
    assert samples == []


@pytest.mark.parametrize(
    "fault,error",
    [
        ("not_owned", "completed relic reward not owned"),
        ("still_pending", "reward still pending at completion"),
    ],
)
def test_explicit_relic_decision_retains_native_completion_checks(monkeypatch, fault, error):
    result, samples, commands = reward_run(
        monkeypatch, version=7, explicit=True, offered=True, fault=fault
    )
    assert result["error"] == error, result
    assert len(commands) == 1
    assert samples == []

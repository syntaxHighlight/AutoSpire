"""Converter gold integration preserves FIFO writes and native action binding."""

import copy
import json
from pathlib import Path

import pytest

import autospire.replay.execution.segment as execution_segment

ROOT = Path(__file__).parents[3]


def entry(before=99, after=49, cursor=0, *, operation="lose_gold", **fields):
    return {
        "cursor": cursor,
        "before": before,
        "after": after,
        "delta": after - before,
        "operation": operation,
        "requested": abs(after - before),
        "loss_type": "Spent" if operation == "lose_gold" else None,
        "was_stolen_back": False if operation == "gain_gold" else None,
        "player_ref": "player",
        "player_kind": "CHARACTER.IRONCLAD",
        "act": 1,
        "floor": 3,
        "room_kind": "EVENT.TEA_MASTER",
        "actor_ref": None,
        "actor_kind": None,
        "actor_slot": None,
        "cause_ref": None,
        "cause_kind": None,
        **fields,
    }


def event_run(monkeypatch, *, fault=None, version=6, native_gold=True, writes=None, sources=None):
    before = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"][0][
        "before"
    ]
    before["context"].update(act=1, floor=3)
    before["autospire"]["enemies"] = []
    before["autospire"]["rewards"] = []
    option = "TEA_MASTER.pages.INITIAL.options.BONE_TEA"
    choice = before["autospire"]["choices"][0]
    choice.update(kind=option, context="EVENT.TEA_MASTER:INITIAL", enabled=True)
    before["replay_evidence"] = {"gold_history_version": 1, "gold_changes": [], "selections": []}
    if not native_gold:
        before["replay_evidence"].pop("gold_history_version")
    after = copy.deepcopy(before)
    after["decision"] = "map_select"
    after["autospire"]["choices"] = []
    writes = [entry()] if writes is None else copy.deepcopy(writes)
    after["player"]["gold"] = writes[-1]["after"] if writes else before["player"]["gold"]
    after["replay_evidence"]["gold_changes"] = writes
    if fault == "floor":
        writes[0]["floor"] += 1
    elif fault == "actor":
        writes[0]["actor_ref"] = "unknown-actor"
    elif fault == "action":
        writes[0].update(
            loss_type="Stolen",
            actor_ref="gremlin",
            actor_kind="MONSTER.GREMLIN_MERC",
            cause_ref="thievery",
            cause_kind="POWER.THIEVERY_POWER",
        )
    elif fault == "choice_context":
        choice["context"] = "EVENT.OTHER:INITIAL"
    elif fault == "balance":
        after["player"]["gold"] += 1
    elif fault == "cursor":
        writes[0]["cursor"] += 1
    elif fault == "chain":
        writes[0]["before"] -= 1
        writes[0]["delta"] += 1
    elif fault == "player":
        writes[0]["player_kind"] = "CHARACTER.SILENT"
    location = {"act": 1, "floor": 3}
    offer = {
        "t": "decision",
        **location,
        "decision_id": 1,
        "decision_type": "event",
        "event_id": "TEA_MASTER",
        "options": [{"option_id": option, "selectable": True}],
    }
    empty = {**offer, "decision_id": 2, "options": [], "n_presented": 0, "n_selectable": 0}
    events = [
        {
            "t": "header",
            "replay_version": version,
            "character": "IRONCLAD",
            "ascension": 0,
            "seed": "gold",
        },
        {
            "t": "room",
            **location,
            "kind": "event",
            "id": "TEA_MASTER",
            "depth": 3,
            "replay_depth_origin": "v6_room_depth_from_context",
        },
        offer,
        {
            "t": "outcome",
            **location,
            "decision_id": 1,
            "decision_type": "event",
            "outcome": "chosen",
            "option_id": option,
        },
        *([{**location, **event} for event in sources] if sources else []),
        empty,
        {
            "t": "outcome",
            **location,
            "decision_id": 2,
            "decision_type": "event",
            "outcome": "chosen",
            "option_id": "PROCEED",
        },
    ]
    commands = []
    if fault == "choice_context":
        events[-2].update(gold_on_hand=after["player"]["gold"])
    for seq, event in enumerate(events):
        event["s"] = seq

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
    return result, samples, commands


def test_v6_event_expense_uses_bound_choice_and_gold_snapshot(monkeypatch):
    result, samples, commands = event_run(
        monkeypatch,
        sources=[
            {
                "t": "decision",
                "decision_id": 9,
                "decision_type": "deck_select_enchant",
                "gold_on_hand": 49,
            }
        ],
    )
    assert result["error"] == "missing terminal", result
    assert len(commands) == 1
    assert result["gold_history_enabled"]
    assert result["gold_evidence"][0]["origin"] == "v6_native_event_gold_loss"
    assert result["gold_evidence"][0]["source_sequence"] is None
    assert result["gold_evidence"][0]["action_sequence"] == 3
    assert result["inferred_room_depths"] == [
        {"sequence": 1, "depth": 3, "origin": "v6_room_depth_from_context"}
    ]
    assert samples == []


@pytest.mark.parametrize(
    "fault", ["floor", "actor", "action", "choice_context", "balance", "cursor", "chain", "player"]
)
def test_native_gold_context_and_history_cannot_be_relaxed(monkeypatch, fault):
    result, samples, _ = event_run(monkeypatch, fault=fault)
    assert result["error"] != "missing terminal", result
    assert samples == []


def test_assignment_is_never_reclassified_as_an_event_expense(monkeypatch):
    result, _, _ = event_run(monkeypatch, writes=[entry(operation="assignment")])
    assert result["error"] == "unverified native gold assignment", result


@pytest.mark.parametrize(
    "sources", [None, [{"t": "decision", "decision_id": 9, "gold_on_hand": 109}]]
)
def test_unrecorded_gain_cannot_hide_at_checkpoint_or_snapshot(monkeypatch, sources):
    result, samples, _ = event_run(
        monkeypatch, writes=[entry(99, 109, operation="gain_gold")], sources=sources
    )
    assert "unmatched native" in result["error"], result
    assert samples == []


def test_debit_and_refund_match_distinct_source_native_writes(monkeypatch):
    result, _, _ = event_run(
        monkeypatch,
        writes=[entry(99, 89), entry(89, 99, 1, operation="gain_gold", was_stolen_back=True)],
        sources=[{"t": "gold", "gold": 99, "d": 10}],
    )
    assert result["error"] == "missing terminal", result
    assert [r["delta"] for r in result["gold_evidence"]] == [-10, 10]
    assert result["gold_evidence"][-1]["source_sequence"] == 4


@pytest.mark.parametrize(
    "source",
    [
        {"gold": 110},
        {"gold": 109, "d": 9},
        {"gold": 109, "src": "stolen_back"},
        {"gold": 109, "mine": False},
    ],
)
def test_source_gain_cannot_contradict_native_balance_delta_or_origin(monkeypatch, source):
    result, _, _ = event_run(
        monkeypatch,
        writes=[entry(99, 109, operation="gain_gold")],
        sources=[{"t": "gold", **source}],
    )
    assert result["error"] != "missing terminal", result


def test_source_gains_cannot_search_past_fifo_mismatch(monkeypatch):
    result, _, _ = event_run(
        monkeypatch,
        writes=[entry(99, 109, operation="gain_gold"), entry(109, 119, 1, operation="gain_gold")],
        sources=[{"t": "gold", "gold": 119}, {"t": "gold", "gold": 109}],
    )
    assert result["error"] == "recorded gold gain mismatch", result


def test_v6_without_gold_history_keeps_existing_path(monkeypatch):
    result, _, _ = event_run(monkeypatch, native_gold=False, writes=[])
    assert result["error"] == "missing terminal", result
    assert not result["gold_history_enabled"]
    assert result["gold_evidence"] == []


def test_pure_v7_does_not_enable_legacy_gold_deduction(monkeypatch):
    result, _, _ = event_run(monkeypatch, version=7)
    assert not result["gold_history_enabled"]
    assert result["gold_evidence"] == []
    assert result["error"] != "missing terminal"  # v7 empty-offer navigation remains real input.


def reward_run(monkeypatch, *, wrong_amount=False, wrong_sequence=False):
    before = json.loads((ROOT / "tests/fixtures/protocol/reward-screen.json").read_text())["steps"][
        0
    ]["before"]
    reward = next(r for r in before["autospire"]["rewards"] if r["kind"] == "gold")
    before["replay_evidence"] = {"gold_history_version": 1, "gold_changes": []}
    after = copy.deepcopy(before)
    after["player"]["gold"] += reward["amount"]
    after["autospire"]["rewards"] = [
        r for r in after["autospire"]["rewards"] if r["ref"] != reward["ref"]
    ]
    after["replay_evidence"]["gold_changes"] = [
        entry(99, 99 + reward["amount"], operation="gain_gold", room_kind="ENCOUNTER.TEST")
    ]
    location = {"act": 1, "floor": 3}
    events = [
        {
            "t": "header",
            "replay_version": 6,
            "character": "IRONCLAD",
            "ascension": 0,
            "seed": "reward",
        },
        {"t": "room", **location, "kind": "combat", "id": "TEST"},
        {"t": "gold", **location, "gold": after["player"]["gold"] + int(wrong_amount)},
        {
            "t": "resolve",
            **location,
            "decision_id": 1,
            "reward_kind": "GoldReward",
            "gold": reward["amount"],
        },
        {"t": "decision", **location, "decision_id": 2},
    ]
    for seq, event in enumerate(events):
        event["s"] = seq + int(wrong_sequence and seq >= 3)
    submitted = []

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
            submitted.append(prefix)
            return copy.deepcopy(after)

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    return execution_segment._convert_segment(events, ROOT), submitted


def test_gold_reward_source_gain_defers_only_until_its_immediate_resolve(monkeypatch):
    (result, _), commands = reward_run(monkeypatch)
    assert result["error"] == "missing terminal", result
    assert len(commands) == 1
    assert result["gold_evidence"][0]["source_sequence"] == 2
    assert result["gold_evidence"][0]["action_sequence"] == 3


@pytest.mark.parametrize("wrong_amount,wrong_sequence", [(True, False), (False, True)])
def test_deferred_gold_reward_cannot_change_balance_or_sequence(
    monkeypatch, wrong_amount, wrong_sequence
):
    (result, _), _ = reward_run(
        monkeypatch, wrong_amount=wrong_amount, wrong_sequence=wrong_sequence
    )
    assert result["error"] != "missing terminal", result


def mixed_run(monkeypatch, *, missing_loss=False, wrong_loss=False, resume_gold=None):
    """Reload to v7 keeps the v6 run ledger and explicitly consumes v7 debits."""
    before = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"][0][
        "before"
    ]
    first_option = "TEA_MASTER.pages.INITIAL.options.BONE_TEA"
    before["autospire"]["choices"][0].update(kind=first_option, context="EVENT.TEA_MASTER:INITIAL")
    before["replay_evidence"] = {"gold_history_version": 1, "gold_changes": [], "selections": []}
    middle = copy.deepcopy(before)
    middle["player"]["gold"] = 49
    middle["autospire"]["choices"][0].update(kind="PROCEED", context="EVENT.TEA_MASTER:DONE")
    middle["replay_evidence"]["gold_changes"] = [entry()]
    after = copy.deepcopy(middle)
    after["decision"] = "map_select"
    after["autospire"]["choices"] = []
    after["player"]["gold"] = 39
    after["replay_evidence"]["gold_changes"].append(entry(49, 39, 1))
    location = {"act": 1, "floor": 3}
    header = {
        "t": "header",
        "replay_version": 6,
        "character": "IRONCLAD",
        "ascension": 0,
        "seed": "mixed",
    }
    events = [
        header,
        {"t": "room", **location, "kind": "event", "id": "TEA_MASTER"},
        {
            "t": "decision",
            **location,
            "decision_id": 1,
            "decision_type": "event",
            "event_id": "TEA_MASTER",
            "options": [{"option_id": first_option, "selectable": True}],
        },
        {
            "t": "outcome",
            **location,
            "decision_id": 1,
            "decision_type": "event",
            "outcome": "chosen",
            "option_id": first_option,
        },
        {
            "t": "replay_resume",
            **location,
            "gold": 49,
            "hp": before["player"]["hp"],
            "room_kind": "event",
            "header": {
                **header,
                "replay_version": 7,
                "potions": [],
                "starting_relics": [
                    r["kind"].split(".", 1)[1] for r in before["autospire"]["relics"]
                ],
            },
        },
        {"t": "room", **location, "kind": "event", "id": "TEA_MASTER"},
        {
            "t": "decision",
            **location,
            "decision_id": 2,
            "decision_type": "event",
            "event_id": "TEA_MASTER",
            "options": [{"option_id": "PROCEED", "selectable": True}],
        },
        {
            "t": "outcome",
            **location,
            "decision_id": 2,
            "decision_type": "event",
            "outcome": "chosen",
            "option_id": "PROCEED",
        },
    ]
    if resume_gold is not None:
        events.insert(5, {"t": "gold", **location, "gold": 49, **resume_gold})
    if not missing_loss:
        events.append(
            {
                "t": "gold",
                **location,
                "gold": 39,
                "d": -9 if wrong_loss else -10,
                "src": "spent",
                "mine": True,
            }
        )
    events.append({"t": "replay_pause", **location})
    for sequence, event in enumerate(events):
        event["s"] = sequence

    class Client:
        def __init__(self, engine):
            self.responses = iter([middle, after])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return copy.deepcopy(before)

        def submit(self, prefix, *, revision):
            return copy.deepcopy(next(self.responses))

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    return execution_segment._convert_segment(events, ROOT)[0]


def test_v6_to_v7_resume_preserves_ledger_and_matches_explicit_debit(monkeypatch):
    result = mixed_run(monkeypatch)
    assert result["error"] == "validated reload boundary", result
    assert [r["origin"] for r in result["gold_evidence"]] == [
        "v6_native_event_gold_loss",
        "recorded_native_gold_loss",
    ]
    assert [r["native_cursor"] for r in result["gold_evidence"]] == [0, 1]
    assert result["gold_evidence"][-1]["source_sequence"] == 8


@pytest.mark.parametrize("missing_loss,wrong_loss", [(True, False), (False, True)])
def test_v7_resume_cannot_continue_using_omitted_v6_debit_policy(
    monkeypatch, missing_loss, wrong_loss
):
    result = mixed_run(monkeypatch, missing_loss=missing_loss, wrong_loss=wrong_loss)
    assert result["error"] != "validated reload boundary", result
    assert len(result["gold_evidence"]) == 1


def test_saved_absolute_gold_snapshot_is_checked_without_inventing_a_write(monkeypatch):
    result = mixed_run(monkeypatch, resume_gold={})
    assert result["error"] == "validated reload boundary", result
    assert len(result["gold_evidence"]) == 2


@pytest.mark.parametrize(
    "resume_gold",
    [
        {"d": -123, "src": "stolen", "mine": False},
        {"d": -10, "src": "spent"},
        {"d": 10},
        {"src": "spent"},
        {"mine": False},
    ],
)
def test_load_gold_snapshot_cannot_hide_transaction_metadata(monkeypatch, resume_gold):
    result = mixed_run(monkeypatch, resume_gold=resume_gold)
    assert result["error"] != "validated reload boundary", result
    assert len(result["gold_evidence"]) == 1


def shop_removal_run(
    monkeypatch,
    *,
    wrong_price=False,
    duplicate_payment=False,
    missing_receipt=False,
    crossed_room=False,
    pre_room=None,
):
    steps = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"]
    opening, selected = copy.deepcopy(steps[6:8])
    before, middle, after = opening["before"], opening["after"], selected["after"]
    gold = before["player"]["gold"]
    price = gold - after["player"]["gold"]
    for state in (before, middle, after):
        state["replay_evidence"] = {"gold_history_version": 1, "gold_changes": []}
    writes = [entry(gold, gold - price, room_kind=None)]
    if duplicate_payment:
        writes.append(entry(gold - price, gold - 2 * price, 1, room_kind=None))
        after["player"]["gold"] = gold - 2 * price
    after["replay_evidence"]["gold_changes"] = writes
    deck = [c for c in middle["autospire"]["cards"] if c["zone"] == "deck"]
    candidates = {c["ref"] for c in middle["autospire"]["prompt"]["candidates"]}
    picked = next((i, c) for i, c in enumerate(deck) if c["ref"] == selected["action"][1])
    location = {"act": 1, "floor": 3}
    events = [
        {
            "t": "header",
            "replay_version": 6,
            "character": "IRONCLAD",
            "ascension": 0,
            "seed": "shop",
        },
        {"t": "room", **location, "kind": "shop"},
        {
            "t": "shop",
            **location,
            "gold": gold,
            "removal_stocked": True,
            "removal_cost": price + int(wrong_price),
        },
        {
            "t": "decision",
            **location,
            "decision_id": 1,
            "decision_type": "deck_select_remove",
            "n_presented": len(deck),
            "n_selectable": len(candidates),
            "min_select": 1,
            "max_select": 1,
            "options": [
                {
                    "option_index": i,
                    "option_id": c["kind"].split(".", 1)[1],
                    "instance_id": i + 1,
                    "up": c["upgrade"],
                    "presented": True,
                    "selectable": c["ref"] in candidates,
                }
                for i, c in enumerate(deck)
            ],
        },
        {
            "t": "pick",
            **location,
            "decision_id": 1,
            "decision_type": "deck_select_remove",
            "selector": "human",
            "n_picked": 1,
            "cards": [
                {
                    "option_index": picked[0],
                    "c": picked[0] + 1,
                    "id": picked[1]["kind"].split(".", 1)[1],
                    "up": picked[1]["upgrade"],
                }
            ],
        },
    ]
    if crossed_room:
        # Same floor and identical posted price cannot reuse another room's
        # source shop snapshot as this selection's opening proof.
        events.insert(3, {"t": "room", **location, "kind": "shop"})
    initial = before
    responses = [middle, after]
    if pre_room is not None:
        initial = copy.deepcopy(steps[8]["after"])
        initial["player"] = copy.deepcopy(before["player"])
        initial["replay_evidence"] = copy.deepcopy(before["replay_evidence"])
        node = initial["autospire"]["legal_actions"][0]["command"]["args"]
        coord = f"{node['col']},{node['row']}"
        events[1].update(kind="merchant", coord=coord)
        events[1], events[2] = events[2], events[1]  # Actual v6 writes shop before room.
        if pre_room == "outcome":
            events.insert(
                1,
                {
                    "t": "outcome",
                    **location,
                    "decision_type": "map_node",
                    "decision_id": 9,
                    "outcome": "chosen",
                    "option_id": coord,
                },
            )
        responses.insert(0, before)
    if not missing_receipt:
        events.append(
            {
                "t": "buy",
                **location,
                "kind": "removal_service",
                "cost_resource": "gold",
                "cost_current": price,
                "gold_on_hand": after["player"]["gold"],
            }
        )
    events.append({"t": "replay_pause", **location})
    for sequence, event in enumerate(events):
        event["s"] = sequence

    class Client:
        def __init__(self, engine):
            self.responses = iter(responses)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return copy.deepcopy(initial)

        def submit(self, prefix, *, revision):
            return copy.deepcopy(next(self.responses))

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    return execution_segment._convert_segment(events, ROOT)[0]


def test_shop_selection_payment_uses_bound_opening_price_and_source_receipt(monkeypatch):
    result = shop_removal_run(monkeypatch)
    assert result["error"] == "validated reload boundary", result
    assert result["gold_evidence"][0]["origin"] == "recorded_native_shop_gold_loss"
    assert result["gold_evidence"][0]["payment_source_sequence"] == 3
    assert result["gold_evidence"][0]["action_sequence"] == 4


@pytest.mark.parametrize("pre_room", ["room", "outcome"])
def test_shop_snapshot_before_room_binds_only_verified_merchant_entry(monkeypatch, pre_room):
    result = shop_removal_run(monkeypatch, pre_room=pre_room)
    assert result["error"] == "validated reload boundary", result
    assert result["actions"][0]["action"] == "select_map_node"
    assert result["gold_evidence"][0]["origin"] == "recorded_native_shop_gold_loss"


@pytest.mark.parametrize(
    "fault", ["wrong_price", "duplicate_payment", "missing_receipt", "crossed_room"]
)
def test_shop_removal_cannot_guess_price_reuse_receipt_or_omit_receipt(monkeypatch, fault):
    result = shop_removal_run(monkeypatch, **{fault: True})
    assert result["error"] != "validated reload boundary", result

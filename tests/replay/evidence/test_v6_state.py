"""Legacy hand recovery binds native history to the checked prior hand."""

import copy
import json
from pathlib import Path

import pytest

import autospire.replay.evidence.source_cards as source_cards
import autospire.replay.execution.converter as converter
import autospire.replay.execution.segment as execution_segment

ROOT = Path(__file__).parents[3]


def partitions():
    cards = {
        "a": {"ref": "a", "kind": "CARD.STRIKE", "upgrade": 0},
        "b": {"ref": "b", "kind": "CARD.DEFEND", "upgrade": 1},
    }
    event = {"flushed": [copy.deepcopy(cards["a"])], "retained": [copy.deepcopy(cards["b"])]}
    return event, [10, 11], {10: "a", 11: "b"}, cards


def test_native_flush_preserves_retained_source_identity():
    args = partitions()
    original = copy.deepcopy(args)
    assert source_cards.native_retained_hand(*args) == [11]
    assert args == original


def test_native_flush_retained_order_comes_from_receipt_after_card_returns():
    event, previous, refs, cards = partitions()
    event['flushed'] = []
    event['retained'] = [copy.deepcopy(cards['b']), copy.deepcopy(cards['a'])]
    assert source_cards.native_retained_hand(event, previous, refs, cards) == [11, 10]
    assert previous == [10, 11]


@pytest.mark.parametrize(
    "fault",
    [
        "unknown_ref",
        "wrong_kind",
        "changed_upgrade",
        "overlap",
        "duplicate",
        "omitted",
        "alias",
        "unknown_source",
    ],
)
def test_native_flush_refuses_unproved_partition(fault):
    event, previous, refs, cards = partitions()
    if fault == "unknown_ref":
        event["flushed"][0]["ref"] = "other"
    if fault == "wrong_kind":
        event["flushed"][0]["kind"] = "CARD.OTHER"
    if fault == "changed_upgrade":
        event["retained"][0]["upgrade"] = 0
    if fault == "overlap":
        event["retained"].append(copy.deepcopy(event["flushed"][0]))
    if fault == "duplicate":
        event["flushed"].append(copy.deepcopy(event["flushed"][0]))
    if fault == "omitted":
        event["retained"] = []
    if fault == "alias":
        refs[11] = "a"
    if fault == "unknown_source":
        refs.pop(11)
    with pytest.raises(ValueError, match="native flush:"):
        source_cards.native_retained_hand(event, previous, refs, cards)


def flush_run(
    monkeypatch, *, fault=None, redraw=False, early=False, departure=False, version=6,
    boundary="commit", turn_card_capability=False, second_turn=False,
):
    before = json.loads((ROOT / "tests/fixtures/replay/generated-card-states.json").read_text())[
        "frames"
    ]["before"]
    hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
    observed = {c["ref"]: c for c in hand}
    before["replay_evidence"] = {
        "card_payment_version": 1,
        "hand_flush_version": 1,
        "card_departure_version": 1,
        "played_cards": [],
        "generated_cards": [],
        "card_departures": [],
        "hand_flushes": [],
        "drawn_cards": [{"ref": c["ref"], "kind": c["kind"], "turn_start": True} for c in hand],
    }
    retained = hand[0]
    departed = hand[-1] if departure else None
    flushed = [c for c in hand if c is not retained and c is not departed]
    after = copy.deepcopy(before)
    after["round"] += 1
    after["autospire"]["legal_actions"] = [
        action
        for action in after["autospire"]["legal_actions"]
        if action["tokens"][0] == "end_turn" or action["tokens"][1] == retained["ref"]
    ]
    for card in after["autospire"]["cards"]:
        if card["ref"] in observed and card["ref"] != retained["ref"]:
            card["zone"] = "exhaust" if departed and card["ref"] == departed["ref"] else "discard"
            card["index"] = None
    evidence = after["replay_evidence"]
    native = {
        "round": 1,
        "departure_cursor": int(departure),
        "play_cursor": 0,
        "draw_cursor": len(hand),
        "flushed": [{"ref": c["ref"], "kind": c["kind"], "upgrade": c["upgrade"]} for c in flushed],
        "retained": [
            {"ref": retained["ref"], "kind": retained["kind"], "upgrade": retained["upgrade"]}
        ],
    }
    evidence["hand_flushes"] = [native]
    if departure:
        evidence["card_departures"] = [
            {
                "event": "exhaust",
                "ref": departed["ref"],
                "kind": departed["kind"],
                "upgrade": departed["upgrade"],
            }
        ]
    if fault == "missing_history":
        after["replay_evidence"].pop("hand_flush_version")
    if fault == "multiple":
        evidence["hand_flushes"].append(copy.deepcopy(native))
    if fault == "wrong_round":
        native["round"] = 2
    if fault == "unobserved_draw":
        native["draw_cursor"] += 1
    if fault == "missing_retained":
        native["retained"] = []
    if fault == "native_exhaust_missing":
        evidence["card_departures"] = []
        native["departure_cursor"] = 0
    if fault == "native_exhaust_wrong":
        evidence["card_departures"][0]["event"] = "discard"
    if fault == "forged_departure":
        # An unverified discard cannot erase a card that the real flush retained.
        evidence["card_departures"] = [
            {
                "event": "discard",
                "ref": retained["ref"],
                "kind": retained["kind"],
                "upgrade": retained["upgrade"],
            }
        ]
        native["departure_cursor"] = 1
    if fault == "post_flush_return":
        next(c for c in after["autospire"]["cards"] if c["ref"] == flushed[0]["ref"]).update(
            zone="hand", index=1
        )
    if fault == "post_flush_remove":
        next(c for c in after["autospire"]["cards"] if c["ref"] == retained["ref"]).update(
            zone="discard", index=None
        )
    if fault == "post_flush_upgrade":
        next(c for c in after["autospire"]["cards"] if c["ref"] == retained["ref"])["upgrade"] += 1
    if redraw:
        drawn = flushed[0]
        next(c for c in after["autospire"]["cards"] if c["ref"] == drawn["ref"]).update(
            zone="hand", index=1
        )
        evidence["drawn_cards"].append(
            {"ref": drawn["ref"], "kind": drawn["kind"], "turn_start": True}
        )
    events = [
        {
            "t": "header",
            "s": 0,
            "character": "REGENT",
            "ascension": 10,
            "seed": "flush",
            "replay_version": version,
        },
        {
            "t": "combat_start",
            "s": 1,
            "enemies": [
                {
                    "cid": i,
                    "id": c["kind"].split(".", 1)[1],
                    "hp": before["enemies"][i]["hp"],
                    "max_hp": before["enemies"][i]["max_hp"],
                }
                for i, c in enumerate(before["autospire"]["enemies"])
            ],
        },
        *[
            {"t": "draw", "s": i + 2, "c": i, "id": c["kind"].split(".", 1)[1]}
            for i, c in enumerate(hand)
        ],
        *([{"t": "energy", "s": 99, "energy": before["energy"]}] if version == 7 else []),
        {"t": "turn", "s": 100, "side": "player", "n": 1},
        *(
            [
                {
                    "t": "exhaust",
                    "s": 101,
                    "c": len(hand) - 1,
                    "id": departed["kind"].split(".", 1)[1],
                }
            ]
            if departure
            else []
        ),
        *(
            [{"t": "discard", "s": 101, "c": 0, "id": retained["kind"].split(".", 1)[1]}]
            if fault == "forged_departure"
            else []
        ),
        {"t": "end_turn", "s": 102, "side": "player", "n": 1},
        *(
            [{"t": "draw", "s": 103, "c": hand.index(drawn), "id": drawn["kind"].split(".", 1)[1]}]
            if redraw
            else []
        ),
        {"t": "turn", "s": 104, "side": "player", "n": 2},
        {
            "t": "play",
            "s": 105,
            "c": 0,
            "id": retained["kind"].split(".", 1)[1],
            "up": retained["upgrade"],
            "cost_paid": 1,
            "stars_paid": 0,
        },
        {"t": "combat_end", "s": 106, "result": "victory"},
        {"t": "decision", "s": 107, "decision_id": 1},
    ]
    if fault == "post_flush_upgrade":
        next(e for e in events if e["t"] == "play")["up"] += 1
        events.insert(
            -3, {"t": "upgrade", "s": 104, "c": 0, "id": retained["kind"].split(".", 1)[1]}
        )
    terminal = copy.deepcopy(after)
    terminal.update(decision="reward_screen")
    terminal.pop("round", None)
    terminal["replay_evidence"]["played_cards"].append(
        {
            "ref": retained["ref"],
            "kind": retained["kind"],
            "auto": False,
            "target": None,
            "play_index": 0,
            "play_count": 1,
            "result_pile": "discard",
            "cost_paid": 1,
            "stars_paid": 0,
        }
    )
    # Exercise the already-executed card-induced/auto end-turn branch by using
    # a valid early end_turn plan; the native command still executes exactly once.
    if early:
        auto = {
            "t": "play",
            "s": 101,
            "c": 0,
            "id": retained["kind"].split(".", 1)[1],
            "up": retained["upgrade"],
            "auto": early != "card",
            "play_index": 0,
            "play_count": 1,
            "cost_paid": int(early == "card"),
            "stars_paid": 0,
        }
        evidence["played_cards"] = [
            {
                "ref": retained["ref"],
                "kind": retained["kind"],
                "auto": early != "card",
                "target": None,
                "play_index": 0,
                "play_count": 1,
                "result_pile": "hand",
                "cost_paid": int(early == "card"),
                "stars_paid": 0,
            }
        ]
        native["play_cursor"] = 1
        terminal["replay_evidence"]["played_cards"] = (
            copy.deepcopy(evidence["played_cards"]) + terminal["replay_evidence"]["played_cards"]
        )
        events.insert(events.index(next(e for e in events if e["t"] == "end_turn")), auto)
    if boundary == "pause":
        events[-2:] = [{"t": "replay_pause", "s": 107}]
    elif boundary == "end":
        terminal["decision"] = "game_over"
        events[-2:] = [
            {"t": "gold", "s": 106, "gold": terminal["player"]["gold"]},
            {
                "t": "end", "s": 107,
                "hp": terminal["player"]["hp"], "max_hp": terminal["player"]["max_hp"],
                "final_deck": [
                    {"id": c["kind"].split(".", 1)[1], "up": c["upgrade"]}
                    for c in terminal["autospire"]["cards"] if c["zone"] == "deck"
                ],
                "final_relics": [r["kind"].split(".", 1)[1] for r in terminal["autospire"]["relics"]],
            },
        ]
    if fault == "late_departure":
        # This source event occurs after combat_end's check, before acceptance.
        # There is no corresponding native departure for this mapped instance.
        events.insert(-1, {"t": "discard", "c": 0, "id": retained["kind"].split(".", 1)[1]})
    elif fault == "late_native_departure":
        terminal["replay_evidence"]["card_departures"].append(
            {"event": "discard", "ref": retained["ref"], "kind": retained["kind"], "upgrade": 0}
        )
    elif fault == "late_native_flush":
        terminal["replay_evidence"]["hand_flushes"].append(copy.deepcopy(native))
    if turn_card_capability:
        events.insert(1, dict(t='room', kind='combat', id='fixture', depth=1, coord='1,1'))
    for sequence, event in enumerate(events):
        event["s"] = sequence
    if turn_card_capability:
        for frame in (before, after, terminal):
            frame['context'].update(act=1, floor=2)
            frame['replay_evidence'].update(
                turn_end_card_history_version=4, turn_end_card_events=[], pending_turn_end_cards=[],
                turn_end_card_combat_ref='combat', turn_end_card_player_ref='player',
                creature_combat_ref='combat', energy_player_ref='player', energy_pcs_ref='pcs')
            for flush in frame['replay_evidence']['hand_flushes']:
                flush['turn_end_card_cursor'] = 0
        for event in events:
            event.update(act=1, floor=2)
        events[0]['floor'] = 0
        if fault == 'card_trigger_round':
            next(e for e in events if e['t'] == 'end_turn')['n'] = 2
        elif fault == 'card_trigger_domain':
            after['replay_evidence']['turn_end_card_combat_ref'] = 'foreign'
        elif fault == 'card_trigger_extra_operation':
            after['replay_evidence']['turn_end_card_events'] = [{'unproved': True}]
        elif fault == 'card_trigger_multiple_rounds':
            after['round'] += 1
        elif fault in {'card_trigger_foreign_combat', 'card_trigger_foreign_player'}:
            key = 'turn_end_card_combat_ref' if fault.endswith('combat') else 'turn_end_card_player_ref'
            for frame in (before, after, terminal):
                frame['replay_evidence'][key] = 'foreign'
    second = None
    if second_turn:
        second = copy.deepcopy(after)
        second['round'] = 3
        second['replay_evidence']['hand_flushes'].append({**copy.deepcopy(native), 'round': 2, 'flushed': []})
        terminal['replay_evidence']['hand_flushes'] = copy.deepcopy(second['replay_evidence']['hand_flushes'])
        events[-3:-3] = [dict(t='end_turn', side='player', n=2, act=1, floor=2),
                        dict(t='turn', side='player', n=3, act=1, floor=2)]
        for sequence, event in enumerate(events):
            event['s'] = sequence
    submitted = []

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
            submitted.append(prefix)
            if second_turn and prefix[0] == 'end_turn':
                return second
            return (
                after
                if prefix[0] == "end_turn" or (early == "card" and len(submitted) == 1)
                else terminal
            )

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    return converter.convert(events, ROOT), submitted


@pytest.mark.parametrize("redraw", [False, True])
@pytest.mark.parametrize("departure", [False, True])
def test_v6_recovery_keeps_retain_and_proves_ethereal_departures(monkeypatch, redraw, departure):
    (result, samples), submitted = flush_run(monkeypatch, redraw=redraw, departure=departure)
    assert result["error"] == "missing terminal", result
    assert result["completed_combats"] == 1
    assert [a[0] for a in submitted] == ["end_turn", "play_card"]
    assert len(samples) == 2
    assert result["recovered_flushes"][0]["retained_card_ids"] == [0]
    assert result["checks"]["v6_native_hand_flush"] == result["checks"]["post_flush_hand"] == 1
    assert result["checks"].get("native_card_departure", 0) == int(departure)
    assert all("replay_evidence" not in s["observation"] for s in samples)


@pytest.mark.parametrize(
    "fault, error",
    [
        ("missing_history", "missing native hand flush evidence"),
        ("multiple", "missing or ambiguous native hand flush"),
        ("wrong_round", "native flush round mismatch"),
        ("unobserved_draw", "unvalidated effects before native flush"),
        ("missing_retained", "native flush: previous hand not fully partitioned"),
        ("native_exhaust_missing", "unvalidated native card departure"),
        ("native_exhaust_wrong", "native card departure mismatch"),
        ("forged_departure", "native flush: previous hand not fully partitioned"),
    ],
)
def test_v6_recovery_refuses_missing_or_unbound_native_evidence(monkeypatch, fault, error):
    (result, samples), _ = flush_run(
        monkeypatch, fault=fault, departure=fault.startswith("native_exhaust")
    )
    assert result["error"] == error, result
    assert samples == []


def test_v6_early_native_auto_end_turn_flush_binds_once(monkeypatch):
    (result, samples), submitted = flush_run(monkeypatch, early=True)
    assert result["error"] == "missing terminal", result
    assert len(samples) == 2
    assert [a[0] for a in submitted] == ["end_turn", "play_card"]
    assert result["checks"]["early_turn_end"] == result["checks"]["v6_native_hand_flush"] == 1


@pytest.mark.parametrize('turn_card_capability', [False, True])
def test_v6_card_induced_end_turn_flush_binds_once(monkeypatch, turn_card_capability):
    (result, samples), submitted = flush_run(monkeypatch, early="card", turn_card_capability=turn_card_capability)
    assert result["error"] == "missing terminal", result
    assert len(samples) == 2
    assert [a[0] for a in submitted] == ["play_card", "play_card"]
    assert result["checks"]["native_card_turn_end"] == result["checks"]["v6_native_hand_flush"] == 1


def test_card_induced_first_flush_advances_ledger_before_ordinary_end_turn(monkeypatch):
    (result, samples), submitted = flush_run(monkeypatch, early='card', turn_card_capability=True,
                                            second_turn=True)
    assert result['completed_combats'] == 1 and len(samples) == 3, result
    assert [a[0] for a in submitted] == ['play_card', 'end_turn', 'play_card']
    assert result['checks']['v6_native_hand_flush'] == 2


@pytest.mark.parametrize('fault', ['card_trigger_round', 'card_trigger_domain',
                                 'card_trigger_extra_operation', 'card_trigger_multiple_rounds',
                                 'card_trigger_foreign_combat', 'card_trigger_foreign_player'])
def test_card_induced_flush_requires_exact_empty_transfer_boundary(monkeypatch, fault):
    (result, samples), submitted = flush_run(
        monkeypatch, early='card', turn_card_capability=True, fault=fault)
    assert not samples and result['completed_combats'] == 0, result
    assert [a[0] for a in submitted] == ['play_card']


@pytest.mark.parametrize("fault", ["post_flush_return", "post_flush_remove"])
def test_unrecorded_post_flush_hand_mutation_is_not_hidden(monkeypatch, fault):
    (result, samples), _ = flush_run(monkeypatch, fault=fault)
    assert result["error"] == "post-flush hand mismatch"
    assert samples == []


def test_flush_metadata_remains_frozen_before_later_recorded_upgrade(monkeypatch):
    (result, samples), _ = flush_run(monkeypatch, fault="post_flush_upgrade")
    assert result["error"] == "missing terminal", result
    assert len(samples) == 2


def test_v7_does_not_infer_missing_recorded_flush(monkeypatch):
    (result, samples), _ = flush_run(monkeypatch, version=7)
    assert result["error"] == "pre-action hand mismatch"
    assert samples == []
    assert result["recovered_flushes"] == []


@pytest.mark.parametrize("boundary", ["commit", "pause", "end"])
def test_v6_acceptance_rejects_departures_without_native_proof(monkeypatch, boundary):
    (result, samples), _ = flush_run(monkeypatch, boundary=boundary, fault="late_departure")
    assert result["error"] == "unvalidated native card departure", result
    assert result["completed_combats"] == 0
    assert result["unvalidated_departures"] == 1
    assert samples == []


@pytest.mark.parametrize("boundary", ["pause", "end"])
def test_v6_acceptance_keeps_complete_native_history(monkeypatch, boundary):
    (result, _), _ = flush_run(monkeypatch, boundary=boundary)
    assert result["success"] is (boundary == "end"), result
    if boundary == "pause":
        assert result["error"] == "validated reload boundary", result
    assert result["unvalidated_departures"] == 0


@pytest.mark.parametrize("boundary", ["pause", "end"])
@pytest.mark.parametrize(
    "fault, error",
    [("late_native_departure", "unmatched native card departure"),
     ("late_native_flush", "unmatched native hand flush")],
)
def test_v6_acceptance_rejects_unconsumed_native_history(monkeypatch, boundary, fault, error):
    (result, samples), _ = flush_run(monkeypatch, boundary=boundary, fault=fault)
    assert result["error"] == error, result
    assert result["completed_combats"] == 0
    assert samples == []

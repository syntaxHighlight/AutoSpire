"""Implicit turn-end departures need source-bound receipts before later redraws."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

import autospire.replay.execution.segment as execution_segment
from tests.replay.evidence.turn_end_fixture_evidence import synthetic_journal

ROOT = Path(__file__).parents[3]


def journal(cards, *, player="player", round_number=1):
    rows = json.loads((ROOT / "tests/fixtures/replay/turn-end-card-transfers.json").read_text())[
        "turn_end_card_events"
    ]
    rows = deepcopy(rows)
    for row in rows:
        card = cards[row["ordinal"]]
        row.update(
            card_ref=card["ref"],
            card_kind=card["kind"],
            upgrade=card["upgrade"],
            card_owner_ref=player,
            player_ref=player,
            player_kind="CHARACTER.REGENT",
            pcs_ref="pcs",
            combat_ref="combat",
            act=1,
            floor=1,
            act_floor=1,
            round=round_number,
        )
    return synthetic_journal(rows)


def replay(monkeypatch, *, version=6, fault=None, redraw=False, boundary="commit", flush_first=False,
           non_draw_return=False, ethereal=False, turn_fields=None, flush_draw=False):
    before = json.loads((ROOT / "tests/fixtures/replay/generated-card-states.json").read_text())[
        "frames"
    ]["before"]
    hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
    implicit, retained = hand[1:3], hand[0]
    before["context"].update(act=1, floor=1)
    before["replay_evidence"] = dict(
        card_payment_version=1,
        hand_flush_version=1,
        card_departure_version=1,
        played_cards=[],
        generated_cards=[],
        selections=[],
        card_departures=[],
        hand_flushes=[],
        drawn_cards=[dict(ref=c["ref"], kind=c["kind"], turn_start=True) for c in hand],
        creature_combat_ref="combat",
        energy_player_ref="player",
        energy_pcs_ref="pcs",
        turn_end_card_history_version=4,
        turn_end_card_combat_ref="combat",
        turn_end_card_player_ref="player",
        turn_end_card_events=[],
        pending_turn_end_cards=[],
    )
    after = deepcopy(before)
    after["round"] = 2
    for card in after["autospire"]["cards"]:
        if card["zone"] == "hand" and card["ref"] != retained["ref"]:
            card.update(zone="discard", index=None)
    after["autospire"]["legal_actions"] = [
        a
        for a in after["autospire"]["legal_actions"]
        if a["tokens"] == ["end_turn"] or a["tokens"][1] == retained["ref"]
    ]
    rows = journal(implicit)
    flush = dict(
        round=1,
        departure_cursor=0,
        play_cursor=0,
        draw_cursor=len(hand),
        turn_end_card_cursor=len(rows),
        flushed=[{k: c[k] for k in ("ref", "kind", "upgrade")} for c in hand[3:]],
        retained=[{k: retained[k] for k in ("ref", "kind", "upgrade")}],
    )
    after["replay_evidence"].update(turn_end_card_events=rows, hand_flushes=[flush])
    if redraw:
        next(c for c in after["autospire"]["cards"] if c["ref"] == implicit[0]["ref"]).update(
            zone="hand", index=1
        )
        after["replay_evidence"]["drawn_cards"].append(
            dict(ref=implicit[0]["ref"], kind=implicit[0]["kind"], turn_start=True)
        )
    events = [
        dict(
            t="header", character="REGENT", ascension=10, seed="turn-card", replay_version=version
        ),
        dict(t="room", kind="combat", id="fixture", depth=1, coord="1,1"),
        dict(
            t="combat_start",
            enemies=[
                dict(
                    cid=i,
                    id=c["kind"].split(".", 1)[1],
                    hp=before["enemies"][i]["hp"],
                    max_hp=before["enemies"][i]["max_hp"],
                )
                for i, c in enumerate(before["autospire"]["enemies"])
            ],
        ),
        *[dict(t="draw", c=i, id=c["kind"].split(".", 1)[1]) for i, c in enumerate(hand)],
        dict(t="energy", energy=before["energy"]),
        dict(t="turn", side="player", n=1),
        dict(t="end_turn", side="player", n=1) | (turn_fields or {}),
    ]
    if version == 7:
        events.append(dict(t="flush", flushed_c=list(range(3, len(hand))), retained_c=[0]))
        if flush_first:
            events[-2], events[-1] = events[-1], events[-2]
    if redraw:
        events.append(dict(t="draw", c=1, id=implicit[0]["kind"].split(".", 1)[1]))
    events += [
        dict(t="turn", side="player", n=2),
        dict(
            t="play",
            c=0,
            id=retained["kind"].split(".", 1)[1],
            up=retained["upgrade"],
            cost_paid=1,
            stars_paid=0,
        ),
        dict(t="combat_end", result="victory"),
        dict(t="decision", decision_id=1),
    ]
    terminal = deepcopy(after)
    terminal.update(decision="reward_screen")
    terminal.pop("round", None)
    terminal["replay_evidence"]["played_cards"].append(
        dict(
            ref=retained["ref"],
            kind=retained["kind"],
            auto=False,
            target=None,
            play_index=0,
            play_count=1,
            result_pile="discard",
            cost_paid=1,
            stars_paid=0,
        )
    )
    if fault == "wrong_ref":
        rows[0]["card_ref"] = "foreign"
    elif fault == "wrong_player":
        rows[0]["player_kind"] = "CHARACTER.SILENT"
    elif fault == "pending":
        after["replay_evidence"]["pending_turn_end_cards"] = [
            dict(operation_id=1, status="authorized")
        ]
    elif fault == "partial":
        after["replay_evidence"]["turn_end_card_events"] = rows[:-1]
    elif fault == "flush_cursor":
        flush["turn_end_card_cursor"] = 4
    elif fault == "bad_partition":
        flush["retained"] = []
    elif fault == "metadata":
        rows[0]["upgrade"] += 1
    elif fault == "capability_lost":
        after["replay_evidence"].pop("turn_end_card_history_version")
    elif fault == "source_flush":
        next(e for e in events if e["t"] == "flush")["retained_c"] = [1]
    elif fault == "terminal_unmatched":
        extra = deepcopy(rows[:6])
        for row in extra:
            row.update(cursor=row["cursor"] + 12, operation_id=3, ordinal=0, round=2)
            if row["receipt_cursor"] is not None:
                row["receipt_cursor"] += 12
        terminal["replay_evidence"]["turn_end_card_events"] += extra
    elif fault == "native_missing_flush":
        after["replay_evidence"]["hand_flushes"] = []
    elif fault in {"prior_exhaust", "prior_exhaust_missing", "prior_exhaust_wrong_ref"}:
        card = hand[3]
        events.insert(
            next(i for i, event in enumerate(events) if event["t"] == "end_turn"),
            dict(t="exhaust", c=3, id=card["kind"].split(".", 1)[1]),
        )
        flush["flushed"] = [c for c in flush["flushed"] if c["ref"] != card["ref"]]
        if fault != "prior_exhaust_missing":
            after["replay_evidence"]["card_departures"].append(
                dict(
                    event="exhaust",
                    ref=card["ref"] if fault == "prior_exhaust" else "foreign",
                    kind=card["kind"],
                    upgrade=card["upgrade"],
                )
            )
            flush["departure_cursor"] = 1
        terminal["replay_evidence"]["card_departures"] = deepcopy(
            after["replay_evidence"]["card_departures"]
        )
    if boundary == "pause":
        events[-3:] = [dict(t="replay_pause")]
    elif boundary == "eof":
        events = events[: next(i for i, e in enumerate(events) if e["t"] == "end_turn")]
    elif boundary == "resume":
        events[-3:] = [
            dict(
                t="replay_resume",
                header=dict(replay_version=7, starting_deck=[]),
                hp=before["player"]["hp"],
                gold=before["player"]["gold"],
                room_kind="combat",
            )
        ]
    if ethereal:
        for frame in (before, after, terminal):
            frame['replay_evidence']['turn_end_card_history_version'] = 4
            for row in frame['replay_evidence']['turn_end_card_events']:
                row['caused_by_ethereal'] = False if row['stage'].startswith('to_result_') else None
                if row['stage'] == 'operation_completed':
                    row['caused_by_ethereal'] = row['operation_id'] == rows[0]['operation_id']
                    if row['caused_by_ethereal']:
                        row['target_pile'] = 'Exhaust'
                if row['operation_id'] == rows[0]['operation_id'] and row['stage'].startswith('to_result_'):
                    row['caused_by_ethereal'] = True
                    row['destination' if row['stage'] == 'to_result_receipt' else 'result_target_pile'] = 'Exhaust'
        for frame in (after, terminal):
            frame['replay_evidence']['card_departures'] = [dict(
                event='exhaust', ref=implicit[0]['ref'], kind=implicit[0]['kind'], upgrade=implicit[0]['upgrade'])]
            frame['replay_evidence']['hand_flushes'][0]['departure_cursor'] = 1
            next(c for c in frame['autospire']['cards'] if c['ref'] == implicit[0]['ref']).update(zone='exhaust')
        if fault != 'missing_ethereal_source':
            boundary_index = next(i for i, e in enumerate(events) if e['t'] in {'flush', 'end_turn'})
            events.insert(boundary_index, dict(t='exhaust', c=1, id=implicit[0]['kind'].split('.', 1)[1], ethereal=True))
            if fault == 'false_source_ethereal':
                events[boundary_index]['ethereal'] = False
            elif fault == 'integer_source_ethereal':
                events[boundary_index]['ethereal'] = 1
            elif fault == 'missing_source_ethereal':
                events[boundary_index].pop('ethereal')
        if fault == 'wrong_ethereal_cause':
            after['replay_evidence']['turn_end_card_events'][5]['caused_by_ethereal'] = False
    middle = None
    if non_draw_return:
        returning = hand[-1]
        middle = deepcopy(before)
        middle['energy'] -= 1
        middle['hand'] = [c for c in middle['hand'] if c['index'] != returning['index']]
        next(c for c in middle['autospire']['cards'] if c['ref'] == returning['ref']).update(zone='discard', index=None)
        played = dict(ref=returning['ref'], kind=returning['kind'], auto=False, target=None,
                      play_index=0, play_count=1, result_pile='discard', cost_paid=1, stars_paid=0)
        middle['replay_evidence']['played_cards'] = [played]
        for frame in (after, terminal):
            frame['replay_evidence']['played_cards'].insert(0, deepcopy(played))
            actual_flush = frame['replay_evidence']['hand_flushes'][0]
            actual_flush['play_cursor'] = 1
            actual_flush['flushed'] = [c for c in actual_flush['flushed'] if c['ref'] != returning['ref']]
            next(c for c in frame['autospire']['cards'] if c['ref'] == returning['ref']).update(zone='hand', index=1)
            frame['hand'] = [deepcopy(before['hand'][0]), {**deepcopy(before['hand'][returning['index']]), 'index': 1}]
        for event in events:
            if event['t'] == 'flush':
                event['flushed_c'].remove(len(hand) - 1)
        first_boundary = next(i for i, e in enumerate(events) if e['t'] in {'end_turn', 'flush'})
        events.insert(first_boundary, dict(t='play', c=len(hand) - 1, id=returning['kind'].split('.', 1)[1],
                                           up=returning['upgrade'], cost_paid=1, stars_paid=0))
        if fault == 'return_in_flush':
            after['replay_evidence']['hand_flushes'][0]['retained'].append(
                {k: returning[k] for k in ('ref', 'kind', 'upgrade')})
    if flush_draw:
        drawn_card = next(c for c in before['autospire']['cards'] if c['zone'] == 'draw')
        receipt = {k: drawn_card[k] for k in ('ref', 'kind', 'upgrade')}
        source_flush_index = next(i for i, event in enumerate(events) if event['t'] == 'flush')
        events[source_flush_index]['flushed_c'].append(90)
        if fault != 'missing_draw_source':
            events.insert(source_flush_index, dict(t='draw', c=90,
                          id=drawn_card['kind'].split('.', 1)[1], turn_start=False))
        for frame in (after, terminal):
            ev = frame['replay_evidence']
            ev['drawn_cards'].append(dict(ref=drawn_card['ref'], kind=drawn_card['kind'], turn_start=False))
            ev['hand_flushes'][0]['draw_cursor'] += 1
            ev['hand_flushes'][0]['flushed'].append(deepcopy(receipt))
            if fault == 'draw_upgrade_changed':
                ev['hand_flushes'][0]['flushed'][-1]['upgrade'] += 1
        if fault == 'draw_not_in_input':
            before['autospire']['cards'].remove(drawn_card)
    for s, event in enumerate(events):
        event.update(s=s, act=1, floor=1)
    if fault in {"source_floor", "source_act"}:
        next(event for event in events if event["t"] == "end_turn")[fault.removeprefix("source_")] = 999
    commands = []

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return deepcopy(before)

        def submit(self, prefix, *, revision):
            commands.append(tuple(prefix))
            if non_draw_return and len(commands) == 1:
                return deepcopy(middle)
            return deepcopy(after if prefix[0] == "end_turn" else terminal)

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    return execution_segment._convert_segment(events, ROOT), commands


@pytest.mark.parametrize("version", [6, 7])
@pytest.mark.parametrize("fault", ["source_floor", "source_act"])
def test_turn_end_input_cannot_borrow_a_foreign_source_location(monkeypatch, version, fault):
    (result, samples), commands = replay(monkeypatch, version=version, fault=fault)
    assert not samples and result["completed_combats"] == 0
    assert "source location mismatch" in result["error"]
    assert commands == []


@pytest.mark.parametrize("version", [6, 7])
@pytest.mark.parametrize("redraw", [False, True])
def test_full_receipts_remove_originals_before_possible_redraw(monkeypatch, version, redraw):
    (result, samples), commands = replay(monkeypatch, version=version, redraw=redraw)
    assert result["completed_combats"] == 1, result
    assert len(result["recovered_turn_end_card_transfers"]) == 2
    assert result["turn_end_card_cursor"] == 12
    assert commands[0] == ("end_turn",) and len(commands) == 2
    assert len(samples) == 2


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_ref",
        "wrong_player",
        "pending",
        "partial",
        "flush_cursor",
        "bad_partition",
        "metadata",
        "capability_lost",
        "terminal_unmatched",
        "native_missing_flush",
    ],
)
def test_unproved_transfers_do_not_accept_combat(monkeypatch, fault):
    (result, samples), _ = replay(monkeypatch, fault=fault)
    assert not samples and result["completed_combats"] == 0, result
    assert result.get("error") != "missing terminal", result
    if fault == "bad_partition":
        assert result["turn_end_card_cursor"] == 0


def test_v7_source_partition_must_match_native_receipts(monkeypatch):
    (result, samples), _ = replay(monkeypatch, version=7, fault="source_flush")
    assert not samples and result["completed_combats"] == 0, result


@pytest.mark.parametrize(
    "fault", ["prior_exhaust", "prior_exhaust_missing", "prior_exhaust_wrong_ref"]
)
def test_recorded_early_departure_still_requires_actual_native_departure(monkeypatch, fault):
    (result, samples), commands = replay(monkeypatch, fault=fault)
    assert commands[0] == ("end_turn",)
    if fault == "prior_exhaust":
        assert result["completed_combats"] == 1 and len(samples) == 2, result
        assert result["checks"]["native_card_departure"] == 1
    else:
        assert not samples and result["completed_combats"] == 0, result


def passive_with_journal(monkeypatch, *, fault=None, terminal=False, explicit=False):
    import inspect

    import tests.replay.evidence.test_v6_passive_turn_end as passive

    real = passive.execution_segment._convert_segment

    def convert(logs, engine):
        before = inspect.getclosurevars(passive.execution_segment.EngineClient.request).nonlocals["before"]
        after = inspect.getclosurevars(passive.execution_segment.EngineClient.submit).nonlocals["after"]
        hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
        rows = journal(hand[:2], round_number=before["round"])[:6] if not terminal else []
        for row in rows:
            row["player_kind"] = "CHARACTER.IRONCLAD"
        for state, entries in [(before, []), (after, rows)]:
            state["replay_evidence"].update(
                turn_end_card_history_version=4,
                turn_end_card_combat_ref="combat",
                turn_end_card_player_ref="player",
                turn_end_card_events=entries,
                pending_turn_end_cards=[],
            )
        if not terminal:
            flush = after["replay_evidence"]["hand_flushes"][0]
            flush["turn_end_card_cursor"] = len(rows)
            flush["flushed"] = [c for c in flush["flushed"] if c["ref"] != hand[0]["ref"]]
        if fault == "draw_before_completion":
            completion = next(i for i, e in enumerate(logs) if e["t"] == "end_turn")
            cid = next(e["c"] for e in logs if e["t"] == "draw" and e["id"] == "INFECTION")
            logs.insert(completion, dict(t="draw", c=cid, id="INFECTION", act=1, floor=1))
            after["replay_evidence"]["drawn_cards"].append(
                dict(ref=hand[0]["ref"], kind=hand[0]["kind"], turn_start=False)
            )
        elif fault == "eof":
            logs = logs[: next(i for i, e in enumerate(logs) if e["t"] == "end_turn") + 1]
        elif fault == "terminal_operations":
            extra = journal(hand[:2], round_number=before["round"])
            for row in extra:
                row["player_kind"] = "CHARACTER.IRONCLAD"
            after["replay_evidence"]["turn_end_card_events"] = extra
        for i, event in enumerate(logs):
            event["s"] = i
        return real(logs, engine)

    monkeypatch.setattr(passive.execution_segment, "_convert_segment", convert)
    return passive.replay(monkeypatch, terminal=terminal, fault="explicit_terminal" if explicit else None)


def test_v7_source_flush_before_end_turn_uses_one_recorded_input(monkeypatch):
    (result, samples), commands = replay(monkeypatch, version=7, flush_first=True)
    assert result['completed_combats'] == 1 and samples, result
    assert commands.count(('end_turn',)) == 1
    assert result['turn_end_card_cursor'] == 12


def test_draw_during_turn_end_can_join_flush_after_fifo_validation(monkeypatch):
    (result, samples), commands = replay(monkeypatch, version=7, flush_draw=True)
    assert result['completed_combats'] == 1 and samples, result
    assert commands.count(('end_turn',)) == 1


@pytest.mark.parametrize('fault', ['missing_draw_source', 'draw_upgrade_changed', 'draw_not_in_input'])
def test_turn_end_draw_requires_source_and_prior_metadata(monkeypatch, fault):
    (result, samples), _ = replay(monkeypatch, version=7, flush_draw=True, fault=fault)
    assert result['completed_combats'] == 0 and not samples, result


def test_v7_player_turn_counter_can_differ_from_combat_round(monkeypatch):
    (result, samples), commands = replay(monkeypatch, version=7, flush_first=True,
                                         turn_fields={'n': 2, 'round': 1})
    assert result['completed_combats'] == 1 and samples, result
    assert commands.count(('end_turn',)) == 1


@pytest.mark.parametrize('round_number', [None, True, 1.0, '1', 0, 2])
def test_v7_explicit_round_cannot_fall_back_to_matching_turn_counter(monkeypatch, round_number):
    (result, samples), _ = replay(monkeypatch, version=7, flush_first=True,
                                 turn_fields={'n': 1, 'round': round_number})
    assert result['completed_combats'] == 0 and not samples, result


@pytest.mark.parametrize('turn_number', [None, True, 2.0, '2', 0])
def test_v7_explicit_round_does_not_authorize_invalid_player_turn(monkeypatch, turn_number):
    (result, samples), _ = replay(monkeypatch, version=7, flush_first=True,
                                 turn_fields={'n': turn_number, 'round': 1})
    assert result['completed_combats'] == 0 and not samples, result


def test_v7_non_draw_return_is_kept_after_old_flush_partition(monkeypatch):
    (result, samples), commands = replay(monkeypatch, version=7, flush_first=True, non_draw_return=True)
    assert result['completed_combats'] == 1 and len(samples) == 3, result
    assert result['checks']['native_post_flush_return'] == 1
    assert [a[0] for a in commands] == ['play_card', 'end_turn', 'play_card']


def test_non_draw_return_cannot_also_be_part_of_old_flush(monkeypatch):
    (result, samples), _ = replay(monkeypatch, version=7, flush_first=True,
                                  non_draw_return=True, fault='return_in_flush')
    assert not samples and result['completed_combats'] == 0, result


def test_v2_ethereal_transfer_and_explicit_exhaust_remove_one_instance_once(monkeypatch):
    (result, samples), commands = replay(monkeypatch, version=7, flush_first=True, ethereal=True)
    assert result['completed_combats'] == 1 and len(samples) == 2, result
    assert commands.count(('end_turn',)) == 1
    proof = result['recovered_turn_end_card_transfers'][0]
    assert proof['target_pile'] == 'Exhaust' and proof['departure_cursor'] == 0


@pytest.mark.parametrize('fault', ['missing_ethereal_source', 'wrong_ethereal_cause',
                                 'false_source_ethereal', 'integer_source_ethereal', 'missing_source_ethereal'])
def test_v2_ethereal_transfer_requires_both_source_and_native_exhaust(monkeypatch, fault):
    (result, samples), _ = replay(monkeypatch, version=7, flush_first=True, ethereal=True, fault=fault)
    assert not samples and result['completed_combats'] == 0, result


@pytest.mark.parametrize('fault', ['bad_partition', 'source_floor', 'source_act'])
def test_v7_flush_before_end_turn_preserves_source_checks(monkeypatch, fault):
    (result, samples), commands = replay(monkeypatch, version=7, flush_first=True, fault=fault)
    assert not samples and result['completed_combats'] == 0, result


def test_early_passive_window_consumes_twelfth_stream_before_release(monkeypatch):
    (result, _), commands = passive_with_journal(monkeypatch)
    assert result["error"] == "validated reload boundary", result
    assert commands == [("end_turn",)]
    assert result["turn_end_card_cursor"] == 6
    assert result["recovered_passive_turn_ends"][0]["end_cursors"]["turn_end_card_cursor"] == 6


def test_same_instance_draw_before_source_completion_stays_unsupported(monkeypatch):
    (result, samples), commands = passive_with_journal(monkeypatch, fault="draw_before_completion")
    assert "redrawn or recycled before source completion" in result["error"], result
    assert commands == [("end_turn",)] and not samples
    assert result["turn_end_card_cursor"] == 0


def test_early_window_eof_cannot_submit_partial_combat(monkeypatch):
    (result, samples), commands = passive_with_journal(monkeypatch, fault="eof")
    assert not samples and commands == [("end_turn",)]
    assert result["completed_combats"] == 0
    assert "passive turn effects remain unconsumed" in result["error"], result


def test_terminal_empty_journal_keeps_existing_orb_proof(monkeypatch):
    (result, _), commands = passive_with_journal(monkeypatch, terminal=True, explicit=True)
    assert result["error"] == "validated reload boundary", result
    assert result["completed_combats"] == 1 and commands == [("end_turn",)]
    assert result["turn_end_card_cursor"] == 0


def test_terminal_without_flush_cannot_swallow_completed_operations(monkeypatch):
    (result, samples), commands = passive_with_journal(
        monkeypatch, terminal=True, explicit=True, fault="terminal_operations"
    )
    assert not samples and commands == [("end_turn",)]
    assert "lacks native flush" in result["error"], result

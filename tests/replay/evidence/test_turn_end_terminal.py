"""Typed ending receipts close a fatal input without inventing card movements."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

import autospire.replay.execution.segment as execution_segment
from autospire.replay.evidence.potion_marker import marker_cursor_histories
from autospire.replay.evidence.turn_end_cards import TurnEndCardTimeline
from tests.replay.evidence.test_potion_marker import validate as validate_potion
from tests.replay.evidence.test_potion_marker_v2 import v2_fixture as potion_fixture
from tests.replay.evidence.turn_end_fixture_evidence import synthetic_journal

ROOT = Path(__file__).parents[3]


def rows_for(cards):
    template = json.loads(
        (ROOT / "tests/fixtures/replay/turn-end-card-transfers.json").read_text()
    )["turn_end_card_events"][:5]
    rows = []
    for ordinal, card in enumerate(cards):
        for position, original in enumerate(template):
            row = deepcopy(original)
            row.update(
                cursor=len(rows),
                operation_id=ordinal + 1,
                ordinal=ordinal,
                card_ref=card["ref"],
                card_kind=card["kind"],
                upgrade=card["upgrade"],
                card_owner_ref="player",
                player_ref="player",
                player_kind="CHARACTER.REGENT",
                pcs_ref="pcs",
                combat_ref="combat",
                act=1,
                floor=2,
                act_floor=2,
                round=1,
                caused_by_ethereal=False if position >= 3 else None,
                cancellation_reason=None,
                native_is_ending=None,
            )
            if position in (2, 4):
                row["receipt_cursor"] = row["cursor"] - 1
            cancelled = ordinal == 2 and position in (1, 2) or ordinal >= 1 and position in (3, 4)
            if cancelled:
                play = position < 3
                if position in (1, 3):
                    row.update(
                        stage="to_play_ending_cancel_receipt"
                        if play
                        else "to_result_ending_cancel_receipt",
                        index=None,
                        cancellation_reason="game_ending",
                        native_is_ending=True,
                    )
                else:
                    row.update(
                        stage="to_play_cancelled" if play else "to_result_cancelled",
                        result_success=False,
                        result_old_pile=None,
                        result_target_pile="None",
                    )
            rows.append(row)
    return synthetic_journal(rows)


def fixture():
    cards = [dict(ref=f"card-{i}", kind="CARD.TOXIC", upgrade=0) for i in range(3)]
    rows = rows_for(cards)
    ledger = TurnEndCardTimeline(
        combat_ref="combat",
        player_ref="player",
        player_kind="CHARACTER.REGENT",
        pcs_ref="pcs",
        act=1,
        floor=2,
        act_floor=2,
    )
    evidence = dict(
        turn_end_card_history_version=4,
        turn_end_card_combat_ref="combat",
        creature_combat_ref="combat",
        turn_end_card_player_ref="player",
        energy_player_ref="player",
        turn_end_card_events=rows,
        pending_turn_end_cards=[dict(operation_id=i, status="ending_cancelled") for i in (2, 3)],
    )
    end = dict(t="end", hp=0, terminal_reason="death", is_game_over=True, capture_status="complete")
    args = dict(
        source_end=end,
        native_state=dict(decision="game_over", victory=False, player=dict(hp=0)),
        source_round=1,
        previous_hand=[0, 1, 2],
        card_refs={i: c["ref"] for i, c in enumerate(cards)},
        before_cards={c["ref"]: c for c in cards},
        input_action=("end_turn",),
        input_start_cursor=0,
        damage_validated=True,
        input_evidence={'energy_player_ref': 'player', 'creature_combat_ref': 'combat'},
    )
    args['native_state']['replay_evidence'] = evidence
    return ledger, evidence, args


def test_terminal_dispositions_keep_successful_transfer_and_two_cancelled_requests_separate():
    ledger, evidence, args = fixture()
    with pytest.raises(ValueError, match="pending"):
        ledger.observe(evidence)
    ledger.observe(evidence, allow_terminal_cancellation=True)
    transfers, cancellations = ledger.consume_terminal(**args)
    assert [p.card_id for p in transfers] == [0]
    assert [(p.card_id, p.play_cancelled) for p in cancellations] == [(1, False), (2, True)]
    assert args["previous_hand"] == [0, 1, 2]
    ledger.require_idle()
    ledger.observe(evidence)
    with pytest.raises(ValueError, match="repeated"):
        ledger.consume_terminal(**args)


@pytest.mark.parametrize("index,key,value", [
    (6, "player_ref", "foreign"), (6, "combat_ref", "foreign"), (6, "round", 2),
    (11, "first_cursor", 0), (11, "disposition", "unknown"),
    (11, "target_pile", "Discard"), (11, "caused_by_ethereal", True),
    (11, "play_cancelled", 1), (17, "first_cursor", True),
    (17, "stage", "to_result_rejected"), (17, "error", "native_fault"),
])
def test_bad_cancel_guard_or_original_completion_never_closes(index, key, value):
    ledger, evidence, args = fixture()
    evidence["turn_end_card_events"][index][key] = value
    with pytest.raises(ValueError):
        ledger.observe(evidence, allow_terminal_cancellation=True)
        ledger.consume_terminal(**args)
    assert ledger.cursor == 0


@pytest.mark.parametrize(
    "fault",
    [
        "extra_pending_field",
        "pending_alias",
        "wrong_pending",
        "partial_pending",
        "missing_pending",
        "partial_chain",
        "untyped_failure",
    ],
)
def test_pending_must_exactly_cover_complete_typed_cancel_chains(fault):
    ledger, evidence, args = fixture()
    if fault == "extra_pending_field":
        evidence["pending_turn_end_cards"][0]["error"] = "fault"
    elif fault == "pending_alias":
        evidence["pending_turn_end_cards"][0]["operation_id"] = 2.0
    elif fault == "wrong_pending":
        evidence["pending_turn_end_cards"][0]["operation_id"] = 1
    elif fault == "partial_pending":
        evidence["pending_turn_end_cards"][1]["status"] = "play_ending_cancelled"
    elif fault == "missing_pending":
        evidence["pending_turn_end_cards"].pop()
    elif fault == "partial_chain":
        evidence["turn_end_card_events"].pop()
    elif fault == "untyped_failure":
        evidence["turn_end_card_events"][11]["disposition"] = "transferred"
    with pytest.raises(ValueError):
        ledger.observe(evidence, allow_terminal_cancellation=True)
        ledger.consume_terminal(**args)
    assert ledger.cursor == 0


@pytest.mark.parametrize(
    "key,value",
    [
        ("input_action", ("play_card",)),
        ("input_action", ["end_turn"]),
        ("input_start_cursor", True),
        ("input_start_cursor", 5),
        ("damage_validated", False),
        ("damage_validated", 1),
        ("source_round", True),
        ("source_round", 2),
    ],
)
def test_terminal_requires_frozen_real_input_and_validated_damage(key, value):
    ledger, evidence, args = fixture()
    ledger.observe(evidence, allow_terminal_cancellation=True)
    args[key] = value
    with pytest.raises(ValueError):
        ledger.consume_terminal(**args)
    assert ledger.cursor == 0


@pytest.mark.parametrize(
    "key,value",
    [
        ("terminal_reason", "left_run"),
        ("capture_status", "truncated"),
        ("is_game_over", 1),
        ("hp", False),
        ("t", "combat_end"),
    ],
)
def test_native_game_over_cannot_substitute_for_source_death(key, value):
    ledger, evidence, args = fixture()
    ledger.observe(evidence, allow_terminal_cancellation=True)
    args["source_end"][key] = value
    with pytest.raises(ValueError, match="source death"):
        ledger.consume_terminal(**args)


def test_cancel_never_authorizes_ordinary_flush_or_mutable_terminal_tail():
    ledger, evidence, args = fixture()
    ledger.observe(evidence, allow_terminal_cancellation=True)
    with pytest.raises(ValueError, match="ordinary flush"):
        ledger.consume_flush(
            dict(round=1, turn_end_card_cursor=18),
            **{
                key: args[key]
                for key in ("source_round", "previous_hand", "card_refs", "before_cards")
            },
        )
    ledger.consume_terminal(**args)
    evidence["pending_turn_end_cards"].pop()
    with pytest.raises(ValueError, match="pending disposition"):
        ledger.observe(evidence)


def test_v3_successful_five_stage_transfer_still_uses_ordinary_flush():
    ledger, evidence, args = fixture()
    evidence['turn_end_card_events'] = evidence['turn_end_card_events'][:6]
    evidence['pending_turn_end_cards'] = []
    ledger.observe(evidence)
    hand, transfers = ledger.consume_flush(dict(round=1, turn_end_card_cursor=6),
        **{key: args[key] for key in ('source_round', 'previous_hand', 'card_refs', 'before_cards')})
    assert hand == [1, 2] and [p.card_id for p in transfers] == [0]
    ledger.require_idle()
    evidence['turn_end_card_history_version'] = 2
    with pytest.raises(ValueError, match='unsupported capability'):
        ledger.observe(evidence)


@pytest.mark.parametrize('fault', ['missing_journal', 'owner', 'hp', 'victory'])
def test_ending_snapshot_must_prove_same_native_owner_and_death(fault):
    ledger, evidence, args = fixture()
    ledger.observe(evidence, allow_terminal_cancellation=True)
    args['native_state'] = deepcopy(args['native_state'])
    if fault == 'missing_journal':
        args['native_state'].pop('replay_evidence')
    elif fault == 'owner':
        args['native_state']['replay_evidence']['energy_player_ref'] = 'foreign'
    elif fault == 'hp':
        args['native_state']['player']['hp'] = False
    elif fault == 'victory':
        args['native_state']['victory'] = True
    with pytest.raises(ValueError):
        ledger.consume_terminal(**args)
    assert ledger.cursor == 0


def test_potion_marker_keeps_twelve_streams_and_requires_idle_v3_operations():
    before, after = potion_fixture()
    for state in (before, after):
        state['replay_evidence']['turn_end_card_history_version'] = 4
    marker = validate_potion(before, after)
    assert len(marker_cursor_histories(marker)) == 12
    after['replay_evidence']['pending_turn_end_cards'] = [dict(operation_id=2, status='ending_cancelled')]
    with pytest.raises(ValueError, match='turn-end card domain'):
        validate_potion(before, after)


def replay(monkeypatch, fault=None):
    before = json.loads((ROOT / "tests/fixtures/replay/generated-card-states.json").read_text())[
        "frames"
    ]["before"]
    before["context"].update(act=1, floor=2)
    before["player"].update(hp=6, block=0)
    hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
    for card in hand[:3]:
        card.update(kind="CARD.TOXIC", upgrade=0)
    for card in before["hand"][:3]:
        card["id"] = "CARD.TOXIC"
    before["replay_evidence"] = dict(
        card_payment_version=1,
        hand_flush_version=1,
        card_departure_version=1,
        played_cards=[],
        generated_cards=[],
        selections=[],
        card_departures=[],
        hand_flushes=[],
        spawned_enemies=[],
        drawn_cards=[dict(ref=c["ref"], kind=c["kind"], turn_start=True) for c in hand],
        creature_combat_ref="combat",
        energy_player_ref="player",
        energy_pcs_ref="pcs",
        turn_end_card_history_version=4,
        turn_end_card_combat_ref="combat",
        turn_end_card_player_ref="player",
        turn_end_card_events=[],
        pending_turn_end_cards=[],
        player_hp_history_version=1,
        player_hp_changes=[],
        player_damage_history_version=1,
        player_damage_received=[],
        gold_history_version=1,
        gold_changes=[],
        energy_history_version=1,
        energy_changes=[],
        pending_energy_sets=[],
        creature_history_version=3,
        creature_events=[],
        creature_death_transition_version=1,
        pending_creature_death_transitions=[],
    )
    if fault == 'unchanged_pending_creature':
        before['replay_evidence']['pending_creature_death_transitions'] = ['pending-giant']
    elif fault == 'unchanged_pending_energy':
        before['replay_evidence']['pending_energy_sets'] = ['pending-energy']
    after = deepcopy(before)
    after.update(decision="game_over", victory=False)
    after.pop("round")
    after["player"]["hp"] = 0
    ev = after["replay_evidence"]
    ev.update(
        turn_end_card_events=rows_for(hand[:3]),
        pending_turn_end_cards=[dict(operation_id=i, status="ending_cancelled") for i in (2, 3)],
    )
    hp = 6
    for i, damage in enumerate((5, 1)):
        ev["player_hp_changes"].append(
            dict(
                cursor=i,
                before=hp,
                after=hp - damage,
                delta=-damage,
                player_kind="CHARACTER.REGENT",
                player_ref="player",
                act=1,
                floor=2,
            )
        )
        hp -= damage
        ev["player_damage_received"].append(
            dict(
                cursor=i,
                card_ref=hand[i]["ref"],
                card_kind="CARD.TOXIC",
                card_upgrade=0,
                card_owner_ref="player",
                player_kind="CHARACTER.REGENT",
                player_ref="player",
                act=1,
                floor=2,
                hp_cursor=i + 1,
                unblocked_damage=damage,
                blocked_damage=0,
                overkill_damage=0 if i == 0 else 4,
                was_target_killed=i == 1,
                was_fully_blocked=False,
                was_block_broken=False,
                props="Unpowered, Move",
                receiver_ref='player', receiver_kind='CHARACTER.REGENT',
                dealer_ref='player', dealer_kind='CHARACTER.REGENT', dealer_slot=None,
                act_floor=2, room_type='Monster', room_kind='ENCOUNTER.FIXTURE', round=1,
            )
        )
        ev['creature_events'].append(dict(
            cursor=i, event='hit', combat_ref='combat', player_ref='player', player_kind='CHARACTER.REGENT',
            pcs_ref='pcs', act=1, floor=2, act_floor=2, room_type='Monster', room_kind='ENCOUNTER.FIXTURE',
            round=1, side='player', card_ref=hand[i]['ref'], card_kind='CARD.TOXIC', card_upgrade=0,
            card_owner_ref='player', unblocked_damage=damage, blocked_damage=0,
            overkill_damage=0 if i == 0 else 4, was_block_broken=False, was_fully_blocked=False,
            was_target_killed=i == 1, props='Unpowered, Move', result_props='Unpowered, Move', receiver_ref='player',
            actor_ref='player', actor_kind='CHARACTER.REGENT', actor_slot=None, actor_is_player=True,
            actor_is_enemy=False, actor_is_pet=False, actor_is_alive=i == 0, actor_side='player',
            target_ref='player', target_kind='CHARACTER.REGENT', target_slot=None, target_is_player=True,
            target_is_enemy=False, target_is_pet=False, target_is_alive=i == 0, target_side='player'))
    events = [
        dict(t="header", character="REGENT", ascension=10, seed="cancel-death", replay_version=7),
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
        dict(t="gold", gold=before["player"]["gold"]),
        dict(t="hp", dst="player", hp=6),
        dict(t="energy", energy=before["energy"]),
        dict(t="turn", side="player", n=1),
        *[
            dict(
                t="hit",
                src="player",
                dst="player",
                card="TOXIC",
                dmg=damage,
                blocked=0,
                overkill=0 if i == 0 else 4,
                killed=i == 1,
                dmg_type=["unpowered", "move"],
            )
            for i, damage in enumerate((5, 1))
        ],
        dict(t="death", tgt="player", killed_by="TOXIC", removal_prevented=False),
        dict(
            t="end",
            terminal_reason="death",
            is_game_over=True,
            capture_status="complete",
            hp=0,
            max_hp=after["player"]["max_hp"],
            final_deck=[
                dict(id=c["kind"].split(".", 1)[1], up=c["upgrade"])
                for c in after["autospire"]["cards"]
                if c["zone"] == "deck"
            ],
            final_relics=[r["kind"].split(".", 1)[1] for r in after["autospire"]["relics"]],
        ),
    ]
    if fault in (
        "generated_cards",
        "drawn_cards",
        "played_cards",
        "selections",
        "spawned_enemies",
        "card_departures",
        "hand_flushes",
    ):
        ev[fault].append(dict(unconsumed=True))
    elif fault == "damage":
        ev["player_damage_received"][-1]["overkill_damage"] = 3
    elif fault == "hp":
        ev["player_hp_changes"][-1]["delta"] = 0
    elif fault == "capture":
        events[-1]["capture_status"] = "truncated"
    elif fault == "source_death":
        events.pop(-2)
    elif fault == "receipt":
        ev["turn_end_card_events"][11]["first_cursor"] = 0
    elif fault == 'net_zero_gold':
        balance = after['player']['gold']
        ev['gold_changes'] = [dict(cursor=0, before=balance, after=balance+1, delta=1),
                              dict(cursor=1, before=balance+1, after=balance, delta=-1)]
    elif fault == 'net_zero_energy':
        balance = before['energy']
        ev['energy_changes'] = [dict(cursor=0, before=balance, after=balance+1, delta=1),
                                dict(cursor=1, before=balance+1, after=balance, delta=-1)]
    elif fault == 'creature_power':
        ev['creature_events'].append(dict(cursor=2, event='power', power_kind='POWER.STRENGTH_POWER'))
    elif isinstance(fault, tuple) and fault[0] == 'creature_projection':
        ev['creature_events'][-1][fault[1]] = fault[2]
    for i, event in enumerate(events):
        event.update(s=i, act=1, floor=2)
    events[0]["floor"] = 0
    if fault == 'end_omits_location':
        events[-1].pop('act')
        events[-1].pop('floor')
    elif isinstance(fault, tuple) and fault[0] == 'end_location':
        events[-1][fault[1]] = fault[2]

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return deepcopy(before)

        def submit(self, prefix, *, revision):
            assert prefix == ("end_turn",)
            return deepcopy(after)

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    return execution_segment._convert_segment(events, ROOT)


def test_complete_fatal_input_and_typed_cancel_commit_final_combat(monkeypatch):
    result, samples = replay(monkeypatch)
    assert result["success"] and result["completed_combats"] == 1, result
    assert len(samples) == 1
    assert result["checks"]["native_terminal_turn_end_cancellation"] == 2
    assert result["checks"]["native_terminal_turn_end_transfer"] == 1


def test_exact_frozen_final_end_may_omit_location_like_real_recorder(monkeypatch):
    result, samples = replay(monkeypatch, 'end_omits_location')
    assert result['success'] and result['completed_combats'] == 1 and len(samples) == 1, result
    assert result['checks']['native_terminal_turn_end_cancellation'] == 2


@pytest.mark.parametrize('key,value', [('act', 9), ('floor', 9), ('act', True), ('floor', 2.0),
                                      ('act', None), ('floor', None), ('floor', '2')])
def test_final_end_explicit_location_never_inherits_or_aliases_room(monkeypatch, key, value):
    result, samples = replay(monkeypatch, ('end_location', key, value))
    assert not result['success'] and not samples and result['completed_combats'] == 0, result
    assert result['error'] == 'turn-end card source location changed'


@pytest.mark.parametrize('fault', ['net_zero_gold', 'net_zero_energy', 'creature_power',
                                  'unchanged_pending_creature', 'unchanged_pending_energy'])
def test_terminal_cancel_requires_consumption_even_when_resource_balances_are_unchanged(monkeypatch, fault):
    result, samples = replay(monkeypatch, fault)
    assert not result['success'] and not samples and result['completed_combats'] == 0, result


@pytest.mark.parametrize('key,value', [
    ('cursor', 1.0), ('event', 'power'), ('player_ref', 'foreign'), ('pcs_ref', 'foreign'),
    ('combat_ref', 'foreign'), ('round', 2), ('floor', 3), ('room_kind', 'ENCOUNTER.OTHER'),
    ('actor_ref', 'enemy'), ('actor_is_player', 1), ('actor_is_alive', True),
    ('target_is_enemy', True), ('target_kind', 'CHARACTER.IRONCLAD'),
    ('was_target_killed', 1), ('overkill_damage', 3), ('result_props', 'Unpowered'),
    ('card_ref', 'foreign'), ('card_owner_ref', 'foreign'), ('unknown', True),
])
def test_terminal_creature_projection_must_exactly_match_validated_damage(monkeypatch, key, value):
    result, samples = replay(monkeypatch, ('creature_projection', key, value))
    assert not result['success'] and not samples and result['completed_combats'] == 0, result


@pytest.mark.parametrize('history', ['gold_changes', 'energy_changes', 'creature_events'])
def test_terminal_auxiliary_full_input_prefix_cannot_be_rewritten_at_same_length(history):
    ledger, evidence, args = fixture()
    old = [{'cursor': 0, 'nested': {'amount': 1}}]
    args['input_evidence'][history] = deepcopy(old)
    evidence[history] = deepcopy(old)
    evidence[history][0]['nested']['amount'] = True
    ledger.observe(evidence, allow_terminal_cancellation=True)
    with pytest.raises(ValueError):
        ledger.consume_terminal(**args)
    assert ledger.cursor == 0


def test_terminal_energy_pcs_may_detach_only_from_bound_input_domain():
    ledger, evidence, args = fixture()
    args['input_evidence']['energy_pcs_ref'] = 'pcs'
    evidence['energy_pcs_ref'] = None
    ledger.observe(evidence, allow_terminal_cancellation=True)
    assert len(ledger.consume_terminal(**args)[1]) == 2
    ledger, evidence, args = fixture()
    args['input_evidence']['energy_pcs_ref'] = 'foreign'
    evidence['energy_pcs_ref'] = None
    ledger.observe(evidence, allow_terminal_cancellation=True)
    with pytest.raises(ValueError, match='energy_pcs_ref'):
        ledger.consume_terminal(**args)
    assert ledger.cursor == 0


@pytest.mark.parametrize(
    "fault",
    [
        "generated_cards",
        "drawn_cards",
        "played_cards",
        "selections",
        "spawned_enemies",
        "card_departures",
        "hand_flushes",
        "damage",
        "hp",
        "capture",
        "source_death",
        "receipt",
    ],
)
def test_cancelled_native_tail_does_not_hide_other_unvalidated_effects(monkeypatch, fault):
    result, samples = replay(monkeypatch, fault)
    assert not result["success"] and not samples and result["completed_combats"] == 0, result

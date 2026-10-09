"""Terminal cancellation rows remain diagnostic evidence, not card movements."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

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
    )
    args['native_state']['replay_evidence'] = evidence
    return ledger, evidence, args


def test_pending_terminal_cancellations_cannot_be_consumed_as_ordinary_flush():
    ledger, evidence, _ = fixture()
    with pytest.raises(ValueError, match="pending"):
        ledger.observe(evidence)
    assert ledger.cursor == 0


@pytest.mark.parametrize("key,value", [("target_pile", "Discard"),
                                      ("caused_by_ethereal", True),
                                      ("play_cancelled", 1),
                                      ("disposition", "unknown")])
def test_terminal_cancellation_completion_schema_remains_checked(key, value):
    ledger, evidence, _ = fixture()
    evidence["pending_turn_end_cards"] = []
    evidence["turn_end_card_events"][11][key] = value
    with pytest.raises(ValueError):
        ledger.observe(evidence)
    assert ledger.cursor == 0


def test_complete_cancellation_rows_are_parsed_but_cannot_authorize_a_transfer():
    ledger, evidence, args = fixture()
    evidence["pending_turn_end_cards"] = []
    ledger.observe(evidence)
    with pytest.raises(ValueError, match="terminal cancellation at ordinary flush"):
        ledger.consume_flush(dict(round=1, turn_end_card_cursor=len(evidence["turn_end_card_events"])),
            **{key: args[key] for key in ("source_round", "previous_hand", "card_refs", "before_cards")})
    assert ledger.cursor == 0
    with pytest.raises(ValueError, match="unconsumed native operations"):
        ledger.require_idle()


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


def test_potion_marker_keeps_twelve_streams_and_requires_idle_v3_operations():
    before, after = potion_fixture()
    for state in (before, after):
        state['replay_evidence']['turn_end_card_history_version'] = 4
    marker = validate_potion(before, after)
    assert len(marker_cursor_histories(marker)) == 12
    after['replay_evidence']['pending_turn_end_cards'] = [dict(operation_id=2, status='ending_cancelled')]
    with pytest.raises(ValueError, match='turn-end card domain'):
        validate_potion(before, after)

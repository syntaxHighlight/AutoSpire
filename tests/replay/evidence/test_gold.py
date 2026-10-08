"""Every gold write needs its own source match or proven v6 omission."""

import copy
from dataclasses import replace

import pytest

from autospire.replay.evidence.gold import GoldAction, GoldActor, GoldLedger


def ledger(version=6):
    return GoldLedger(99, recorder_version=version, player_kind="CHARACTER.IRONCLAD")


def action(**overrides):
    defaults = dict(
        sequence=10,
        action="choose_option",
        act=1,
        floor=3,
        room_kind="EVENT.TEA_MASTER",
        phase="event_choice",
        choice_context="EVENT.TEA_MASTER",
        choice_kind="TEA_MASTER.pages.INITIAL.options.BONE_TEA",
        source_option_id="TEA_MASTER.pages.INITIAL.options.BONE_TEA",
    )
    return GoldAction(**(defaults | overrides))


def loss(before=99, after=49, cursor=0, **overrides):
    defaults = dict(
        cursor=cursor,
        before=before,
        after=after,
        delta=after - before,
        operation="lose_gold",
        requested=before - after,
        loss_type="Spent",
        was_stolen_back=None,
        player_ref="player",
        player_kind="CHARACTER.IRONCLAD",
        act=1,
        floor=3,
        room_kind="EVENT.TEA_MASTER",
        room_type="Event",
        round=None,
        cause_ref=None,
        cause_kind=None,
        actor_ref=None,
        actor_kind=None,
        actor_slot=None,
    )
    return defaults | overrides


def gain(before=99, after=109, cursor=0, **overrides):
    defaults = dict(
        operation="gain_gold", requested=after - before, loss_type=None, was_stolen_back=False
    )
    return loss(before, after, cursor, **(defaults | overrides))


def evidence(*entries):
    return {"gold_history_version": 1, "gold_changes": list(entries)}


def source(value=109, sequence=11, **overrides):
    return dict(t="gold", s=sequence, act=1, floor=3, gold=value) | overrides


def test_recorded_v7_loss_continues_the_same_ledger_after_reload():
    book = ledger()
    book.observe_native(evidence(loss()), action(), native_balance=49)
    book.finish_boundary(49, sequence=11)
    book.resume(dict(s=12, gold=49), recorder_version=7, native_balance=49)
    book.observe_native(evidence(loss(), loss(49, 29, 1)), action(sequence=13), native_balance=29)
    book.source_loss(source(29, 14, d=-20, src="spent", mine=True))
    book.finish_boundary(29)
    assert book.cursor == 2
    assert [row["origin"] for row in book.records] == ["v6_native_event_gold_loss", "recorded_native_gold_loss"]


@pytest.mark.parametrize("fault", ["delta", "balance", "kind", "floor", "mine", "sequence", "gain_first"])
def test_v7_loss_requires_its_exact_next_native_write(fault):
    book = ledger(7)
    row = source(49, d=-50, src="spent", mine=True)
    if fault == "gain_first":
        book.observe_native(evidence(gain(), loss(109, 59, 1)), action(), native_balance=59)
        row.update(gold=59)
    else:
        book.observe_native(evidence(loss()), action(), native_balance=49)
        key, value = {"delta": ("d", -49), "balance": ("gold", 48), "kind": ("src", "stolen"),
                      "floor": ("floor", 4), "mine": ("mine", False), "sequence": ("s", 9)}[fault]
        row[key] = value
    with pytest.raises(ValueError, match="source gold loss|recorded gold loss"):
        book.source_loss(row)
    assert book.cursor == 0


@pytest.mark.parametrize("metadata", [{"d": -1}, {"mine": False}, {"src": "spent"}, {"d": 11}])
def test_gain_rejects_explicit_contradictory_metadata(metadata):
    book = ledger()
    book.observe_native(evidence(gain()), action(), native_balance=109)
    with pytest.raises(ValueError, match="gold gain"):
        book.source_gain(source(**metadata))
    assert book.cursor == 0


@pytest.mark.parametrize("version", [6, 7])
def test_source_shop_cost_proves_exactly_one_payment(version):
    book = ledger(version)
    command = action(action="buy_card", phase="shop", room_kind="SHOP", recorded_cost=10)
    book.observe_native(evidence(loss(99, 89, room_kind="SHOP")), command, native_balance=89)
    book.source_snapshot(dict(s=11, gold_on_hand=89))
    book.observe_native(evidence(loss(99, 89, room_kind="SHOP"), loss(89, 79, 1, room_kind="SHOP")),
                        command, native_balance=79)
    with pytest.raises(ValueError, match="repeated or partial payment"):
        book.source_snapshot(dict(s=12, gold_on_hand=79))
    assert book.cursor == 1


def test_clamped_loss_does_not_prove_full_shop_purchase_cost():
    book = ledger()
    command = action(action="buy_card", phase="shop", room_kind="SHOP", recorded_cost=100)
    book.observe_native(evidence(loss(99, 0, requested=100, room_kind="SHOP")), command, native_balance=0)
    with pytest.raises(ValueError, match="partial payment"):
        book.source_snapshot(dict(s=11, gold_on_hand=0))


@pytest.mark.parametrize("version", [6, 7])
def test_shop_removal_selection_continues_its_proven_service(version):
    book = ledger(version)
    opening = action(action="remove_card", phase="shop", room_kind=None, recorded_cost=50)
    book.before_action(opening, native_balance=99)
    book.observe_native(evidence(), opening, native_balance=99)
    selection = action(sequence=11, action="select_cards", phase="card_select", room_kind=None,
                       recorded_cost=50, removal_service_sequence=10)
    book.before_action(selection, native_balance=99)
    book.observe_native(evidence(loss(room_kind=None)), selection, native_balance=49)
    book.source_snapshot(dict(s=12, gold_on_hand=49))
    assert book.records[0]["action_sequence"] == 11
    assert book.records[0]["payment_source_sequence"] == 10


@pytest.mark.parametrize("fault", ["absent", "wrong_service", "cost", "floor", "room", "reused"])
def test_removal_payment_cannot_be_rebound_to_unproven_selection(fault):
    book = ledger()
    opening = action(action="remove_card", phase="shop", room_kind="SHOP", recorded_cost=10)
    if fault != "absent":
        book.before_action(opening, native_balance=99)
    selection = action(sequence=11, action="select_cards", phase="card_select", room_kind="SHOP",
                       recorded_cost=10, removal_service_sequence=10)
    if fault in {"wrong_service", "cost", "floor", "room"}:
        key, value = {"wrong_service": ("removal_service_sequence", 9), "cost": ("recorded_cost", 11),
                      "floor": ("floor", 4), "room": ("room_kind", "OTHER")}[fault]
        selection = replace(selection, **{key: value})
    entries = evidence(loss(99, 89, room_kind="SHOP"))
    book.observe_native(entries, selection, native_balance=89)
    if fault == "reused":
        book.source_snapshot(dict(s=12, gold_on_hand=89))
        selection = replace(selection, sequence=13)
        entries["gold_changes"].append(loss(89, 79, 1, room_kind="SHOP"))
        book.observe_native(entries, selection, native_balance=79)
    with pytest.raises(ValueError, match="gold loss|payment"):
        book.finish_boundary(79 if fault == "reused" else 89)


def test_net_zero_keeps_debit_credit_separate_and_refund_needs_source_gain():
    book = ledger()
    entries = evidence(loss(99, 89), gain(89, 99, 1, was_stolen_back=True))
    book.observe_native(entries, action(), native_balance=99)
    with pytest.raises(ValueError, match="unmatched native gold gain"):
        book.finish_boundary(99)
    assert book.cursor == 1 and book.balance == 89
    book.source_gain(source(99))
    book.finish_boundary(99)
    assert [row["delta"] for row in book.records] == [-10, 10]
    assert book.records[-1]["was_stolen_back"] is True
    assert book.records[-1]["source_sequence"] == 11


def test_multiple_gains_losses_and_refunds_are_fifo_even_with_equal_after_values():
    book = ledger()
    entries = evidence(gain(99, 109), loss(109, 104, 1), gain(104, 109, 2))
    book.observe_native(entries, action(), native_balance=109)
    book.source_gain(source(109, 11))
    assert book.cursor == 1
    book.source_gain(source(109, 12))
    book.finish_boundary(109)
    assert [row["delta"] for row in book.records] == [10, -5, 5]
    assert [row["native_cursor"] for row in book.records] == [0, 1, 2]


def test_source_gain_does_not_search_past_mismatching_first_gain():
    book = ledger()
    book.observe_native(evidence(gain(), gain(109, 119, 1)), action(), native_balance=119)
    with pytest.raises(ValueError, match="recorded gold gain mismatch"):
        book.source_gain(source(119))
    assert book.cursor == 0


@pytest.mark.parametrize("method", ["snapshot", "boundary", "action"])
def test_missing_gain_cannot_hide_behind_future_snapshot_or_input(method):
    book = ledger()
    book.observe_native(evidence(gain()), action(), native_balance=109)
    with pytest.raises(ValueError, match="unmatched native gain|unmatched native gold gain"):
        if method == "snapshot":
            book.source_snapshot(dict(s=12, gold_on_hand=109))
        elif method == "boundary":
            book.finish_boundary(109)
        else:
            book.before_action(action(sequence=12), native_balance=109)


def test_deferred_reward_anchor_matches_only_its_immediate_resolve_action():
    book = ledger()
    reward = dict(
        t="resolve", s=12, act=1, floor=3, reward_kind="GoldReward", decision_id=5, gold=10
    )
    book.source_gain(source(109), following_reward=reward)
    assert book.balance == 99
    command = action(
        sequence=12, action="take_reward", phase="reward_screen", reward_kind="GoldReward"
    )
    book.before_action(command, native_balance=99)
    book.observe_native(evidence(gain()), command, native_balance=109)
    book.finish_boundary(109)
    assert book.records[0]["source_sequence"] == 11
    assert book.records[0]["action_sequence"] == 12


@pytest.mark.parametrize("fault", ["sequence", "room", "kind", "decision", "absent"])
def test_deferred_gain_requires_adjacent_same_room_gold_reward(fault):
    book = ledger()
    reward = dict(
        t="resolve", s=12, act=1, floor=3, reward_kind="GoldReward", decision_id=5, gold=10
    )
    if fault == "sequence":
        reward["s"] = 13
    if fault == "room":
        reward["floor"] = 4
    if fault == "kind":
        reward["reward_kind"] = "RelicReward"
    if fault == "decision":
        reward.pop("decision_id")
    if fault == "absent":
        reward = None
    with pytest.raises(ValueError, match="absent from native history"):
        book.source_gain(source(), following_reward=reward)


@pytest.mark.parametrize("fault", ["unrelated", "no_gain", "snapshot", "boundary"])
def test_deferred_anchor_cannot_cross_unrelated_action_or_acceptance(fault):
    book = ledger()
    reward = dict(
        t="resolve", s=12, act=1, floor=3, reward_kind="GoldReward", decision_id=5, gold=10
    )
    book.source_gain(source(), following_reward=reward)
    with pytest.raises(ValueError, match="deferred|unrelated"):
        if fault == "unrelated":
            book.before_action(action(sequence=12), native_balance=99)
        elif fault == "no_gain":
            book.observe_native(
                evidence(),
                action(sequence=12, action="take_reward", reward_kind="GoldReward"),
                native_balance=99,
            )
        elif fault == "snapshot":
            book.source_snapshot(dict(s=12, gold_on_hand=99))
        else:
            book.finish_boundary(99)


def test_source_snapshot_confirms_event_expense_but_cannot_overwrite_mismatch():
    book = ledger()
    book.observe_native(evidence(loss()), action(), native_balance=49)
    with pytest.raises(ValueError, match="snapshot mismatch"):
        book.source_snapshot(dict(s=12, gold_on_hand=50))
    assert book.balance == 49
    book.source_snapshot(dict(s=13, gold_on_hand=49))
    book.finish_boundary(49)


@pytest.mark.parametrize(
    "fault", ["actor", "cause", "ref", "location", "operation", "command", "version"]
)
def test_thievery_requires_actual_bound_native_actor_and_source_end_turn(fault):
    book = ledger(7 if fault == "version" else 6)
    entry = loss(
        99,
        79,
        loss_type="Stolen",
        room_kind="ENCOUNTER.GREMLIN_MERC_NORMAL",
        cause_ref="theft",
        cause_kind="POWER.THIEVERY_POWER",
        actor_ref="merc",
        actor_kind="MONSTER.GREMLIN_MERC",
        actor_slot="0",
    )
    command = action(
        action="end_turn",
        room_kind="ENCOUNTER.GREMLIN_MERC_NORMAL",
        phase="combat_play",
        actors=(GoldActor("merc", "MONSTER.GREMLIN_MERC", "0"),),
    )
    if fault == "actor":
        entry["actor_kind"] = "MONSTER.TOADPOLE"
    if fault == "cause":
        entry["cause_kind"] = "POWER.SURPRISE_POWER"
    if fault == "ref":
        entry["actor_ref"] = "other"
    if fault == "location":
        entry["floor"] = 4
    if fault == "operation":
        entry["operation"] = "assignment"
    if fault == "command":
        command = replace(command, action="play_card")
    book.observe_native(evidence(entry), command, native_balance=79)
    with pytest.raises(ValueError):
        book.finish_boundary(79)


def test_low_balance_thievery_uses_actual_clamped_delta_and_records_cause():
    book = ledger()
    entry = loss(
        99,
        0,
        requested=100,
        loss_type="Stolen",
        room_kind="ENCOUNTER.GREMLIN_MERC_NORMAL",
        cause_ref="theft",
        cause_kind="POWER.THIEVERY_POWER",
        actor_ref="merc",
        actor_kind="MONSTER.GREMLIN_MERC",
        actor_slot="0",
    )
    command = action(
        action="end_turn",
        room_kind="ENCOUNTER.GREMLIN_MERC_NORMAL",
        phase="combat_play",
        actors=(GoldActor("merc", "MONSTER.GREMLIN_MERC", "0"),),
    )
    book.observe_native(evidence(entry), command, native_balance=0)
    book.finish_boundary(0, sequence=12)
    assert book.records[0]["delta"] == -99
    assert book.records[0]["requested"] == 100
    assert book.records[0]["origin"] == "v6_native_thievery_loss"


@pytest.mark.parametrize("fault", ["context", "source_option", "action", "location", "unbound"])
def test_event_loss_requires_actual_legal_choice_bound_to_same_source_option(fault):
    book = ledger()
    command = action()
    if fault == "context":
        command = replace(command, choice_context="EVENT.NEOW")
    if fault == "source_option":
        command = replace(command, source_option_id="PROCEED")
    if fault == "action":
        command = replace(command, action="select_cards")
    if fault == "location":
        command = replace(command, floor=4)
    if fault == "unbound":
        command = None
    book.observe_native(evidence(loss()), command, native_balance=49)
    with pytest.raises(ValueError):
        book.finish_boundary(49)


def test_shop_cost_is_an_explicit_source_assertion():
    book = ledger()
    command = action(action="buy_card", room_kind="SHOP", phase="shop", recorded_cost=50)
    book.observe_native(evidence(loss(room_kind="SHOP")), command, native_balance=49)
    book.source_snapshot(dict(t="buy", s=10, gold_on_hand=49))
    assert book.records[0]["origin"] == "recorded_native_shop_gold_loss"


def test_unknown_assignment_is_rejected_even_when_snapshot_matches():
    book = ledger()
    book.observe_native(evidence(loss(operation="assignment")), action(), native_balance=49)
    with pytest.raises(ValueError, match="assignment"):
        book.source_snapshot(dict(s=12, gold_on_hand=49))


@pytest.mark.parametrize(
    "fault", ["cursor", "chain", "delta", "balance", "type", "player", "amount"]
)
def test_malformed_native_history_is_rejected_before_acceptance(fault):
    book = ledger()
    entry = loss()
    balance = 49
    if fault == "cursor":
        entry["cursor"] = 1
    if fault == "chain":
        entry["before"] = 100
        entry["delta"] = -51
    if fault == "delta":
        entry["delta"] = -40
    if fault == "balance":
        balance = 50
    if fault == "type":
        entry["before"] = True
    if fault == "player":
        entry["player_kind"] = "CHARACTER.DEFECT"
    if fault == "amount":
        entry["requested"] = 49
    with pytest.raises(ValueError):
        book.observe_native(evidence(entry), action(), native_balance=balance)
    assert book.cursor == 0


@pytest.mark.parametrize("fault", ["rollback", "mutate", "player"])
def test_reconstructed_reload_never_resets_or_rewrites_native_history(fault):
    book = ledger()
    entries = evidence(loss())
    book.observe_native(entries, action(), native_balance=49)
    book.finish_boundary(49)
    incoming = copy.deepcopy(entries)
    if fault == "rollback":
        incoming["gold_changes"] = []
    if fault == "mutate":
        incoming["gold_changes"][0]["requested"] = 49
    if fault == "player":
        incoming["gold_changes"].append(gain(49, 59, 1, player_ref="new"))
    with pytest.raises(ValueError):
        book.observe_native(incoming, action(), native_balance=59 if fault == "player" else 49)


def test_resume_checks_saved_balance_and_switches_capability_without_reset():
    book = ledger()
    book.observe_native(evidence(loss()), action(), native_balance=49)
    book.resume(dict(s=12, gold=49), recorder_version=7, native_balance=49)
    assert book.cursor == 1 and book.recorder_version == 7
    book.observe_native(evidence(loss(), loss(49, 39, 1)), action(), native_balance=39)
    with pytest.raises(ValueError, match="outside v6"):
        book.finish_boundary(39)


def test_resume_snapshot_cannot_restore_saved_gold_into_live_ledger():
    book = ledger()
    with pytest.raises(ValueError, match="snapshot mismatch"):
        book.resume(dict(s=12, gold=98), recorder_version=6, native_balance=99)
    assert book.balance == 99


def test_native_evidence_is_explicitly_required_only_after_caller_opts_in():
    with pytest.raises(ValueError, match="missing native gold history"):
        ledger().observe_native({}, None, native_balance=99)

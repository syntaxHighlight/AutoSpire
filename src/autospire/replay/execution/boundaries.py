"""Acceptance rules for source, preserved recovery, and discarded attempts."""

import collections
from decimal import Decimal
from enum import Enum, auto

import autospire.replay.evidence.energy as energy_adapter
from autospire.game.actions import ActionSpace


class HistoryBoundary(Enum):
    INPUT = auto()
    DECK = auto()
    TERMINAL = auto()


_HISTORY = (
    ("spawned_enemies", "spawned_cursor", "unmatched native enemy spawn"),
    ("selections", "selection_cursor", "unmatched native selection"),
    ("generated_cards", "generated_cursor", "unmatched native card generation"),
    ("drawn_cards", "drawn_cursor", "unmatched native card draw"),
    ("played_cards", "played_cursor", "unmatched native card play"),
)


def _require_history(run, boundary, *, defer_creatures=False):
    evidence = run.state.get("replay_evidence", {})
    if boundary is HistoryBoundary.TERMINAL:
        run.check(
            all(name in evidence and getattr(run, cursor) == len(evidence[name])
                for name, cursor, _ in _HISTORY),
            "unvalidated native terminal death effects",
        )
        return
    fields = _HISTORY if boundary is HistoryBoundary.INPUT else (
        _HISTORY[1], _HISTORY[2], _HISTORY[3], _HISTORY[4], _HISTORY[0]
    )
    for name, cursor, message in fields:
        if (defer_creatures and name == "spawned_enemies" and run.creature_enabled
                and run.creature_ledger is not None
                and run.creature_ledger.cursor < len(run.creature_ledger.rows)):
            continue
        required = False
        if boundary is HistoryBoundary.INPUT and name in {
            "generated_cards", "drawn_cards", "played_cards"
        }:
            if "round" not in run.state or "replay_evidence" not in run.state:
                continue
            required = name == "generated_cards"
        if name in evidence or required:
            if boundary is HistoryBoundary.DECK:
                message = "deck identity transition has unread native " + name
            run.check(
                (boundary is not HistoryBoundary.DECK or type(evidence[name]) is list)
                and getattr(run, cursor) == len(evidence[name]),
                message,
            )


def require_native_obligations(run, boundary):
    evidence = run.state.get("replay_evidence", {})
    for key in (
        "pending_energy_sets", "pending_turn_end_cards", "pending_blocked_auto",
        "pending_creature_death_transitions",
    ):
        if key in evidence:
            run.check(type(evidence[key]) is list and evidence[key] == [],
                      boundary + " has pending native " + key)
    run.check(evidence.get("pending_selection_cause") is None,
              boundary + " has pending native selection")


class RecoveryBoundary(Enum):
    EXTERNAL_DISCARD = auto()
    REWARD = auto()


def native_effects_drained(run, *, include_noncombat_selection=False):
    """Available evidence owners and native cursors have no remaining callbacks."""
    if (run.passive_turn.pending is not None or run.preplay.pending is not None
            or run.effect_potion.pending is not None):
        return False
    try:
        run.passive_hp.require_drained(run)
        run.turn_end_cards.require_idle(run)
    except ValueError:
        return False
    evidence = run.state.get('replay_evidence', {})
    selection_owned = 'round' in run.state or include_noncombat_selection
    if (selection_owned
            and run.state.get('decision') in {'card_select', 'bundle_select'}):
        return False
    if (selection_owned and evidence.get('pending_selection_cause') is not None) or any(
        evidence.get(key) for key in (
            'pending_energy_sets', 'pending_turn_end_cards', 'pending_blocked_auto',
            'pending_creature_death_transitions',
        )
    ):
        return False
    cursors = (
        ('played_cards', run.played_cursor), ('drawn_cards', run.drawn_cursor),
        ('generated_cards', run.generated_cursor), ('selections', run.selection_cursor),
        ('spawned_enemies', run.spawned_cursor), ('card_departures', run.departure_cursor),
    )
    if any(key in evidence and cursor != len(evidence[key]) for key, cursor in cursors):
        return False
    if (run.turn_end_cards.available and 'hand_flushes' in evidence
            and run.flush_cursor != len(evidence['hand_flushes'])):
        return False
    if run.creature_enabled and run.creature_ledger is not None:
        try:
            run.creature_ledger.require_idle()
        except ValueError:
            return False
    if (run.resources.gold_ledger is not None
            and run.resources.gold_ledger.cursor != len(evidence.get('gold_changes', []))):
        return False
    return True


def source_windows_pending(run, *, discarded_attempt=False):
    """Unfinished inputs survive every boundary, including abandoned combat."""
    return (
        bool(run.input_order.pending())
        or bool(run.event_effects.pending)
        or bool(run.creature_ledger is not None and run.creature_ledger.pending_sources)
        or not run.potions.idle
        or run.effect_potion.pending is not None
        or run.passive_turn.pending is not None
        or run.passive_hp.pending is not None
        or run.preplay.pending is not None
        or bool(run.pending_special_reward)
        or bool(run.resources.pending_shop_relic)
        or bool(run.inferred_rest)
        or not discarded_attempt
        and (bool(run.pending_departures) or bool(run.pending_creature_combat))
    )


def recovery_windows_idle(run, boundary):
    """A discard releases attempt evidence, never an unfinished input."""
    if not isinstance(boundary, RecoveryBoundary):
        raise ValueError("unknown recovery boundary")
    discarded = boundary is RecoveryBoundary.EXTERNAL_DISCARD
    if source_windows_pending(run, discarded_attempt=discarded):
        return False
    if any(
        (
            run.resources.membership_payment,
            run.started_rewards,
            run.resources.deferred_gold_reward_sequence,
        )
    ):
        return False
    if boundary is RecoveryBoundary.REWARD:
        # The reward caller separately proves energy and combat commitment
        # before sealing the branch; preserve that check's position.
        return True
    return not any(
        (
            run.resources.pending_book_shop_heal,
            run.turn_end_cards.pending_input,
            run.effect_potion.source_to_finalize,
            run.passive_turn.source_to_finalize,
            run.combat_finished,
        )
    )


def require_source_idle(run, boundary, *, allow_finished_combat=False):
    run.check(
        not source_windows_pending(run)
        and (not run.sample_transaction.pending or allow_finished_combat and run.combat_finished),
        boundary + " has pending source obligation",
    )
    run.check(
        not (run.event_choice and run.event_choice.has_pending_rewards),
        boundary + " has pending event reward",
    )


def require_completed_inputs(run, *, allow_source_pending=False):
    """Drain checked evidence in the native input boundary's original order."""
    run.turn_end_cards.require_idle(run)
    run.passive_turn.require_idle(run)
    run.effect_potion.require_idle(run)
    run.passive_hp.require_idle(run)
    if allow_source_pending:
        run.creature_boundary(allow_source_pending=True)
    else:
        run.creature_boundary()
    run.potions.require_input_ready(run)
    run.preplay.require_idle(run)


def _require_checkpoint_state(run, *, resource_check=None):
    """Prove resources after input owners have already drained."""
    run.check(run.resources.pending_book_shop_heal is None, "unfinished Book shop healing purchase")
    run.resources.gold_boundary(run)
    run.check_flush_hand()
    for cid, damage in run.forged_damage.items() if "round" in run.state else ():
        matches = [card for card in run.state["autospire"]["cards"] if card["ref"] == run.cm[cid]]
        run.check(len(matches) == 1, "forged card instance absent")
        run.check(Decimal(matches[0]["stats"]["damage"]) == Decimal(str(damage)),
                  "forged damage mismatch")
        run.checks["forged_damage"] += 1
    run.resources.checkpoint(
        run.state, enemies=run.em, creature_enabled=run.creature_enabled,
        check=run.check if resource_check is None else resource_check, checks=run.checks,
    )
    run.inputs.pending_turn_checkpoint = False


def require_checkpoint(run, *, resource_check=None):
    run.check(run.resources.pending_book_shop_heal is None, "unfinished Book shop healing purchase")
    require_completed_inputs(run)
    _require_checkpoint_state(run, resource_check=resource_check)


def _input_boundary(run, action, *, energy_neutral=False):
    if run.resources.pending_book_shop_heal is not None:
        run.check(
            run.resources.pending_book_shop_heal.started
            and not run.resources.pending_book_shop_heal.attempted
            and tuple(action) == run.resources.pending_book_shop_heal.command
            and run.seq == run.resources.pending_book_shop_heal.buy_event["s"],
            "unowned input during Book shop healing",
        )
    defer_creatures = action[0] in {
        "play_card", "end_turn", "use_potion", "select_cards",
    } and "round" in run.state
    require_completed_inputs(run, allow_source_pending=defer_creatures)
    run.check_v6_history(allow_pending_departures=action[0] == "end_turn")
    checkpointed = run.inputs.pending_turn_checkpoint or run.inputs.pending_resume_checkpoint
    if checkpointed:
        _require_checkpoint_state(run)
    if run.inputs.pending_resume_checkpoint:
        run.check(collections.Counter(
            potion["kind"].split(".", 1)[1] for potion in run.state["autospire"]["potions"]
        ) == run.resources.expected_potions, "resumed potion inventory mismatch")
        run.inputs.pending_resume_checkpoint = False
        run.checks["restarted_room_checkpoint"] += 1
    if run.recorder_version == 6 and run.resources.expected_energy is None and "round" in run.state:
        run.check(run.state.get("replay_evidence", {}).get("card_payment_version") == 1,
                  "missing native card payment evidence")
    run.check(not run.resources.unresolved_turn_energy or energy_neutral,
              "unresolved turn energy mismatch")
    _require_history(run, HistoryBoundary.INPUT, defer_creatures=defer_creatures)
    space = ActionSpace.from_response(run.state)
    run.adapter.encode(run.state)
    return space, checkpointed


def require_input_boundary(run, action, *, energy_neutral=False):
    return _input_boundary(run, action, energy_neutral=energy_neutral)[0]


def _require_input_checkpoint(run, action):
    _, checkpointed = _input_boundary(run, action)
    if not checkpointed:
        _require_checkpoint_state(run)


def require_segment_end(run):
    """Finalize the last source before checking EOF obligations, in owner order."""
    run.event_effects.settle(run)
    if run.creature_ledger is not None:
        run.creature_ledger.require_idle()
    if run.logs:
        run.turn_end_cards.finish_source(run, run.logs[-1])
    run.turn_end_cards.require_idle(run)
    for owner in (run.passive_turn, run.effect_potion):
        owner.finalize_source(run)
        owner.require_idle(run)
    run.check(run.potions.energy is None, "missing energy potion completion")
    run.check(run.potions.power is None, "missing power potion completion")
    run.check(run.preplay.pending is None, "missing preplay completion")
    run.passive_hp.require_idle(run)
    run.potion_inputs.finish_drained(run)
    run.combat_inputs.require_idle(run)
    run.input_order.require_idle()


def require_terminal_boundary(run):
    """Prove terminal or checked recording exit before accepting final state."""
    run.check_v6_history()
    run.creature_boundary()
    recording_exit = (
        run.state["decision"] in {"map_select", "reward_screen"}
        and "round" not in run.state
        and not run.sample_transaction.pending
        and bool(run.inputs.history)
        and run.index == len(run.logs) - 1
        and run.e.get("terminal_reason") == "left_run"
        and run.e.get("capture_status") == "complete"
        and run.e.get("is_game_over") is False
    )
    run.check(run.state["decision"] == "game_over" or recording_exit, "not terminal")
    if recording_exit:
        require_source_idle(run, "recording end")
        require_native_obligations(run, "recording end")
        run.check(not run.resources.unresolved_turn_energy, "unfinished recording-end energy")
    pending_death = bool(run.sample_transaction.pending) and run.e.get("terminal_reason") == "death"
    if pending_death:
        run.check(
            run.e.get("is_game_over") is True and run.e.get("capture_status") == "complete"
            and type(run.e.get("hp")) is int and run.e["hp"] == 0
            and run.state.get("victory") is False
            and type(run.state["player"].get("hp")) is int and run.state["player"]["hp"] == 0
            and run.index == len(run.logs) - 1,
            "unproved terminal death capture",
        )
    if pending_death or recording_exit:
        run.check(not run.resources.unresolved_turn_energy, "unresolved terminal death energy")
        run.check(not run.pending_departures, "unvalidated terminal source card departure")
        evidence = run.state.get("replay_evidence", {})
        if "energy_history_version" in evidence:
            energy_adapter.require_energy_idle(run.state)
        for key, cursor in (("card_departures", run.departure_cursor), ("hand_flushes", run.flush_cursor)):
            run.check(key not in evidence or cursor == len(evidence[key]),
                      "unvalidated native terminal death " + key)
        _require_history(run, HistoryBoundary.TERMINAL)
    if run.normalized_dialogue_sequences or run.checks["inferred_architect_direct_proceed"]:
        run.check(run.state.get("victory") is True, "native Architect victory missing")
        run.checks["native_architect_victory"] += 1
    require_checkpoint(run)
    return recording_exit, pending_death


def commit_completed_combat(run):
    """Prove trailing callbacks and input receipts before committing either scope."""
    run.check_v6_history()
    require_checkpoint(run)
    run.combat_inputs.finish_drained(run, before_source=True)
    run.potion_inputs.finish_drained(run, before_source=True)
    run.input_order.require_idle()
    run.sample_transaction.commit_combat()
    # The resource checkpoint above already proved this unchanged gold and
    # turn-end boundary. Input receipt finalization does not mutate native state.
    run.sample_transaction.commit_noncombat(
        run.sample_transaction.combat_start_cutoff,
        scope="following_checked_combat", sequence=run.seq,
    )
    run.combat_finished = False


def require_noncombat_commit(run):
    run.event_effects.settle(run)
    if run.creature_ledger is not None:
        run.creature_ledger.require_idle()
    run.turn_end_cards.require_idle(run)
    run.resources.gold_boundary(run)


def require_deck_transition(run):
    require_source_idle(run, "deck identity transition")
    _require_input_checkpoint(run, ("deck_identity_transition",))
    require_native_obligations(run, "deck identity transition")
    _require_history(run, HistoryBoundary.DECK)


def require_recording_cleanup(run):
    require_source_idle(run, "recording-exit cleanup", allow_finished_combat=True)
    require_native_obligations(run, "recording-exit cleanup")
    require_checkpoint(run)


def require_reward_restore(run):
    _require_input_checkpoint(run, ("reward_checkpoint_restore",))
    run.check(not run.resources.unresolved_turn_energy and not run.combat_finished,
              "reward checkpoint original combat not fully committed")

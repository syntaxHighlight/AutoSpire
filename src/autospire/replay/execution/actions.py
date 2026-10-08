"""Actions rules within one replay execution attempt."""

import collections
from copy import deepcopy
from decimal import Decimal

import autospire.replay.evidence.energy as energy_adapter
import autospire.replay.evidence.turn_end_cards as turn_end_card_adapter
import autospire.replay.recovery.in_process_checkpoint as in_process_checkpoint_adapter
from autospire.game.actions import ActionSpace
from autospire.replay.evidence.source_turns import (
    auto_play_turn_end,
    play_energy_payment,
    source_combat_round,
)

from .boundaries import require_completed_inputs


class InputSubmission:
    def __init__(self):
        self.history = []
        self.pending_turn_checkpoint = False
        self.submitted_turn_end = None
        self.created_refs = set()
        self.last_action_prefix = None
        self.last_action_combat = False
        self.forced_pick_consumed = False
        self.transition_cards = {}
        self.pending_resume_checkpoint = False

    def checkpoint(self, run, *, abandoned_tail=None):
        run.check(
            run.resources.pending_book_shop_heal is None, "unfinished Book shop healing purchase"
        )
        if run.checkpoint_execution is not None:
            run.checkpoint_execution.resources.idle(run.state)
        require_completed_inputs(run, abandoned_tail=abandoned_tail)
        run.resources.gold_boundary(run)
        run.check_flush_hand()
        for cid, damage in run.forged_damage.items() if "round" in run.state else ():
            matches = [c for c in run.state["autospire"]["cards"] if c["ref"] == run.cm[cid]]
            run.check(len(matches) == 1, "forged card instance absent")
            run.check(
                Decimal(matches[0]["stats"]["damage"]) == Decimal(str(damage)),
                "forged damage mismatch",
            )
            run.checks["forged_damage"] += 1
        run.resources.checkpoint(
            run.state,
            enemies=run.em,
            creature_enabled=run.creature_enabled,
            check=run.check,
            checks=run.checks,
        )
        self.pending_turn_checkpoint = False

    def require_input_boundary(self, run, action, *, energy_neutral=False, abandoned_tail=None):
        if run.resources.pending_book_shop_heal is not None:
            run.check(
                run.resources.pending_book_shop_heal.started
                and not run.resources.pending_book_shop_heal.attempted
                and tuple(action) == run.resources.pending_book_shop_heal.command
                and run.seq == run.resources.pending_book_shop_heal.buy_event["s"],
                "unowned input during Book shop healing",
            )
        require_completed_inputs(run, abandoned_tail=abandoned_tail)
        run.check_v6_history(allow_pending_departures=action[0] == "end_turn")
        if self.pending_turn_checkpoint or self.pending_resume_checkpoint:
            self.checkpoint(run, abandoned_tail=abandoned_tail)
        if self.pending_resume_checkpoint:
            run.check(
                collections.Counter(
                    p["kind"].split(".", 1)[1] for p in run.state["autospire"]["potions"]
                )
                == run.resources.expected_potions,
                "resumed potion inventory mismatch",
            )
            self.pending_resume_checkpoint = False
            run.checks["restarted_room_checkpoint"] += 1
        if (
            run.recorder_version == 6
            and run.resources.expected_energy is None
            and "round" in run.state
        ):
            run.check(
                run.state.get("replay_evidence", {}).get("card_payment_version") == 1,
                "missing native card payment evidence",
            )
        run.check(
            not run.resources.unresolved_turn_energy or energy_neutral,
            "unresolved turn energy mismatch",
        )
        if "spawned_enemies" in run.state.get("replay_evidence", {}):
            run.check(
                run.spawned_cursor == len(run.state["replay_evidence"]["spawned_enemies"]),
                "unmatched native enemy spawn",
            )
        if "selections" in run.state.get("replay_evidence", {}):
            run.check(
                run.selection_cursor == len(run.state["replay_evidence"]["selections"]),
                "unmatched native selection",
            )
        if "round" in run.state and "replay_evidence" in run.state:
            run.check(
                run.generated_cursor == len(run.state["replay_evidence"]["generated_cards"]),
                "unmatched native card generation",
            )
            if "drawn_cards" in run.state["replay_evidence"]:
                run.check(
                    run.drawn_cursor == len(run.state["replay_evidence"]["drawn_cards"]),
                    "unmatched native card draw",
                )
            if "played_cards" in run.state["replay_evidence"]:
                run.check(
                    run.played_cursor == len(run.state["replay_evidence"]["played_cards"]),
                    "unmatched native card play",
                )
        space = ActionSpace.from_response(run.state)
        run.adapter.encode(run.state)
        if run.checkpoint_execution is not None:
            run.checkpoint_execution.resources.idle(run.state)
        return space

    def act(
        self,
        run,
        prefix,
        *,
        energy_neutral=False,
        action_origin=None,
        event_reward_continuation=False,
        source_sequence=None,
        source_event=None,
    ):
        action_sequence = run.seq if source_sequence is None else source_sequence
        energy_event = run.e if source_event is None else source_event
        early_submission = (
            {"early_submission_sequence": run.seq} if action_sequence != run.seq else {}
        )
        if run.event_choice is not None and run.event_choice.has_deferred_skip:
            # CardReward.OnSelect(null) unsubscribes relic callbacks immediately.
            # We can defer the whole native reward-set skip only if no other
            # input runs before the proved final navigation. Never replay a
            # later pickup while the skipped reward's listener is still active.
            run.check(
                prefix == ("leave_rewards",)
                and action_origin == "v6_event_reward_navigation"
                and event_reward_continuation,
                "unsupported event input after deferred reward skip",
            )
        resolved_event_reward = None
        if run.event_reward_scope() and prefix[0] == "take_reward" and run.e.get("t") == "resolve":
            resolved_event_reward = run.event_choice.rewards.bind_native_completion(
                prefix[1], run.e, run.seq, run.state, run.check
            )
            if resolved_event_reward is not None:
                event_reward_continuation = True
        if event_reward_continuation:
            run.check(run.event_reward_scope(), "unbound native event reward continuation")
        if run.event_choice is not None:
            # Only the event's native nested card selection can finish this
            # choice. Reward navigation, combat and unrelated inputs invalidate it.
            if not (
                event_reward_continuation
                or (
                    prefix[0] == "select_cards"
                    and run.state["decision"] == "card_select"
                    and run.current_room is not None
                    and run.current_room["s"] == run.event_choice.room_sequence
                    and all(run.e.get(k) == getattr(run.event_choice, k) for k in ("act", "floor"))
                )
            ):
                run.event_choice = None
        space = self.require_input_boundary(run, prefix, energy_neutral=energy_neutral)
        submitted_gold_action = run.resources.before_action(run, prefix)
        before = run.state["decision"]
        snapshot = run.state
        if run.turn_end_cards.timeline is not None and "round" not in snapshot:
            run.turn_end_cards.retire(run)
        if run.blocked_auto.timeline is not None and "round" not in snapshot:
            run.blocked_auto.retire(run)
        if prefix[0] == "end_turn":
            run.turn_end_cards.bind_input(run, action_sequence)
        blocked_proof = run.blocked_auto.freeze_input(run, prefix, action_sequence, energy_event)
        if not run.resources.unresolved_turn_energy:
            # The source has now reached the next actual input. Until this
            # boundary, even an anchored balance must validate later writes
            # belonging to the preceding translated action.
            run.resources.energy_translation_cursor = None
        run.state = run.client.submit(tuple(prefix), revision=space.revision)
        if run.reward_checkpoint_execution is not None:
            run.reward_checkpoint_execution.record_input(
                action_sequence, tuple(prefix), snapshot, run.state
            )
        if run.in_process_checkpoint_execution is not None and (
            run.in_process_checkpoint_epoch is None
            or isinstance(
                run.in_process_checkpoint_execution,
                in_process_checkpoint_adapter.ExternalCombatCheckpointExecution,
            )
        ):
            run.in_process_checkpoint_execution.record_input(
                action_sequence, tuple(prefix), snapshot, run.state
            )
        if run.checkpoint_execution is not None:
            matches = [i for i, row in enumerate(run.logs) if row.get("s") == action_sequence]
            run.check(len(matches) == 1, "checkpoint actual input source index ambiguous")
            run.checkpoint_execution.record_input(
                matches[0], action_sequence, prefix, snapshot, run.state
            )
            run.checkpoint_execution.resources.observe(run.state)
        run.turn_end_cards.observe(run)
        run.blocked_auto.bind_after_input(run, blocked_proof)
        run.observe_creatures()
        run.resources.after_action(run, submitted_gold_action, prefix)
        if run.recorder_version == 6 or run.turn_end_cards.available:
            run.consume_departures()
        if run.resources.unresolved_turn_energy:
            if "energy_history_version" in snapshot.get("replay_evidence", {}):
                proof = energy_adapter.validate_energy_translation(
                    snapshot,
                    run.state,
                    character=run.h["character"],
                    act=energy_event.get("act"),
                    floor=energy_event.get("floor"),
                )
                run.resources.deferred_energy_translations.append({"sequence": run.seq, **proof})
                if (
                    run.resources.energy_translation_cursor is None
                    and proof["end_cursor"] > proof["start_cursor"]
                ):
                    run.resources.energy_translation_cursor = proof["start_cursor"]
                run.checks[
                    "deferred_energy_translation_action"
                    if proof["delta"]
                    else "deferred_energy_neutral_action"
                ] += 1
            else:
                run.check(
                    run.state.get("energy") is not None
                    and run.state["energy"] == snapshot.get("energy"),
                    "unverified action changed energy",
                )
                run.checks["deferred_energy_neutral_action"] += 1
        self.last_action_prefix = tuple(prefix)
        self.last_action_combat = "round" in snapshot
        self.forced_pick_consumed = False
        self.transition_cards = {c["ref"]: c for c in snapshot["autospire"]["cards"]}
        if (
            "round" in snapshot
            and "round" in run.state
            and "drawn_cards" in run.state.get("replay_evidence", {})
        ):
            # Preserve known instances returned by native hooks (e.g. Make It So).
            # Actual draws have their own history entries and must still match log records.
            drawn_refs = {
                c["ref"] for c in run.state["replay_evidence"]["drawn_cards"][run.drawn_cursor :]
            }
            known = {ref: cid for cid, ref in run.cm.items()}
            for c in run.state["autospire"]["cards"]:
                before_card = self.transition_cards.get(c["ref"])
                if (
                    c["zone"] == "hand"
                    and before_card is not None
                    and before_card["zone"] in {"draw", "discard", "exhaust", "play"}
                    and c["ref"] in known
                    and c["ref"] not in drawn_refs
                    and known[c["ref"]] not in run.expected_hand
                ):
                    if (
                        prefix[0] == "end_turn"
                        and run.turn_end_cards.pending_input is not None
                        and not run.turn_end_cards.pending_input["closed"]
                    ):
                        # Keep an actual non-draw return outside the old flush
                        # partition until that receipt has independently matched.
                        run.turn_end_cards.pending_input.setdefault("non_draw_returns", []).append(
                            {"cid": known[c["ref"]], "ref": c["ref"]}
                        )
                    else:
                        run.expected_hand.append(known[c["ref"]])
                    run.checks["native_non_draw_return"] += 1
        self.created_refs = {c["ref"] for c in run.state["autospire"]["cards"]} - {
            c["ref"] for c in snapshot["autospire"]["cards"]
        }
        if before == "combat_play" or (before == "card_select" and "round" in snapshot):
            run.sample_transaction.record(
                {
                    "sequence": action_sequence,
                    "observation": {k: v for k, v in snapshot.items() if k != "replay_evidence"},
                    "action": list(prefix),
                    **({"action_origin": action_origin} if action_origin else {}),
                    **early_submission,
                },
                combat=True,
            )
        elif (
            run.include_noncombat
            and prefix[0] not in {"skip_reward", "leave_rewards", "leave_room"}
            and action_origin != "replay_navigation"
            and run.seq not in run.architect_dialogues
        ):
            # These labels reconstruct logged choices, not exact UI click order.
            # Keep them provisional until a later combat or terminal check validates the path.
            run.sample_transaction.record(
                {
                    "sequence": run.seq,
                    "observation": {k: v for k, v in snapshot.items() if k != "replay_evidence"},
                    "action": list(prefix),
                    "sample_scope": "noncombat",
                    "action_origin": action_origin or "reconstructed_log_choice",
                },
                combat=False,
            )
        self.history.append(
            {
                "sequence": action_sequence,
                "phase": before,
                "action": prefix[0],
                "next_phase": run.state["decision"],
                "hp": run.state["player"]["hp"],
                "energy": run.state.get("energy"),
                **({"action_origin": action_origin} if action_origin else {}),
                **early_submission,
            }
        )
        if resolved_event_reward is not None:
            potion_completed = run.event_choice.rewards.complete_native_reward(
                resolved_event_reward, run.e, run.seq, snapshot, run.state, run.check
            )
            if potion_completed:
                run.checks["v6_event_potion_space_completed"] += 1

    def submit_manual_play(self, run, event, event_index, *, source_sequence=None):
        previous = play_energy_payment(run.logs, event_index)
        paid = event.get("cost_paid")
        if previous is not None and type(paid) is int and paid > 0 and previous.get("d") == -paid:
            run.check(
                run.state["energy"] == previous["energy"] + paid,
                "pre-action energy mismatch",
            )
            if run.resources.unresolved_turn_energy and "energy_history_version" in run.state.get(
                "replay_evidence", {}
            ):
                energy_adapter.require_energy_idle(run.state)
            run.resources.energy_translation_cursor = None
            run.resources.unresolved_turn_energy = False
            run.checks["pre_action_energy"] += 1
        self.checkpoint(run)
        hand = run.cards("hand")
        run.check(
            collections.Counter(v["ref"] for v in hand)
            == collections.Counter(run.cm[c] for c in run.expected_hand),
            "pre-action hand mismatch",
        )
        card = next(v for v in hand if v["ref"] == run.cm[event["c"]])
        run.check(
            card["kind"] == "CARD." + event["id"] and card["upgrade"] == event["up"],
            "played card mismatch",
        )
        prefix = ["play_card", card["ref"]]
        if "target_cid" in event:
            prefix.append(run.em[event["target_cid"]])
        before_round = run.state.get("round")
        before_turn_evidence = (
            deepcopy(
                {
                    k: run.state["replay_evidence"].get(k)
                    for k in (
                        "turn_end_card_events",
                        "turn_end_card_combat_ref",
                        "turn_end_card_player_ref",
                        "creature_combat_ref",
                        "energy_player_ref",
                    )
                }
            )
            if run.turn_end_cards.available
            else None
        )
        before_turn_cards = (
            deepcopy({c["ref"]: c for c in hand}) if run.turn_end_cards.available else None
        )
        self.act(
            run,
            prefix,
            energy_neutral=paid == 0,
            source_sequence=source_sequence,
            source_event=event,
            action_origin="v6_effects_before_manual_play" if source_sequence is not None else None,
        )
        if before_round is not None and run.state.get("round", before_round) > before_round:
            # Cards such as Void Form end the turn inside their native
            # play operation. The recorder's end_turn is its effect.
            boundary = auto_play_turn_end(run.logs, event_index)
            run.check(boundary is not None, "native turn advance without recorded end turn")
            run.check(self.submitted_turn_end is None, "overlapping native turn end")
            if run.turn_end_cards.available:
                evidence = run.state["replay_evidence"]
                run.check(
                    run.state["round"] == before_round + 1
                    and run.turn_end_cards.pending_input is None
                    and evidence.get("turn_end_card_events")
                    == before_turn_evidence.get("turn_end_card_events")
                    and all(
                        evidence.get(k) == before_turn_evidence.get(k)
                        and isinstance(evidence.get(k), str)
                        and bool(evidence[k])
                        for k in ("turn_end_card_combat_ref", "turn_end_card_player_ref")
                    ),
                    "unproved card-induced turn-end operations",
                )
                run.check(
                    all(
                        ev.get("turn_end_card_combat_ref") == ev.get("creature_combat_ref")
                        and ev.get("turn_end_card_player_ref") == ev.get("energy_player_ref")
                        for ev in (before_turn_evidence, evidence)
                    ),
                    "card-induced turn-end owner mismatch",
                )
                matches = [
                    (i, row)
                    for i, row in enumerate(run.logs[event_index + 1 :], start=event_index + 1)
                    if row.get("s") == boundary
                ]
                run.check(len(matches) == 1, "ambiguous card-induced end turn completion")
                completion_index, completion = matches[0]
                run.check(
                    run.current_room is not None
                    and source_combat_round(completion, run.recorder_version) == before_round
                    and all(
                        type(row.get(k)) is int and row[k] == run.current_room.get(k)
                        for row in (event, completion)
                        for k in ("act", "floor")
                    ),
                    "card-induced end turn source mismatch",
                )
                if run.turn_end_cards.timeline is None:
                    # This may be the combat's first end-turn input. Its empty
                    # transfer journal still owns a real flush position, which
                    # the following ordinary end turn must not consume again.
                    run.turn_end_cards.timeline = turn_end_card_adapter.TurnEndCardTimeline(
                        combat_ref=evidence["turn_end_card_combat_ref"],
                        player_ref=evidence["energy_player_ref"],
                        player_kind="CHARACTER." + run.h["character"],
                        pcs_ref=evidence.get("energy_pcs_ref"),
                        act=run.current_room.get("act"),
                        floor=run.current_room.get("floor"),
                        act_floor=run.state["context"].get("floor"),
                    )
                    run.turn_end_cards.timeline.observe(evidence)
                # The actual card command advanced the round. It may reuse the
                # existing flush proof only if it added no implicit transfers.
                run.turn_end_cards.pending_input = {
                    "source_sequence": boundary,
                    "submitted_sequence": run.seq,
                    "completion_index": completion_index,
                    "completion_event": deepcopy(completion),
                    "room_sequence": run.current_room["s"],
                    "round": before_round,
                    "combat_ref": evidence["turn_end_card_combat_ref"],
                    "hand": list(run.expected_hand),
                    "cards": before_turn_cards,
                    "source_index": event_index,
                    "closed": False,
                }
            self.submitted_turn_end = boundary
            run.checks["native_card_turn_end"] += 1

    def command(self, run, name, args):
        if name == "select_map_node" and run.deck.plan is not None:
            entry = run.deck.plan.before_navigation(run.index, f"{args['col']},{args['row']}")
            if entry is not None:
                run.deck.consume_deck_identity(run, *entry)
        space = ActionSpace.from_response(run.state)
        self.act(
            run,
            space.tokens({"cmd": "action", "action": name, "args": args}, revision=space.revision),
            energy_neutral=name == "select_cards",
        )
        if name == "select_map_node":
            run.current_coord = f"{args['col']},{args['row']}"

    def leave_to_map(self, run):
        if run.state["decision"] == "reward_screen":
            self.act(run, ("leave_rewards",))
        if run.state["decision"] == "shop":
            self.command(run, "leave_room", {})
        if run.state["decision"] in ("event_choice", "rest_site"):
            space = ActionSpace.from_response(run.state)
            run.check(len(space.commands) == 1, "ambiguous proceed")
            self.act(run, next(iter(space.commands)), action_origin="replay_navigation")
        run.check(run.state["decision"] == "map_select", "expected map")

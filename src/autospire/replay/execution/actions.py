"""Actions rules within one replay execution attempt."""

import collections
from copy import deepcopy

import autospire.replay.evidence.energy as energy_adapter
from autospire.replay.evidence.source_turns import (
    play_energy_payment,
)

from .boundaries import require_checkpoint, require_input_boundary


class InputSubmission:
    def __init__(self):
        self.history = []
        self.pending_turn_checkpoint = False
        self.created_refs = set()
        self.last_action_prefix = None
        self.last_action_combat = False
        self.forced_pick_consumed = False
        self.transition_cards = {}
        self.pending_resume_checkpoint = False

    def checkpoint(self, run, *, resource_check=None):
        require_checkpoint(run, resource_check=resource_check)

    def require_input_boundary(self, run, action, *, energy_neutral=False):
        return require_input_boundary(run, action, energy_neutral=energy_neutral)

    def act(
        self,
        run,
        prefix,
        *,
        source_input,
        energy_neutral=False,
        action_origin=None,
        event_reward_continuation=False,
        reward_model=None,
        reward_completion_deferred=False,
    ):
        action_sequence = source_input.source_sequence
        energy_event = run.logs[source_input.source_index]
        submission_sequence = run.logs[run.index]["s"]
        early_submission = (
            {"early_submission_sequence": submission_sequence}
            if source_input.source_index != run.index else {}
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
                prefix[1], run.e, run.seq, run.state, run.check, model=reward_model,
                deferred=reward_completion_deferred,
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
            run.turn_end_cards.bind_input(run, action_sequence, source_input=source_input)
        blocked_proof = run.blocked_auto.freeze_input(run, prefix, action_sequence, energy_event,
                                                     source_input=source_input)
        if not run.resources.unresolved_turn_energy:
            # The source has now reached the next actual input. Until this
            # boundary, even an anchored balance must validate later writes
            # belonging to the preceding translated action.
            run.resources.energy_translation_cursor = None
        ordinal = run.input_order.mark_submitted(source_input, at_index=run.index)
        submission = {
            "execution_ordinal": ordinal,
            "submission_sequence": submission_sequence,
            "submission_index": run.index,
            "source_index": source_input.source_index,
        }
        run.state = run.client.submit(tuple(prefix), revision=space.revision)
        if run.reward_checkpoint_execution is not None:
            run.reward_checkpoint_execution.record_input(
                action_sequence, tuple(prefix), snapshot, run.state
            )
        if run.external_combat_execution is not None:
            run.external_combat_execution.record_input(
                action_sequence, tuple(prefix), snapshot, run.state
            )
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
        mechanical = source_input.mechanical
        if not mechanical and (before == "combat_play" or (before == "card_select" and "round" in snapshot)):
            run.sample_transaction.record(
                {
                    "sequence": action_sequence,
                    **submission,
                    "observation": {k: v for k, v in snapshot.items() if k != "replay_evidence"},
                    "action": list(prefix),
                    **({"action_origin": action_origin} if action_origin else {}),
                    **early_submission,
                },
                combat=True,
            )
        elif (
            run.include_noncombat
            and not mechanical
            and prefix[0] not in {"skip_reward", "leave_room"}
            and (prefix[0] != "leave_rewards" or source_input.parameters.get("outcome") == "skip")
            and action_origin != "replay_navigation"
            and run.seq not in run.architect_dialogues
        ):
            # These labels reconstruct logged choices, not exact UI click order.
            # Keep them provisional until a later combat or terminal check validates the path.
            run.sample_transaction.record(
                {
                    "sequence": action_sequence,
                    **submission,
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
                **submission,
                **({"mechanical": True} if mechanical else {}),
                "phase": before,
                "action": prefix[0],
                "next_phase": run.state["decision"],
                "hp": run.state["player"]["hp"],
                "energy": run.state.get("energy"),
                **({"action_origin": action_origin} if action_origin else {}),
                **early_submission,
            }
        )
        if resolved_event_reward is not None and not reward_completion_deferred:
            potion_completed = run.event_choice.rewards.complete_native_reward(
                resolved_event_reward, run.e, run.seq, snapshot, run.state, run.check
            )
            if potion_completed:
                run.checks["v6_event_potion_space_completed"] += 1

    def submit_manual_play(self, run, event, event_index, *, source_input):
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
            source_input=source_input,
            action_origin="v6_effects_before_manual_play"
            if source_input.submit_before_index < source_input.source_index else None,
        )
        if before_round is not None and run.state.get("round", before_round) > before_round:
            run.combat_inputs.satisfy_card_turn(
                run, source_input, event, event_index, before_round,
                before_turn_evidence, before_turn_cards,
            )

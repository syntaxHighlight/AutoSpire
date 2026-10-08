"""Restore rules within one replay execution attempt."""

import autospire.replay.recovery.in_process_checkpoint as in_process_checkpoint_adapter
from autospire.replay.recovery.recovery_session import discarded_combat_sample_receipt

from .boundaries import RecoveryBoundary, recovery_windows_idle
from .restart_planning import (
    ordered_deck_bindings,
)
from .segment_start import (
    CombatRestore,
    LegacyCombatContinuation,
    PreRoomRestore,
    RewardRestore,
)


class RestoreExecution:
    def restore_in_process(self):
        from .segment import _convert_segment

        if (
            self.in_process_checkpoint_execution is not None
            and self.in_process_checkpoint_epoch is None
            and self.in_process_checkpoint_execution.lifecycle.capture is not None
            and self.in_process_checkpoint_execution.lifecycle.noncombat_json is None
            and self.seq > self.in_process_checkpoint_execution.original_room["s"]
        ):
            owner = self.in_process_checkpoint_execution
            owner.enter(
                self.state,
                self.sample_transaction.noncombat,
                self.deck.bindings,
                ordered_deck_bindings(self.deck.snapshot, self.cards("deck"), self.deck.bindings),
                self.client,
                source_deck=self.deck.snapshot,
                source_deck_sequence=self.deck.snapshot_sequence,
            )
        if (
            self.in_process_checkpoint_execution is not None
            and self.in_process_checkpoint_epoch is None
            and self.seq == self.in_process_checkpoint_execution.boundary_sequence
        ):
            owner = self.in_process_checkpoint_execution
            windows_idle = recovery_windows_idle(self, RecoveryBoundary.IN_PROCESS)
            external_discard = isinstance(
                owner, in_process_checkpoint_adapter.ExternalCombatCheckpointExecution
            )
            discarded_count = len(self.sample_transaction.pending)
            if external_discard:
                # These windows represent unfinished inputs/selections.
                # Expected resource balances and unread history cursors
                # belong to the discarded attempt, not the next epoch.
                windows_idle = recovery_windows_idle(self, RecoveryBoundary.EXTERNAL_DISCARD)
                isolation = discarded_combat_sample_receipt(
                    owner,
                    committed=self.sample_transaction.committed,
                    pending=self.sample_transaction.pending,
                    noncombat=self.sample_transaction.noncombat,
                    room=self.current_room,
                    combat_finished=self.combat_finished,
                )
                owner.prove_source_teardown(
                    self.state, windows_idle=windows_idle, abandoned_attempt=isolation
                )
                # Retain the count/positions in the receipt, never labels
                # or history cursors from this discarded combat.
                self.sample_transaction.discard_attempt()
                self.checks["discarded_combat_sample_isolation"] += 1
            else:
                self.observe_creatures()
                tail = owner.prove_abandoned_power_tail(
                    self.state, self.creature_ledger, windows_idle=windows_idle
                )
                self.inputs.require_input_boundary(
                    self, ("in_process_checkpoint_restore",), abandoned_tail=tail
                )
                self.inputs.checkpoint(self, abandoned_tail=tail)
            if self.external_combat_checkpoint_context is not None:
                context = self.external_combat_checkpoint_context
                context.reserve(owner, owner.resume_sequence, self.client)
                context.completed_combats = (
                    self.sample_transaction.completed_combats + owner.handoff.completed_combats
                )
            epoch = owner.restore(
                self.client,
                self.state,
                noncombat=self.sample_transaction.noncombat,
                discarded_pending=discarded_count,
                windows_idle=windows_idle,
            )
            following, following_samples = _convert_segment(
                self.raw_logs,
                self.engine,
                unlock_profile=self.unlock_profile,
                include_noncombat=self.include_noncombat,
                start=PreRoomRestore(
                    owner, epoch, self.client,
                    noncombat=self.sample_transaction.noncombat,
                    continuation=(
                        self.external_combat_checkpoint_context or self.reward_checkpoint_chain
                    ),
                ),
            )
            if external_discard:
                self.check(
                    all(
                        sample["sequence"] <= owner.entry_input_sequence
                        or sample["sequence"] >= epoch.start_source_sequence
                        for sample in following_samples
                    ),
                    "discarded attempt leaked into restored training samples",
                )
            for sample in following_samples:
                if sample["sequence"] >= epoch.start_source_sequence:
                    sample.setdefault("replay_resume_sequence", epoch.resume_source_sequence)
            return self.merge_restored(following, following_samples)

    def restore_reward(self):
        from .segment import _convert_segment

        if (
            self.reward_checkpoint_execution is not None
            and self.reward_checkpoint_execution.epoch is None
            and self.reward_checkpoint_execution.source_index(self.seq)
            == self.reward_checkpoint_execution.plan.exit_index
        ):
            self.inputs.require_input_boundary(self, ("reward_checkpoint_restore",))
            self.inputs.checkpoint(self)
            self.check(
                not self.resources.unresolved_turn_energy and not self.combat_finished,
                "reward checkpoint original combat not fully committed",
            )
            windows_idle = recovery_windows_idle(self, RecoveryBoundary.REWARD)
            owned_cursors = {
                "selections": self.selection_cursor,
                "generated_cards": self.generated_cursor,
                "drawn_cards": self.drawn_cursor,
                "played_cards": self.played_cursor,
                "spawned_enemies": self.spawned_cursor,
                "card_departures": self.departure_cursor,
                "hand_flushes": self.flush_cursor,
            }
            if self.resources.gold_ledger is not None:
                owned_cursors["gold_changes"] = self.resources.gold_ledger.cursor
            preserved, _ = self.reward_checkpoint_execution.seal_branch(
                self.state,
                windows_idle=windows_idle,
                cursors=owned_cursors,
                pending_samples=self.sample_transaction.pending,
                noncombat=self.sample_transaction.noncombat,
            )
            if self.external_combat_checkpoint_context is not None:
                self.external_combat_checkpoint_context.reserve(
                    self.reward_checkpoint_execution,
                    self.reward_checkpoint_execution.plan.resume["s"],
                    self.client,
                )
            epoch = self.reward_checkpoint_execution.restore(self.client, self.state)
            following, following_samples = _convert_segment(
                self.raw_logs,
                self.engine,
                unlock_profile=self.unlock_profile,
                include_noncombat=self.include_noncombat,
                start=RewardRestore(
                    self.reward_checkpoint_execution, epoch, self.client,
                    noncombat=preserved,
                    continuation=(
                        self.external_combat_checkpoint_context
                        if self.external_combat_checkpoint_context is not None
                        else LegacyCombatContinuation(
                            self.in_process_checkpoint_execution, self.reward_checkpoint_chain
                        )
                        if self.in_process_checkpoint_execution is not None
                        else self.reward_checkpoint_chain
                    ),
                ),
            )
            for sample in following_samples:
                if sample["sequence"] >= epoch.start_source_sequence:
                    sample.setdefault("replay_resume_sequence", epoch.resume_source_sequence)
            return self.merge_restored(following, following_samples, verify_prefix=True)

    def restore_combat(self):
        from .segment import _convert_segment

        if self.checkpoint_execution is not None:
            lineage = self.checkpoint_execution.lineage_at_entry(self.index)
            if lineage is not None:
                self.inputs.require_input_boundary(self, ("entry_proof",))
                self.inputs.checkpoint(self)
                self.check(self.hand_matches(), "checkpoint original opening hand mismatch")
                cursors = self.effect_potion.live_cursors(self, local=False)
                cursors.update(self.checkpoint_execution.resources.cursors)
                proof = self.checkpoint_execution.prove_entry(
                    lineage,
                    self.index,
                    self.state,
                    cursors,
                    resources={
                        "hp": self.resources.expected_hp,
                        "gold": self.resources.expected_gold,
                    },
                    noncombat=self.sample_transaction.noncombat,
                )
                if self.checkpoint_execution.should_restore(lineage):
                    epoch, _ = self.checkpoint_execution.restore(proof, self.client, self.state)
                    following, following_samples = _convert_segment(
                        self.raw_logs,
                        self.engine,
                        unlock_profile=self.unlock_profile,
                        include_noncombat=self.include_noncombat,
                        start=CombatRestore(
                            self.checkpoint_execution, epoch, self.client,
                            noncombat=self.sample_transaction.noncombat,
                        ),
                    )
                    return self.merge_restored(following, following_samples)
            resumed = next(
                (
                    seed
                    for seed in self.checkpoint_execution.epochs
                    if seed.lineage.resumed_first_input_index == self.index
                ),
                None,
            )
            if resumed is not None:
                self.check(
                    resumed.lineage.resumed_combat_start_index
                    in self.checkpoint_execution.openings,
                    "checkpoint resumed opening RNG missing",
                )
                self.inputs.require_input_boundary(self, ("resumed_entry_proof",))
                self.inputs.checkpoint(self)
                self.check(self.hand_matches(), "checkpoint resumed opening hand mismatch")
            if (
                self.index == self.checkpoint_execution.target.exit_index
                and not self.checkpoint_execution.recover
            ):
                self.turn_end_cards.require_idle(self)
                self.resources.gold_boundary(self)
                windows_idle = recovery_windows_idle(self, RecoveryBoundary.COMBAT_TAIL)
                cursors = self.effect_potion.live_cursors(self, local=False)
                cursors.update(self.checkpoint_execution.resources.cursors)
                tail = self.checkpoint_execution.finish_tail(
                    self.index,
                    self.state,
                    cursors,
                    source_hp=self.resources.expected_hp,
                    pending_samples=self.sample_transaction.pending,
                    windows_idle=windows_idle,
                    source_deck=self.deck.snapshot,
                )
                return {
                    "success": False,
                    "error": "validated interrupted checkpoint tail",
                    "last_sequence": self.seq,
                    "actions": self.inputs.history,
                    "samples": len(self.sample_transaction.committed),
                    "completed_combats": self.sample_transaction.completed_combats,
                    "checks": dict(self.checks),
                    "noncombat_samples": self.sample_transaction.accepted_noncombat,
                    "discarded_noncombat": len(self.sample_transaction.noncombat),
                    "discarded_pending": len(self.sample_transaction.pending),
                    "checkpoint_tail": {"exit_index": tail.exit_index, "residual": tail.residual},
                }, self.sample_transaction.committed

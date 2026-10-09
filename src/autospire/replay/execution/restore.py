"""Restore rules within one replay execution attempt."""

from autospire.replay.recovery.recovery_session import discarded_combat_sample_receipt

from .boundaries import RecoveryBoundary, recovery_windows_idle, require_reward_restore
from .restart_planning import (
    ordered_deck_bindings,
)
from .segment_start import (
    PreRoomRestore,
    RewardRestore,
)


class RestoreExecution:
    def restore_external_combat(self):
        from .segment import _convert_segment

        if (
            self.external_combat_execution is not None
            and self.external_combat_epoch is None
            and self.external_combat_execution.lifecycle.capture is not None
            and self.external_combat_execution.lifecycle.noncombat_json is None
            and self.seq > self.external_combat_execution.original_room["s"]
        ):
            owner = self.external_combat_execution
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
            self.external_combat_execution is not None
            and self.external_combat_epoch is None
            and self.seq == self.external_combat_execution.boundary_sequence
        ):
            owner = self.external_combat_execution
            # The unfinished combat's evidence is discarded as a whole;
            # input completion still belongs to the ordinary source consumer.
            windows_idle = recovery_windows_idle(self, RecoveryBoundary.EXTERNAL_DISCARD)
            discarded_count = len(self.sample_transaction.pending)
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
            self.sample_transaction.discard_attempt()
            self.checks["discarded_combat_sample_isolation"] += 1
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
                    owner,
                    epoch,
                    self.client,
                    noncombat=self.sample_transaction.noncombat,
                    continuation=self.external_combat_checkpoint_context,
                ),
            )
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
            require_reward_restore(self)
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
                    self.reward_checkpoint_execution,
                    epoch,
                    self.client,
                    noncombat=preserved,
                    continuation=self.external_combat_checkpoint_context,
                ),
            )
            for sample in following_samples:
                if sample["sequence"] >= epoch.start_source_sequence:
                    sample.setdefault("replay_resume_sequence", epoch.resume_source_sequence)
            return self.merge_restored(following, following_samples, verify_prefix=True)

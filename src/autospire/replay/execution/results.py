"""Results rules within one replay execution attempt."""

from collections import Counter
from copy import deepcopy

from autospire.replay.recovery.reward_checkpoint_chain import retain_committed_prefix

from .boundaries import require_noncombat_commit
from .samples import execution_order


class ResultsExecution:
    def commit_noncombat(self, count, scope):
        require_noncombat_commit(self)
        self.sample_transaction.commit_noncombat(count, scope=scope, sequence=self.seq)

    def finish(self):
        if (
            self.result.get("success")
            and self.terminal_death_combat_proved
            and self.sample_transaction.pending
        ):
            # The recorder can omit combat_end on ordinary deaths. Commit
            # only after full terminal and history validation.
            self.result["terminal_combat_commit"] = {
                "source_end_sequence": self.result["last_sequence"],
                "first_sample_sequence": self.sample_transaction.pending[0]["sequence"],
                "last_sample_sequence": self.sample_transaction.pending[-1]["sequence"],
                "samples": len(self.sample_transaction.pending),
                "origin": "validated_terminal_death_without_combat_end",
            }
            self.sample_transaction.commit_combat()
            self.checks["terminal_death_combat_committed"] += 1
        if self.include_noncombat:
            if self.result.get("success"):
                self.commit_noncombat(len(self.sample_transaction.noncombat), "full_run")
            elif self.result.get("recording_end"):
                self.commit_noncombat(len(self.sample_transaction.noncombat), "recording_end")
            self.result["noncombat_samples"] = self.sample_transaction.accepted_noncombat
            self.result["discarded_noncombat"] = len(self.sample_transaction.noncombat)
        self.result.update(
            {
                "actions": self.inputs.history,
                "samples": len(self.sample_transaction.committed),
                "completed_combats": self.sample_transaction.completed_combats,
                "checks": dict(self.checks),
                "discarded_pending": len(self.sample_transaction.pending)
                + self.sample_transaction.discarded_attempt,
                **self.evidence_summary(),
            }
        )
        return self.result, self.sample_transaction.publish(chronological=self.include_noncombat)

    def evidence_summary(self):
        return {
            "normalized_dialogue_sequences": self.normalized_dialogue_sequences,
            "normalized_navigation": self.normalized_navigation,
            "recovered_event_potion_spaces": self.recovered_event_potion_spaces,
            "recovered_potion_selections": self.potions.recovered_selections,
            "recovered_potion_uses": self.potions.recovered_uses,
            "recovered_power_potions": self.potions.recovered_powers,
            "recovered_preplays": self.preplay.recovered,
            "recovered_effect_potions": self.effect_potion.recovered,
            "recovered_passive_turn_ends": self.passive_turn.recovered,
            "validated_event_stages": self.validated_event_stages,
            "normalized_rest": self.normalized_rest,
            "validated_selection_declines": self.validated_selection_declines,
            "deferred_energy_translations": self.resources.deferred_energy_translations,
            "validated_deck_bindings": self.deck.validated_bindings,
            "normalized_relic_rewards": [],
            "normalized_shop_relic_purchases": self.resources.normalized_shop_relic_purchases,
            "normalized_shop_payments": self.resources.normalized_shop_payments,
            "gold_history_enabled": self.resources.gold_ledger is not None,
            "gold_evidence": self.resources.gold_ledger.records
            if self.resources.gold_ledger is not None
            else [],
            "creature_history_enabled": bool(self.creature_ledgers),
            "creature_evidence": [
                {
                    "combat_ref": ledger.combat_ref,
                    "player_ref": ledger.player_ref,
                    "act": ledger.act,
                    "floor": ledger.floor,
                    "cursor": ledger.cursor,
                    "native_count": len(ledger.rows),
                    "proofs": ledger.proofs,
                    "deferred_sequences": ledger.deferred_sequences,
                    "reordered_sequences": ledger.reordered_sequences,
                    "deferred_native_cursors": sorted(ledger.deferred_native_cursors),
                    "pending_source_sequences": [row.get("s") for row in ledger.pending_sources],
                    "bindings": ledger.bindings,
                    "hp": ledger.hp,
                }
                for ledger in self.creature_ledgers
            ],
            "input_order": self.input_order.audit(),
            "inferred_room_depths": self.inferred_room_depths,
            "validated_departures": self.validated_departures,
            "recovered_flushes": self.recovered_flushes,
            "recovered_turn_end_card_transfers": self.turn_end_cards.transfers,
            "recovered_terminal_turn_end_cards": [],
            "recovered_blocked_auto": self.blocked_auto.transfers,
            "blocked_auto_cursor": self.blocked_auto.timeline.cursor
            if self.blocked_auto.timeline is not None
            else 0,
            "turn_end_card_cursor": self.turn_end_cards.timeline.cursor
            if self.turn_end_cards.timeline is not None
            else 0,
            "pending_turn_end_card_source": None
            if self.turn_end_cards.pending_input is None
            else {
                k: deepcopy(self.turn_end_cards.pending_input[k])
                for k in (
                    "source_sequence",
                    "submitted_sequence",
                    "room_sequence",
                    "round",
                    "combat_ref",
                    "closed",
                )
            },
            "unvalidated_departures": len(self.pending_departures),
            "normalized_hp": self.resources.normalized_hp,
            "paired_hp_hits": self.resources.paired_hp_hits,
            "paired_hp_losses": self.resources.paired_hp_losses,
            **(
                {
                    "deck_identity_transitions": self.deck.transitions,
                    "deck_retired_cids": sorted(self.deck.retired),
                    "deck_identity_archives": self.deck.archives,
                }
                if self.deck.plan is not None
                else {}
            ),
        }

    def merge_restored(self, following, following_samples, *, verify_prefix=False):
        """Retain only committed labels and combine audits in chronological order."""
        if verify_prefix:
            merged = retain_committed_prefix(
                following,
                following_samples,
                actions=self.inputs.history,
                samples=self.sample_transaction.committed,
                completed_combats=self.sample_transaction.completed_combats,
            )
        else:
            following["actions"] = self.inputs.history + following.get("actions", [])
            following["completed_combats"] += self.sample_transaction.completed_combats
            merged = self.sample_transaction.committed + following_samples
            following["samples"] = len(merged)
        if self.include_noncombat:
            merged.sort(key=execution_order)
            following["noncombat_samples"] += self.sample_transaction.accepted_noncombat
        following["checks"] = dict(self.checks + Counter(following.get("checks", {})))
        for key, value in self.evidence_summary().items():
            if isinstance(value, list):
                following[key] = value + following.get(key, [])
        following["gold_history_enabled"] |= self.resources.gold_ledger is not None
        following["creature_history_enabled"] |= bool(self.creature_ledgers)
        return following, merged

"""Own original reward inputs and their native mutation evidence until sealing.

Source grammar, saved/ready checkpoint validation and observed branch execution
are separate proofs. This owner binds actual inputs to inventory/FIFO receipts;
it cannot call the client, restore a checkpoint or set simulator resources.
"""

import hashlib
import json
from typing import Any, cast

from autospire.replay.recovery.reward_branch_source import RewardBranchSource, frozen, require
from autospire.replay.recovery.reward_checkpoint import SavedRewardCheckpointValidation

# These arrays have no run-wide source consumer for this reward grammar. They
# must remain unchanged; an owned consumer checks its own source FIFO separately.
UNCHANGED_BRANCH = (
    "creature_events",
    "played_cards",
    "drawn_cards",
    "generated_cards",
    "selections",
    "card_departures",
    "hand_flushes",
    "spawned_enemies",
    "player_hp_changes",
    "player_damage_received",
    "player_heals",
    "player_max_hp_changes",
    "energy_changes",
    "turn_end_card_events",
    "blocked_auto_events",
    "potion_uses",
)


RESOURCE_HISTORIES = {
    "player_heal_history_version": "player_heals",
    "player_max_hp_history_version": "player_max_hp_changes",
}


def require_resource_evidence(state: dict[str, Any]) -> None:
    evidence = state.get("replay_evidence", {})
    for capability, journal in RESOURCE_HISTORIES.items():
        require(
            type(evidence.get(capability)) is int
            and evidence[capability] == 1
            and type(evidence.get(journal)) is list,
            "missing native reward resource evidence " + journal,
        )


class OriginalRewardBranch:
    def __init__(
        self,
        source: RewardBranchSource,
        saved: SavedRewardCheckpointValidation,
        *,
        retirement_proven: bool,
    ) -> None:
        require_resource_evidence(saved.original_state)
        self.source = source
        self.plan = source.plan
        self.saved = saved
        self.retirement_proven = retirement_proven
        self._inputs: list[dict[str, Any]] = []
        self._pending_card: dict[str, Any] | None = None
        self._expected_cards = frozen(saved.original_state["autospire"]["cards"])
        self._expected_potions = frozen(saved.original_state["autospire"]["potions"])
        self._gold_receipts: list[dict[str, Any]] = []
        self._gold_branch_history = (
            frozen(saved.original_state["replay_evidence"]["gold_changes"])
            if source.replay_version == 7
            else None
        )
        self._seal_json: str | None = None

    @property
    def is_sealed(self) -> bool:
        return self._seal_json is not None

    def matches_seal(self, state: dict[str, Any]) -> bool:
        return self._seal_json is not None and self._seal_json == frozen(state)

    @property
    def sealed_state_sha256(self) -> str | None:
        return hashlib.sha256(self._seal_json.encode()).hexdigest() if self._seal_json else None

    def _prove_v7_gold(
        self,
        index: int,
        reward: dict[str, Any],
        before: dict[str, Any],
        after: dict[str, Any],
        record: dict[str, Any],
    ) -> None:
        """Own only this branch's actual gold append, leaving earlier FIFO intact."""
        assert self.saved is not None
        completion, anchor = self.plan.row(index), self.plan.row(index - 1)
        amount = reward.get("amount")
        require(
            completion["t"] == "resolve"
            and completion.get("reward_kind") == "GoldReward"
            and anchor["t"] == "gold"
            and anchor.get("gold") == after["player"]["gold"]
            and completion.get("decision_id") == self.plan.old_offer.get("decision_id")
            and type(amount) is int
            and amount > 0
            and before["player"]["gold"] + amount == after["player"]["gold"],
            "original v7 gold source lacks adjacent balance/completion",
        )
        old, new = (
            before["replay_evidence"]["gold_changes"],
            after["replay_evidence"]["gold_changes"],
        )
        require(
            before["replay_evidence"].get("gold_history_version") == 1
            and after["replay_evidence"].get("gold_history_version") == 1
            and frozen(old) == self._gold_branch_history
            and len(new) == len(old) + 1
            and frozen(new[:-1]) == frozen(old),
            "original v7 gold lacks one append-only native write",
        )
        actual = new[-1]
        cap = self.saved.capture
        require(
            all(
                type(actual.get(k)) is int and actual[k] == v
                for k, v in {
                    "cursor": len(old),
                    "before": before["player"]["gold"],
                    "after": after["player"]["gold"],
                    "delta": amount,
                    "requested": amount,
                    "act": cap.act,
                    "floor": cap.floor,
                    "act_floor": cap.act_floor,
                    "round": self.plan.completed_combat_end.get("rounds"),
                }.items()
            )
            and actual.get("operation") == "gain_gold"
            and actual.get("player_ref") == cap.player_creature_ref
            and actual.get("player_kind") == cap.player_kind
            and actual.get("room_kind") == cap.encounter
            and actual.get("room_type") == cap.metadata["point_type"]
            and actual.get("was_stolen_back") is False
            and all(
                actual.get(k) is None
                for k in (
                    "actor_ref",
                    "actor_kind",
                    "actor_slot",
                    "cause_ref",
                    "cause_kind",
                    "loss_type",
                )
            ),
            "original v7 gold native actor/write/stage mismatch",
        )
        previous = [
            r
            for r in before["replay_evidence"]["gold_reward_offers"]
            if r.get("ref") == reward["ref"]
        ]
        selected = [
            r
            for r in after["replay_evidence"]["gold_reward_offers"]
            if r.get("ref") == reward["ref"]
        ]
        require(
            len(previous) == 1
            and not selected
            and previous[0].get("selected") is False
            and previous[0].get("exact_gold_reward") is True
            and previous[0].get("local_player") is True
            and previous[0].get("player_ref") == cap.player_creature_ref
            and previous[0].get("amount") == amount
            and previous[0].get("was_stolen_back") is False,
            "original v7 gold lacks actual selected offer receipt",
        )
        self._gold_receipts.append(
            {
                "input": record,
                "source_balance_sequence": anchor["s"],
                "completion_sequence": completion["s"],
                "native_write": actual,
                "run_ref": cap.run_ref,
                "reward_ref": reward["ref"],
            }
        )
        self._gold_branch_history = frozen(new)

    def record_input(
        self,
        index: int,
        tokens: tuple[str, ...],
        before: dict[str, Any],
        after: dict[str, Any],
        record: dict[str, Any],
    ) -> None:
        require(not self.is_sealed, "original branch is already sealed")
        require(
            self.plan.old_offer_index <= index < self.plan.exit_index,
            "original reward input crossed source boundary",
        )
        row = self.plan.row(index)
        self._require_unchanged_obligations(tokens, before, after)
        if tokens[0] == "select_card_reward":
            self._complete_card_selection(row, tokens, before, after, record)
            return
        require(self._pending_card is None, "original card reward input still pending")
        require(
            tokens[0] == "take_reward" and len(tokens) == 2, "unsupported original reward command"
        )
        selected = [r for r in before["autospire"].get("rewards", []) if r["ref"] == tokens[1]]
        require(len(selected) == 1, "original reward instance is not offered")
        reward = selected[0]
        require(
            reward.get("kind") in {"gold", "relic", "potion", "card"},
            "unsupported original reward kind",
        )
        completion = (
            row
            if row["t"] == "resolve"
            else next(
                (
                    self.plan.row(i)
                    for i in range(index + 1, self.plan.exit_index)
                    if self.plan.row(i)["t"] == "resolve"
                ),
                {},
            )
        )
        require(
            completion.get("reward_kind")
            == {
                "gold": "GoldReward",
                "relic": "RelicReward",
                "potion": "PotionReward",
                "card": "CardReward",
            }[reward["kind"]],
            "original reward completion kind mismatch",
        )
        if reward["kind"] == "gold":
            require(
                type(completion.get("gold")) is int and completion["gold"] == reward.get("amount"),
                "original reward amount mismatch",
            )
            if self.source.replay_version == 7:
                self._prove_v7_gold(index, reward, before, after, record)
        elif reward["kind"] == "relic":
            require(
                row["t"] == "relic" and reward.get("model_id") == "RELIC." + row["id"],
                "original relic acquisition mismatch",
            )
        elif reward["kind"] == "potion":
            self._prove_potion_acquisition(index, row, reward, completion, before, after)
        else:
            self._begin_card_selection(row, reward, completion, before, after, record)
            return
        self._complete_reward(reward, completion, before, after, record)

    def _require_unchanged_obligations(
        self, tokens: tuple[str, ...], before: dict[str, Any], after: dict[str, Any]
    ) -> None:
        require_resource_evidence(before)
        require_resource_evidence(after)
        selected_kinds = (
            [
                r["kind"]
                for r in before["autospire"].get("rewards", [])
                if len(tokens) == 2 and r["ref"] == tokens[1]
            ]
            if tokens[0] == "take_reward"
            else []
        )
        is_gold = tokens[0] == "take_reward" and selected_kinds == ["gold"]
        if self.source.replay_version == 7:
            require(
                frozen(before["replay_evidence"]["gold_changes"]) == self._gold_branch_history,
                "original v7 branch changed owned gold prefix",
            )
            if not is_gold:
                require(
                    frozen(after["replay_evidence"]["gold_changes"]) == self._gold_branch_history,
                    "original v7 non-gold input changed native gold history",
                )
        if tokens[0] == "select_card_reward" or selected_kinds in (["card"], ["potion"]):
            require(
                all(
                    frozen(before["autospire"].get(k)) == frozen(after["autospire"].get(k))
                    for k in ("relics", "effects", "pets")
                ),
                "original card/potion input changed unrelated owned effects",
            )
        if self.source.requires_retirement:
            require(
                self.retirement_proven
                and all(
                    s["autospire"].get("pets") == [] and s["autospire"].get("effects") == []
                    for s in (before, after)
                ),
                "original exit cleanup pet projection reappeared",
            )
        require(
            frozen(before["autospire"]["cards"]) == self._expected_cards
            and frozen(before["autospire"]["potions"]) == self._expected_potions,
            "original reward inventory changed between actual inputs",
        )
        for key in UNCHANGED_BRANCH:
            require(
                frozen(before["replay_evidence"][key]) == frozen(after["replay_evidence"][key]),
                "original reward changed unsupported journal " + key,
            )
        require(
            all(before["player"][k] == after["player"][k] for k in ("hp", "max_hp")),
            "original reward changed unsupported player resources",
        )

    def _complete_card_selection(
        self,
        row: dict[str, Any],
        tokens: tuple[str, ...],
        before: dict[str, Any],
        after: dict[str, Any],
        record: dict[str, Any],
    ) -> None:
        pending = self._pending_card
        require(
            pending is not None
            and len(tokens) == 2
            and row["t"] == "acquire"
            and pending["source_sequence"] == row["s"]
            and pending["after_json"] == frozen(before),
            "original card selection lacks actual reward input",
        )
        assert pending is not None
        choices = [
            c
            for c in before["autospire"]["cards"]
            if c["ref"] == tokens[1] and c["zone"] == "offer"
        ]
        options = [o for o in self.plan.old_offer["options"] if o.get("instance_id") == row["c"]]
        candidates = [
            c for c in before["autospire"]["prompt"]["candidates"] if c["ref"] == tokens[1]
        ]
        require(
            len(choices) == len(options) == len(candidates) == 1
            and candidates[0]["index"] == row["option_index"]
            and choices[0]["kind"] == "CARD." + row["id"]
            and choices[0]["upgrade"] == options[0].get("up", 0)
            and choices[0].get("enchantment") is None
            and choices[0].get("affliction") is None,
            "original card selection metadata mismatch",
        )
        deck = [c for c in before["autospire"]["cards"] if c["zone"] == "deck"]
        selected_card = {**choices[0], "zone": "deck", "index": None}
        require(
            frozen(after["autospire"]["cards"]) == frozen(deck + [selected_card])
            and after.get("decision") == "reward_screen"
            and not any(
                r["ref"] == pending["native_ref"] for r in after["autospire"].get("rewards", [])
            ),
            "original card selection lacks exact native deck append",
        )
        require(
            frozen(after["autospire"]["potions"]) == self._expected_potions
            and before["player"]["gold"] == after["player"]["gold"],
            "original card selection changed other resources",
        )
        self._inputs.append(
            {k: v for k, v in pending.items() if k != "after_json"}
            | {
                "selection_input": record,
                "native_card_ref": tokens[1],
                "model_id": choices[0]["kind"],
                "source_card_id": row["c"],
            }
        )
        self._pending_card = None
        self._expected_cards = frozen(after["autospire"]["cards"])
        return

    def _prove_potion_acquisition(
        self,
        index: int,
        row: dict[str, Any],
        reward: dict[str, Any],
        completion: dict[str, Any],
        before: dict[str, Any],
        after: dict[str, Any],
    ) -> None:
        previous = self.plan.row(index - 1)
        require(
            row["t"] == "resolve"
            and previous["t"] == "potion_got"
            and previous.get("id") == completion.get("id")
            and reward.get("model_id") == "POTION." + completion["id"],
            "original potion acquisition mismatch",
        )
        old_potions, new_potions = before["autospire"]["potions"], after["autospire"]["potions"]
        old_refs = {p["ref"] for p in old_potions}
        added = [p for p in new_potions if p["ref"] not in old_refs]
        capacity = self.saved.saved_player["max_potion_slot_count"] if self.saved else 0
        free = [i for i in range(capacity) if i not in {p["index"] for p in old_potions}]
        require(
            len(added) == 1
            and bool(free)
            and added[0]["index"] == free[0]
            and added[0]["kind"] == reward["model_id"]
            and frozen(new_potions)
            == frozen(sorted(old_potions + added, key=lambda p: p["index"])),
            "original potion input lacks exact native inventory append",
        )

    def _begin_card_selection(
        self,
        row: dict[str, Any],
        reward: dict[str, Any],
        completion: dict[str, Any],
        before: dict[str, Any],
        after: dict[str, Any],
        record: dict[str, Any],
    ) -> None:
        require(
            row["t"] == "acquire"
            and after.get("decision") == "card_reward"
            and frozen([c for c in after["autospire"]["cards"] if c["zone"] == "deck"])
            == frozen(before["autospire"]["cards"]),
            "original card reward input lacks unchanged native deck",
        )
        offers = [
            r for r in before["replay_evidence"]["reward_offers"] if r["ref"] == reward["ref"]
        ]
        require(
            len(offers) == 1
            and [(c["kind"], c["upgrade"]) for c in offers[0]["cards"]]
            == [("CARD." + o["option_id"], o.get("up", 0)) for o in self.plan.old_offer["options"]],
            "original card input offer mismatch",
        )
        require(
            frozen(after["autospire"]["potions"]) == self._expected_potions
            and before["player"]["gold"] == after["player"]["gold"],
            "original card reward input changed other resources",
        )
        self._pending_card = {
            **record,
            "native_ref": reward["ref"],
            "kind": "card",
            "completion_sequence": completion["s"],
            "after_json": frozen(after),
        }
        self._expected_cards = frozen(after["autospire"]["cards"])
        return

    def _complete_reward(
        self,
        reward: dict[str, Any],
        completion: dict[str, Any],
        before: dict[str, Any],
        after: dict[str, Any],
        record: dict[str, Any],
    ) -> None:
        require(
            not any(
                value["native_ref"] == reward["ref"]
                or value["completion_sequence"] == completion["s"]
                for value in self._inputs
            ),
            "original reward instance or completion reused",
        )
        require(
            not any(r["ref"] == reward["ref"] for r in after["autospire"].get("rewards", [])),
            "original reward input did not finish",
        )
        require(
            frozen(after["autospire"]["cards"]) == self._expected_cards,
            "original reward changed unsupported card inventory",
        )
        if reward["kind"] != "potion":
            require(
                frozen(after["autospire"]["potions"]) == self._expected_potions,
                "original reward changed unsupported potion inventory",
            )
        if reward["kind"] == "potion":
            require(
                before["player"]["gold"] == after["player"]["gold"],
                "original reward changed unsupported gold",
            )
        self._inputs.append(
            {
                **record,
                "native_ref": reward["ref"],
                "kind": reward["kind"],
                "model_id": reward.get("model_id"),
                "amount": reward.get("amount"),
                "completion_sequence": completion["s"],
            }
        )
        self._expected_potions = frozen(after["autospire"]["potions"])

    def seal(self, state: dict[str, Any], *, cursors: dict[str, int]) -> None:
        require(not self.is_sealed, "repeated original branch seal")
        require_resource_evidence(state)
        require(self._pending_card is None, "original card reward selection still pending")
        assert self.saved is not None
        initial = self.saved.original_state
        ev = state["replay_evidence"]
        gold_inputs = [value for value in self._inputs if value["kind"] == "gold"]
        receipt_owned = (
            self.source.replay_version == 7
            and len(self._gold_receipts) == len(gold_inputs)
            and [r["completion_sequence"] for r in self._gold_receipts]
            == [r["completion_sequence"] for r in gold_inputs]
            and frozen(ev["gold_changes"]) == self._gold_branch_history
        )
        require(
            not gold_inputs or "gold_changes" in cursors or receipt_owned,
            "original gold reward lacks its owned source FIFO",
        )
        if self.source.replay_version == 7:
            require(receipt_owned, "original v7 branch has unowned gold suffix")
        for key in UNCHANGED_BRANCH:
            require(
                key in ev
                and key in initial["replay_evidence"]
                and frozen(ev[key]) == frozen(initial["replay_evidence"][key]),
                "original reward changed unsupported journal " + key,
            )
        for key, cursor in cursors.items():
            require(
                key in ev
                and type(ev[key]) is list
                and type(cursor) is int
                and cursor == len(ev[key]),
                "original branch has unconsumed owned history " + key,
            )
        for key in ("hp", "max_hp"):
            require(
                state["player"][key] == initial["player"][key],
                "original reward changed unsupported " + key,
            )
        for key, expected in (("cards", self._expected_cards), ("potions", self._expected_potions)):
            require(
                frozen(state["autospire"][key]) == expected,
                "original reward changed unsupported inventory " + key,
            )
        if self.source.requires_retirement:
            require(
                self.retirement_proven
                and state["autospire"].get("pets") == []
                and state["autospire"].get("effects") == [],
                "original exit cleanup lacks preserved retirement",
            )
        completions = self.source.completion_sequences
        require(
            sorted(completions) == sorted(value["completion_sequence"] for value in self._inputs),
            "original reward completion lacks an actual input",
        )
        initial_refs = {reward["ref"] for reward in initial["autospire"]["rewards"]}
        used_refs = {value["native_ref"] for value in self._inputs}
        require(
            {reward["ref"] for reward in state["autospire"].get("rewards", [])}
            == initial_refs - used_refs,
            "original reward inventory changed without source input",
        )
        expected_relics = self.source.relic_kinds
        actual_relics = [
            value["model_id"].split(".", 1)[1] for value in self._inputs if value["kind"] == "relic"
        ]
        require(
            sorted(expected_relics) == sorted(actual_relics),
            "original relic source was not actually consumed",
        )
        before_relics = [r["kind"] for r in initial["autospire"]["relics"]]
        require(
            sorted(r["kind"] for r in state["autospire"]["relics"])
            == sorted(before_relics + ["RELIC." + kind for kind in actual_relics]),
            "original relic effects lack source proof",
        )
        require(
            not self.source.gold_balances
            or state["player"]["gold"] == self.source.gold_balances[-1],
            "original source gold mismatch",
        )
        self._seal_json = frozen(state)

    def audit(self) -> dict[str, Any]:
        value = {
            "original_reward_inputs": self._inputs,
            "original_gold_write_receipts": self._gold_receipts,
            "sealed_original_state_sha256": self.sealed_state_sha256,
        }
        return cast(dict[str, Any], json.loads(frozen(value)))

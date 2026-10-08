"""Native potion-space transition proof for one event reward reservation."""

import collections
from dataclasses import dataclass


def event_potion_inventory(response, check):
    inventory = response["autospire"]["potions"]
    check(
        len({p["ref"] for p in inventory}) == len(inventory)
        and all(type(p.get("index")) is int and p["index"] >= 0 for p in inventory)
        and len({p["index"] for p in inventory}) == len(inventory),
        "invalid event potion inventory",
    )
    # Native Player.Potions compresses slot indices after discarding. The
    # permanent potion reference and every other exported field must stay.
    return {p["ref"]: {k: v for k, v in p.items() if k != "index"} for p in inventory}


@dataclass
class EventPotionSpace:
    before: dict
    proof: dict

    @classmethod
    def prepare(
        cls, stage, potion, *, state, event, sequence, logs, index, expected_potions, check
    ):
        check(index + 2 < len(logs), "missing event potion space completion")
        got, completion = logs[index + 1 : index + 3]
        check(
            got.get("t") == "potion_got"
            and completion.get("t") == "resolve"
            and completion.get("reward_kind") == "PotionReward"
            and got.get("id") == completion.get("id")
            and completion.get("decision_id") == stage.decision_id
            and all(
                event.get(k) == getattr(stage, k)
                for event in (got, completion)
                for k in ("act", "floor")
            ),
            "unbound event potion space completion",
        )
        matches = [
            r
            for r in state["autospire"].get("rewards", [])
            if r["kind"] == "potion"
            and r.get("model_id") == "POTION." + got["id"]
            and stage.rewards.native_potion_rewards.get(r["ref"]) == r["model_id"]
        ]
        check(
            len(matches) == 1 and matches[0].get("enabled") is False,
            "ambiguous or available event potion reward",
        )
        reward = matches[0]
        check(
            not any(r["native_ref"] == reward["ref"] for r in stage.rewards.reward_bindings)
            and not stage.rewards.pending_potion_space,
            "reused event potion space reward",
        )
        inventory = event_potion_inventory(state, check)
        check(
            collections.Counter(p["kind"].split(".", 1)[1] for p in inventory.values())
            == expected_potions
            and potion["ref"] in inventory
            and potion["kind"] == "POTION." + event["id"],
            "event potion space inventory mismatch",
        )
        check(
            any(
                a["tokens"] == ["discard_potion", potion["ref"]]
                and a["command"].get("args", {}).get("potion_index") == potion["index"]
                for a in state["autospire"].get("legal_actions", [])
            ),
            "event potion discard not legal for actual slot",
        )
        proof = {
            "source_sequence": sequence,
            "got_sequence": got["s"],
            "completion_sequence": completion["s"],
            "room_sequence": stage.room_sequence,
            "event_id": stage.event_id,
            "choice_sequence": stage.sequence,
            "choice_decision_id": stage.decision_id,
            "native_context": stage.native_context,
            "native_ref": reward["ref"],
            "discarded_ref": potion["ref"],
            "discarded_index": potion["index"],
            "discarded_kind": potion["kind"],
            "reward_kind": reward["model_id"],
            "completed": False,
            "origin": "v6_event_potion_reward_space",
        }
        return cls(state, proof)

    def after_discard(self, state, check):
        expected = event_potion_inventory(self.before, check)
        expected.pop(self.proof["discarded_ref"])
        check(
            event_potion_inventory(state, check) == expected,
            "event potion space removal mismatch",
        )
        remaining_order = [
            p["ref"]
            for p in self.before["autospire"]["potions"]
            if p["ref"] != self.proof["discarded_ref"]
        ]
        check(
            [(p["ref"], p["index"]) for p in state["autospire"]["potions"]]
            == [(ref, i) for i, ref in enumerate(remaining_order)],
            "event potion space slot order mismatch",
        )
        old_rewards = {
            r["ref"]: {k: v for k, v in r.items() if k != "enabled"}
            for r in self.before["autospire"].get("rewards", [])
        }
        new_rewards = {
            r["ref"]: {k: v for k, v in r.items() if k != "enabled"}
            for r in state["autospire"].get("rewards", [])
        }
        reward = next(
            (
                r
                for r in state["autospire"].get("rewards", [])
                if r["ref"] == self.proof["native_ref"]
            ),
            None,
        )
        check(
            old_rewards == new_rewards
            and reward is not None
            and reward.get("enabled") is True
            and any(
                a["tokens"] == ["take_reward", self.proof["native_ref"]]
                for a in state["autospire"].get("legal_actions", [])
            ),
            "event potion reward not available after discard",
        )
        check(
            {k: v for k, v in self.before["player"].items() if k != "potions"}
            == {k: v for k, v in state["player"].items() if k != "potions"}
            and all(
                self.before["autospire"].get(k) == state["autospire"].get(k)
                for k in ("cards", "relics", "effects", "enemies", "choices", "prompt")
            )
            and self.before.get("replay_evidence", {}) == state.get("replay_evidence", {}),
            "event potion discard changed unrelated effects or history",
        )
        return self.proof

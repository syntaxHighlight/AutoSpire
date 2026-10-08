"""Prove the original reward branch grammar before starting a native session.

A source proof describes obligations only: callbacks are never evidence that a
native command ran or permission to reconstruct game resources.
"""

import json
from dataclasses import dataclass
from typing import Any

from autospire.replay.recovery.reward_restart_plan import RewardRestartPlan


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError("reward checkpoint execution: " + message)


def frozen(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, slots=True)
class RewardBranchSource:
    plan: RewardRestartPlan
    replay_version: int
    requires_retirement: bool
    completion_sequences: tuple[int, ...]
    relic_kinds: tuple[str, ...]
    gold_balances: tuple[int, ...]

    @classmethod
    def prove(cls, plan: RewardRestartPlan) -> "RewardBranchSource":
        rows = plan.rows(plan.abandoned_rewards)
        require(
            all(
                row["t"]
                in {
                    "decision",
                    "gold",
                    "relic",
                    "resolve",
                    "deck",
                    "potion_got",
                    "acquire",
                    "power_lost",
                }
                for row in rows
            ),
            "unsupported original reward branch callback",
        )
        require(
            all(
                row["t"] != "resolve"
                or row.get("reward_kind")
                in {"GoldReward", "RelicReward", "PotionReward", "CardReward"}
                for row in rows
            ),
            "unsupported original reward branch input",
        )
        require(
            all(row["t"] != "decision" or row == plan.old_offer for row in rows),
            "unsupported nested original reward decision",
        )
        expected_deck = json.loads(frozen(plan.row(plan.entry_deck_index)["cards"]))
        for index, row in enumerate(rows):
            if row["t"] in {"potion_got", "acquire"}:
                _prove_acquisition(plan, rows, index, expected_deck)
            if row["t"] == "deck":
                require(
                    frozen(row.get("cards")) == frozen(expected_deck),
                    "original reward deck callback differs from proven acquisition deck",
                )
            if row["t"] == "power_lost":
                _prove_exit_retirement(plan, rows, index)
        gold_rows = [row for row in rows if row["t"] == "gold"]
        return cls(
            plan,
            plan.row(0).get("replay_version", 0),
            any(row["t"] == "power_lost" for row in rows),
            tuple(row["s"] for row in rows if row["t"] == "resolve"),
            tuple(row["id"] for row in rows if row["t"] == "relic"),
            tuple(row["gold"] for row in gold_rows),
        )


def _prove_acquisition(
    plan: RewardRestartPlan,
    rows: list[dict[str, Any]],
    index: int,
    expected_deck: list[dict[str, Any]],
) -> None:
    row = rows[index]
    require(
        index + 1 < len(rows) and rows[index + 1]["t"] == "resolve",
        "original callback lacks adjacent completion",
    )
    completion = rows[index + 1]
    require(
        row.get("decision_id", plan.old_offer.get("decision_id"))
        == plan.old_offer.get("decision_id"),
        "original callback offer identity mismatch",
    )
    require(
        "decision_id" not in completion
        or (
            type(completion["decision_id"]) is int
            and completion["decision_id"] == plan.old_offer.get("decision_id")
        ),
        "original callback completion offer identity mismatch",
    )
    if row["t"] == "potion_got":
        require(
            completion.get("reward_kind") == "PotionReward"
            and completion.get("id") == row.get("id"),
            "original potion callback completion mismatch",
        )
    else:
        options = [o for o in plan.old_offer["options"] if o.get("instance_id") == row.get("c")]
        require(
            len(options) == 1
            and row.get("source") == "reward"
            and row.get("option_index") == options[0].get("option_index")
            and row.get("id") == options[0].get("option_id")
            and completion.get("reward_kind") == "CardReward"
            and type(row.get("c")) is int
            and row["c"] > 0
            and not any(c["c"] == row["c"] for c in expected_deck),
            "original card callback offer mismatch",
        )
        require(
            plan.row(0).get("replay_version") == 7,
            "original card callback requires v7 source metadata",
        )
        require(
            "up" not in row or (type(row["up"]) is int and row["up"] == options[0].get("up", 0)),
            "original card acquisition upgrade mismatch",
        )
        expected_deck.append(
            {
                "c": row["c"],
                "id": row["id"],
                "up": options[0].get("up", 0),
                "added_floor": row["floor"],
            }
        )


def _prove_exit_retirement(
    plan: RewardRestartPlan,
    rows: list[dict[str, Any]],
    index: int,
) -> None:
    row = rows[index]
    require(
        all(r["t"] == "power_lost" for r in rows[index:])
        and rows[-1]["s"] + 1 == plan.row(plan.exit_index)["s"]
        and isinstance(row.get("id"), str)
        and bool(row["id"])
        and isinstance(row.get("tgt"), str)
        and bool(row["tgt"])
        and ("tgt_cid" not in row or (type(row["tgt_cid"]) is int and row["tgt_cid"] > 0))
        and type(row.get("n")) is int
        and row["n"] != 0
        and type(row.get("amount")) is int
        and row["amount"] == 0
        and row.get("post_combat") is True
        and "dead" not in row
        and all(row.get(k) == plan.completed_combat_end.get(k) for k in ("act", "floor")),
        "unsupported original exit cleanup callback",
    )

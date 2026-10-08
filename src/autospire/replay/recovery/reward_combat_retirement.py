"""Bind source cleanup callbacks to a native combat-ending input.

The simulator owns death, block reset and effect retirement. This proof compares
its existing before/after evidence with source callbacks; it never performs any
of those transitions or synthesizes missing journal entries.
"""

from typing import Any

from autospire.replay.evidence.creatures import match_creature_event
from autospire.replay.evidence.effect_cleanup import bind_effect_history, prove_effect_removals
from autospire.replay.recovery.reward_branch_source import frozen, require
from autospire.replay.recovery.reward_restart_plan import RewardRestartPlan


def prove_combat_retirement(
    plan: RewardRestartPlan, before: dict[str, Any], after: dict[str, Any], record: dict[str, Any]
) -> dict[str, Any] | None:
    """Prove actual retirement, independent of card, creature and effect kinds."""
    abandoned = [r for r in plan.rows(plan.abandoned_rewards) if r["t"] == "power_lost"]
    completed = plan.rows(plan.completed_callbacks)
    source = [plan.row(i) for i in range(plan.combat_start_index, plan.combat_end_index + 1)]
    death_losses = [
        r for r in source if r["t"] == "power_lost" and r["s"] > record["source_sequence"]
    ]
    effects = before["autospire"].get("effects", [])
    if not abandoned and not completed and not death_losses:
        return None
    require(
        all(r["t"] in {"power_lost", "block"} for r in completed),
        "unsupported completed cleanup callbacks",
    )
    require(
        after["autospire"].get("effects") == [], "combat ending did not retire effect projections"
    )
    previous = before["replay_evidence"]["creature_events"]
    native = after["replay_evidence"]["creature_events"]
    require(
        frozen(native[: len(previous)]) == frozen(previous),
        "original cleanup changed previous native creature history",
    )
    domain = before["replay_evidence"].get("creature_combat_ref")
    require(
        isinstance(domain, str)
        and bool(domain)
        and after["replay_evidence"].get("creature_combat_ref") == domain,
        "original cleanup changed combat identity",
    )
    suffix = native[len(previous) :]
    recorded_events = [
        r
        for r in source
        if r["s"] > record["source_sequence"] and r["t"] in {"hit", "power", "move"}
    ]
    require(
        not any(
            r["s"] > record["source_sequence"]
            and r["t"]
            in {"play", "end_turn", "potion_start", "potion_used", "pick", "decision", "resolve"}
            for r in source
        ),
        "cleanup has an intervening source input",
    )
    require(len(recorded_events) == len(suffix), "completed cleanup lacks owned input suffix")
    bindings: dict[int, str] = {}
    match: Any = match_creature_event
    for recorded, actual in zip(recorded_events, suffix, strict=True):
        require(actual.get("combat_ref") == domain, "completed cleanup combat mismatch")
        bindings = match(recorded, actual, bindings)
    histories = {}
    for effect in effects:
        bindings, history = bind_effect_history(source, previous, effect, bindings, domain=domain)
        histories[effect["ref"]] = history
    deaths = [r for r in source if r["t"] == "death" and r["s"] > record["source_sequence"]]
    dead_refs = set()
    for death in deaths:
        hits = [
            r
            for r in recorded_events
            if r["t"] == "hit"
            and r.get("killed") is True
            and r.get("dst_cid") == death.get("tgt_cid")
            and r.get("dst") == death.get("tgt")
            and r["s"] < death["s"]
        ]
        require(
            len(hits) == 1
            and death.get("removal_prevented") is False
            # Recorder CallerId derives this from the stack owner;
            # v1.1.1 can report Hook or AttackHitHook for the same
            # fatal-hit callback. The native hit/death pairing below
            # remains the proof of the actual removal.
            and death.get("killed_by") in {"ATTACK_HIT_HOOK", "HOOK"}
            and death.get("tgt_cid") in bindings,
            "completed cleanup lacks source/native fatal death pairing",
        )
        ref = bindings[death["tgt_cid"]]
        require(
            ref not in dead_refs
            and any(e.get("ref") == ref for e in before["autospire"].get("enemies", []))
            and not any(e.get("ref") == ref for e in (after["autospire"].get("enemies") or [])),
            "completed cleanup enemy projection mismatch",
        )
        dead_refs.add(ref)
    losses = abandoned + [r for r in completed if r["t"] == "power_lost"] + death_losses
    receipts = prove_effect_removals(
        losses,
        before,
        after,
        bindings=bindings,
        semantics="combat_retirement",
        act=plan.completed_combat_end["act"],
        floor=plan.completed_combat_end["floor"],
    )
    require(
        {r["live_power"]["ref"] for r in receipts} == {e["ref"] for e in effects},
        "completed cleanup has unaccounted effect projection",
    )
    for receipt in receipts:
        row = receipt["source"]
        if row.get("dead") is True:
            require(
                receipt["native_creature_ref"] in dead_refs
                and any(
                    d.get("tgt_cid") == row.get("tgt_cid") and d["s"] < row["s"] for d in deaths
                ),
                "dead effect lacks proven creature death",
            )
        else:
            remaining = [
                *(after["autospire"].get("pets") or []),
                *(after["autospire"].get("enemies") or []),
            ]
            require(
                not any(p.get("ref") == receipt["native_creature_ref"] for p in remaining),
                "post-combat creature projection did not retire",
            )
    block_rows = [r for r in completed if r["t"] == "block"]
    block = before["player"].get("block", 0)
    require(
        type(block) is int and len(block_rows) == (1 if block != 0 else 0),
        "completed block cleanup projection mismatch",
    )
    block_receipts = []
    for row in block_rows:
        require(
            row.get("src") == "player"
            and row.get("reason") == "lost"
            and type(row.get("n")) is int
            and row["n"] == -block
            and type(row.get("left")) is int
            and row["left"] == 0
            and after["player"].get("block") == 0
            and all(row.get(k) == plan.completed_combat_end[k] for k in ("act", "floor")),
            "completed block cleanup projection mismatch",
        )
        block_receipts.append(
            {
                "source_sequence": row["s"],
                "before_block": block,
                "after_block": 0,
                "ending_input_sequence": record["source_sequence"],
                "observed_removal_hook": False,
            }
        )

    def completed_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
        row, effect = receipt["source"], receipt["live_power"]
        return {
            "source_sequence": row["s"],
            **histories[effect["ref"]],
            "before_effect": effect,
            "ending_input_sequence": record["source_sequence"],
            "source_death_sequence": next(
                (
                    d["s"]
                    for d in deaths
                    if row.get("dead") is True and d.get("tgt_cid") == row.get("tgt_cid")
                ),
                None,
            ),
            "observed_removal_hook": False,
        }

    extras = [
        completed_receipt(next(r for r in receipts if r["live_power"]["ref"] == effect["ref"]))
        for effect in effects
        if not any(
            r["source"] in abandoned and r["live_power"]["ref"] == effect["ref"] for r in receipts
        )
    ] + block_receipts
    primary = next((r for r in receipts if r["source"] in abandoned), None)
    receipt = {
        "proof": "owned_combat_ending_input_retired_bound_projections",
        "ending_input_sequence": record["source_sequence"],
        "command": record["command"],
        "combat_ref": domain,
        "observed_removal_hook": False,
        "effect_retirements": receipts,
        "completed_projection_cleanup": extras,
    }
    if primary is not None:
        effect, row = primary["live_power"], primary["source"]
        actor_name = "player" if "tgt_cid" not in row else row["tgt"]
        source_hits = [
            r
            for r in source
            if r["t"] == "hit"
            and r.get("src") == actor_name
            and r.get("src_cid") == row.get("tgt_cid")
        ]
        native_hits = [
            r
            for r in native
            if r.get("event") == "hit" and r.get("actor_ref") == primary["native_creature_ref"]
        ]
        require(len(source_hits) == len(native_hits), "cleanup actor hit history mismatch")
        for recorded, actual in zip(source_hits, native_hits, strict=True):
            require(actual.get("combat_ref") == domain, "cleanup actor history domain mismatch")
            bindings = match(recorded, actual, bindings)
        receipt.update(
            {
                "source_sequence": row["s"],
                "source_pet_cid": row.get("tgt_cid"),
                "native_pet_ref": primary["native_creature_ref"],
                "native_power_ref": effect["ref"],
                "source_hit_sequences": [r["s"] for r in source_hits],
                "native_hit_cursors": [r["cursor"] for r in native_hits],
                **histories[effect["ref"]],
            }
        )

    return receipt

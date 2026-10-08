"""Prove abandoned combat attempts and restore engine-owned checkpoints."""

import hashlib
import json

import autospire.replay.evidence.blocked_auto as blocked_auto_adapter
import autospire.replay.recovery.checkpoint_execution as checkpoint_execution_adapter
import autospire.replay.recovery.checkpoint_plan as checkpoint_plan_adapter

from . import artifacts, restart_planning
from . import segment as segment_execution
from .segment_start import CombatReplay


def convert_checkpoint_replay(raw, logs, engine, *, unlock_profile="all", include_noncombat=False):
    """Validate abandoned attempts, then rebuild/restore using fresh owned saves."""
    try:
        source_sha = hashlib.sha256(raw).hexdigest()
        raw_logs = [json.loads(line) for line in raw.splitlines() if line.strip()]
        checkpoint_execution_adapter.require(
            blocked_auto_adapter._same(raw_logs, logs), "raw source rows changed"
        )
        candidates = []
        for resume_index, row in enumerate(logs):
            if row.get("t") != "resume":
                continue
            first = next(
                (
                    i
                    for i in range(resume_index + 1, len(logs))
                    if logs[i].get("t") in {"play", "potion_start", "end_turn", "end", "header"}
                ),
                None,
            )
            if first is None:
                continue
            try:
                branches, _ = restart_planning.replay_restarts(logs[: first + 1])
                metadata = [value for _, value in branches]
                target = next(
                    i
                    for i, value in enumerate(metadata)
                    if value["resume_sequence"] == resume_index
                )
                plan = checkpoint_plan_adapter.build_combat_restart_plan(
                    raw,
                    expected_source_sha256=source_sha,
                    resume_index=resume_index,
                    restart_metadata=metadata[target],
                    earlier_restart_metadata=metadata[:target],
                    checkpoint_card_mapper=restart_planning.checkpoint_card_mapping,
                )
                if plan.restart.interrupted_end_turn_index is not None:
                    candidates.append(plan)
            except (ValueError, KeyError, TypeError, StopIteration):
                continue
        checkpoint_execution_adapter.require(
            bool(candidates), "no supported raw checkpoint recovery plan"
        )
        plan = candidates[-1]
        plan.require_source(raw)
        build = artifacts.engine_fingerprint(engine)["sts2.dll"]
        tails, validations = [], []
        for lineage in (*plan.earlier_reloads, plan.restart):
            execution = checkpoint_execution_adapter.CheckpointExecution(
                plan, build_sha256=build, target=lineage, recover=False, validated_tails=tails
            )
            result, samples = segment_execution._convert_segment(
                logs,
                engine,
                unlock_profile=unlock_profile,
                include_noncombat=include_noncombat,
                start=CombatReplay(execution),
            )
            if execution.tail is None:
                result["checkpoint_execution"] = {
                    "enabled": True,
                    "validated": validations,
                    "controls": execution.controls,
                    "error": "abandoned attempt failed its original consumers",
                }
                return result, samples
            tails.append(execution.tail)
            validations.append(
                {
                    "resume_index": lineage.resume_index,
                    "exit_index": lineage.exit_index,
                    "residual": execution.tail.residual,
                    "source_hp": execution.tail.source_hp,
                    "actions": execution.actions,
                    "controls": execution.controls,
                    "entry_proofs": execution.entry_audit(),
                    "committed_samples": checkpoint_execution_adapter.sample_projection(
                        samples, ascension=logs[0]["ascension"]
                    ),
                    "committed_sequences": [sample["sequence"] for sample in samples],
                    "committed_history": [
                        action
                        for action in result["actions"]
                        if action["sequence"] < lineage.original_room_index
                    ],
                }
            )
        execution = checkpoint_execution_adapter.CheckpointExecution(
            plan, build_sha256=build, target=plan.restart, recover=True, validated_tails=tails
        )
        result, samples = segment_execution._convert_segment(
            logs,
            engine,
            unlock_profile=unlock_profile,
            include_noncombat=include_noncombat,
            start=CombatReplay(execution),
        )
        prefix = [
            sample
            for sample in samples
            if sample["sequence"] in validations[-1]["committed_sequences"]
        ]
        checkpoint_execution_adapter.require(
            checkpoint_execution_adapter.sample_projection(prefix, ascension=logs[0]["ascension"])
            == validations[-1]["committed_samples"],
            "reconstructed committed model prefix changed",
        )
        checkpoint_execution_adapter.require(
            [
                action
                for action in result["actions"]
                if action["sequence"] < plan.restart.original_room_index
            ]
            == validations[-1]["committed_history"],
            "reconstructed committed action prefix changed",
        )
        checkpoint_execution_adapter.require(
            execution.entries[plan.restart.resume_index].noncombat_projection
            == validations[-1]["entry_proofs"][-1]["noncombat_projection"],
            "reconstructed provisional noncombat model prefix changed",
        )
        result["checkpoint_execution"] = {
            "enabled": True,
            "source_sha256": source_sha,
            "validated": validations,
            "controls": execution.controls,
            "actions": execution.actions,
            "entry_proofs": execution.entry_audit(),
            "executed_reloads": execution.loads,
            "recovered_samples": sum(
                sample["sequence"] >= plan.restart.resumed_room_index for sample in samples
            ),
        }
        return result, samples
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "samples": 0,
            "completed_combats": 0,
            "last_sequence": -1,
            "actions": [],
            "checkpoint_execution": {"enabled": True},
        }, []

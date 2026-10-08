"""Prepare and audit reward and chronological native recovery executions."""

import hashlib

import autospire.replay.recovery.in_process_checkpoint as in_process_checkpoint_adapter
import autospire.replay.recovery.recovery_session as recovery_session_adapter
import autospire.replay.recovery.reward_checkpoint_chain as reward_checkpoint_chain_adapter
import autospire.replay.recovery.reward_checkpoint_execution as reward_checkpoint_execution_adapter
import autospire.replay.recovery.reward_restart_plan as reward_checkpoint_plan_adapter

from . import artifacts, recovery_source
from . import segment as segment_execution
from .segment_start import LegacyCombatContinuation, RewardReplay, SessionReplay


def convert_reward_checkpoint_replay(
    raw,
    logs,
    engine,
    *,
    ordinary_executor,
    unlock_profile="all",
    include_noncombat=False,
    allow_unknown_environment=False,
    listed_build=None,
    in_process_checkpoint_recovery=False,
    reward_checkpoint_reload_limit=1,
    external_combat_checkpoint_recovery=False,
    recovery_session=False,
    checkpoint_reload_limit=8,
):
    """Execute the complete original reward branch before one same-client load."""
    execution, chain = None, None
    external_context = (
        recovery_session_adapter.RecoverySession(
            raw,
            artifacts.engine_fingerprint(engine)["sts2.dll"],
            limit=checkpoint_reload_limit,
            unified=recovery_session,
        )
        if external_combat_checkpoint_recovery or recovery_session
        else None
    )
    reward_checkpoint_chain_adapter.validate_reload_limit(reward_checkpoint_reload_limit)
    if (external_combat_checkpoint_recovery or recovery_session) and in_process_checkpoint_recovery:
        raise ValueError("Session recovery cannot combine legacy in-process recovery")
    if reward_checkpoint_reload_limit != 1 and in_process_checkpoint_recovery:
        raise ValueError("Two reward loads do not support in-process recovery")
    try:
        source_sha = hashlib.sha256(raw).hexdigest()
        rows = recovery_source.validate_recovery_source(
            raw,
            logs,
            listed_build=listed_build,
            allow_unknown_environment=allow_unknown_environment,
        )
        plans, unsupported = [], []
        for row in rows:
            if row.get("t") != "resume":
                continue
            try:
                plan = reward_checkpoint_plan_adapter.plan_reward_restart(
                    raw,
                    source_sha256=source_sha,
                    resume_sequence=row["s"],
                    listed_build=listed_build,
                    allow_unknown_environment=allow_unknown_environment,
                )
                # Validate the initial owner's grammar now; later owners need
                # the same-session ready handoff and are never preconstructed.
                if not plan.earlier_resume_indices:
                    reward_checkpoint_execution_adapter.RewardCheckpointExecution(
                        plan, raw, build_sha256=artifacts.engine_fingerprint(engine)["sts2.dll"]
                    )
                plans.append(plan)
            except (ValueError, KeyError, TypeError) as exc:
                unsupported.append({"resume_sequence": row["s"], "reason": str(exc)})
                continue
        if (not plans or plans[0].earlier_resume_indices) and external_context is None:
            # No native recovery has started. An unsupported reload shape must
            # not discard the prefix that the ordinary converter can validate.
            result, samples = ordinary_executor(
                logs, engine, unlock_profile=unlock_profile, include_noncombat=include_noncombat
            )
            result["reward_checkpoint_execution"] = {
                "enabled": True,
                "status": "unsupported_plan",
                "fallback": "ordinary",
                "reason": "no supported raw reward recovery plan",
                "candidates": unsupported,
                "executed_reloads": [],
            }
            return result, samples
        if plans and not plans[0].earlier_resume_indices:
            chain = reward_checkpoint_chain_adapter.RewardCheckpointChain(
                plans,
                raw,
                build_sha256=artifacts.engine_fingerprint(engine)["sts2.dll"],
                reload_limit=checkpoint_reload_limit
                if recovery_session
                else reward_checkpoint_reload_limit,
            )
            execution = chain.pending
        if external_context is not None:
            external_context.chain, external_context.plans = chain, plans
        in_process, in_process_error = None, None
        if in_process_checkpoint_recovery:
            try:
                in_process = in_process_checkpoint_adapter.InProcessCheckpointExecution(
                    raw,
                    after_sequence=execution.plan.resume["s"],
                    build_sha256=artifacts.engine_fingerprint(engine)["sts2.dll"],
                )
            except (ValueError, KeyError, TypeError) as exc:
                in_process_error = str(exc)
        result, samples = segment_execution._convert_segment(
            logs,
            engine,
            unlock_profile=unlock_profile,
            include_noncombat=include_noncombat,
            start=(
                SessionReplay(external_context)
                if external_context is not None
                else RewardReplay(
                    execution,
                    LegacyCombatContinuation(in_process, chain)
                    if in_process is not None
                    else chain,
                )
            ),
        )
        if external_context is not None:
            chain = external_context.chain
        result["reward_checkpoint_execution"] = (
            chain.audit()
            if chain is not None
            else {"enabled": True, "executed_reloads": [], "status": "no_reward_owner"}
        )
        if external_context is not None:
            owners = external_context.owners
            audits = [owner.audit() for owner in owners]
            result["external_combat_checkpoint_execution"] = {
                "enabled": True,
                "mode": "external_combat",
                "steps": audits,
                "status": "owned_chain" if owners else "unsupported_plan",
                "reason": external_context.reason,
                "executed_reloads": [v for audit in audits for v in audit["executed_reloads"]],
                "actual_inputs": [v for audit in audits for v in audit["actual_inputs"]],
            }
        if in_process is not None:
            result["in_process_checkpoint_execution"] = in_process.audit()
        elif in_process_checkpoint_recovery:
            result["in_process_checkpoint_execution"] = {
                "enabled": True,
                "status": "unsupported_plan",
                "reason": in_process_error,
                "executed_reloads": [],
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
            "reward_checkpoint_execution": chain.audit()
            if chain is not None
            else {"enabled": True},
        }, []

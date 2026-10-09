"""Prepare reward owners for one chronological native recovery session."""

import hashlib

import autospire.replay.recovery.recovery_session as recovery_session_adapter
import autospire.replay.recovery.reward_checkpoint_chain as reward_checkpoint_chain_adapter
import autospire.replay.recovery.reward_checkpoint_execution as reward_checkpoint_execution_adapter
import autospire.replay.recovery.reward_restart_plan as reward_checkpoint_plan_adapter
from autospire.replay.recovery.input_search import mark_execution_error

from . import artifacts, recovery_source
from . import segment as segment_execution
from .segment_start import SessionReplay


def convert_reward_checkpoint_replay(
    raw,
    logs,
    engine,
    *,
    unlock_profile="all",
    include_noncombat=False,
    allow_unknown_environment=False,
    listed_build=None,
    reload_limit=8,
):
    """Replay the raw source using one shared budget for all native restore owners."""
    chain = None
    try:
        rows = recovery_source.validate_recovery_source(
            raw,
            logs,
            listed_build=listed_build,
            allow_unknown_environment=allow_unknown_environment,
        )
        build_sha256 = artifacts.engine_fingerprint(engine)["sts2.dll"]
        session = recovery_session_adapter.RecoverySession(
            raw, build_sha256, limit=reload_limit
        )
        source_sha = hashlib.sha256(raw).hexdigest()
        plans = []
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
                # Later owners require a validated same-session handoff.
                if not plan.earlier_resume_indices:
                    reward_checkpoint_execution_adapter.RewardCheckpointExecution(
                        plan, raw, build_sha256=build_sha256
                    )
                plans.append(plan)
            except (ValueError, KeyError, TypeError):
                # The session tries its combat owner at the same chronological
                # boundary. Unsupported grammar never skips a source resume.
                continue
        if plans and not plans[0].earlier_resume_indices:
            chain = reward_checkpoint_chain_adapter.RewardCheckpointChain(
                plans, raw, build_sha256=build_sha256, reload_limit=reload_limit
            )
        session.chain, session.plans = chain, plans
        result, samples = segment_execution._convert_segment(
            logs,
            engine,
            unlock_profile=unlock_profile,
            include_noncombat=include_noncombat,
            start=SessionReplay(session),
        )
        chain = session.chain
        result["reward_checkpoint_execution"] = (
            chain.audit()
            if chain is not None
            else {"enabled": True, "executed_reloads": [], "status": "no_reward_owner"}
        )
        audits = [owner.audit() for owner in session.owners]
        result["external_combat_checkpoint_execution"] = {
            "enabled": True,
            "mode": "external_combat",
            "steps": audits,
            "status": "owned_chain" if audits else "unsupported_plan",
            "reason": session.reason,
            "executed_reloads": [v for audit in audits for v in audit["executed_reloads"]],
            "actual_inputs": [v for audit in audits for v in audit["actual_inputs"]],
        }
        return result, samples
    except Exception as exc:
        incomplete = mark_execution_error(exc)
        return {
            "success": False,
            "error": str(exc),
            "samples": 0,
            "completed_combats": 0,
            "last_sequence": -1,
            "actions": [],
            **({"input_search_incomplete": incomplete} if incomplete is not None else {}),
            "reward_checkpoint_execution": chain.audit()
            if chain is not None
            else {"enabled": True},
        }, []

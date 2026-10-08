"""Require raw-source identity and eligibility before native recovery."""

import json

import autospire.replay.evidence.blocked_auto as blocked_auto_adapter
import autospire.replay.recovery.reward_checkpoint_execution as reward_checkpoint_execution_adapter
from autospire.replay.validation.admission import admit_replay


def validate_recovery_source(raw, logs, *, allow_unknown_environment=False, listed_build=None):
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    reward_checkpoint_execution_adapter.require(
        blocked_auto_adapter._same(rows, logs), "raw source rows changed"
    )
    admission = admit_replay(
        rows, listed_build, allow_unknown_environment=allow_unknown_environment
    )
    reward_checkpoint_execution_adapter.require(
        admission.reason is None, "source admission: " + str(admission.reason)
    )
    return rows

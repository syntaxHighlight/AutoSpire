"""Admit one source run and publish its provenance-bound execution."""

import gzip
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import autospire.replay.recovery.recovery_session as recovery_session_adapter
from autospire.replay.validation.admission import admit_replay

from . import bundles, converter, profiles


def _convert_source_run(args, manifest, output, artifacts, admission_fingerprint):
    row = next(r for r in manifest["runs"] if r["run_hash"] == args.run_hash)
    profile = profiles.replay_profile(row)
    data = gzip.decompress(Path(row["path"]).read_bytes())
    assert hashlib.sha256(data).hexdigest() == row["sha256"]
    logs = [json.loads(line) for line in data.splitlines() if line.strip()]
    header = logs[0]
    admission = admit_replay(
        logs,
        row.get("build_id"),
        allow_unknown_environment=args.allow_unknown_environment,
    )
    source_admission = {
        "environment": admission.environment,
        "unknown_environment_headers": list(admission.unknown_environment_headers),
        "recorder_versions": list(admission.recorder_versions),
        "policy_sha256": admission_fingerprint,
    }

    def publish(result, samples, *, pending=False):
        result, samples = deepcopy((result, samples))
        result, samples = recovery_session_adapter.bind_recording_completion(
            (result, samples), logs
        )
        if pending:
            result["recovery_strategy"].update(reason="native_pending", incomplete_attempt=True)
        result.update(
            {
                **artifacts,
                "run_hash": row["run_hash"],
                "character": header["character"],
                "ascension": header["ascension"],
                "listed_win": row["win"],
                "seed_hash": hashlib.sha256(header["seed"].encode()).hexdigest(),
                "player_group": hashlib.sha256(
                    str(row.get("player_token") or row["run_hash"]).encode()
                ).hexdigest(),
                "source_sha256": row["sha256"],
                "source_build_id_full": header.get("build_id_full"),
                "source_replay_version": header.get("replay_version"),
                "game_version_admission": "v0.111.0-any-build-suffix",
                "replay_eligibility_version": admission.eligibility_version,
                "source_admission": source_admission,
                "replay_profile": profile,
            }
        )
        # Hidden replay fields and account metadata do not enter observations.
        for sample in samples:
            sample["replay_profile"] = profile
            sample["source_admission"] = source_admission
        if pending:
            bundles.write_conversion_bundle(
                output / "validated-baseline", row["run_hash"], result, samples
            )
        return bundles.write_conversion_bundle(output, row["run_hash"], result, samples)

    reason = admission.reason
    if reason:
        result, samples = (
            {"success": False, "error": reason, "samples": 0, "completed_combats": 0},
            [],
        )
    else:
        result, samples = converter.convert(
            logs,
            args.engine,
            unlock_profile=profile["unlock_profile"],
            include_noncombat=args.include_noncombat,
            checkpoint_raw=data if args.checkpoint_recovery else None,
            reward_checkpoint_raw=data if args.reward_checkpoint_recovery else None,
            reward_checkpoint_allow_unknown_environment=args.allow_unknown_environment,
            reward_checkpoint_listed_build=row.get("build_id"),
            in_process_checkpoint_recovery=args.in_process_checkpoint_recovery,
            reward_checkpoint_reload_limit=args.reward_checkpoint_reload_limit,
            external_combat_checkpoint_recovery=args.external_combat_checkpoint_recovery,
            recovery_session=args.recovery_session,
            checkpoint_reload_limit=args.checkpoint_reload_limit,
            recovery_baseline_sink=lambda execution: publish(*execution, pending=True),
        )
    result = publish(result, samples)
    print(row["run_hash"], result["samples"], result.get("error", "complete"), flush=True)

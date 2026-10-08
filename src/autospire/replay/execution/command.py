"""Convert source replays into conservatively validated demonstrations."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import autospire.replay.validation.admission as admission_policy

from . import artifacts, source_run, workers


def _conversion_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--run-hash")
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Maximum concurrently converted source runs (default: 2)",
    )
    parser.add_argument(
        "--worker-timeout",
        type=float,
        default=180,
        help="Maximum seconds per source conversion worker (default: 180)",
    )
    parser.add_argument(
        "--include-noncombat",
        action="store_true",
        help="Export noncombat choices validated by a later completed combat or terminal check",
    )
    parser.add_argument(
        "--profiles", type=Path, help="Source-hash-bound replay profile assignments"
    )
    parser.add_argument(
        "--reuse", action="store_true", help="Reuse results from this converter revision"
    )
    parser.add_argument(
        "--allow-unknown-environment",
        action="store_true",
        help="Export separately marked candidates whose source omits mod metadata",
    )
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument(
        "--checkpoint-recovery",
        action="store_true",
        help="Validate raw abandoned combat attempts and execute engine-owned checkpoint loads (opt-in)",
    )
    recovery.add_argument(
        "--reward-checkpoint-recovery",
        action="store_true",
        help="Execute the original reward branch before an engine-owned reward checkpoint load (opt-in)",
    )
    parser.add_argument(
        "--in-process-checkpoint-recovery",
        action="store_true",
        help="Restore one later exact in-process room restart after reward recovery (opt-in)",
    )
    parser.add_argument(
        "--reward-checkpoint-reload-limit",
        type=int,
        default=1,
        help="Maximum chronological reward loads in one native session (default: 1)",
    )
    parser.add_argument(
        "--external-combat-checkpoint-recovery",
        action="store_true",
        help="Restore chronological external combat reloads in the same session (opt-in)",
    )
    parser.add_argument(
        "--recovery-session",
        action="store_true",
        help="Choose a validated reconstruction or native recovery execution preserving its proven samples",
    )
    parser.add_argument(
        "--checkpoint-reload-limit",
        type=int,
        default=8,
        help="Maximum restore attempts within each native execution (default: 8)",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be a positive integer")
    if not math.isfinite(args.worker_timeout) or args.worker_timeout <= 0:
        parser.error("--worker-timeout must be finite and positive")
    if args.recovery_session:
        args.reward_checkpoint_recovery = True
        args.external_combat_checkpoint_recovery = True
        args.reward_checkpoint_reload_limit = args.checkpoint_reload_limit
    if args.checkpoint_reload_limit < 1 or args.reward_checkpoint_reload_limit < 1:
        parser.error("reload budgets must be positive integers")
    if args.external_combat_checkpoint_recovery and (
        not args.reward_checkpoint_recovery or args.in_process_checkpoint_recovery
    ):
        parser.error(
            "--external-combat-checkpoint-recovery requires raw-source recovery without in-process recovery"
        )
    if args.reward_checkpoint_reload_limit != 1 and (
        not args.reward_checkpoint_recovery or args.in_process_checkpoint_recovery
    ):
        parser.error(
            "--reward-checkpoint-reload-limit 2 requires reward recovery without in-process recovery"
        )
    if args.in_process_checkpoint_recovery and not args.reward_checkpoint_recovery:
        parser.error("--in-process-checkpoint-recovery requires --reward-checkpoint-recovery")
    return args


def _conversion_dataset(args):
    output = args.worker_output or args.dataset / "converted"
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    if args.profiles:
        profiles = json.loads(args.profiles.read_text())
        for row in manifest["runs"]:
            if row["run_hash"] in profiles:
                row["replay_profile"] = profiles[row["run_hash"]]
    keys = [r["run_hash"] for r in manifest["runs"]]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate source runs in manifest")
    return output, manifest


def main():
    args = _conversion_arguments()
    fingerprints = artifacts._conversion_artifacts(args)
    admission_fingerprint = hashlib.sha256(Path(admission_policy.__file__).read_bytes()).hexdigest()
    output, manifest = _conversion_dataset(args)
    if args.run_hash:
        source_run._convert_source_run(args, manifest, output, fingerprints, admission_fingerprint)
    else:
        workers._convert_batch(args, manifest, output, fingerprints, admission_fingerprint)


if __name__ == "__main__":
    main()

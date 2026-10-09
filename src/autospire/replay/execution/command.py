"""Convert source replays into conservatively validated demonstrations."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import autospire.replay.validation.admission as admission_policy

from . import artifacts, source_run, workers


def _conversion_arguments():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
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
    parser.add_argument(
        "--recovery",
        choices=("auto", "off"),
        default="off",
        help="Supplement reconstruction with one native recovery session (default: off)",
    )
    parser.add_argument(
        "--reload-limit",
        type=int,
        default=8,
        help="Maximum chronological restore attempts in the recovery session (default: 8)",
    )
    parser.add_argument(
        "--search-limit", type=int, default=32,
        help="Maximum extra candidate replays and engine starts (default: 32; 0 disables retries)",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be a positive integer")
    if not math.isfinite(args.worker_timeout) or args.worker_timeout <= 0:
        parser.error("--worker-timeout must be finite and positive")
    if args.reload_limit < 1:
        parser.error("--reload-limit must be a positive integer")
    if args.search_limit < 0:
        parser.error("--search-limit must be a nonnegative integer")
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

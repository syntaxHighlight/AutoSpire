"""Execute isolated source workers and publish completed batch results."""

import concurrent.futures
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from . import bundles, profiles


def run_conversion_worker(command, worker_output, output, run_hash, *, timeout=180):
    """Only a fresh worker directory may supply a success or timeout fallback."""
    failure = None
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            _, stderr = process.communicate(timeout=timeout)
            if process.returncode:
                failure = "worker_error: " + stderr[-400:]
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            failure = "worker_timeout"
    except OSError as exc:
        failure = "worker_error: " + str(exc)
    try:
        result, samples = bundles.read_conversion_bundle(worker_output, run_hash)
    except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
        failure = failure or "worker_output_error: " + str(exc)
        try:
            # Keep a separate committed baseline through the two-file native
            # publication, including a kill between its sample/result replaces.
            result, samples = bundles.read_conversion_bundle(
                worker_output / "validated-baseline", run_hash
            )
        except (OSError, ValueError, KeyError, TypeError, EOFError):
            return {"run_hash": run_hash, "samples": 0, "error": failure}
    if not failure and result.get("recovery_strategy", {}).get("reason") == "native_pending":
        failure = "worker_output_error: worker exited before committing native selection"
    if failure:
        strategy = result.get("recovery_strategy", {})
        if strategy.get("reason") != "native_pending":
            # A finished bundle was already committed before the worker died.
            result["worker_exit_error"] = failure
        else:
            strategy.update(
                reason="native_attempt_incomplete",
                incomplete_attempt=True,
                native_attempt={
                    "status": "timeout" if failure == "worker_timeout" else "worker_error",
                    "error": failure,
                },
            )
    return bundles.write_conversion_bundle(output, run_hash, result, samples)


def _cached_conversion_matches(previous, row, artifacts, admission_fingerprint):
    """Published and reused results share one exact, type-sensitive identity."""
    defaults = {
        "checkpoint_recovery": False,
        "reward_checkpoint_reload_limit": 1,
        "external_combat_checkpoint_recovery": False,
        "recovery_session": False,
        "checkpoint_reload_limit": 8,
        "sample_scope": "combat",
    }
    skipped = (
        set()
        if artifacts["external_combat_checkpoint_recovery"]
        else {"checkpoint_reload_limit", "external_combat_checkpoint_execution_fingerprint"}
    )
    return (
        previous.get("source_sha256") == row["sha256"]
        and previous.get("replay_profile") == profiles.replay_profile(row)
        and previous.get("source_admission", {}).get("policy_sha256") == admission_fingerprint
        and all(
            type(previous.get(key, defaults.get(key))) is type(value)
            and previous.get(key, defaults.get(key)) == value
            for key, value in artifacts.items()
            if key not in skipped
        )
    )


def _convert_batch(args, manifest, output, artifacts, admission_fingerprint):
    def one(row):
        result_path = output / (row["run_hash"] + ".result.json")
        if args.reuse and result_path.exists():
            previous = json.loads(result_path.read_text())
            if bundles.conversion_bundle_reusable(
                output, row["run_hash"], previous
            ) and _cached_conversion_matches(previous, row, artifacts, admission_fingerprint):
                return previous
        command = [
            sys.executable,
            "-m",
            "autospire.replay.execution.command",
            "--dataset",
            str(args.dataset),
            "--engine",
            str(args.engine),
            "--run-hash",
            row["run_hash"],
        ]
        if args.profiles:
            command.extend(["--profiles", str(args.profiles)])
        if args.include_noncombat:
            command.append("--include-noncombat")
        if args.allow_unknown_environment:
            command.append("--allow-unknown-environment")
        if args.checkpoint_recovery:
            command.append("--checkpoint-recovery")
        if args.reward_checkpoint_recovery:
            command.append("--reward-checkpoint-recovery")
            command.extend(
                ["--reward-checkpoint-reload-limit", str(args.reward_checkpoint_reload_limit)]
            )
        if args.in_process_checkpoint_recovery:
            command.append("--in-process-checkpoint-recovery")
        if args.recovery_session:
            command += ["--recovery-session"]
        command += ["--checkpoint-reload-limit", str(args.checkpoint_reload_limit)]
        if args.external_combat_checkpoint_recovery:
            command.append("--external-combat-checkpoint-recovery")
        import tempfile

        worker_output = Path(tempfile.mkdtemp(prefix=row["run_hash"] + "-", dir=output))
        command.extend(["--worker-output", str(worker_output)])
        return run_conversion_worker(
            command, worker_output, output, row["run_hash"], timeout=args.worker_timeout
        )

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, row) for row in manifest["runs"] if "path" in row]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                len(results),
                result["run_hash"],
                result["samples"],
                result.get("error", "complete"),
                flush=True,
            )
            summary = args.dataset / "conversion-summary.json"
            temporary = summary.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(results, indent=2) + "\n")
            temporary.replace(summary)

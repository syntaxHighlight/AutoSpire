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
    selected_output = worker_output
    try:
        result, _ = bundles.read_conversion_bundle(selected_output, run_hash)
    except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
        failure = failure or "worker_output_error: " + str(exc)
        try:
            # Keep a separate committed baseline through the two-file native
            # publication, including a kill between its sample/result replaces.
            selected_output = worker_output / "validated-baseline"
            result, _ = bundles.read_conversion_bundle(selected_output, run_hash)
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
    return bundles.copy_conversion_bundle(selected_output, output, run_hash, result)


def _cached_conversion_matches(previous, row, artifacts, admission_fingerprint):
    """Published and reused results share one exact, type-sensitive identity."""
    return (
        previous.get("source_sha256") == row["sha256"]
        and previous.get("replay_profile") == profiles.replay_profile(row)
        and previous.get("source_admission", {}).get("policy_sha256") == admission_fingerprint
        and all(
            key in previous
            and type(previous[key]) is type(value)
            and previous[key] == value
            for key, value in artifacts.items()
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
        command += ["--recovery", args.recovery, "--reload-limit", str(args.reload_limit)]
        command += ["--search-limit", str(getattr(args, "search_limit", 32))]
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

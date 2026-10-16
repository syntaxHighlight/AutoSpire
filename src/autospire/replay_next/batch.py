"""Independent IR batches using the shared replay config and immutable snapshots."""

import concurrent.futures
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import uuid4

from autospire.monitoring.replay_ir_progress import ProgressCallback
from autospire.replay.inputs import check_inputs
from autospire.replay_next.artifacts import (
    atomic_json,
    compile_identity,
    identities,
    prepare_snapshot,
    read_package,
    source_report,
    verification_identity,
)
from autospire.replay_next.heuristics import discover_successes, load_successes, package_success
from autospire.replay_next.lane import WorkerLane

RUN_FORMAT = "autospire-ir-batch-v1"


def check_batch(config: dict[str, Any], root: Path) -> dict[str, Any]:
    if config.get("rerun_from") or config.get("run_hash"):
        raise ValueError("IR batches do not consume legacy rerun outputs; supply a selected manifest")
    if not config["include_noncombat"]:
        raise ValueError("IR compilation requires noncombat inputs")
    if config["diagnostics"] == "full":
        raise ValueError("IR batches do not capture full traces; use off or failures")
    if any(s["allow_unknown_environment"] for s in config["sources"]):
        raise ValueError("IR compilation accepts declared-unmodified v7 only")
    output = Path(config["output"])
    marker = output / "run.json"
    if marker.exists() and json.loads(marker.read_text()).get("format") != RUN_FORMAT:
        raise ValueError("IR output must be isolated from the legacy replay runner")
    if output.exists() and not marker.exists() and any(p.name != ".run.lock" for p in output.iterdir()):
        raise ValueError("nonempty output has no IR batch identity")
    return check_inputs(config, root)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return dict(sources=len(rows), source_win_labels=sum(r.get("source_win_label") == 1 for r in rows),
                native_victories=sum(r.get("native_result") == "victory" for r in rows),
                native_deaths=sum(r.get("native_result") == "death" for r in rows),
                recording_exits=sum(r.get("end") == "recording_exit" for r in rows),
                executable_prefixes=sum(r.get("end") == "prefix" for r in rows),
                verified_prefixes=sum(r.get("end") == "prefix" and r["verification_status"] == "passed" for r in rows),
                completed_combats=sum(r.get("completed_combats", 0) for r in rows),
                compile_statuses=dict(Counter(r["compile_status"] for r in rows)),
                verification_statuses=dict(Counter(r["verification_status"] for r in rows)),
                replay_statuses=dict(Counter(r["replay_status"] for r in rows)),
                errors=dict(Counter(r.get("error", "").split(":", 1)[0] for r in rows if r.get("error"))))


def run_batch(config: dict[str, Any], root: Path, *,
              on_progress: ProgressCallback | None = None) -> dict[str, Any]:
    # Match the existing runner's nonblocking directory-lock contract. Hold it
    # across validation, snapshot preparation and all shared report publication.
    output = Path(config["output"])
    if output.resolve().is_relative_to(Path(config["engine"]).resolve()):
        raise ValueError("输出目录不能位于引擎目录内")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("输出目录已有运行中的任务") from error
        return _run_locked(config, root, on_progress=on_progress)


def _run_locked(config: dict[str, Any], root: Path, *,
                on_progress: ProgressCallback | None = None) -> dict[str, Any]:
    if on_progress:
        on_progress(dict(phase='checking'))
    inputs = check_batch(config, root)
    if on_progress:
        on_progress(dict(phase='snapshot', total=inputs['source_count']))
    output = Path(config["output"])
    versions = identities(Path(config["engine"]), dotnet=Path(config["dotnet"]))
    # Keep the existing search budget; reserve a quarter for publication and
    # optional independent replay instead of searching until the hard deadline.
    options = dict(timeout=min(30, config["worker_timeout"]), search_limit=config["search_limit"],
                   time_budget=config["worker_timeout"] * 0.75, recovery=config["recovery"] == "auto",
                   reload_limit=config["reload_limit"], backtrack_limit=config["backtrack_limit"],
                   initialization=config.get("initialization", "off"), verify=config.get("verify", False))
    for key in ('session_reuse', 'cache_adjacent', 'probe_cache', 'replay_evidence_profile'):
        if config.get(key):
            options[key] = config[key]
    persistent = bool(config.get('session_reuse'))
    if persistent and config['workers'] > 3:
        raise ValueError('at most 3 native worker lanes are supported')
    history_mode = config.get('initialization_history', 'auto')
    history_enabled = options['initialization'] == 'infer' and history_mode != 'off'
    initial_history = (discover_successes(output.parent, versions['engine']) if history_mode == 'auto'
                       else load_successes(Path(history_mode), versions['engine'])) if history_enabled else []
    if history_enabled:
        options['initialization_history'] = initial_history
    successes = {record['source_sha256']: record for record in initial_history}
    history_lock = threading.Lock()

    def learn(package: dict[str, Any]) -> None:
        if history_enabled and history_mode == 'auto':
            record = package_success(package, versions['engine'])
            if record is not None:
                with history_lock:
                    successes.setdefault(record['source_sha256'], record)

    snapshot = prepare_snapshot(output, Path(config["engine"]))
    atomic_json(output / "run.json", dict(format=RUN_FORMAT, snapshot=str(snapshot),
                                         identities=versions, options=options,
                                         config=config, inputs=inputs,
                                         source_count=inputs["source_count"]))
    rows_to_run = [row for manifest in inputs["manifests"].values() for row in manifest["runs"]]
    results: list[dict[str, Any]] = []
    started = time.monotonic()
    lanes: list[WorkerLane] = []
    lane_local = threading.local()
    lane_lock = threading.RLock()
    stopping = threading.Event()
    pending_verifications: list[dict[str, Any]] = []
    environment = dict(os.environ, PYTHONPATH=str(snapshot / 'snapshot' / 'src'),
                       AUTOSPIRE_DOTNET=config['dotnet'], DOTNET_PROCESSOR_COUNT='1')

    def check_running() -> None:
        if stopping.is_set():
            raise RuntimeError('batch cancelled')

    def lane(*, verification: bool = False) -> WorkerLane:
        with lane_lock:
            check_running()
            key = 'verification' if verification else 'build'
            current = getattr(lane_local, key, None)
            if current is None:
                current = WorkerLane([sys.executable, '-m', 'autospire.replay_next.worker',
                                      '--verification-lane' if verification else '--lane'],
                                     environment, output/'.lanes'/(uuid4().hex+'.log'))
                setattr(lane_local, key, current)
                lanes.append(current)
            return current

    def close_lanes(*, abort: bool = False) -> None:
        with lane_lock:
            if abort:
                stopping.set()
            for current in lanes:
                if abort:
                    current.cancel()
                else:
                    current.close()
            lanes.clear()

    def publish_package(destination: Path, package: dict[str, Any]) -> None:
        with lane_lock:
            check_running()
            atomic_json(destination, package)

    def publish_progress(phase: str) -> None:
        if on_progress:
            on_progress(dict(phase=phase, total=len(rows_to_run), completed=len(results),
                             verified=sum(r['verification_status'] == 'passed' for r in results),
                             victories=sum(r.get('native_result') == 'victory' for r in results),
                             prefixes=sum(r.get('end') == 'prefix' for r in results),
                             unpublished=sum('package' not in r for r in results),
                             reused=sum(bool(r.get('reused')) for r in results),
                             combats=sum(r.get('completed_combats', 0) for r in results)))

    # A fresh status must be visible even before the first slow worker finishes.
    atomic_json(output / 'status.json', dict(rows=[], summary=summarize([]), elapsed_seconds=0))
    publish_progress('running')

    def one(source: dict[str, Any]) -> dict[str, Any]:
        check_running()
        job_options = dict(options)
        if history_enabled:
            with history_lock:
                history = [successes[key] for key in sorted(successes)
                           if key != source['sha256']]
                job_options['initialization_history'] = history
                history_hash = hashlib.sha256(json.dumps(history, sort_keys=True).encode()).hexdigest()
                atomic_json(output / 'initialization-history' / (history_hash + '.json'), history)
        key = compile_identity(source, versions, job_options)
        destination = output / "packages" / source["run_hash"] / (key + ".json")
        if config["reuse"] and destination.exists():
            try:
                package = read_package(destination)
                if (package["compile_key"] == key
                        and package["verification"]["identity"] == verification_identity(versions)):
                    learn(package)
                    return source_report(source, package, reused=True) | {"package": str(destination)}
            except (OSError, ValueError, KeyError, TypeError):
                pass  # A broken/stale entry is never a successful cache hit.
        with tempfile.TemporaryDirectory(prefix="ir-worker-", dir=output) as directory:
            work = Path(directory)
            job: dict[str, Any] = dict(source=source, engine=str(snapshot / 'engine'), identities=versions,
                       compile_key=key, options=dict(job_options))
            if persistent:
                job['job_id'] = uuid4().hex
                job['options']['verify'] = False
            atomic_json(work / 'job.json', job)
            failure = None
            job_started = time.monotonic()
            if persistent:
                try:
                    lane().run(work/'job.json', job['job_id'], timeout=config['worker_timeout'])
                except TimeoutError:
                    failure = 'worker_timeout'
                except (OSError, ValueError, RuntimeError) as exc:
                    failure = f'worker_error: {exc}'
            else:
                with (work / "stderr.log").open("w") as stderr:
                    process = subprocess.Popen([sys.executable, "-m", "autospire.replay_next.worker",
                                                str(work / "job.json")], env=environment,
                                               stdout=subprocess.DEVNULL, stderr=stderr,
                                               start_new_session=True)
                    try:
                        code = process.wait(timeout=config["worker_timeout"])
                        if code:
                            failure = "worker_error: " + (work / "stderr.log").read_text()[-600:]
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                        failure = "worker_timeout"
            result_path = work / "result.json"
            row = json.loads(result_path.read_text()) if not failure and result_path.exists() else source_report(source,
                error=failure or "worker_error: no completed output")
            if persistent and not failure and (row.get('job_id') != job['job_id']
                                               or row.get('run_hash') != source['run_hash']):
                raise ValueError('worker result belongs to another source task')
            if not failure and (work / "package.json").exists():
                package = read_package(work / "package.json")
                if package["compile_key"] != key or package["verification"]["identity"] != verification_identity(versions):
                    raise ValueError("worker published a foreign verification identity")
                if persistent and config.get('verify'):
                    candidate = output/'.candidates'/(job['job_id']+'.json')
                    atomic_json(candidate, package)
                    with lane_lock:
                        pending_verifications.append(dict(source=source, candidate=str(candidate),
                            destination=str(destination), compile_key=key, options=job_options,
                            remaining=config['worker_timeout']-(time.monotonic()-job_started)))
                    row['compile_status'] = 'candidate'
                else:
                    publish_package(destination, package)
                    row["package"] = str(destination)
                    learn(package)
            if failure:
                row["worker_error"] = failure
            return dict(row)

    def verify_candidate(task: dict[str, Any]) -> dict[str, Any]:
        check_running()
        source = task['source']
        if task['remaining'] <= 0:
            return source_report(source, error='worker_timeout', worker_error='worker_timeout')
        with tempfile.TemporaryDirectory(prefix='ir-verify-', dir=output) as directory:
            work = Path(directory)
            job_id = uuid4().hex
            atomic_json(work/'job.json', dict(job_id=job_id, operation='verify', source=source,
                candidate=task['candidate'], engine=str(snapshot/'engine'), identities=versions,
                compile_key=task['compile_key'], options=task['options']))
            lane(verification=True).run(work/'job.json', job_id, timeout=task['remaining'])
            row = json.loads((work/'result.json').read_text())
            if row.get('job_id') != job_id or row.get('run_hash') != source['run_hash']:
                raise ValueError('verification result belongs to another source task')
            if (work/'package.json').exists():
                package = read_package(work/'package.json')
                if (package['compile_key'] != task['compile_key']
                        or package['verification']['identity'] != verification_identity(versions)
                        or not package['verification']['guarantees']['independent_replay']):
                    raise ValueError('verification worker published a foreign or unverified candidate')
                publish_package(Path(task['destination']), package)
                row['package'] = task['destination']
                learn(package)
            return dict(row)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=config["workers"]) as pool:
            pending = {}
            try:
                for source in rows_to_run:
                    pending[pool.submit(one, source)] = source
                for future in concurrent.futures.as_completed(pending):
                    source = pending[future]
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        results.append(source_report(source, error=f"worker_error: {type(exc).__name__}: {exc}"))
                    atomic_json(output / "status.json", dict(rows=results, summary=summarize(results),
                                                            elapsed_seconds=time.monotonic() - started))
                    publish_progress('running')
            except BaseException:
                stopping.set()
                for future in pending:
                    future.cancel()
                close_lanes(abort=True)
                raise
    finally:
        close_lanes()
    # All build process groups have exited before verification workers start.
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=config['workers']) as pool:
            checks = {}
            try:
                for task in pending_verifications:
                    checks[pool.submit(verify_candidate, task)] = task
                for future in concurrent.futures.as_completed(checks):
                    task = checks[future]
                    previous = next(row for row in results if row['run_hash'] == task['source']['run_hash'])
                    try:
                        verified = future.result()
                    except Exception as exc:
                        verified = source_report(task['source'], compile_status='candidate',
                            verification_status='failed', error=str(exc),
                            worker_error='worker_timeout' if isinstance(exc, TimeoutError) else 'worker_error')
                    verification_launches = verified.get('native_launches', 0)
                    verification_peak = verified.get('worker_memory_peak_bytes')
                    if verified.get('verification_status') != 'passed':
                        failed = verified
                        verified = dict(previous)
                        verified.update({key: failed[key] for key in (
                            'verification_status', 'error', 'failure_kind', 'worker_error',
                            'verification_seconds', 'elapsed_seconds', 'worker_pid') if key in failed})
                        verified['verification_status'] = 'failed'
                    verified['elapsed_seconds'] = (previous.get('elapsed_seconds', 0)
                                                   + verified.get('elapsed_seconds', 0))
                    verified['build_native_launches'] = previous.get('native_launches', 0)
                    verified['verification_native_launches'] = verification_launches
                    verified['native_launches'] = previous.get('native_launches', 0)+verification_launches
                    verified['worker_memory_peak_bytes'] = previous.get('worker_memory_peak_bytes')
                    verified['verification_worker_memory_peak_bytes'] = verification_peak
                    verified['verification_worker_pid'] = verified.pop('worker_pid', None)
                    verified['worker_pid'] = previous.get('worker_pid')
                    verified['process_reuse'] = previous.get('process_reuse')
                    results[results.index(previous)] = verified
                    atomic_json(output/'status.json', dict(rows=results, summary=summarize(results),
                                                           elapsed_seconds=time.monotonic()-started))
                    publish_progress('verifying')
            except BaseException:
                stopping.set()
                for future in checks:
                    future.cancel()
                close_lanes(abort=True)
                raise
    finally:
        close_lanes()
    report = dict(rows=sorted(results, key=lambda r: r["run_hash"]), summary=summarize(results),
                  elapsed_seconds=time.monotonic() - started)
    atomic_json(output / "status.json", report)
    publish_progress('complete')
    return report

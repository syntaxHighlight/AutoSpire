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

from monitoring.replay_ir_progress import ProgressCallback
from replay.artifacts import exists, read_json, write_json
from replay.compilation.heuristics import discover_successes, load_successes, package_success
from replay.jobs.lane import WorkerLane
from replay.jobs.report import source_report
from replay.jobs.runs import allocate_run
from replay.package import read_package
from replay.runtime import (
    compile_identity,
    identities,
    prepare_snapshot,
    provenance,
    validate_snapshot,
    verification_identity,
)
from replay.snapshot import atomic_json
from replay.source.manifest import check_inputs

RUN_FORMAT = "autospire-ir-batch-v1"
# These affect dispatch, diagnostics or reuse, not the meaning of completed rows.
RESUME_RUNTIME_KEYS = frozenset({
    'workers', 'worker_timeout', 'diagnostics', 'reuse', 'session_reuse',
    'cache_adjacent', 'probe_cache', 'snapshot_store',
})


def resume_identity(config: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in config.items() if key not in RESUME_RUNTIME_KEYS}


def build_report(row: dict[str, Any]) -> dict[str, Any]:
    """Batch output describes executed IR; independent audit records live separately."""
    return {key: value for key, value in row.items()
            if not key.startswith(('verification_', 'replay_'))}


def restore_pending(output: Path, rows: list[dict[str, Any]], sources: list[dict[str, Any]],
                    versions: dict[str, str], options: dict[str, Any], timeout: float) -> list[dict[str, Any]]:
    """Recover only persisted, unverified candidates; completed failures are not retried."""
    indexed = {source['run_hash']: source for source in sources}
    pending = []
    for row in rows:
        if row.get('compile_status') != 'candidate' or row.get('verification_status') != 'not_run':
            continue
        source = indexed[row['run_hash']]
        job_id = row['job_id']
        if not isinstance(job_id, str) or len(job_id) != 32 or any(c not in '0123456789abcdef' for c in job_id):
            raise ValueError('invalid persisted candidate job ID')
        candidate = output/'.candidates'/(job_id+'.json')
        package = read_package(candidate)
        recorded = package['program']['metadata']['source']
        if (recorded['id'] != source['run_hash'] or recorded['sha256'] != source['sha256']
                or package['verification']['identity'] != verification_identity(versions)):
            raise ValueError('persisted candidate does not belong to this source/runtime')
        key = package['compile_key']
        if not isinstance(key, str) or len(key) != 64 or any(c not in '0123456789abcdef' for c in key):
            raise ValueError('invalid persisted compile key')
        pending.append(dict(source=source, candidate=str(candidate),
            destination=str(output/'packages'/source['run_hash']/(key+'.json')),
            compile_key=key, options=dict(options),
            remaining=row.get('verification_remaining', timeout-row.get('elapsed_seconds', timeout))))
    return pending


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
    if config.get('output_mode', 'single') == 'runs':
        return check_inputs(config, root)
    if exists(marker) and read_json(marker).get("format") != RUN_FORMAT:
        raise ValueError("IR output must be isolated from the legacy replay runner")
    if output.exists() and not exists(marker) and any(p.name != ".run.lock" for p in output.iterdir()):
        raise ValueError("nonempty output has no IR batch identity")
    return check_inputs(config, root)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return dict(sources=len(rows), source_win_labels=sum(r.get("source_win_label") == 1 for r in rows),
                native_victories=sum(r.get("native_result") == "victory" for r in rows),
                native_deaths=sum(r.get("native_result") == "death" for r in rows),
                recording_exits=sum(r.get("end") == "recording_exit" for r in rows),
                executable_prefixes=sum(r.get("end") == "prefix" for r in rows),
                completed_combats=sum(r.get("completed_combats", 0) for r in rows),
                compile_statuses=dict(Counter(r["compile_status"] for r in rows)),
                errors=dict(Counter(r.get("error", "").split(":", 1)[0] for r in rows if r.get("error"))))


def run_batch(config: dict[str, Any], root: Path, *,
              on_progress: ProgressCallback | None = None, resume: bool = False) -> dict[str, Any]:
    # Match the existing runner's nonblocking directory-lock contract. Hold it
    # across validation, snapshot preparation and all shared report publication.
    config = config if resume else allocate_run(config)
    if config.get('verify'):
        raise ValueError('batch verification was removed; finalize legacy candidates before resuming')
    output = Path(config["output"])
    if output.resolve().is_relative_to(Path(config["engine"]).resolve()):
        raise ValueError("输出目录不能位于引擎目录内")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("输出目录已有运行中的任务") from error
        report = _run_locked(config, root, on_progress=on_progress, resume=resume)
        return dict(report, output=str(output), run_id=config.get('run_id'))


def _run_locked(config: dict[str, Any], root: Path, *,
                on_progress: ProgressCallback | None = None, resume: bool = False) -> dict[str, Any]:
    if on_progress:
        on_progress(dict(phase='checking'))
    inputs = check_batch(config, root)
    if on_progress:
        on_progress(dict(phase='snapshot', total=inputs['source_count']))
    output = Path(config["output"])
    versions = identities(Path(config["engine"]), dotnet=Path(config["dotnet"]))
    previous_run = read_json(output/'run.json') if resume else None
    previous_report = read_json(output/'status.json') if resume else None
    if previous_run is not None and (previous_run['identities'] != versions
                                    or previous_run['inputs'] != inputs
                                    or resume_identity(previous_run['config']) != resume_identity(config)):
        raise ValueError('resume requires unchanged runtime, inputs and replay semantics')
    # Keep the existing search budget; reserve a quarter for publication and
    # optional independent replay instead of searching until the hard deadline.
    options = dict(timeout=min(30, config["worker_timeout"]), search_limit=config["search_limit"],
                   time_budget=config["worker_timeout"] * 0.75, recovery=config["recovery"] == "auto",
                   reload_limit=config["reload_limit"], backtrack_limit=config["backtrack_limit"],
                   initialization=config.get("initialization", "off"))
    for key in ('session_reuse', 'cache_adjacent', 'probe_cache', 'replay_evidence_profile',
                'replay_wire_profile', 'search_reuse'):
        if config.get(key):
            options[key] = config[key]
    persistent = bool(config.get('session_reuse'))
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

    if previous_run is None:
        snapshot = prepare_snapshot(Path(config.get('snapshot_store') or output), Path(config["engine"]))
    else:
        # Continue the same frozen implementation even after compatible source edits.
        snapshot = Path(previous_run['snapshot'])
        validate_snapshot(snapshot)
    if previous_run is None:
        write_json(output / "run.json", dict(format=RUN_FORMAT, snapshot=str(snapshot),
                                         identities=versions, provenance=provenance(), options=options,
                                         config=config, inputs=inputs,
                                         source_count=inputs["source_count"]))
    rows_to_run = [row for manifest in inputs["manifests"].values() for row in manifest["runs"]]
    results: list[dict[str, Any]] = previous_report['rows'] if previous_report else []
    started = time.monotonic() - (previous_report.get('elapsed_seconds', 0) if previous_report else 0)
    lanes: list[WorkerLane] = []
    lane_local = threading.local()
    lane_lock = threading.RLock()
    stopping = threading.Event()
    pending_verifications: list[dict[str, Any]] = []
    if resume:
        pending_verifications = restore_pending(output, results, rows_to_run, versions, options, config['worker_timeout'])
        completed = {row['run_hash'] for row in results}
        rows_to_run = [source for source in rows_to_run if source['run_hash'] not in completed]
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
                current = WorkerLane([sys.executable, '-m', 'replay.jobs.worker',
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
            write_json(destination, package)

    def publish_progress(phase: str) -> None:
        if on_progress:
            on_progress(dict(phase=phase, total=inputs['source_count'], completed=len(results),
                             victories=sum(r.get('native_result') == 'victory' for r in results),
                             prefixes=sum(r.get('end') == 'prefix' for r in results),
                             unpublished=sum('package' not in r for r in results),
                             reused=sum(bool(r.get('reused')) for r in results),
                             combats=sum(r.get('completed_combats', 0) for r in results)))

    # A fresh status must be visible even before the first slow worker finishes.
    if not resume:
        write_json(output / 'status.json', dict(rows=[], summary=summarize([]), elapsed_seconds=0))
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
                write_json(output / 'initialization-history' / (history_hash + '.json'), history)
        key = compile_identity(source, versions, job_options)
        destination = output / "packages" / source["run_hash"] / (key + ".json")
        if config["reuse"] and exists(destination):
            try:
                package = read_package(destination)
                if (package["compile_key"] == key
                        and package["verification"]["identity"] == verification_identity(versions)):
                    learn(package)
                    return build_report(source_report(source, package, reused=True)) | {"package": str(destination)}
            except (OSError, ValueError, KeyError, TypeError):
                pass  # A broken/stale entry is never a successful cache hit.
        with tempfile.TemporaryDirectory(prefix="ir-worker-", dir=output) as directory:
            work = Path(directory)
            job: dict[str, Any] = dict(source=source, engine=str(snapshot / 'engine'), identities=versions,
                       snapshot_identity=snapshot.name,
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
                    process = subprocess.Popen([sys.executable, "-m", "replay.jobs.worker",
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
                    write_json(candidate, package)
                    row['verification_remaining'] = config['worker_timeout']-(time.monotonic()-job_started)
                    with lane_lock:
                        pending_verifications.append(dict(source=source, candidate=str(candidate),
                            destination=str(destination), compile_key=key, options=job_options,
                            remaining=row['verification_remaining']))
                    row['compile_status'] = 'candidate'
                else:
                    publish_package(destination, package)
                    row["package"] = str(destination)
                    learn(package)
            if failure:
                row["worker_error"] = failure
            return build_report(row)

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
                snapshot_identity=snapshot.name,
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
                        results.append(build_report(source_report(source, error=f"worker_error: {type(exc).__name__}: {exc}")))
                    write_json(output / "status.json", dict(rows=results, summary=summarize(results),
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
                    write_json(output/'status.json', dict(rows=results, summary=summarize(results),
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
    write_json(output / "status.json", report)
    publish_progress('complete')
    return report

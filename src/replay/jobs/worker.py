"""A disposable source worker; its parent owns the process-group deadline."""

import json
import os
import resource
import sys
import time
from pathlib import Path

from game.engine import EngineClient
from replay.jobs.report import source_report
from replay.package import make_package, read_package
from replay.playback.host import ReplayEngineHost
from replay.runtime import identities, validate_snapshot, verification_identity
from replay.snapshot import atomic_json


def execute_job(job_path: Path, host: ReplayEngineHost | None = None) -> int:
    job = json.loads(job_path.read_text())
    from replay.compilation.compiler import (
        CompilationError,
        VerificationError,
        compile_replay,
        verification_failure,
    )

    started = time.monotonic()
    native_launches_before = EngineClient.process_launches
    source = job["source"]
    report = source_report(source)
    try:
        engine = Path(job["engine"])
        if 'snapshot_identity' in job:
            if validate_snapshot(engine.parent) != job['snapshot_identity']:
                raise ValueError('worker snapshot identity changed')
        versions = identities(engine)
        if versions != job["identities"]:
            raise ValueError("worker snapshot or engine identity changed")
        options = dict(job['options'])
        options.pop('session_reuse', None)
        if host is not None and options.get('verify'):
            raise ValueError('persistent build lanes require a separate verification phase')
        if host is not None:
            options['host'] = host
        if job.get('operation') == 'verify':
            from replay.playback.verification import verify_program

            package = read_package(Path(job['candidate']))
            if (package['compile_key'] != job['compile_key']
                    or package['verification']['identity'] != verification_identity(versions)):
                raise ValueError('verification candidate identity mismatch')
            report = source_report(source, package)
            verify_started = time.monotonic()
            try:
                verify_program(package['program'], engine, timeout=options.get('timeout', 30),
                               expected_digest=package['verification']['digest'],
                               cache_adjacent=options.get('cache_adjacent', False),
                               replay_wire_profile=options.get('replay_wire_profile', 'full'))
            except Exception as exc:
                report["verification_seconds"] = time.monotonic()-verify_started
                raise verification_failure(exc) from exc
            package['verification']['guarantees']['independent_replay'] = True
            package['compilation']['timings']['verification'] = time.monotonic()-verify_started
            atomic_json(job_path.parent / "package.json", package)
            report = source_report(source, package)
        else:
            result = compile_replay(source, engine, **options)
            if "program" in result:
                package = make_package(result, versions, job["compile_key"])
                atomic_json(job_path.parent / "package.json", package)
                report = source_report(source, package)
            else:
                report.update(error=result["error"], search_attempts=result["search_attempts"],
                              compile_seconds=result["timings"]["compile"], failure_at=result["at"],
                              failure_kind=result["failure_kind"], search_backtracks=result["search_backtracks"],
                              search_trace=result.get('search_trace', []))
                if 'search_reuse' in result:
                    report['search_reuse'] = result['search_reuse']
    except VerificationError as exc:
        report.update(compile_status="candidate", verification_status="failed", failure_kind=exc.failure_kind, error=str(exc))
    except CompilationError as exc:
        report.update(compile_status="rejected", failure_kind="source", error=str(exc))
    except Exception as exc:
        report.update(error=f"{type(exc).__name__}: {exc}", failure_kind="infrastructure")
    report["elapsed_seconds"] = time.monotonic() - started
    report["native_launches"] = EngineClient.process_launches-native_launches_before
    if 'job_id' in job:
        report.update(job_id=job['job_id'], worker_pid=os.getpid(),
                      worker_memory_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                      * (1 if sys.platform == "darwin" else 1024))
    if host is not None:
        report['process_reuse'] = dict(launches=host.launches, hits=host.hits,
                                       retirements=host.retirements, events=list(host.events))
    atomic_json(job_path.parent / "result.json", report)
    return 0


def lane_main(*, verification: bool = False) -> int:
    host: ReplayEngineHost | None = None
    try:
        for line in sys.stdin:
            task = json.loads(line)
            job_path = Path(task['job_path']).resolve()
            job = json.loads(job_path.read_text())
            if not isinstance(task.get('job_id'), str) or job.get('job_id') != task['job_id']:
                raise ValueError('worker job ownership mismatch')
            engine = Path(job['engine']).resolve()
            if verification != (job.get('operation') == 'verify'):
                raise ValueError('worker lane operation mismatch')
            if host is None and not verification:
                host = ReplayEngineHost(engine, reuse=True, timeout=job['options'].get('timeout', 30),
                                        replay_wire_profile=job['options'].get('replay_wire_profile', 'full'))
            elif host is not None and engine != host.engine:
                raise ValueError('worker lane cannot switch engine snapshots')
            execute_job(job_path, host)
            print(json.dumps(dict(job_id=task['job_id'], job_path=str(job_path),
                                  worker_pid=os.getpid())), flush=True)
    finally:
        if host is not None:
            host.close()
    return 0


def main() -> int:
    if sys.argv[1] in {'--lane', '--verification-lane'}:
        return lane_main(verification=sys.argv[1] == '--verification-lane')
    return execute_job(Path(sys.argv[1]))


if __name__ == "__main__":
    raise SystemExit(main())

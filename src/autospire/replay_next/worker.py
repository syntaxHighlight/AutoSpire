"""A disposable source worker; its parent owns the process-group deadline."""

import json
import sys
import time
from pathlib import Path

from autospire.replay_next.artifacts import atomic_json, identities, make_package, source_report


def main() -> int:
    job_path = Path(sys.argv[1])
    job = json.loads(job_path.read_text())
    from autospire.replay_next.compiler import CompilationError, VerificationError, compile_replay

    started = time.monotonic()
    source = job["source"]
    report = source_report(source)
    try:
        engine = Path(job["engine"])
        versions = identities(engine)
        if versions != job["identities"]:
            raise ValueError("worker snapshot or engine identity changed")
        result = compile_replay(source, engine, **job["options"])
        if "program" in result:
            package = make_package(result, versions, job["compile_key"])
            atomic_json(job_path.parent / "package.json", package)
            report = source_report(source, package)
        else:
            report.update(error=result["error"], search_attempts=result["search_attempts"],
                          compile_seconds=result["timings"]["compile"], failure_at=result["at"],
                          failure_kind=result["failure_kind"], search_backtracks=result["search_backtracks"],
                          search_trace=result.get('search_trace', []))
    except VerificationError as exc:
        report.update(compile_status="candidate", verification_status="failed", failure_kind=exc.failure_kind, error=str(exc))
    except CompilationError as exc:
        report.update(compile_status="rejected", failure_kind="source", error=str(exc))
    except Exception as exc:
        report.update(error=f"{type(exc).__name__}: {exc}", failure_kind="infrastructure")
    report["elapsed_seconds"] = time.monotonic() - started
    atomic_json(job_path.parent / "result.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

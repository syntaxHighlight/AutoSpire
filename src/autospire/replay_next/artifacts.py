"""Content-bound verification and single-file atomic IR publication."""

import fcntl
import importlib.metadata
import json
import os
import platform
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from jsonschema import ValidationError  # type: ignore[import-untyped]

from autospire.game.runtime import RUNTIME_MANIFEST_VERSION, runtime_files
from autospire.replay.snapshot import copy_files, file_hash
from autospire.replay_next.ir import validate_program
from autospire.replay_next.verification import digest, verify_program

PACKAGE_FORMAT = "autospire-executed-ir-v3"
LEGACY_PACKAGE_FORMAT = "autospire-verified-ir-v2"
RECORD_PROTOCOL = "autospire-replay-records-v3"
_ROOT = Path(__file__).resolve().parents[1]
CODE = dict(
    compiler=("replay_next/compiler.py", "replay_next/scheduling.py", "replay_next/pruning.py", "replay_next/heuristics.py",
              "replay_next/initialization.py", "replay_next/probe_cache.py", "replay_next/budget.py", "replay_next/candidates.py",
              "replay_next/crystal.py", "replay_next/crystal_bitmap.py", "replay_next/crystal_rewards.py",
              "replay_next/compilation/session.py", "replay_next/compilation/actions.py",
              "replay_next/compilation/combat.py", "replay_next/search_state.py", "replay_next/search_cache.py",
              "replay_next/search_reuse.py",
              "replay_next/alignment.py", "replay_next/recovery.py", "replay_next/preparation.py",
              "replay_next/source_names.py", "replay_next/title_aliases.json",
              "replay/evidence/source_inputs.py", "replay/evidence/source_ending.py",
              "replay/profiles.py", "replay/validation/admission.py",
              "replay/validation/compatibility.py", "game/automatic.py"),
    executor=("replay_next/execution.py", "replay_next/host.py", "replay_next/artifacts.py", "replay/snapshot.py",
              "game/actions.py", "game/engine.py", "game/wire.py", "game/diagnostics.py", "game/runtime.py",
              "game/replay_wire.py"),
    policy=("replay_next/ir.py", "replay_next/verification.py"),
    worker=("replay_next/worker.py", "replay_next/lane.py"),
)


def source_files(paths: tuple[str, ...]) -> dict[str, Path]:
    files = {_ROOT / p for p in paths}
    for path in tuple(files):
        files.update(parent / "__init__.py" for parent in path.parents
                     if parent.is_relative_to(_ROOT) and (parent / "__init__.py").is_file())
    return {str(p.relative_to(_ROOT)): p for p in sorted(files)}


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".publish-", suffix=".tmp", delete=False) as stream:
            temporary = stream.name
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def identities(engine: Path, *, dotnet: Path | None = None) -> dict[str, str]:
    dotnet = dotnet or Path(os.environ.get("AUTOSPIRE_DOTNET") or shutil.which("dotnet") or "dotnet")
    code = {key: digest({p: file_hash(source) for p, source in source_files(paths).items()})
            for key, paths in CODE.items()}
    try:
        solver = importlib.metadata.version('z3-solver')
    except importlib.metadata.PackageNotFoundError:
        solver = 'unavailable'  # Playback does not need the compiler's solver installation.
    code['compiler'] = digest([code['compiler'], code.pop('worker'), solver])
    return dict(
        **code,
        engine_manifest=RUNTIME_MANIFEST_VERSION,
        engine=digest(dict(version=RUNTIME_MANIFEST_VERSION,
                           files={p: file_hash(source) for p, source in runtime_files(engine).items()})),
        protocol=RECORD_PROTOCOL,
        environment=digest({"python": platform.python_version(),
                            "jsonschema": importlib.metadata.version("jsonschema"),
                            "dotnet": file_hash(dotnet)}),
    )


def prepare_snapshot(output: Path, engine: Path) -> Path:
    """Freeze the worker's declared dependencies, independent of run configuration."""
    if output.resolve().is_relative_to(engine.resolve()):
        raise ValueError('snapshot store cannot be inside the engine directory')
    files = {"snapshot/src/autospire/" + p: source
             for p, source in source_files(sum(CODE.values(), ())).items()}
    files.update({"engine/" + p: source for p, source in runtime_files(engine).items()})
    fingerprints = {p: file_hash(source) for p, source in files.items()}
    snapshot = output / "snapshots" / digest(fingerprints)
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    with (snapshot.parent / (snapshot.name + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _publish_snapshot(snapshot, files, fingerprints)
    return snapshot


def _publish_snapshot(snapshot: Path, files: dict[str, Path], fingerprints: dict[str, str]) -> None:
    if snapshot.exists():
        if ({"engine/" + p for p in runtime_files(snapshot / "engine")}
                != {p for p in fingerprints if p.startswith("engine/")}
                or json.loads((snapshot / "snapshot.json").read_text()) != fingerprints
                or any(file_hash(snapshot / p) != sha for p, sha in fingerprints.items())):
            raise ValueError("frozen runtime files changed")
    else:
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".prepare-", dir=snapshot.parent) as temporary:
            staging = Path(temporary) / "ready"
            if copy_files(staging, files) != fingerprints:
                raise ValueError("runtime files changed while freezing")
            atomic_json(staging / "snapshot.json", fingerprints)
            staging.replace(snapshot)


def source_report(source: dict[str, Any], package: dict[str, Any] | None = None,
                  *, reused: bool = False, **updates: Any) -> dict[str, Any]:
    report = dict(run_hash=source["run_hash"], source_win_label=source.get("win"),
                  compile_status="failed", verification_status="not_run", replay_status="not_run",
                  native_result=None, completed_combats=0, actions=0,
                  external_actions=0, automatic_actions=0, search_attempts=0, reused=reused, native_launches=0,
                  failure_at=None, failure_kind=None, search_backtracks=0,
                  compile_seconds=0, verification_seconds=0, replay_seconds=0, elapsed_seconds=0)
    if package is not None:
        end, verified, compilation = (package["program"]["metadata"]["end"], package["verification"],
                                      package["compilation"])
        kind = end["kind"]
        report.update(compile_status="partial" if kind == "prefix" else "complete",
                      verification_status="passed" if verified["guarantees"]["independent_replay"] else "not_run",
                      native_result=verified["native_result"],
                      end=kind, coverage=end["at"], actions=verified["actions"],
                      external_actions=verified["external_actions"],
                      automatic_actions=verified["automatic_actions"],
                      completed_combats=verified["completed_combats"], error=compilation["error"],
                      search_attempts=compilation["search_attempts"], failure_at=compilation["failure_at"],
                      failure_kind=compilation.get("failure_kind"),
                      search_backtracks=compilation.get("search_backtracks", 0))
        if 'search_reuse' in compilation:
            report['search_reuse'] = compilation['search_reuse']
        if not reused:
            report.update(compile_seconds=compilation["timings"]["compile"],
                          verification_seconds=compilation["timings"]["verification"])
    return report | updates


def compile_identity(source: dict[str, Any], versions: dict[str, str],
                     options: dict[str, Any]) -> str:
    return digest({"source": {k: v for k, v in source.items() if k != "path"},
                   "compiler": versions["compiler"], "execution": verification_identity(versions),
                   "options": options})


def verification_identity(versions: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in versions.items() if k != "compiler"}


def verification_key(program: dict[str, Any], versions: dict[str, str]) -> str:
    return digest({"ir": digest(program), "verification": verification_identity(versions)})


def export_identity(package: dict[str, Any], exporter: str, options: dict[str, Any]) -> str:
    """Future exporters own their version/options; they do not change the IR cache."""
    return digest({"verification": package["verification"]["key"],
                   "records": RECORD_PROTOCOL, "exporter": exporter, "options": options})


def make_package(result: dict[str, Any], versions: dict[str, str], key: str) -> dict[str, Any]:
    if result.get("validation") not in (
            dict(structure=True, native_actions=True, independent_replay=True),
            dict(structure=True, native_actions=True, independent_replay=False)):
        raise ValueError("only natively executed IR can be packaged")
    if result.get("operation_completed") is not True:
        raise ValueError("cannot package an incomplete native operation")
    program = result["program"]
    validate_program(program)
    return dict(format=PACKAGE_FORMAT, program=program, ir_sha256=digest(program), compile_key=key,
                compilation={k: result[k] for k in ("status", "error", "failure_at", "search_attempts", "timings",
                                                    "discarded_attempts", "preparation", "search_backtracks", "failure_kind",
                                                    "search_failures", "search_trace", "reload_attempts",
                                                    "search_reuse") if k in result},
                verification=dict(key=verification_key(program, versions),
                                  identity=verification_identity(versions),
                                  digest=result["digest"], guarantees=result["validation"],
                                  completed_combats=result["completed_combats"],
                                  actions=result["actions"], native_result=result["native_result"],
                                  external_actions=result["external_actions"],
                                  automatic_actions=result["automatic_actions"]))


def read_package(path: Path) -> dict[str, Any]:
    package: dict[str, Any] = json.loads(path.read_text())
    if package.get("format") not in (PACKAGE_FORMAT, LEGACY_PACKAGE_FORMAT):
        raise ValueError("unsupported IR package")
    if digest(package["program"]) != package.get("ir_sha256"):
        raise ValueError("IR content hash mismatch")
    try:
        validate_program(package["program"])
    except ValidationError as exc:
        raise ValueError("IR structure invalid: " + exc.message) from exc
    verification = package["verification"]
    if verification["key"] != verification_key(package["program"], verification["identity"]):
        raise ValueError("verification identity mismatch")
    guarantees = verification.get("guarantees")
    if guarantees not in (dict(structure=True, native_actions=True, independent_replay=True),
                          dict(structure=True, native_actions=True, independent_replay=False)):
        raise ValueError("package has no native execution evidence")
    if package['format'] == LEGACY_PACKAGE_FORMAT and not guarantees['independent_replay']:
        raise ValueError("legacy package is not independently verified")
    return package


def replay_package(path: Path, engine: Path, *, timeout: float = 30,
                   retain_observations: bool = True) -> dict[str, Any]:
    package = read_package(path)
    versions = identities(engine)
    if package["verification"]["identity"] != verification_identity(versions):
        raise ValueError("IR verification cache is stale for this engine/executor/policy")
    started = time.monotonic()
    result = verify_program(package["program"], engine, timeout=timeout,
                            retain_observations=retain_observations)
    if result["digest"] != package["verification"]["digest"]:
        raise ValueError("independent playback digest mismatch")
    return result | {"replay_status": "passed", "replay_seconds": time.monotonic() - started}


def revalidate_package(path: Path, engine: Path, *, output: Path | None = None,
                       timeout: float = 30) -> dict[str, Any]:
    """Refresh verification independently of compilation or source availability."""
    package = read_package(path)
    versions = identities(engine)
    started = time.monotonic()
    result = verify_program(package["program"], engine, timeout=timeout, retain_observations=False)
    if result["digest"] != package["verification"]["digest"]:
        raise ValueError("independent playback digest mismatch")
    package["verification"].update(identity=verification_identity(versions),
                                   key=verification_key(package["program"], versions))
    package["verification"]["guarantees"]["independent_replay"] = True
    if output is not None:
        atomic_json(output, package)
    return dict(verification_status="passed", verification_key=package["verification"]["key"],
                verification_seconds=time.monotonic() - started,
                completed_combats=result["completed_combats"], actions=result["actions"],
                external_actions=result["external_actions"],
                automatic_actions=result["automatic_actions"])

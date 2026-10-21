"""Fingerprint and freeze the code and engine used by replay jobs."""

import fcntl
import importlib.metadata
import json
import os
import platform
import shutil
import tempfile
from pathlib import Path
from typing import Any

from game.runtime import RUNTIME_MANIFEST_VERSION, runtime_files
from replay.playback.verification import digest
from replay.snapshot import atomic_json, copy_files, file_hash

RECORD_PROTOCOL = "autospire-replay-records-v3"
_ROOT = Path(__file__).resolve().parents[1]
CODE = dict(
    compiler=("replay/compilation/compiler.py", "replay/compilation/scheduling.py", "replay/compilation/pruning.py", "replay/compilation/heuristics.py",
              "replay/compilation/initialization.py", "replay/compilation/colorless.py", "replay/compilation/probe_cache.py", "replay/compilation/budget.py", "replay/compilation/candidates.py",
              "replay/compilation/crystal.py", "replay/compilation/crystal_bitmap.py", "replay/compilation/crystal_rewards.py",
              "replay/compilation/session.py", "replay/compilation/actions.py",
              "replay/compilation/combat.py", "replay/compilation/search_state.py", "replay/compilation/search_cache.py",
              "replay/compilation/search_reuse.py",
              "replay/compilation/alignment.py", "replay/compilation/recovery.py", "replay/compilation/preparation.py",
              "replay/compilation/source_names.py", "replay/compilation/title_aliases.json",
              "replay/source/loading.py", "replay/source/storage.py", "replay/source/receipts.py", "replay/source/ending.py",
              "replay/source/profiles.py", "replay/source/admission.py",
              "replay/source/version.py", "game/automatic.py"),
    executor=("replay/playback/execution.py", "replay/playback/host.py", "replay/package.py", "replay/playback/package.py", "replay/playback/isolated.py",
              "replay/runtime.py", "replay/snapshot.py", "replay/artifacts.py",
              "game/actions.py", "game/action_structure.py", "game/engine.py", "game/wire.py", "game/diagnostics.py", "game/runtime.py",
              "game/replay_wire.py"),
    policy=("replay/ir.py", "replay/playback/verification.py"),
    worker=("replay/jobs/report.py", "replay/jobs/worker.py", "replay/jobs/lane.py"),
)


def source_files(paths: tuple[str, ...]) -> dict[str, Path]:
    files = {_ROOT / p for p in paths}
    for path in tuple(files):
        files.update(parent / "__init__.py" for parent in path.parents
                     if parent.is_relative_to(_ROOT) and (parent / "__init__.py").is_file())
    return {str(p.relative_to(_ROOT)): p for p in sorted(files)}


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
    files = {"snapshot/src/" + p: source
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

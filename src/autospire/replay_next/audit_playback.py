"""Private frozen-runtime audit worker and its bounded subprocess transport.

Keep top-level imports stdlib-only: this file is executed against older frozen
runtimes which do not contain the current audit/reporting modules.
"""

import argparse
import ast
import hashlib
import importlib.abc
import importlib.util
import inspect
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import FrameType, ModuleType
from typing import Any


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _legacy_inputs(raw: dict[str, Any], engine: Path) -> set[Path] | None:
    """Authorize compatibility only for a byte-verified, content-addressed snapshot."""
    identity = raw.get('verification', {}).get('identity', {})
    if not identity or 'engine_manifest' in identity:
        return None
    root = engine.resolve().parent
    manifest = json.loads((root / 'snapshot.json').read_text())
    if not isinstance(manifest, dict) or _canonical_hash(manifest) != root.name:
        raise ValueError('invalid legacy snapshot manifest')
    for name, digest in manifest.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or str(relative) != name:
            raise ValueError('invalid legacy snapshot path')
        path = root / relative
        if not path.resolve().is_relative_to(root):
            raise ValueError('legacy snapshot path escapes snapshot')
        if name.startswith('snapshot/src/') and name.endswith('.py'):
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError('legacy frozen source changed')
    engine_hashes = {name.removeprefix('engine/'): digest for name, digest in manifest.items()
                     if name.startswith('engine/')}
    if _canonical_hash(engine_hashes) != identity.get('engine'):
        raise ValueError('legacy engine manifest does not match package')
    budget = root / 'snapshot/src/autospire/replay_next/budget.py'
    if str(budget.relative_to(root)) not in manifest:
        raise ValueError('legacy budget is not declared')
    definitions = [node for node in ast.parse(budget.read_text()).body
                   if isinstance(node, ast.ClassDef) and node.name == 'BudgetExceeded']
    if len(definitions) != 1:
        raise ValueError('unsupported legacy budget exception')
    definition = definitions[0]
    if (definition.decorator_list or definition.keywords or len(definition.bases) != 1
            or not isinstance(definition.bases[0], ast.Name) or definition.bases[0].id != 'ValueError'
            or len(definition.body) != 1 or not isinstance(definition.body[0], ast.Pass)):
        raise ValueError('unsupported legacy budget exception')
    return {(root / name).resolve() for name in manifest
            if name.startswith('engine/') and name.endswith(('.jsonl', '.jsonl.gz'))}


class _LegacyExceptionLoader(importlib.abc.Loader):
    """Do not execute any statement or expose any search counter from old budget."""
    def create_module(self, spec: Any) -> None:
        return None

    def exec_module(self, module: ModuleType) -> None:
        module.__dict__['BudgetExceeded'] = type('BudgetExceeded', (ValueError,), {'__module__': module.__name__})


def isolated_replay(package_path: Path, engine: Path) -> dict[str, Any]:
    raw = json.loads(package_path.read_text())
    portable = raw.get("format") in {"autospire-verified-ir-v2", "autospire-executed-ir-v3"}
    legacy_logs = _legacy_inputs(raw, engine) if portable else None
    identity_active = False
    identity_code: Any = None
    hash_code: Any = None
    # Install guards before importing playback. The subprocess receives only IR,
    # engine and frozen Python code; source logs and search are forbidden.
    class NoCompiler(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
            if fullname == 'autospire.replay_next.budget' and legacy_logs is not None:
                return importlib.util.spec_from_loader(fullname, _LegacyExceptionLoader())
            if portable and fullname.startswith(("autospire.game.automatic", "autospire.game.observation",
                                                  "autospire.encoding", "autospire.policy", "autospire.training",
                                                  "autospire.replay_next.projection")):
                raise RuntimeError("forbidden playback import: " + fullname)
            if fullname.startswith(("autospire.replay.execution", "autospire.replay_next.compiler", "autospire.replay_next.compilation",
                                    "autospire.replay_next.budget", "autospire.replay_next.alignment",
                                    "autospire.replay_next.candidates", "autospire.replay_next.source_names",
                                    "autospire.replay_next.recovery", "autospire.replay_next.preparation",
                                    "autospire.replay_next.crystal", "autospire.replay_next.scheduling",
                                    "autospire.replay_next.initialization", "autospire.replay_next.probe_cache",
                                    "autospire.replay_next.heuristics", "autospire.replay_next.search_state",
                                    "autospire.replay_next.search_cache",
                                    "autospire.replay_next.search_reuse", "z3")):
                raise RuntimeError("forbidden playback import: " + fullname)

    def deny_sources(event: str, args: tuple[Any, ...]) -> None:
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            if os.fsdecode(args[0]).endswith((".jsonl", ".jsonl.gz")):
                if identity_active and legacy_logs is not None and Path(os.fsdecode(args[0])).resolve() in legacy_logs:
                    flags = args[2]
                    if not flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                        frame: FrameType | None = sys._getframe()
                        codes = set()
                        while frame is not None:
                            codes.add(frame.f_code)
                            frame = frame.f_back
                        if identity_code in codes and hash_code in codes:
                            return
                raise RuntimeError("source log access during isolated playback")

    sys.meta_path.insert(0, NoCompiler())
    sys.addaudithook(deny_sources)
    from autospire.replay_next.artifacts import read_package, replay_package

    package = read_package(package_path)
    # Old immutable snapshots predate this memory-saving option and remain auditable.
    options = ({'retain_observations': False}
               if 'retain_observations' in inspect.signature(replay_package).parameters else {})
    if legacy_logs is not None:
        from autospire.replay_next import artifacts
        original_identities = artifacts.identities
        identity_code = original_identities.__code__
        hash_code = getattr(artifacts, 'file_hash').__code__
        frozen_source = engine.resolve().parent / 'snapshot/src'
        if not all(Path(code.co_filename).resolve().is_relative_to(frozen_source)
                   for code in (identity_code, hash_code)):
            raise ValueError('legacy identity implementation is not frozen')

        def checked_identities(*args: Any, **kwargs: Any) -> Any:
            nonlocal identity_active
            identity_active = True
            try:
                return original_identities(*args, **kwargs)
            finally:
                identity_active = False

        artifacts.identities = checked_identities
        try:
            result = replay_package(package_path, engine, **options)
        finally:
            artifacts.identities = original_identities
    else:
        result = replay_package(package_path, engine, **options)
    if portable:
        return dict(status=result['replay_status'], seconds=result['replay_seconds'],
                    digest=result['digest'], completed_combats=result['completed_combats'],
                    actual_actions=result['actions'], external_actions=result['external_actions'],
                    automatic_actions=result['automatic_actions'], native_result=result['native_result'],
                    record_protocol='autospire-replay-records-v3',
                    records=result['records'], actions=[], boundaries=[])
    instructions = package["program"]["instructions"]

    def metadata(record: dict[str, Any], key: str) -> Any:
        if key in record:
            return record[key]
        if package['program'].get('automatic_policy') is not None:
            raise ValueError('automatic replay record is missing bound metadata: ' + key)
        # Historical immutable runtimes emitted one record per instruction.
        return instructions[record['order']][key]

    return dict(status=result["replay_status"], seconds=result["replay_seconds"],
                digest=result["digest"], completed_combats=result["completed_combats"],
                actual_actions=result['actions'],
                external_actions=result.get('external_actions', result['actions']),
                automatic_actions=result.get('automatic_actions', 0),
                actions=[dict(at=r["at"], command=r["command"],
                              guard=metadata(r, 'guard'))
                         for r in result["records"] if r.get("supervised")],
                boundaries=[dict(at=r["at"], facts={k: r["facts"][k] for k in (
                    "act", "floor", "hp", "max_hp", "gold", "decision", "combat_result", "victory")},
                    compared=list(metadata(r, 'expected')),
                    uncompared=metadata(r, 'uncompared'))
                            for r in result["records"]
                            if r["kind"] == "checkpoint" and not r.get("abandoned")])



def run_isolated_replay(package: Path, snapshot: Path, *, dotnet: str,
                        timeout: float) -> dict[str, Any]:
    started = time.monotonic()
    environment = dict(os.environ, PYTHONPATH=str(snapshot / 'snapshot/src'),
                       AUTOSPIRE_DOTNET=dotnet)
    process = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), '--play', str(package),
         '--engine', str(snapshot / 'engine')], env=environment,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        return dict(status='failed', error='isolated replay timeout',
                    seconds=time.monotonic() - started, process_seconds=time.monotonic() - started)
    try:
        result = json.loads(stdout)
    except ValueError:
        result = dict(status='failed', error=stderr[-2000:] or 'isolated worker returned no JSON')
    if not isinstance(result, dict):
        result = dict(status='failed', error='isolated worker returned invalid JSON')
    if process.returncode or result.get('status') != 'passed':
        result.update(status='failed', error=result.get('error') or stderr[-2000:] or 'isolated worker failed')
        result.pop('actions', None)
        result.pop('boundaries', None)
    result.setdefault('seconds', time.monotonic() - started)
    result['process_seconds'] = time.monotonic() - started
    return dict(result)


def _play_main() -> int:
    parser = argparse.ArgumentParser(description='Isolated IR playback worker')
    parser.add_argument('--play', type=Path, required=True)
    parser.add_argument('--engine', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    try:
        result = isolated_replay(args.play, args.engine)
    except Exception as exc:
        result = dict(status='failed', error=f'{type(exc).__name__}: {exc}',
                      seconds=time.monotonic() - started,
                      at=getattr(exc, 'at', None),
                      verified_instructions=getattr(exc, 'verified_instructions', None))
    print(json.dumps(result))
    return 0 if result['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(_play_main())

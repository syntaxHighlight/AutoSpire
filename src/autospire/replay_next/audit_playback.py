"""Private frozen-runtime audit worker and its bounded subprocess transport.

Keep top-level imports stdlib-only: this file is executed against older frozen
runtimes which do not contain the current audit/reporting modules.
"""

import argparse
import importlib.abc
import inspect
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def isolated_replay(package_path: Path, engine: Path) -> dict[str, Any]:
    portable = json.loads(package_path.read_text()).get("format") in {"autospire-verified-ir-v2", "autospire-executed-ir-v3"}
    # Install guards before importing playback. The subprocess receives only IR,
    # engine and frozen Python code; source logs and search are forbidden.
    class NoCompiler(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
            if portable and fullname.startswith(("autospire.game.automatic", "autospire.game.observation",
                                                  "autospire.encoding", "autospire.policy", "autospire.training",
                                                  "autospire.replay_next.projection")):
                raise RuntimeError("forbidden playback import: " + fullname)
            if fullname.startswith(("autospire.replay.execution", "autospire.replay_next.compiler", "autospire.replay_next.compilation",
                                    "autospire.replay_next.budget", "autospire.replay_next.alignment",
                                    "autospire.replay_next.candidates", "autospire.replay_next.source_names",
                                    "autospire.replay_next.recovery", "autospire.replay_next.preparation",
                                    "autospire.replay_next.crystal", "z3")):
                raise RuntimeError("forbidden playback import: " + fullname)

    def deny_sources(event: str, args: tuple[Any, ...]) -> None:
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            if os.fsdecode(args[0]).endswith((".jsonl", ".jsonl.gz")):
                raise RuntimeError("source log access during isolated playback")

    sys.meta_path.insert(0, NoCompiler())
    sys.addaudithook(deny_sources)
    from autospire.replay_next.artifacts import read_package, replay_package

    package = read_package(package_path)
    # Old immutable snapshots predate this memory-saving option and remain auditable.
    options = ({'retain_observations': False}
               if 'retain_observations' in inspect.signature(replay_package).parameters else {})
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

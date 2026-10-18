"""Private frozen-runtime audit worker and its bounded subprocess transport.

Keep top-level imports stdlib-only: playback runs against the frozen runtime
without importing the current audit/reporting modules.
"""

import argparse
import importlib.abc
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def isolated_replay(package_path: Path, engine: Path) -> dict[str, Any]:
    # Install guards before importing playback. The subprocess receives only IR,
    # engine and frozen Python code; source logs and search are forbidden.
    class NoCompiler(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
            if fullname.startswith(("autospire.game.automatic", "autospire.game.observation",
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
                raise RuntimeError("source log access during isolated playback")

    sys.meta_path.insert(0, NoCompiler())
    sys.addaudithook(deny_sources)
    from autospire.replay_next.artifacts import replay_package

    result = replay_package(package_path, engine, retain_observations=False)
    return dict(status=result['replay_status'], seconds=result['replay_seconds'],
                digest=result['digest'], completed_combats=result['completed_combats'],
                actual_actions=result['actions'], external_actions=result['external_actions'],
                automatic_actions=result['automatic_actions'], native_result=result['native_result'],
                record_protocol='autospire-replay-records-v3',
                records=result['records'], actions=[], boundaries=[])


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

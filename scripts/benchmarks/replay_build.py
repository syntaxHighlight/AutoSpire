"""Run one frozen build/verification job with bounded, non-retaining cost counters.

Launch each job in a new Python process with PYTHONPATH pointing to its frozen
sources. Timings are inclusive and must not be added. No wire bodies are saved.
"""

import argparse
import ctypes
import hashlib
import inspect
import json
import os
import struct
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any, ParamSpec, TextIO, TypeVar
from unittest.mock import patch
from weakref import WeakKeyDictionary

from game.engine import EngineClient
from replay import runtime, snapshot
from replay.jobs import worker
from replay.jobs.report import source_report
from replay.package import read_package
from replay.playback import verification
from replay.playback.execution import Executor
from replay.playback.host import ReplayEngineHost

P = ParamSpec('P')
T = TypeVar('T')


class NativeSampling:
    """Constant-space RSS aggregates; samples are observations, never exact peaks.

    Steady interval begins one second after spawn and ends immediately before
    close begins. Startup and retirement samples are reported separately.
    """

    interval_seconds = 0.5

    def __init__(self, counts: Counter[str], evidence_path: Path | None = None) -> None:
        self.counts = counts
        self.evidence_path = evidence_path
        self.stack = ExitStack()
        self.popen = subprocess.Popen
        self.proc = None
        if sys.platform == 'darwin':
            self.proc = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True).proc_pidinfo
            self.proc.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
            self.proc.restype = ctypes.c_int
        self.active: dict[int, tuple[subprocess.Popen[str], float, bool]] = {}
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.rows: dict[str, dict[str, float]] = {}
        self.total_rss: dict[str, float] = {}
        self.partial_ticks = 0
        self.errors = 0
        self.retired = 0
        self.launched = 0
        self.cost_seconds = 0.0
        self.persistence_seconds = 0.0
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def launch(self, *args: Any, **kwargs: Any) -> subprocess.Popen[str]:
        process = self.popen(*args, **kwargs)
        # This hook is scoped to EngineClient launches. Count actual serialized
        # writes, including handshake, transformed actions and checkpoint import.
        if process.stdin is not None:
            stream = process.stdin
            original = stream.write

            def write(value: str) -> int:
                written = original(value)
                self.counts['request_bytes'] += len(value[:written].encode(getattr(stream, 'encoding', 'utf-8') or 'utf-8'))
                self.counts['request_lines'] += value[:written].count('\n')
                return written

            self.stack.enter_context(patch.object(stream, 'write', write))
        with self.lock:
            self.active[process.pid] = (process, time.monotonic(), False)
            self.launched += 1
        return process

    def retiring(self, pid: int) -> None:
        with self.lock:
            if pid in self.active:
                process, born, _ = self.active[pid]
                self.active[pid] = (process, born, True)
        self.sample()

    def sample(self) -> None:
        started = time.monotonic()
        with self.lock:
            attempted, successful, total = 0, 0, 0.0
            for pid, (process, born, retiring) in list(self.active.items()):
                if process.poll() is not None:
                    del self.active[pid]
                    self.retired += 1
                    continue
                attempted += 1
                try:
                    if self.proc is not None:
                        # Darwin PROC_PIDTASKINFO / proc_taskinfo: resident_size
                        # is the second uint64; sizeof(proc_taskinfo) is 96.
                        buffer = ctypes.create_string_buffer(96)
                        if self.proc(pid, 4, 0, buffer, len(buffer)) != len(buffer):
                            raise OSError(ctypes.get_errno(), 'proc_pidinfo failed')
                        value = float(struct.unpack_from('=QQ', buffer)[1])
                    else:
                        pages = int(Path(f'/proc/{pid}/statm').read_text().split()[1])
                        value = float(pages * os.sysconf('SC_PAGE_SIZE'))
                except (OSError, ValueError, IndexError):
                    if process.poll() is None:
                        self.errors += 1
                    continue
                successful += 1
                total += value
                phase = 'retirement' if retiring else ('steady' if time.monotonic() - born >= 1 else 'startup')
                for key in ('all', phase):
                    row = self.rows.setdefault(key, dict(samples=0, sum_bytes=0, min_bytes=value, sampled_peak_bytes=0))
                    row['samples'] += 1
                    row['sum_bytes'] += value
                    row['min_bytes'] = min(row['min_bytes'], value)
                    row['sampled_peak_bytes'] = max(row['sampled_peak_bytes'], value)
            if attempted and successful == attempted:
                if not self.total_rss:
                    self.total_rss = dict(samples=0, sum_bytes=0, min_bytes=total, sampled_peak_bytes=0)
                self.total_rss['samples'] += 1
                self.total_rss['sum_bytes'] += total
                self.total_rss['min_bytes'] = min(self.total_rss['min_bytes'], total)
                self.total_rss['sampled_peak_bytes'] = max(self.total_rss['sampled_peak_bytes'], total)
            elif attempted:
                self.partial_ticks += 1
            self.cost_seconds += time.monotonic() - started

    def loop(self) -> None:
        while not self.stop.is_set():
            self.sample()
            self.persist()
            self.stop.wait(self.interval_seconds)

    def finish(self) -> None:
        self.stop.set()
        self.thread.join(timeout=2)
        self.sample()
        self.persist()
        self.stack.close()

    def persist(self) -> None:
        if self.evidence_path is not None:
            started = time.monotonic()
            snapshot.atomic_json(self.evidence_path, dict(native_rss=self.report(), counters=dict(self.counts)))
            with self.lock:
                self.persistence_seconds += time.monotonic() - started

    def report(self) -> dict[str, Any]:
        with self.lock:
            return dict(interval_seconds=self.interval_seconds, interval_is_nominal=True, exact_peak=False,
                        per_process_scope='phases pool individual process observations; peak is per-process',
                    active_total_scope='sum of all active PIDs per tick; only complete nonempty ticks included',
                    partial_total_ticks=self.partial_ticks,
                    active_total=dict(self.total_rss, mean_bytes=self.total_rss['sum_bytes'] / self.total_rss['samples'])
                        if self.total_rss else {},
                    source='proc_pidinfo resident_size' if self.proc is not None else '/proc/pid/statm resident pages',
                        steady_interval='spawn + 1 second until close begins; sample-weighted statistics',
                        retention='constant-space aggregate per phase; no frame or sample history',
                        launched=self.launched, retired=self.retired, remaining=len(self.active),
                        errors=self.errors, sampling_wall_seconds=self.cost_seconds,
                        persistence_wall_seconds=self.persistence_seconds,
                        phases={key: dict(row, mean_bytes=row['sum_bytes'] / row['samples'])
                                for key, row in self.rows.items()})


def completed_action(command: dict[str, Any], response: dict[str, Any]) -> bool:
    receipt = response.get('replay_operation', {})
    return (command['cmd'] in ('action', 'replay_action')
            and receipt.get('executed') is True and receipt.get('completed') is True)


def measure(job_path: Path) -> None:
    job = json.loads(job_path.read_text())
    timings: dict[str, dict[str, float]] = defaultdict(lambda: {'calls': 0, 'seconds': 0})
    counts: Counter[str] = Counter()
    positions: list[str] = []
    prefixes: WeakKeyDictionary[Executor, bytes] = WeakKeyDictionary()
    seen: set[bytes] = set()

    def timed(original: Callable[P, T], label: str) -> Callable[P, T]:
        def call(*args: P.args, **kwargs: P.kwargs) -> T:
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                timings[label]['calls'] += 1
                timings[label]['seconds'] += time.perf_counter() - started
        return call

    drain = EngineClient._drain
    request = EngineClient.request
    execute = Executor.execute
    observe = verification.Transcript.observe

    def observed(transcript: verification.Transcript, instruction: dict[str, Any],
                 before: dict[str, Any], after: dict[str, Any], record: dict[str, Any]) -> None:
        timed(observe, 'transcript_observe')(transcript, instruction, before, after, record)
        if job.get('operation') == 'verify':
            positions.append(transcript.digest)

    def counted_drain(client: EngineClient, stream: TextIO, stderr: bool) -> None:
        if stderr:
            drain(client, stream, stderr)
            return
        for line in stream:
            counts['response_bytes'] += len(line.encode('utf-8'))
            counts['response_lines'] += 1
            client._messages.put(line)
        client._messages.put(None)

    def counted_request(client: EngineClient, command: dict[str, Any]) -> dict[str, Any]:
        label = 'request:' + str(command['cmd'])
        if command['cmd'] in ('action', 'replay_action'):
            counts['native_action_requests'] += 1
        response = timed(request, label)(client, command)
        if completed_action(command, response):
            counts['physical_completed_replay_actions'] += 1
        return response

    def counted_execute(executor: Executor, instruction: dict[str, Any]) -> None:
        # A matching rolling prefix means the same initialization and every prior
        # deterministic instruction match. Repeated commands alone do not qualify.
        previous = prefixes.get(executor)
        if previous is None:
            previous = hashlib.sha256(json.dumps(executor.start, sort_keys=True).encode()).digest()
        logical = {k: v for k, v in instruction.items() if k != 'metadata'}
        current = hashlib.sha256(previous + json.dumps(logical, sort_keys=True).encode()).digest()
        before = len(executor.records)
        try:
            execute(executor, instruction)
        finally:
            if len(executor.records) > before:
                prefixes[executor] = current
                counts['executed:' + instruction['op']] += 1
                if instruction['op'] == 'action':
                    counts['same_initialization_repeated_prefix_actions'] += int(current in seen)
                    seen.add(current)

    started = time.perf_counter()
    with ExitStack() as stack:
        sampling = NativeSampling(counts, job_path.parent / 'native-sampling.json')
        original_init = EngineClient.__init__
        original_close = EngineClient.close

        def launch(client: EngineClient, *args: Any, **kwargs: Any) -> None:
            with patch('game.engine.subprocess.Popen', sampling.launch):
                timed(original_init, 'launch_and_ready')(client, *args, **kwargs)

        def close(client: EngineClient) -> None:
            sampling.retiring(client._process.pid)
            timed(original_close, 'process_close')(client)
            sampling.sample()

        sampling.thread.start()
        stack.callback(sampling.finish)
        stack.enter_context(patch.object(EngineClient, '__init__', launch))
        stack.enter_context(patch.object(EngineClient, 'close', close))
        for owner, name, label in (
            (worker, 'identities', 'identity_scan'),
            (verification, 'canonical_state', 'canonical_state'),
        ):
            stack.enter_context(patch.object(owner, name, timed(getattr(owner, name), label)))
        stack.enter_context(patch.object(verification.Transcript, 'observe', observed))
        stack.enter_context(patch.object(EngineClient, '_drain', counted_drain))
        stack.enter_context(patch.object(EngineClient, 'request', counted_request))
        stack.enter_context(patch.object(Executor, 'execute', counted_execute))
        host = None
        if job.get('operation') != 'verify':
            host_options = dict(reuse=True, timeout=job['options'].get('timeout', 30))
            if 'replay_wire_profile' in job['options']:
                host_options['replay_wire_profile'] = job['options']['replay_wire_profile']
            host = ReplayEngineHost(Path(job['engine']), **host_options)
            stack.callback(host.close)
        if job.get('operation') == 'verify':
            package = read_package(Path(job['candidate']))
            versions = runtime.identities(Path(job['engine']))
            if (versions != job['identities'] or package['compile_key'] != job['compile_key']
                    or package['verification']['identity'] != runtime.verification_identity(versions)):
                raise ValueError('independent verification identity mismatch')
            verify_options = {key: job['options'][key] for key in
                              ('timeout', 'cache_adjacent', 'replay_wire_profile')
                              if key in job['options']}
            if any(key not in inspect.signature(verification.verify_program).parameters
                   for key in verify_options):
                raise ValueError('verification option unsupported by frozen version')
            verification.verify_program(package['program'], Path(job['engine']),
                                        expected_digest=package['verification']['digest'], **verify_options)
            forbidden = ('replay.compilation.compiler', 'replay.compilation',
                         'replay.compilation.initialization', 'replay.compilation.search_cache')
            if any(name.startswith(forbidden) for name in sys.modules):
                raise ValueError('independent verification imported compilation/search')
            package['verification']['guarantees']['independent_replay'] = True
            snapshot.atomic_json(job_path.parent / 'package.json', package)
            snapshot.atomic_json(job_path.parent / 'result.json', source_report(job['source'], package))
        else:
            worker.execute_job(job_path, host)
    metrics: dict[str, Any] = dict(wall_seconds=time.perf_counter() - started,
                                  timings=dict(timings), counters=dict(counts),
                                  instrumentation=True, instrumentation_version=2, inclusive_timings=True,
                                  native_rss=sampling.report(),
                                  completed_action_scope='action/replay_action requests with executed=true and completed=true')
    package_path = job_path.parent / 'package.json'
    if package_path.exists():
        package = json.loads(package_path.read_text())
        trace = package['compilation'].get('search_trace', [])
        metrics['attempt_kinds'] = dict(Counter(
            row.get('recommendation', {}).get('reason', 'unknown') for row in trace))
        metrics['attempt_seconds_by_kind'] = {
            kind: sum(row['seconds'] for row in trace
                      if row.get('recommendation', {}).get('reason', 'unknown') == kind)
            for kind in metrics['attempt_kinds']}
        metrics['search_reuse'] = package['compilation'].get('search_reuse')
        metrics['logical_reloads'] = package['compilation'].get('reload_attempts')
        metrics['digest'] = package['verification']['digest']
        metrics['ir_sha256'] = package['ir_sha256']
    if positions:
        snapshot.atomic_json(job_path.parent / 'instruction-digests.json', positions)
    snapshot.atomic_json(job_path.parent / 'metrics.json', metrics)
    print(json.dumps(metrics), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    measure(parser.parse_args().job)


if __name__ == '__main__':
    main()

"""Disposable frozen-runtime playback, with bounded stdout and a process-group deadline.

Top-level imports must stay stdlib-only: this script is launched with frozen src
on PYTHONPATH, independently of the coordinator's training implementation.
"""

import hashlib
import importlib.abc
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

MAX_STREAM_MESSAGE_BYTES = 16 * 1024 * 1024


def emit_message(message: dict[str, Any]) -> None:
    """Bound the entire UTF-8 NDJSON message, including its terminating newline."""
    data = (json.dumps(message, allow_nan=False, separators=(',', ':')) + '\n').encode()
    if len(data) > MAX_STREAM_MESSAGE_BYTES:
        raise ValueError(f'preprocessing stream message exceeds {MAX_STREAM_MESSAGE_BYTES} bytes')
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


def file_hash(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_snapshot(snapshot: Path) -> str:
    """Read and verify every declared engine/Python file; never repair a snapshot."""
    content = (snapshot / 'snapshot.json').read_bytes()
    files = json.loads(content)
    if not isinstance(files, dict) or not files:
        raise ValueError('invalid frozen snapshot manifest')
    identity = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':'),
                                         allow_nan=False).encode()).hexdigest()
    if identity != snapshot.name:
        raise ValueError('frozen snapshot manifest identity changed')
    declared = set()
    for relative, expected in files.items():
        path = snapshot / relative
        if (not isinstance(relative, str) or not isinstance(expected, str)
                or not path.resolve().is_relative_to(snapshot.resolve())
                or not relative.startswith(('snapshot/src/', 'engine/'))
                or file_hash(path) != expected):
            raise ValueError(f'frozen runtime files changed: {relative}')
        declared.add(relative)
    actual = {str(path.relative_to(snapshot)) for tree in ('snapshot/src', 'engine')
              for path in (snapshot / tree).rglob('*') if path.is_file()
              and '__pycache__' not in path.parts and path.suffix != '.pyc'}
    if actual != declared:
        raise ValueError('frozen runtime file inventory changed')
    return identity


def validate_publication(payload: dict[str, Any], package: dict[str, Any],
                         runtime: dict[str, Any]) -> dict[str, Any]:
    """Bind execution evidence to its runtime; only explicit reverification checks digests."""
    if payload.get('status') != 'passed':
        raise ValueError(payload.get('error', 'independent playback failed'))
    result = payload['result']
    mode = runtime.get('mode', 'frozen')
    if mode not in ('frozen', 'export', 'reverify'):
        raise ValueError('unknown preprocessing execution mode')
    proof = payload.get('verification')
    expected = dict(mode=mode, source_key=package['verification']['key'],
                    runtime_identity={key: value for key, value in runtime['identities'].items()
                                      if key != 'compiler'},
                    passes=2 if mode == 'reverify' else 1)
    if mode == 'reverify':
        expected['digest'] = result.get('digest')
        if not isinstance(expected['digest'], str) or not expected['digest']:
            raise ValueError('export verification digest is missing')
    else:
        expected.update(replay_status='completed', verification_status='not_run')
        if any(result.get(key) != expected[key]
               for key in ('replay_status', 'verification_status')):
            raise ValueError('export playback is incomplete or implicitly audited')
    if proof != expected:
        raise ValueError('export verification is missing or bound to a different runtime')
    if mode == 'reverify':
        for key in ('actions', 'external_actions', 'automatic_actions',
                    'completed_combats', 'native_result'):
            if key in package['verification'] and result.get(key) != package['verification'][key]:
                raise ValueError(f'new export runtime changed retained IR outcome: {key}')
    return expected


def execute_job(job_path: Path) -> int:
    try:
        job = json.loads(job_path.read_bytes())
        snapshot = Path(job['snapshot'])
        if validate_snapshot(snapshot) != job['snapshot_identity']:
            raise ValueError('frozen snapshot identity mismatch')
        if file_hash(Path(job['dotnet'])) != job['dotnet_sha256']:
            raise ValueError('frozen dotnet identity changed')
        class PlaybackOnly(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
                forbidden = ('game.automatic', 'game.observation', 'encoding', 'policy',
                             'training', 'replay.playback.projection', 'replay.compilation',
                             'replay.source', 'z3')
                if any(fullname == name or fullname.startswith(name + '.') for name in forbidden):
                    raise RuntimeError('forbidden playback import: ' + fullname)

        def deny_sources(event: str, args: tuple[Any, ...]) -> None:
            if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
                if os.fsdecode(args[0]).endswith(('.jsonl', '.jsonl.gz')):
                    raise RuntimeError('source log access during preprocessing playback')

        sys.meta_path.insert(0, PlaybackOnly())
        sys.addaudithook(deny_sources)
        from replay.package import read_package
        from replay.runtime import identities, verification_identity

        versions = identities(snapshot / 'engine', dotnet=Path(job['dotnet']))
        if versions != job['identities']:
            raise ValueError('frozen runtime identities differ from replay batch')
        package_path = Path(job['package'])
        if file_hash(package_path) != job['package_sha256']:
            raise ValueError('worker package differs from pinned SQL package bytes')
        package = read_package(package_path)
        if package['verification']['identity'] != verification_identity(
            job.get('source_identities', versions)
        ):
            raise ValueError('package runtime identity mismatch')
        from replay.playback.execution import replay_program, visible

        def stream_record(instruction: dict[str, Any], before: dict[str, Any],
                          after: dict[str, Any], record: dict[str, Any]) -> None:
            # Never attach observations to executor.records: frozen executors keep
            # that metadata for restore bookkeeping until the program finishes.
            outgoing = dict(record)
            if instruction['op'] == 'action':
                outgoing.update(observation=visible(before), after=visible(after))
            emit_message(dict(type='record', record=outgoing))

        if job.get('mode') == 'reverify':
            from replay.playback.verification import Transcript, verify_program

            first_digest = verify_program(package['program'], snapshot / 'engine',
                timeout=job['timeout'], retain_observations=False)['digest']
            transcript = Transcript()

            def observe(instruction: dict[str, Any], before: dict[str, Any],
                        after: dict[str, Any], record: dict[str, Any]) -> None:
                transcript.observe(instruction, before, after, record)
                stream_record(instruction, before, after, record)

            result = replay_program(package['program'], snapshot / 'engine', timeout=job['timeout'],
                                    retain_observations=False, observer=observe)
            result.pop('records', None)
            result['digest'] = transcript.digest
            if first_digest != result['digest']:
                raise ValueError('new export runtime is not independently reproducible')
        else:
            # Old frozen snapshots may still audit inside replay_package. Execute
            # their determined program directly so ordinary exports never audit.
            result = replay_program(package['program'], snapshot / 'engine', timeout=job['timeout'],
                                    retain_observations=False, observer=stream_record)
            result.pop('records', None)
            result.update(replay_status='completed', verification_status='not_run')
        proof = dict(mode=job.get('mode', 'frozen'),
                     source_key=package['verification']['key'],
                     runtime_identity=verification_identity(versions),
                     passes=2 if job.get('mode') == 'reverify' else 1)
        if job.get('mode') == 'reverify':
            proof['digest'] = result['digest']
        else:
            proof.update(replay_status='completed', verification_status='not_run')
        payload = dict(status='passed', result=result, verification=proof)
        validate_publication(payload, package, job)
    except Exception as exc:
        payload = dict(status='failed', error=f'{type(exc).__name__}: {exc}')
    emit_message(dict(type='result', payload=payload))
    return 0 if payload['status'] == 'passed' else 1


def run_worker(job_path: Path, *, timeout: float, stopping: threading.Event,
               stream: socket.socket) -> None:
    """The coordinator owns cleanup; always kill descendants on timeout/cancel/exit."""
    try:
        job = json.loads(job_path.read_bytes())
        environment = dict(os.environ, PYTHONPATH=str(Path(job['snapshot']) / 'snapshot/src'),
                           AUTOSPIRE_DOTNET=job['dotnet'], DOTNET_PROCESSOR_COUNT='1',
                           PYTHONDONTWRITEBYTECODE='1')
        deadline = time.monotonic() + timeout
        with (job_path.parent / 'stderr.log').open('wb') as errors:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(job_path)],
                                       cwd=job_path.parent, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=stream.fileno(), stderr=errors, start_new_session=True)
            try:
                while process.poll() is None:
                    if stopping.is_set():
                        raise RuntimeError('preprocessing interrupted')
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f'preprocessing worker timeout after {timeout:g}s')
                    stopping.wait(min(.1, max(0, deadline - time.monotonic())))
                if process.returncode:
                    with (job_path.parent / 'stderr.log').open('rb') as log:
                        log.seek(max(0, log.seek(0, os.SEEK_END) - 2000))
                        detail = log.read().decode(errors='replace')
                    raise ValueError(f'preprocessing worker exited {process.returncode}: {detail}')
            finally:
                # Even a failed worker may leave native descendants in its session.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
    finally:
        # The coordinator retains its socket object; closing only the child's fd
        # cannot signal EOF while that duplicate remains open.
        try:
            stream.shutdown(socket.SHUT_WR)
        except OSError:
            pass  # A disconnected reader must not hide the supervisor's failure.


if __name__ == '__main__':
    raise SystemExit(execute_job(Path(sys.argv[1])))

"""Small process supervisor for checkpointed Flow/IQL memory-guard stops.

The parent uses only the standard library. A private per-attempt token and PID
bind the atomic retry receipt to the child that just exited, never to old logs.
"""

import json
import os
import signal
import subprocess
import tempfile
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from types import FrameType

MEMORY_RESTART_EXIT = 75
CHILD_TOKEN_ENV = 'AUTOSPIRE_MEMORY_CHILD_TOKEN'
RECEIPT_ENV = 'AUTOSPIRE_MEMORY_RECEIPT'


def write_retry_record(checkpoint: Path, *, phase: str, stage_index: int, epoch: int,
                       update_index: int, global_updates: int) -> None:
    """Publish only after the checkpoint save completed successfully."""
    token, destination = os.environ.get(CHILD_TOKEN_ENV), os.environ.get(RECEIPT_ENV)
    if token is None or destination is None:
        return
    path = Path(destination)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump({'token': token, 'pid': os.getpid(), 'checkpoint': str(checkpoint.resolve()),
                   'progress': [phase, stage_index, epoch, update_index, global_updates]}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _retry_progress(path: Path, token: str, pid: int) -> tuple[str | int, ...] | None:
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get('token') != token or record.get('pid') != pid:
        return None
    checkpoint, progress = record.get('checkpoint'), record.get('progress')
    if (not isinstance(checkpoint, str) or not Path(checkpoint).is_file()
            or not isinstance(progress, list) or len(progress) != 5
            or progress[0] != 'training'
            or any(type(value) is not int or value < 0 for value in progress[1:])):
        return None
    # The checks above narrow the untrusted JSON fields at this boundary.
    return tuple(value for value in progress if isinstance(value, (str, int)))


def _resume_latest(command: Sequence[str]) -> list[str]:
    result: list[str] = []
    index = 0
    while index < len(command):
        argument = command[index]
        if argument == '--resume':
            index += 1
            if index < len(command) and not command[index].startswith('--'):
                index += 1
        elif argument.startswith('--resume='):
            index += 1
        else:
            result.append(argument)
            index += 1
    return [*result, '--resume', 'latest']


def _signal_group(process: subprocess.Popen[bytes], signum: int) -> None:
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass


def supervise(command: Sequence[str], *, max_restarts: int) -> int:
    """Wait for full child exit before bounded checkpoint-based process replacement."""
    if max_restarts < 0:
        raise ValueError('max_restarts must be nonnegative')
    child: subprocess.Popen[bytes] | None = None
    interrupted: int | None = None
    stop_deadline: float | None = None

    def interrupt(signum: int, frame: FrameType | None) -> None:
        nonlocal interrupted, stop_deadline
        repeated = interrupted is not None
        interrupted = signum
        # SIGINT preserves TrainingUI's deferred update/checkpoint boundary.
        # A second interrupt forces exit; SIGTERM has a bounded cleanup window.
        stop_deadline = time.monotonic() + 30 if signum == signal.SIGTERM else None
        if child is not None:
            _signal_group(child, signal.SIGKILL if repeated else signum)

    previous = {signum: signal.signal(signum, interrupt)
                for signum in (signal.SIGINT, signal.SIGTERM)}
    try:
        with tempfile.TemporaryDirectory(prefix='autospire-memory-') as directory:
            receipt = Path(directory) / 'retry.json'
            previous_progress: tuple[str | int, ...] | None = None
            invocation = list(command)
            for attempt in range(max_restarts + 1):
                if interrupted is not None:
                    return 128 + interrupted
                receipt.unlink(missing_ok=True)
                token = uuid.uuid4().hex
                environment = dict(os.environ, **{CHILD_TOKEN_ENV: token, RECEIPT_ENV: str(receipt)})
                child = subprocess.Popen(invocation, env=environment, start_new_session=True)
                try:
                    while True:
                        try:
                            code = child.wait(timeout=.2)
                            break
                        except subprocess.TimeoutExpired:
                            if stop_deadline is not None and time.monotonic() >= stop_deadline:
                                _signal_group(child, signal.SIGKILL)
                    if interrupted is not None:
                        return 128 + interrupted
                    if code != MEMORY_RESTART_EXIT:
                        return code if code >= 0 else 128 - code
                    progress = _retry_progress(receipt, token, child.pid)
                    if progress is None:
                        print('Memory guard stopped; no valid saved-checkpoint retry receipt.', flush=True)
                        return code
                    if progress == previous_progress:
                        print('Memory guard stopped twice without committed training progress; stopping.',
                              flush=True)
                        return code
                    if attempt == max_restarts:
                        print('Memory guard restart budget exhausted; latest checkpoint preserved.',
                              flush=True)
                        return code
                    previous_progress = progress
                    invocation = _resume_latest(invocation)
                    print(f'Memory guard: restarting from latest checkpoint '
                          f'({attempt + 1}/{max_restarts}).', flush=True)
                finally:
                    # Stop remaining worker processes and reap the direct training child.
                    _signal_group(child, signal.SIGKILL)
                    child.wait()
                    child = None
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    raise AssertionError('unreachable restart loop')

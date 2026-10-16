"""One sequential worker process group with per-task deadlines and ownership."""

import json
import os
import queue
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, TextIO


class WorkerLane:
    def __init__(self, command: list[str], environment: dict[str, str], log: Path) -> None:
        self.command, self.environment, self.log = command, environment, log
        self._lifecycle = threading.RLock()
        self._cancelled = False
        self._process: subprocess.Popen[str] | None = None
        self._stderr: TextIO | None = None
        self._reader: threading.Thread | None = None
        self._messages: queue.Queue[str | None] = queue.Queue()

    def _start(self) -> subprocess.Popen[str]:
        with self._lifecycle:
            if self._cancelled:
                raise RuntimeError("worker lane cancelled")
            return self._start_locked()

    def _start_locked(self) -> subprocess.Popen[str]:
        if self._process is None:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            self._stderr = self.log.open('a')
            try:
                self._process = subprocess.Popen(self.command, env=self.environment, stdin=subprocess.PIPE,
                                                 stdout=subprocess.PIPE, stderr=self._stderr, text=True,
                                                 bufsize=1, start_new_session=True)
            except BaseException:
                self._stderr.close()
                raise
            assert self._process.stdout is not None
            stream = self._process.stdout
            messages: queue.Queue[str | None] = queue.Queue()
            self._messages = messages

            def read() -> None:
                try:
                    for line in stream:
                        messages.put(line)
                finally:
                    messages.put(None)

            self._reader = threading.Thread(target=read, daemon=True)
            self._reader.start()
        return self._process

    def run(self, job_path: Path, job_id: str, *, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic()+timeout
        try:
            process = self._start()
            assert process.stdin is not None
            path = str(job_path.resolve())
            process.stdin.write(json.dumps(dict(job_id=job_id, job_path=path))+'\n')
            process.stdin.flush()
            try:
                line = self._messages.get(timeout=max(0, deadline-time.monotonic()))
            except queue.Empty:
                raise TimeoutError('worker_timeout') from None
            if line is None:
                raise RuntimeError('worker exited without a completed task')
            result: dict[str, Any] = json.loads(line)
            if (not isinstance(result, dict) or result.get('job_id') != job_id
                    or result.get('job_path') != path):
                raise ValueError('worker returned a stale or foreign task')
            return result
        except BaseException:
            self.close(abort=True)
            raise

    def cancel(self) -> None:
        with self._lifecycle:
            self._cancelled = True
            self.close(abort=True)

    def close(self, *, abort: bool = False) -> None:
        with self._lifecycle:
            self._close_locked(abort=abort)

    def _close_locked(self, *, abort: bool = False) -> None:
        process = self._process
        if process is None:
            return
        try:
            process.poll()
            if abort:
                self._kill_group(process)
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._kill_group(process)
                process.wait(timeout=3)
            # Also collect descendants if the worker died without cleaning them.
            self._kill_group(process)
            if self._reader is not None:
                self._reader.join(timeout=1)
            if process.stdout is not None:
                process.stdout.close()
        finally:
            if self._stderr is not None:
                self._stderr.close()
            self._process = None

    @staticmethod
    def _kill_group(process: subprocess.Popen[str]) -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def __enter__(self) -> 'WorkerLane':
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

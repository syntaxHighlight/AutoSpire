"""Bounded process replacement without importing or loading a training model."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from training.memory_restart import MEMORY_RESTART_EXIT, supervise


def test_restarts_in_new_processes_with_latest_resume_and_finite_budget(tmp_path: Path) -> None:
    child = tmp_path / 'child.py'
    record = tmp_path / 'children.jsonl'
    child.write_text('''import json, os, sys
from pathlib import Path
from training.memory_restart import MEMORY_RESTART_EXIT, write_retry_record
record = Path(sys.argv[1])
count = len(record.read_text().splitlines()) if record.exists() else 0
with record.open('a') as stream:
    stream.write(json.dumps({'pid': os.getpid(), 'argv': sys.argv[2:]}) + '\\n')
checkpoint = record.parent / 'checkpoint.pt'
checkpoint.write_text('saved')
write_retry_record(checkpoint, phase='training', stage_index=0, epoch=0,
                   update_index=count, global_updates=count)
raise SystemExit(MEMORY_RESTART_EXIT)
''')
    assert supervise([sys.executable, str(child), str(record), '--resume', 'old.pt'],
                     max_restarts=2) == MEMORY_RESTART_EXIT
    children = [json.loads(line) for line in record.read_text().splitlines()]
    assert len(children) == len({child['pid'] for child in children}) == 3
    assert children[0]['argv'] == ['--resume', 'old.pt']
    assert children[1]['argv'] == children[2]['argv'] == ['--resume', 'latest']


def test_two_guard_stops_without_committed_progress_end_early(tmp_path: Path) -> None:
    child = tmp_path / 'stalled.py'
    count = tmp_path / 'count'
    child.write_text('''import sys
from pathlib import Path
from training.memory_restart import MEMORY_RESTART_EXIT, write_retry_record
path = Path(sys.argv[1])
path.write_text(path.read_text() + 'x' if path.exists() else 'x')
write_retry_record(path, phase='training', stage_index=0, epoch=1,
                   update_index=0, global_updates=12)
raise SystemExit(MEMORY_RESTART_EXIT)
''')
    assert supervise([sys.executable, str(child), str(count)], max_restarts=10) == 75
    assert count.read_text() == 'xx'


@pytest.mark.parametrize('mode', ['error', 'interrupt', 'killed', 'missing', 'stale', 'pid',
                                 'evaluation', 'missing-checkpoint'])
def test_only_current_child_checkpoint_receipt_allows_restart(tmp_path: Path, mode: str) -> None:
    child = tmp_path / 'failure.py'
    count = tmp_path / 'count'
    child.write_text('''import json, os, signal, sys
from pathlib import Path
from training.memory_restart import (CHILD_TOKEN_ENV, RECEIPT_ENV, write_retry_record)
path, mode = Path(sys.argv[1]), sys.argv[2]
path.write_text(path.read_text() + 'x' if path.exists() else 'x')
if mode == 'killed':
    os.kill(os.getpid(), signal.SIGKILL)
if mode != 'missing':
    write_retry_record(path, phase='evaluation' if mode == 'evaluation' else 'training',
                       stage_index=0, epoch=0, update_index=0, global_updates=0)
    receipt = Path(os.environ[RECEIPT_ENV])
    record = json.loads(receipt.read_text())
    if mode == 'stale':
        record['token'] = 'previous-invocation'
    if mode == 'pid':
        record['pid'] += 1000
    if mode == 'missing-checkpoint':
        record['checkpoint'] = str(path.parent / 'absent.pt')
    receipt.write_text(json.dumps(record))
raise SystemExit(1 if mode == 'error' else 130 if mode == 'interrupt' else 75)
''')
    expected = {'error': 1, 'interrupt': 130, 'killed': 137}.get(mode, 75)
    assert supervise([sys.executable, str(child), str(count), mode], max_restarts=2) == expected
    assert count.read_text() == 'x'


@pytest.mark.parametrize('repeat', [False, True])
def test_parent_interrupt_preserves_safe_boundary_until_second_interrupt(
    tmp_path: Path, repeat: bool,
) -> None:
    child = tmp_path / 'waiting.py'
    marker = tmp_path / 'pid'
    child.write_text('''import os, signal, sys, time
from pathlib import Path
def stop(*_):
    Path(sys.argv[1] + '.stopping').touch()
    time.sleep(.6)
    Path(sys.argv[1] + '.saved').touch()
    sys.exit(130)
signal.signal(signal.SIGINT, stop)
Path(sys.argv[1]).write_text(str(os.getpid()))
while True:
    time.sleep(.1)
''')
    parent = subprocess.Popen([sys.executable, '-c',
        'import itertools, sys; from types import SimpleNamespace; '
        'from training import memory_restart; '
        'clock = itertools.count(0, 100); '
        'memory_restart.time = SimpleNamespace(monotonic=lambda: next(clock)); '
        'raise SystemExit(memory_restart.supervise(sys.argv[1:], max_restarts=2))',
        sys.executable, str(child), str(marker)], start_new_session=True)
    try:
        deadline = time.monotonic() + 10
        while not marker.exists() and parent.poll() is None and time.monotonic() < deadline:
            time.sleep(.02)
        assert marker.exists()
        pid = int(marker.read_text())
        parent.send_signal(signal.SIGINT)
        stopping = Path(str(marker) + '.stopping')
        while not stopping.exists() and parent.poll() is None and time.monotonic() < deadline:
            time.sleep(.02)
        assert stopping.exists()
        if repeat:
            parent.send_signal(signal.SIGINT)
        assert parent.wait(timeout=10) == 130
        assert Path(str(marker) + '.saved').exists() is (not repeat)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()


def test_supervisor_does_not_import_torch(tmp_path: Path) -> None:
    subprocess.run([sys.executable, '-c',
        "import sys; from training.memory_restart import supervise; "
        "assert supervise([sys.executable, '-c', 'pass'], max_restarts=2) == 0; "
        "assert 'torch' not in sys.modules"], check=True)


def test_successful_resumed_child_ends_without_spending_remaining_budget(tmp_path: Path) -> None:
    child = tmp_path / 'recover.py'
    checkpoint = tmp_path / 'checkpoint'
    child.write_text('''import sys
from pathlib import Path
from training.memory_restart import write_retry_record
checkpoint = Path(sys.argv[1])
if '--resume' in sys.argv:
    assert sys.argv[-2:] == ['--resume', 'latest']
    checkpoint.write_text('resumed')
    raise SystemExit(0)
checkpoint.write_text('saved')
write_retry_record(checkpoint, phase='training', stage_index=0, epoch=0,
                   update_index=1, global_updates=1)
raise SystemExit(75)
''')
    assert supervise([sys.executable, str(child), str(checkpoint)], max_restarts=2) == 0
    assert checkpoint.read_text() == 'resumed'


def test_term_forces_cleanup_of_child_ignoring_termination(tmp_path: Path) -> None:
    child = tmp_path / 'ignore-term.py'
    marker = tmp_path / 'pid'
    child.write_text('''import os, signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).write_text(str(os.getpid()))
while True:
    time.sleep(.1)
''')
    parent = subprocess.Popen([sys.executable, '-c',
        'import itertools, sys; from types import SimpleNamespace; '
        'from training import memory_restart; clock = itertools.count(0, 100); '
        'memory_restart.time = SimpleNamespace(monotonic=lambda: next(clock)); '
        'raise SystemExit(memory_restart.supervise(sys.argv[1:], max_restarts=2))',
        sys.executable, str(child), str(marker)], start_new_session=True)
    try:
        deadline = time.monotonic() + 10
        while not marker.exists() and parent.poll() is None and time.monotonic() < deadline:
            time.sleep(.02)
        assert marker.exists()
        pid = int(marker.read_text())
        parent.terminate()
        assert parent.wait(timeout=10) == 143
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        if marker.exists():
            try:
                os.kill(int(marker.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
        if parent.poll() is None:
            parent.kill()
            parent.wait()

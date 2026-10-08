"""Rich progress follows committed results without exposing subprocess noise."""
import io
import json
import subprocess
import sys

import pytest
from rich.console import Console

from autospire.monitoring.replay_progress import make_progress, run_with_progress, update_progress


def view():
    progress = make_progress(Console(file=io.StringIO(), force_terminal=False))
    task = progress.add_task('v7', total=2, samples=0, combats=0, full=0, wins=0, recordings=0)
    return progress, task


def test_progress_updates_counts_and_keeps_last_valid_frame(tmp_path):
    progress, task = view()
    summary = tmp_path / 'conversion-summary.json'
    summary.write_text(json.dumps([dict(samples=12, completed_combats=2, success=True, victory=True)]))
    update_progress(progress, task, tmp_path)
    assert progress.tasks[task].completed == 1
    assert progress.tasks[task].fields == dict(samples=12, combats=2, full=1, wins=1, recordings=1)
    summary.write_text('[')
    update_progress(progress, task, tmp_path)
    assert progress.tasks[task].completed == 1


def test_previous_run_summary_is_not_current_progress(tmp_path):
    progress, task = view()
    summary = tmp_path / 'conversion-summary.json'
    summary.write_text('[{"samples": 12}]')
    update_progress(progress, task, tmp_path, previous_mtime=summary.stat().st_mtime_ns)
    assert progress.tasks[task].completed == 0


def test_completed_exit_recording_does_not_increment_victories(tmp_path):
    progress, task = view()
    (tmp_path / 'conversion-summary.json').write_text(json.dumps([
        dict(samples=12, success=False, recording_complete=True, victory=None),
        dict(samples=20, success=True, victory=False),
    ]))
    update_progress(progress, task, tmp_path)
    assert progress.tasks[task].fields['recordings'] == 2
    assert progress.tasks[task].fields['full'] == 1
    assert progress.tasks[task].fields['wins'] == 0


def test_real_subprocess_output_goes_to_log_and_exit_updates_progress(tmp_path):
    progress, task = view()
    code = "from pathlib import Path; Path('conversion-summary.json').write_text('[{\"samples\": 7}]'); print('worker detail')"
    run_with_progress([sys.executable, '-c', code], root=tmp_path, env={}, dataset=tmp_path,
                      progress=progress, task=task)
    assert progress.tasks[task].fields['samples'] == 7
    assert 'worker detail' in (tmp_path / 'conversion.log').read_text()
    assert 'worker detail' not in progress.console.file.getvalue()


def test_process_failure_displays_original_error_and_log_path(tmp_path):
    progress, task = view()
    with pytest.raises(subprocess.CalledProcessError):
        run_with_progress([sys.executable, '-c', "raise ValueError('replay failed')"],
                          root=tmp_path, env={}, dataset=tmp_path, progress=progress, task=task)
    output = progress.console.file.getvalue()
    assert 'replay failed' in output and 'conversion.log' in output

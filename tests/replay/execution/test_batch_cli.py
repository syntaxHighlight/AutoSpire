"""Batch limits are configurable and validated before conversion begins."""

import json
import sys

import pytest

import autospire.replay.execution.artifacts as execution_artifacts
import autospire.replay.execution.command as execution_command
import autospire.replay.execution.workers as execution_workers


@pytest.mark.parametrize("options,workers,timeout", [([], 2, 180), (
    ["--workers", "4", "--worker-timeout", "92.5"], 4, 92.5,
)])
def test_batch_cli_passes_execution_limits(tmp_path, monkeypatch, options, workers, timeout):
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": [
        {"run_hash": "fixture", "path": "unused"},
    ]}))
    monkeypatch.setattr(execution_artifacts, "engine_fingerprint", lambda _: {"engine": "fixture"})
    observed = {}

    class Pool:
        def __init__(self, *, max_workers):
            observed["workers"] = max_workers

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, row):
            future = execution_workers.concurrent.futures.Future()
            future.set_result(function(row))
            return future

    def worker(command, worker_output, output, run_hash, *, timeout):
        observed["timeout"] = timeout
        assert "--run-hash" in command
        assert worker_output.parent == output
        return {"run_hash": run_hash, "samples": 0}

    monkeypatch.setattr(execution_workers.concurrent.futures, "ThreadPoolExecutor", Pool)
    monkeypatch.setattr(execution_workers, "run_conversion_worker", worker)
    monkeypatch.setattr(sys, "argv", ["convert", "--dataset", str(tmp_path),
                                     "--engine", "unused", *options])
    execution_command.main()
    assert observed == {"workers": workers, "timeout": timeout}
    assert json.loads((tmp_path / "conversion-summary.json").read_text()) == [
        {"run_hash": "fixture", "samples": 0},
    ]


@pytest.mark.parametrize("option,value", [
    ("--workers", "0"), ("--workers", "-1"), ("--workers", "1.5"),
    ("--worker-timeout", "0"), ("--worker-timeout", "-1"),
    ("--worker-timeout", "nan"), ("--worker-timeout", "inf"),
    ("--worker-timeout", "-inf"),
])
def test_batch_cli_rejects_invalid_limits(tmp_path, monkeypatch, capsys, option, value):
    monkeypatch.setattr(sys, "argv", ["convert", "--dataset", str(tmp_path),
                                     "--engine", "unused", f"{option}={value}"])
    with pytest.raises(SystemExit) as exc:
        execution_command.main()
    assert exc.value.code == 2
    assert option in capsys.readouterr().err
    assert not (tmp_path / "converted").exists()


def test_completed_worker_is_published_before_slow_earlier_source(tmp_path, monkeypatch):
    import time
    (tmp_path / 'manifest.json').write_text(json.dumps({'runs': [
        {'run_hash': 'slow', 'path': 'unused'}, {'run_hash': 'fast', 'path': 'unused'}]}))
    monkeypatch.setattr(execution_artifacts, 'engine_fingerprint', lambda _: {'engine': 'fixture'})
    summary = tmp_path / 'conversion-summary.json'
    def worker(command, worker_output, output, run_hash, **kwargs):
        if run_hash == 'slow':
            deadline = time.monotonic() + 3
            while not summary.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert summary.exists(), 'finished worker hidden behind input ordering'
            assert json.loads(summary.read_text())[0]['run_hash'] == 'fast'
        return {'run_hash': run_hash, 'samples': 1}
    monkeypatch.setattr(execution_workers, 'run_conversion_worker', worker)
    monkeypatch.setattr(sys, 'argv', ['convert', '--dataset', str(tmp_path), '--engine', 'unused', '--workers', '2'])
    execution_command.main()
    assert [r['run_hash'] for r in json.loads(summary.read_text())] == ['fast', 'slow']

"""Exercise both ends of the live Colab stream locally."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from autospire.training.dashboard import RunStore


@pytest.mark.parametrize("mode, sides", [("ab", ["base", "cand"]), ("smoke", ["."]), ("train", ["."])])
def test_live_relay_filters_and_flushes_on_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode, sides) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import colab_monitor as monitor

    for side in sides:
        out = tmp_path / "vm" / "run" / side
        out.mkdir(parents=True)
        events = [{"type": "rloo_group"}, {"type": "rloo_round_committed", "round": 1, "summary": {"wins": 1}}]
        (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events) + '{"type":"rloo_started"')
    script = "print('training')\n"
    if mode == "train":
        script += f"print({json.dumps(events[1])!r})\n"
    payload = monitor.wrap_remote(script + "raise SystemExit(7)", "run", mode)
    result = subprocess.run(
        [sys.executable, "-c", payload.replace("/content/runs", str(tmp_path / "vm"))], capture_output=True, text=True,
    )
    assert result.returncode == 7, result.stderr
    monkeypatch.setattr(monitor, "_ROOT", tmp_path / "local")
    server = Mock()
    monkeypatch.setattr(monitor.subprocess, "Popen", lambda cmd: server)
    with monitor.monitor("run", mode) as receive:
        assert [line for line in result.stdout.splitlines() if not receive(line)] == ["training"]
    server.terminate.assert_called_once()
    assert len(RunStore(tmp_path / "local").list_runs()) == len(sides)
    for side in sides:
        assert json.loads((tmp_path / "local/run" / side / "events.jsonl").read_text()) == events[1]

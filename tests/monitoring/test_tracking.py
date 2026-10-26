"""Monitoring stays local, resumes stable identity and never owns training state."""

import importlib
import json
import os
import signal
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

import pytest
from rich.console import Console

from cli.status import report
from monitoring import tracking
from monitoring.terminal import TrainingUI
from monitoring.tracking import (
    RunStatus,
    TrackingRun,
    _local_backend,
    launch_dashboard,
    training_dashboard,
)


@dataclass
class FakeRun:
    id: str
    calls: list[tuple[int | None, dict[str, object]]] = field(default_factory=list)
    system_calls: list[dict[str, object]] = field(default_factory=list)
    finished: bool = False
    fail: bool = False

    def log(self, metrics: dict[str, object], step: int | None = None) -> None:
        if self.fail:
            raise OSError("disk full")
        self.calls.append((step, metrics))

    def log_system(self, metrics: dict[str, object]) -> None:
        if self.fail:
            raise OSError("disk full")
        self.system_calls.append(metrics)

    def finish(self) -> None:
        self.finished = True


class FakeTrackio:
    def __init__(self) -> None:
        self.runs: dict[str, FakeRun] = {}
        self.options: list[dict[str, object]] = []
        self.dashboard: dict[str, object] = {}

    def init(self, **kwargs: object) -> object:
        self.options.append(kwargs)
        name = str(kwargs["name"])
        if kwargs["resume"] == "must" and name not in self.runs:
            raise ValueError("missing run")
        run = self.runs.setdefault(name, FakeRun(f"id-{len(self.runs)}"))
        return run

    def show(self, **kwargs: object) -> object:
        self.dashboard = kwargs
        return "http://127.0.0.1:7860"

    def Table(self, *, columns: list[str], data: list[list[object]]) -> object:
        return {"table": {"columns": columns, "data": data}}

    def Markdown(self, text: str) -> object:
        return {"markdown": text}


def test_resume_preserves_identity_and_skips_replayed_metrics(tmp_path: Path) -> None:
    backend = FakeTrackio()
    first = TrackingRun(tmp_path, backend=backend, config={"width": 64})
    assert first.log({"train/loss": 2.0}, step=4)
    assert first.log({"validation/loss": 3.0}, step=4)
    first.finish("interrupted")
    resumed = TrackingRun(tmp_path, backend=backend, resume=True)
    assert resumed.run_id == first.run_id
    assert backend.options[-1]["resume"] == "must"
    assert not resumed.log({"train/loss": 100.0}, step=3)
    assert not resumed.log({"train/loss": 100.0}, step=4)
    assert resumed.log({"train/loss": 1.0}, step=5)
    run = backend.runs[first.backend_name]
    assert run.calls == [(4, {"train/loss": 2.0}), (4, {"validation/loss": 3.0}),
                         (5, {"train/loss": 1.0})]
    assert resumed.last_step == 5
    assert not any(path.name.endswith(".tmp") for path in tmp_path.iterdir())


def test_backend_failure_is_visible_and_does_not_raise_into_training(tmp_path: Path) -> None:
    backend = FakeTrackio()
    messages: list[str] = []
    tracking = TrackingRun(tmp_path, backend=backend, warning=messages.append)
    backend.runs[tracking.backend_name].fail = True
    assert not tracking.log({"train/loss": 2.0}, step=1)
    assert not tracking.enabled
    assert messages and "disk full" in messages[0]
    assert tracking.last_step == -1
    tracking.finish("interrupted")


def test_system_metrics_repeat_without_advancing_training_step(tmp_path: Path) -> None:
    backend = FakeTrackio()
    tracking = TrackingRun(tmp_path, backend=backend)
    assert tracking.log({"learning/action_ce": 2.0}, step=4)
    assert tracking.log_system({"evaluation/games": 1})
    assert tracking.log_system({"evaluation/games": 2})
    run = backend.runs[tracking.backend_name]
    assert run.system_calls == [{"evaluation/games": 1}, {"evaluation/games": 2}]
    assert tracking.last_step == 4
    tracking.finish("interrupted")
    resumed = TrackingRun(tmp_path, backend=backend, resume=True)
    assert resumed.log_system({"evaluation/games": 3})
    assert resumed.last_step == 4
    resumed.finish()
    assert run.finished
    assert not resumed.log_system({"evaluation/games": 4})


def test_system_failure_is_isolated_and_finish_still_flushes(tmp_path: Path) -> None:
    backend = FakeTrackio()
    messages: list[str] = []
    tracking = TrackingRun(tmp_path, backend=backend, warning=messages.append)
    run = backend.runs[tracking.backend_name]
    run.fail = True
    assert not tracking.log_system({"performance/update_seconds": 1.0})
    assert not tracking.enabled
    assert messages == ["Trackio system logging failed: disk full"]
    assert tracking.last_step == -1
    tracking.finish("interrupted")
    assert run.finished
    assert json.loads(tracking.path.read_text())["status"] == "interrupted"


def test_native_tables_and_reports_share_resume_deduplication(tmp_path: Path) -> None:
    backend = FakeTrackio()
    tracking = TrackingRun(tmp_path, backend=backend)
    assert tracking.log_table("evaluation/games", columns=("outcome", "actions", "error"),
                              rows=(("victory", 0, None),), step=4)
    assert tracking.log_report("evaluation/summary", "# Evaluation\n\n1 game completed.", step=4)
    run = backend.runs[tracking.backend_name]
    assert run.calls == [
        (4, {"evaluation/games": {"table": {
            "columns": ["outcome", "actions", "error"], "data": [["victory", 0, None]],
        }}}),
        (4, {"evaluation/summary": {"markdown": "# Evaluation\n\n1 game completed."}}),
    ]
    tracking.finish("interrupted")
    resumed = TrackingRun(tmp_path, backend=backend, resume=True)
    assert not resumed.log_table("evaluation/games", columns=(), rows=(), step=4)
    assert not resumed.log_report("evaluation/summary", "replayed", step=4)
    assert len(run.calls) == 2
    assert resumed.log_report("evaluation/summary", "next evaluation", step=5)
    resumed.finish()


def test_media_construction_failure_does_not_escape_to_training(tmp_path: Path) -> None:
    class BrokenMedia(FakeTrackio):
        def Markdown(self, text: str) -> object:
            raise ValueError("invalid report")

    messages: list[str] = []
    tracking = TrackingRun(tmp_path, backend=BrokenMedia(), warning=messages.append)
    assert not tracking.log_report("evaluation/summary", "report", step=1)
    assert not tracking.enabled
    assert messages == ["Trackio media construction failed: invalid report"]
    assert tracking.last_step == -1
    tracking.finish()


def test_disabled_tracking_does_not_import_backend_or_write_files(tmp_path: Path) -> None:
    tracking = TrackingRun(tmp_path, enabled=False)
    assert not tracking.log({"train/loss": 1.0}, step=1)
    assert not tracking.log_system({"performance/update_seconds": 1.0})
    assert not tracking.log_table("evaluation/games", columns=(), rows=(), step=1)
    assert not tracking.log_report("evaluation/summary", "report", step=1)
    tracking.finish()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("changed_field", ["project", "directory"])
def test_rejected_resume_does_not_rewrite_saved_identity(tmp_path: Path, changed_field: str) -> None:
    backend = FakeTrackio()
    TrackingRun(tmp_path, backend=backend).finish()
    state_path = tmp_path / "tracking-state.json"
    original = state_path.read_bytes()
    messages: list[str] = []
    changed = TrackingRun(tmp_path, project="other" if changed_field == "project" else "autospire",
                          directory=tmp_path / "changed" if changed_field == "directory" else None,
                          backend=backend, resume=True, warning=messages.append)
    assert not changed.enabled and "changed during resume" in messages[0]
    changed.finish("failed")
    assert state_path.read_bytes() == original
    restored = TrackingRun(tmp_path, backend=backend, resume=True)
    assert restored.enabled and restored.run_id == changed.run_id
    restored.finish()


def test_disabled_resume_does_not_rewrite_saved_identity(tmp_path: Path) -> None:
    backend = FakeTrackio()
    TrackingRun(tmp_path, backend=backend).finish()
    state_path = tmp_path / "tracking-state.json"
    original = state_path.read_bytes()
    disabled = TrackingRun(tmp_path, enabled=False, resume=True)
    disabled.finish("failed")
    assert state_path.read_bytes() == original


def test_local_import_ignores_remote_environment(tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeTrackio()
    for key in ("TRACKIO_SPACE_ID", "TRACKIO_SERVER_URL", "TRACKIO_WEBHOOK_URL"):
        monkeypatch.setenv(key, "https://must-not-send.example")
    for key in ("TRACKIO_DIR", "HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY",
                "GRADIO_ANALYTICS_ENABLED"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delitem(sys.modules, "trackio", raising=False)

    def load(name: str) -> ModuleType:
        assert name == "trackio"
        assert os.environ["TRACKIO_DIR"] == str(tmp_path.resolve())
        assert "TRACKIO_SPACE_ID" not in os.environ
        assert "TRACKIO_SERVER_URL" not in os.environ
        assert "TRACKIO_WEBHOOK_URL" not in os.environ
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        module = ModuleType(name)
        setattr(module, "init", backend.init)
        setattr(module, "show", backend.show)
        return module

    monkeypatch.setattr(importlib, "import_module", load)
    assert _local_backend(tmp_path) is not None


@pytest.mark.parametrize('host', ['127.0.0.1', '0.0.0.0', '[::1]'])
def test_dashboard_uses_configured_host_without_sharing(tmp_path: Path, host: str) -> None:
    backend = FakeTrackio()
    launch_dashboard(directory=tmp_path, backend=backend, host=host, port=12345)
    assert backend.dashboard["host"] == host.strip('[]')
    assert backend.dashboard["share"] is False
    assert backend.dashboard["mcp_server"] is False
    assert backend.dashboard["server_port"] == 12345
    with pytest.raises(ValueError, match="port"):
        launch_dashboard(directory=tmp_path, backend=backend, port=0)


@pytest.mark.parametrize('host', ['', ' ', '127.0.0.1\n'])
def test_dashboard_rejects_empty_or_whitespace_host(tmp_path: Path, host: str) -> None:
    with pytest.raises(ValueError, match='host'):
        launch_dashboard(directory=tmp_path, backend=FakeTrackio(), host=host)


@pytest.mark.parametrize('host,expected', [
    ('0.0.0.0', 'http://127.0.0.1:7860'), ('192.168.1.5', 'http://192.168.1.5:7860'),
    ('::', 'http://[::1]:7860'), ('[::1]', 'http://[::1]:7860'),
])
def test_dashboard_url_is_browsable_for_wildcard_and_ipv6(host: str, expected: str) -> None:
    assert tracking.dashboard_url(host, 7860) == expected


@pytest.mark.parametrize('host,ipv6', [('0.0.0.0', False), ('[::1]', True)])
def test_dashboard_port_probe_binds_configured_address(
    host: str, ipv6: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    families: list[int] = []
    addresses: list[tuple[str, int]] = []

    class Probe:
        def __enter__(self) -> 'Probe':
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def bind(self, address: tuple[str, int]) -> None:
            addresses.append(address)

    def create(selected_family: int, kind: int) -> Probe:
        assert kind == socket.SOCK_STREAM
        families.append(selected_family)
        return Probe()

    monkeypatch.setattr(socket, 'socket', create)
    assert tracking._dashboard_port_available(host, 12345)
    expected_family = socket.AF_INET6 if ipv6 else socket.AF_INET
    assert families == [expected_family]
    assert addresses == [(host.strip('[]'), 12345)]


@dataclass
class FakeDashboard:
    closed: bool = False

    def close(self) -> None:
        self.closed = True


class DashboardBackend(FakeTrackio):
    def __init__(self) -> None:
        super().__init__()
        self.handle = FakeDashboard()

    def show(self, **kwargs: object) -> object:
        self.dashboard = kwargs
        return (self.handle, "http://127.0.0.1:12345", None, "http://127.0.0.1:12345")


@pytest.mark.parametrize('interrupted', [False, True])
@pytest.mark.parametrize('host', ['127.0.0.1', '0.0.0.0'])
def test_training_dashboard_is_nonblocking_and_closes_on_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupted: bool, host: str,
) -> None:
    backend = DashboardBackend()
    messages: list[str] = []
    probes: list[tuple[str, int]] = []

    def available(host: str, port: int) -> bool:
        probes.append((host, port))
        return True

    monkeypatch.setattr(tracking, '_dashboard_port_available', available)
    try:
        with training_dashboard(enabled=True, directory=tmp_path, port=12345,
                                host=host, message=messages.append, backend=backend):
            assert backend.dashboard['block_thread'] is False
            assert backend.dashboard['open_browser'] is False
            assert backend.dashboard['host'] == host
            assert backend.dashboard['share'] is False
            assert not backend.handle.closed
            if interrupted:
                raise KeyboardInterrupt
    except KeyboardInterrupt:
        assert interrupted
    assert backend.handle.closed
    assert probes == [(host, 12345)]
    assert any('12345' in text for text in messages)
    assert any(f'监听 {host}:12345' in text for text in messages)
    assert any('http://127.0.0.1:12345' in text for text in messages)


@pytest.mark.parametrize('enabled,available', [(False, True), (True, False)])
def test_training_dashboard_does_not_own_disabled_or_occupied_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool, available: bool,
) -> None:
    backend = DashboardBackend()
    messages: list[str] = []
    monkeypatch.setattr(tracking, '_dashboard_port_available', lambda host, port: available)
    with training_dashboard(enabled=enabled, directory=tmp_path,
                            message=messages.append, backend=backend):
        assert not backend.dashboard
    assert not backend.handle.closed
    assert bool(messages) == enabled


def test_dashboard_failure_does_not_prevent_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages: list[str] = []
    monkeypatch.setattr(tracking, '_dashboard_port_available', lambda host, port: True)

    def fail(**options: object) -> object:
        raise OSError('port claimed concurrently')

    monkeypatch.setattr(tracking, 'launch_dashboard', fail)
    with training_dashboard(enabled=True, directory=tmp_path, message=messages.append):
        messages.append('training ran')
    assert 'port claimed concurrently' in messages[0]
    assert messages[1] == 'training ran'


def test_saved_status_is_atomic_and_does_not_claim_process_liveness(tmp_path: Path) -> None:
    status = RunStatus(tmp_path)
    status.update(stage="评估", completed=3, total=50,
                  metrics={"胜率": "2/3"}, metadata={"experiment": "trial"})
    raw = json.loads(status.path.read_text())
    assert raw["stage"] == "评估" and raw["updated_at"]
    status.update(stage="保存")
    assert json.loads(status.path.read_text())["completed"] == 3
    rendered = report(tmp_path)
    assert "最后记录阶段：保存" in rendered
    assert "胜率：2/3" in rendered
    assert "不据此判断进程是否仍在运行" in rendered


def test_rich_header_status_and_double_interrupt(tmp_path: Path) -> None:
    ui = TrainingUI(manage_signals=False)
    ui.configure(output=tmp_path, experiment="test", device="mps", parameters=123,
                 scene_width=64, trace_width=128, dashboard="http://127.0.0.1:7860")
    ui.stage("自主评估", total=10)
    ui.update(advance=2)
    ui.summary({"验证损失 @4": 0.5, "胜率 @4": "1/2"})
    console = Console(record=True, width=100)
    console.print(ui.render())
    display = console.export_text()
    assert "Scene 宽度" in display and "128" in display
    assert "1/2" in display and "自主评估" in display
    ui.defer_interrupt = True
    ui.interrupt(signal.SIGINT, None)
    assert ui.stop_requested
    with pytest.raises(KeyboardInterrupt):
        ui.interrupt(signal.SIGINT, None)
    assert json.loads((tmp_path / "training-status.json").read_text())["stop_requested"]

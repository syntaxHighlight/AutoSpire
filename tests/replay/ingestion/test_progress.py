"""Progress stays on stderr and never changes the machine-readable result."""

import io
import json

from rich.console import Console

from replay.ingestion.progress import DownloadProgress
from tests.replay.ingestion.test_dataset import run, setup, source


class Network:
    def snapshot(self):
        return dict(rate=60, body_bytes=1048576, active=2, wait_seconds=12)


def test_display_includes_counts_transfer_rate_and_backoff():
    output = io.StringIO()
    console = Console(file=output, width=140, color_system=None)
    display = DownloadProgress(Network(), console=console)
    display.update(
        dict(
            phase="downloading",
            indexed=10,
            resolved=4,
            counts={"archived": 2, "pending": 1, "out_of_scope": 1},
        )
    )
    console.print(display.render())
    text = output.getvalue()
    for expected in (
        "下载日志",
        "4/10",
        "已入库 2",
        "待重试 1",
        "1.00 MiB",
        "60 请求/分钟",
        "限速等待 12.0s",
    ):
        assert expected in text


def test_disabled_progress_does_not_render():
    output = io.StringIO()
    with DownloadProgress(Network(), enabled=False, console=Console(file=output)) as display:
        display.update(dict(phase="finished"))
    assert output.getvalue() == ""


def test_index_progress_shows_page_when_known_count_does_not_change() -> None:
    output = io.StringIO()
    console = Console(file=output, width=140, color_system=None)
    display = DownloadProgress(Network(), console=console)
    display.update(dict(phase="indexing", indexed=9000, index_page=4, index_pass=0))
    console.print(display.render())
    assert "下一页 4" in output.getvalue()
    assert "扫描轮次 1" in output.getvalue()


def test_time_exclusions_are_separate_from_download_completion():
    output = io.StringIO()
    console = Console(file=output, width=140, color_system=None)
    display = DownloadProgress(Network(), console=console)
    display.update(
        dict(
            phase="downloading",
            indexed=100,
            resolved=85,
            processed=5,
            counts={"outside_time_window": 80, "archived": 5},
        )
    )
    console.print(display.render())
    assert "5/20" in output.getvalue()
    assert "时间跳过 80" in output.getvalue()


def test_command_stdout_remains_json_and_progress_is_on_stderr(tmp_path, monkeypatch, capsys):
    setup(tmp_path, monkeypatch, [source()], mode="archive")
    run(monkeypatch, tmp_path, "archive", "--recorder-version", "7")
    captured = capsys.readouterr()
    assert json.loads(captured.out)["phase"] == "finished"
    assert "采集完成" in captured.err
    assert not (tmp_path / "progress.json").exists()
    # Legacy progress files are neither read nor overwritten on resume.
    legacy = tmp_path / "progress.json"
    legacy.write_text("stale progress, not JSON")
    run(monkeypatch, tmp_path, "archive", "--no-progress")
    captured = capsys.readouterr()
    assert json.loads(captured.out)["phase"] == "finished"
    assert captured.err == ""
    assert legacy.read_text() == "stale progress, not JSON"

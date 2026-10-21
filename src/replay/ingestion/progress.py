"""Terminal presentation of committed acquisition state and live network activity."""

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.text import Text

PHASES = {
    "verifying": "读取已有归档状态",
    "indexing": "发现来源",
    "downloading": "下载日志",
    "finished": "采集完成",
    "finished_with_pending": "结束，仍有待重试来源",
    "download_budget_reached": "已达下载数量上限",
    "transfer_budget_reached": "已达传输预算",
    "paused_after_errors": "连续失败，已暂停",
    "interrupted": "已中断，可恢复",
    "old_version_boundary_reached": "连续旧格式，已早停（未全量检查）",
}


class DownloadProgress:
    def __init__(self, client, *, enabled=True, console=None):
        self.client = client
        self.enabled = enabled
        self.state = {"phase": "verifying"}
        self.bar = Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            TextColumn("{task.completed:.0f}/{task.fields[expected]}"),
            TimeElapsedColumn(),
            auto_refresh=False,
        )
        self.task = self.bar.add_task("准备采集", total=None, expected="?")
        self.live = Live(
            console=console or Console(stderr=True),
            get_renderable=self.render,
            refresh_per_second=4,
            redirect_stdout=False,
            redirect_stderr=False,
        )

    def __enter__(self):
        if self.enabled:
            self.live.start(refresh=True)
        return self

    def __exit__(self, *exc):
        if self.enabled:
            self.live.stop()

    def update(self, state):
        self.state = dict(state)

    def render(self):
        state = self.state
        phase = state.get("phase", "verifying")
        discovering = phase in {"indexing", "verifying"}
        indexed = state.get("indexed", 0)
        counts = state.get("counts", {})
        skipped = counts.get("outside_time_window", 0)
        completed = (
            indexed if discovering else state.get("processed", state.get("resolved", 0) - skipped)
        )
        total = None if discovering else indexed - skipped
        self.bar.update(
            self.task,
            description=PHASES.get(phase, phase),
            completed=completed,
            total=total,
            expected="?" if total is None else str(total),
        )
        saved = counts.get("archived", 0) + counts.get("ready", 0)
        rejected = counts.get("out_of_scope", 0) + counts.get("rejected", 0)
        metrics = Text(
            f"已入库 {saved} · "
            f"范围外/拒绝 {rejected} · 不可用 {counts.get('unavailable', 0)} · "
            f"待重试 {counts.get('pending', 0)} · 时间跳过 {skipped}"
        )
        if phase == "indexing" and "index_page" in state:
            metrics.append(
                f"\n扫描轮次 {state.get('index_pass', 0) + 1} · "
                f"下一页 {state['index_page']}"
            )
        screening = state.get("source_screening", {})
        if screening:
            metrics.append(
                f"\n初筛通过 {screening.get('ready', 0)} · "
                f"初筛拒绝 {screening.get('rejected', 0)} · "
                f"初筛待核查 {screening.get('pending', 0)}（尚未验证可训练）"
            )
        network = (
            self.client.snapshot()
            if hasattr(self.client, "snapshot")
            else {
                "rate": self.client.rate,
                "body_bytes": 0,
                "active": 0,
                "wait_seconds": 0,
            }
        )
        wait = network["wait_seconds"] if phase in {"indexing", "downloading"} else 0
        activity = f" · 限速等待 {wait:.1f}s" if wait > 0 else ""
        transferred = network["body_bytes"] / 1024 / 1024
        detail = Text(
            f"本轮接收 {transferred:.2f} MiB · {network['rate']:g} 请求/分钟 · "
            f"活动请求 {network['active']}{activity}"
        )
        return Panel(Group(self.bar, metrics, detail), title="回放数据采集", border_style="cyan")

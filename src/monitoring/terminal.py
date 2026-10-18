"""Shared terminal progress and learning summaries for training stages."""

import collections
import signal
from collections.abc import Iterable, Iterator, Mapping
from types import FrameType, TracebackType
from typing import Any

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text


class TrainingCountColumn(ProgressColumn):
    """Show usable progress only when the trainer knows a total."""

    def render(self, task: Task) -> Text:
        if task.total is None:
            return Text("进行中")
        return Text(f"{task.completed:g}/{task.total:g}")


class TrainingUI:
    """Bounded terminal display; SIGINT waits for the current atomic update."""

    def __init__(self, manage_signals: bool = True) -> None:
        self.manage_signals = manage_signals
        self.console = Console()
        self.progress = Progress(
            SpinnerColumn(), TextColumn("{task.description}"), BarColumn(),
            TrainingCountColumn(), TimeElapsedColumn(),
            TimeRemainingColumn(),
        )
        self.task = self.progress.add_task("准备", total=None)
        self.messages: collections.deque[str] = collections.deque(maxlen=6)
        self.metrics: dict[str, str] = {}
        self.live = Live(self.render(), console=self.console, refresh_per_second=4)
        self.stop_requested = False
        self.defer_interrupt = False
        self.previous_handler: Any = None

    def render(self) -> Group:
        panels = [Panel(Text("\n".join(self.messages)), title="训练日志")]
        if self.metrics:
            table = Table.grid(padding=(0, 2), expand=True)
            table.add_column(style="cyan", no_wrap=True)
            table.add_column(ratio=1, overflow="fold")
            for key, value in self.metrics.items():
                table.add_row(Text(key), Text(value))
            panels.insert(0, Panel(table, title="训练状态与学习效果"))
        return Group(self.progress, *panels)

    def log(self, message: str) -> None:
        self.messages.append(message)
        self.live.update(self.render())

    def summary(self, values: Mapping[str, object]) -> None:
        """Update persistent named metrics; pre-format percentages at the caller."""
        self.metrics.update({key: str(value) for key, value in values.items()})
        self.live.update(self.render())

    def stage(self, label: str, total: float | None = None, completed: float = 0) -> None:
        self.progress.reset(self.task, description=label, total=total, completed=int(completed))
        self.live.update(self.render())

    def update(self, completed: float | None = None, *, advance: float | None = None) -> None:
        self.progress.update(self.task, completed=completed, advance=advance)
        self.live.update(self.render())

    def track[T](self, source: Iterable[T], label: str,
                 total: float | None = None) -> Iterator[T]:
        self.stage(label, total)
        for item in source:
            yield item
            self.update(advance=1)

    def interrupt(self, signum: int, frame: FrameType | None) -> None:
        if self.stop_requested or not self.defer_interrupt:
            raise KeyboardInterrupt
        self.stop_requested = True
        self.log("收到 Ctrl+C，完成当前更新后保存并退出；再次按下将立即退出。")

    def __enter__(self) -> "TrainingUI":
        if self.manage_signals:
            self.previous_handler = signal.signal(signal.SIGINT, self.interrupt)
        self.live.start()
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        if self.manage_signals:
            signal.signal(signal.SIGINT, self.previous_handler)
        self.live.stop()

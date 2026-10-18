"""Render committed IR batch counters in the invoking terminal."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from rich.console import Console, Group
from rich.live import Live
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.text import Text

ProgressCallback = Callable[[dict[str, Any]], None]


@contextmanager
def ir_progress(*, enabled: bool = True, console: Console | None = None) -> Iterator[ProgressCallback]:
    """Keep progress on stderr; stdout remains the command's JSON result."""
    if not enabled:
        yield lambda event: None
        return
    console = console or Console(stderr=True)
    progress = Progress(SpinnerColumn(), TextColumn('{task.description}'), BarColumn(),
                        TextColumn('{task.completed:.0f}/{task.total:.0f}'), TimeElapsedColumn(),
                        console=console, auto_refresh=False)
    task = progress.add_task('检查输入', total=0)
    phases = {'checking': '检查输入', 'snapshot': '准备运行快照',
              'running': '构建 IR', 'verifying': '独立复播验收',
              'auditing': '隔离复播与对照', 'complete': '完成'}
    with Live(Group(progress, Text('等待来源清单')), console=console, refresh_per_second=4) as live:
        def update(event: dict[str, Any]) -> None:
            progress.update(task, description=phases[event['phase']],
                            total=event.get('total', 0), completed=event.get('completed', 0))
            counts = Text(f"通关 {event.get('victories', 0)} · "
                          f"前缀 {event.get('prefixes', 0)} · "
                          f"无产物 {event.get('unpublished', 0)} · "
                          f"缓存 {event.get('reused', 0)} · 战斗 {event.get('combats', 0)}")
            if event['phase'] == 'auditing':
                counts.append(f" · 审计通过 {event.get('verified', 0)} · 审计失败 {event.get('failed', 0)}")
            live.update(Group(progress, counts))
        yield update

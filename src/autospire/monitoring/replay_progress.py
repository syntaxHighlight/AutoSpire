"""Live replay progress from committed summaries, compatible with frozen converters."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import BarColumn, Progress, TaskID, TextColumn, TimeElapsedColumn


def make_progress(console: Console | None = None) -> Progress:
    return Progress(
        TextColumn('{task.description}'), BarColumn(),
        TextColumn('{task.completed:.0f}/{task.total:.0f}'),
        TextColumn('完整记录 {task.fields[recordings]} · 胜负结算 {task.fields[full]} · 通关 {task.fields[wins]}'),
        TextColumn('样本 {task.fields[samples]} · 战斗 {task.fields[combats]}'),
        TimeElapsedColumn(), refresh_per_second=4, console=console,
    )


def update_progress(progress: Progress, task: TaskID, dataset: Path,
                    *, previous_mtime: int | None = None) -> None:
    try:
        summary = dataset / 'conversion-summary.json'
        if previous_mtime is not None and summary.stat().st_mtime_ns == previous_mtime:
            return
        rows = json.loads(summary.read_text())
    except (OSError, ValueError):
        # Older frozen converters write the file in place; retry an incomplete
        # write on the next refresh without resetting the last valid display.
        return
    progress.update(task, completed=len(rows), samples=sum(r.get('samples', 0) for r in rows),
                    combats=sum(r.get('completed_combats', 0) for r in rows),
                    full=sum(bool(r.get('success')) for r in rows),
                    recordings=sum(bool(r.get('success') or r.get('recording_complete')) for r in rows),
                    wins=sum(bool(r.get('success') and r.get('victory')) for r in rows))


def run_with_progress(args: list[str], *, root: Path, env: dict[str, str], dataset: Path,
                      progress: Progress, task: TaskID, report: bool = False) -> None:
    log = dataset / ('report.log' if report else 'conversion.log')
    summary = dataset / 'conversion-summary.json'
    previous_mtime = summary.stat().st_mtime_ns if not report and summary.exists() else None
    with log.open('a') as stream:
        process = subprocess.Popen(args, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                update_progress(progress, task, dataset, previous_mtime=previous_mtime)
                time.sleep(0.2)
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    update_progress(progress, task, dataset, previous_mtime=previous_mtime)
    if process.returncode:
        tail = '\n'.join(log.read_text(errors='replace').splitlines()[-15:])
        progress.console.print(f'运行失败，日志：{log}', style='red', markup=False)
        progress.console.print(tail, markup=False)
        raise subprocess.CalledProcessError(process.returncode, args)


def print_report(path: Path, console: Console) -> None:
    data: dict[str, Any] = json.loads(path.read_text())
    counts = data['counts']
    console.print(f"报告已保存：{path}", markup=False)
    console.print(f"完整记录 {counts.get('complete_recording_runs', counts['full_runs']):,} · "
                  f"胜负结算 {counts['full_runs']:,} · 通关 {counts['full_victory_runs']:,} · "
                  f"已核验样本 {counts['samples']:,} · 完整战斗 {counts['completed_combats']:,}")

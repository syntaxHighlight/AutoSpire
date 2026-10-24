"""Export pinned replay IR into validated, prepacked training trajectories."""

import argparse
import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn

from training.preprocessing.config import load_config

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('command', choices=('check', 'run', 'resume', 'status', 'report'))
    parser.add_argument('--config', type=Path, default=Path('configs/preprocess/replay.yaml'))
    parser.add_argument('--batch', type=Path, action='append', help='输入 replay 批次目录，可重复指定')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--catalog', type=Path)
    parser.add_argument('--engine', type=Path, help='校验此引擎与 replay 冻结运行时一致；不替换执行引擎')
    parser.add_argument('--dotnet', type=Path, help='校验运行时一致；必须与 --engine 一起使用')
    parser.add_argument('--derived-only', action=argparse.BooleanOptionalAction, default=None,
                        help='仅从已有 finalized 数组缓存增量生成训练输入，不复播游戏')
    parser.add_argument('--data-jit', choices=('off', 'numba'))
    parser.add_argument('--workers', type=int)
    parser.add_argument('--timeout', type=float)
    parser.add_argument('--include-prefixes', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--reuse', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--run-hash', action='append', help='仅处理指定来源，可重复指定')
    parser.add_argument('--progress', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    try:
        from training.preprocessing.batch import check, run
        from training.preprocessing.store import status

        overrides: dict[str, object] = {key: getattr(args, key) for key in (
            'output', 'catalog', 'engine', 'dotnet', 'workers', 'timeout', 'include_prefixes', 'reuse',
            'derived_only', 'data_jit')}
        overrides.update(batches=args.batch, run_hashes=args.run_hash)
        config = load_config(args.config, overrides, root=ROOT)
        if args.command in {'status', 'report'}:
            report = status(config.output)
        else:
            console = Console(stderr=True)
            with Progress(TextColumn('{task.description}'), BarColumn(), TaskProgressColumn(),
                          TimeElapsedColumn(), console=console, disable=not args.progress) as display:
                task = display.add_task('预处理 · 检查输入', total=None)

                def progress(event: dict[str, Any]) -> None:
                    if event.get('phase') == 'checking':
                        total = event.get('total')
                        count = '' if total is None else f" · {event['completed']}/{total}"
                        display.update(task, total=total, completed=event.get('completed', 0),
                                       description=f"预处理 · 检查输入{count} · {event['detail']}")
                        return
                    display.update(task, total=event.get('total'), completed=event.get('completed', 0),
                                   description=f"预处理 · {event.get('phase', 'running')} · "
                                   f"成功 {event.get('succeeded', 0)} · 失败 {event.get('failed', 0)}")

                report = (check(config, on_progress=progress) if args.command == 'check' else
                          run(config, on_progress=progress, resume=args.command == 'resume'))
        result = report if args.command in {'report', 'check'} else {
            key: value for key, value in report.items() if key != 'rows'}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        summary = report.get('summary', {})
        return 1 if args.command in {'check', 'run', 'resume'} and summary.get('failed', 0) else 0
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

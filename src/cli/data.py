"""Build replay IR and prepared training data with the same local engine version."""

import argparse
import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn

from cli import data_pipeline

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('command', choices=('check', 'run', 'resume', 'status'))
    parser.add_argument('--replay-config', type=Path, default=Path('configs/replays/ir-sql.yaml'))
    parser.add_argument('--preprocess-config', type=Path, default=Path('configs/preprocess/replay.yaml'))
    parser.add_argument('--workers', type=int)
    parser.add_argument('--progress', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    try:
        config = data_pipeline.load_config(args.replay_config, args.preprocess_config,
                                           root=ROOT, workers=args.workers)
        if args.command == 'status':
            result = data_pipeline.status(config)
        else:
            with Progress(TextColumn('{task.description}'), BarColumn(), TaskProgressColumn(),
                          TimeElapsedColumn(), console=Console(stderr=True),
                          disable=not args.progress) as display:
                task = display.add_task('replay · 检查输入', total=None)

                def update(event: dict[str, Any]) -> None:
                    display.update(task, description=f"{event.get('stage', 'preprocess')} · "
                                   f"{event.get('phase', 'checking')}",
                                   total=event.get('total'), completed=event.get('completed', 0))

                result = (data_pipeline.check(config, ROOT, on_progress=update)
                          if args.command == 'check' else data_pipeline.run(
                              config, ROOT, resume=args.command == 'resume', on_progress=update))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if result['state'] == 'failed' else 0
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

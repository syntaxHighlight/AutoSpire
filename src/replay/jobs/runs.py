"""Separate batch results while retaining a shared content-addressed runtime store."""

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from replay.artifacts import exists, read_json


def allocate_run(config: dict[str, Any]) -> dict[str, Any]:
    if config.get('output_mode', 'single') == 'single':
        return config
    base = Path(config['output'])
    if base.resolve().is_relative_to(Path(config['engine']).resolve()):
        raise ValueError('输出目录不能位于引擎目录内')
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ-') + uuid4().hex[:8]
    output = base / 'runs' / name
    output.mkdir(parents=True, exist_ok=False)
    return dict(config, output=str(output), output_mode='single',
                snapshot_store=config.get('snapshot_store') or str(base),
                run_id=name, output_root=str(base))


def list_runs(output: Path) -> list[dict[str, str]]:
    records = []
    for directory in sorted((output / 'runs').glob('*'), reverse=True):
        path = directory / 'run.json'
        if not directory.is_dir() or not exists(path):
            continue
        # Only published run metadata counts; an allocated/preflight-failed directory does not.
        run = read_json(path)
        if run.get('format') == 'autospire-ir-batch-v1':
            records.append(dict(run_id=path.parent.name, output=str(path.parent),
                                snapshot=run['snapshot']))
    return records


def resolve_run(output: Path, run_id: str | None = None, *, prefer_latest: bool = False) -> Path:
    if run_id is not None:
        if not re.fullmatch(r'[a-zA-Z0-9_.-]+', run_id) or run_id in {'.', '..'}:
            raise ValueError('invalid run ID')
        selected = output / 'runs' / run_id
        if not exists(selected / 'run.json'):
            raise ValueError(f'没有运行记录：{selected}')
        return selected
    if not prefer_latest and exists(output / 'run.json'):
        return output
    records = list_runs(output)
    return Path(records[0]['output']) if records else output

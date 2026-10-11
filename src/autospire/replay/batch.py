"""Prepare immutable replay inputs and run the maintained conversion/report tools."""
from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from autospire.monitoring.replay_progress import make_progress, print_report, run_with_progress
from autospire.replay.snapshot import copy_files
from autospire.replay.snapshot import file_hash as _sha


def _read(path: Path) -> Any:
    return json.loads(path.read_text())


def _write(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def _identity(config: dict[str, Any]) -> dict[str, Any]:
    return {'search_limit': 32} | {
        k: v for k, v in config.items() if k not in {'workers', 'worker_timeout', 'reuse'}
    }


def check_inputs(config: dict[str, Any], root: Path) -> dict[str, Any]:
    """Check every source before creating output or starting native processes."""
    dotnet = Path(config['dotnet'])
    if not dotnet.is_file() or not os.access(dotnet, os.X_OK):
        raise ValueError(f'dotnet 不存在或不可执行：{dotnet}')
    engine = Path(config['engine'])
    if Path(config['output']).resolve().is_relative_to(engine.resolve()):
        raise ValueError('输出目录不能位于引擎目录内')
    for relative in ('lib/sts2.dll', 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll',
                     'src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll'):
        if not (engine / relative).is_file():
            raise ValueError(f'引擎缺少文件：{engine / relative}')
    manifests, hashes, seen = {}, {}, set()
    for source in config['sources']:
        path = Path(source['manifest'])
        manifest = _read(path)
        if not isinstance(manifest, dict) or not isinstance(manifest.get('runs'), list):
            raise ValueError(f'来源清单缺少 runs：{path}')
        hashes[str(path)] = _sha(path)
        for row in manifest['runs']:
            key = row.get('run_hash')
            if (not isinstance(key, str) or not key or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in key)
                    or key in seen):
                raise ValueError(f'来源 ID 重复或不合法：{key}')
            seen.add(key)
            raw = Path(row['path'])
            raw = raw if raw.is_absolute() else root / raw
            if hashlib.sha256(gzip.decompress(raw.read_bytes())).hexdigest() != row['sha256']:
                raise ValueError(f'来源内容哈希变化：{key}')
            row['path'] = str(raw.resolve())
        manifests[source['name']] = manifest
    hashes[str(dotnet)] = _sha(dotnet)
    for path in sorted(engine.rglob('*')):
        if path.is_file():
            hashes[str(path)] = _sha(path)
    return {'manifests': manifests, 'input_fingerprints': hashes, 'source_count': len(seen)}


def validate_run(config: dict[str, Any], inputs: dict[str, Any] | None = None) -> dict[str, Any]:
    output = Path(config['output'])
    metadata = _read(output / 'run.json')
    if metadata.get('format_version') != 2:
        raise ValueError('输出目录的代码快照布局不兼容，请指定新的 --output')
    if _identity(metadata['identity']) != _identity(config):
        raise ValueError('输出目录已有不同的数据或恢复配置，请指定新的 --output；并发、超时和 reuse 可原地调整')
    if inputs is not None and metadata['input_fingerprints'] != inputs['input_fingerprints']:
        raise ValueError('原始来源清单或引擎已改变，请指定新的 --output')
    for relative, expected in metadata['frozen_fingerprints'].items():
        if _sha(output / relative) != expected:
            raise ValueError(f'固定运行文件已改变：{relative}')
    return dict(metadata)


def check_output(config: dict[str, Any], inputs: dict[str, Any]) -> None:
    output = Path(config['output'])
    if (output / 'run.json').exists():
        validate_run(config, inputs)
    elif output.exists() and any(path.name != '.run.lock' for path in output.iterdir()):
        raise ValueError('输出目录非空且没有有效 run.json，请指定新的 --output')


def prepare_run(config: dict[str, Any], root: Path, inputs: dict[str, Any]) -> dict[str, Any]:
    output = Path(config['output'])
    if (output / 'run.json').exists():
        return validate_run(config, inputs)
    if any(path.name != '.run.lock' for path in output.iterdir()):
        raise ValueError('输出目录非空且没有有效 run.json，请指定新的 --output')
    with tempfile.TemporaryDirectory(prefix='.prepare-', dir=output) as temporary:
        staging = Path(temporary)
        engine = Path(config['engine'])
        files = {str(Path('snapshot') / p.relative_to(root)): p
                 for p in sorted((root / 'src/autospire').rglob('*.py'))}
        files.update({str(Path('engine') / p.relative_to(engine)): p
                      for p in engine.rglob('*') if p.is_file()})
        fingerprints = copy_files(staging, files)
        for name, manifest in inputs['manifests'].items():
            cohort = staging / 'datasets' / name
            cohort.mkdir(parents=True)
            _write(cohort / 'manifest.json', manifest)
            fingerprints[str((cohort / 'manifest.json').relative_to(staging))] = _sha(cohort / 'manifest.json')
        metadata = dict(format_version=2, identity=_identity(config),
                        input_fingerprints=inputs['input_fingerprints'], source_count=inputs['source_count'],
                        python=sys.version, frozen_fingerprints=fingerprints)
        for name in ('snapshot', 'engine', 'datasets'):
            (staging / name).replace(output / name)
        _write(output / 'run.json', metadata)
    return metadata


def _sources(config: dict[str, Any], names: list[str] | None) -> list[dict[str, Any]]:
    known = {s['name'] for s in config['sources']}
    if names and set(names) - known:
        raise ValueError('未知数据组：' + ', '.join(sorted(set(names) - known)))
    return [s for s in config['sources'] if not names or s['name'] in names]


def command(config: dict[str, Any], source: dict[str, Any], *, report: bool) -> list[str]:
    output = Path(config['output'])
    dataset = output / 'datasets' / source['name']
    module = ('autospire.replay.validation.report' if report
              else 'autospire.replay.execution.command')
    args = [sys.executable, '-m', module, '--dataset', str(dataset)]
    if report:
        args += ['--output', str(dataset / 'replay-report.json')]
    else:
        args += ['--engine', str(output / 'engine'), '--workers', str(config['workers']),
                 '--worker-timeout', str(config['worker_timeout'])]
        if config['include_noncombat']:
            args.append('--include-noncombat')
        if config['reuse']:
            args.append('--reuse')
        args += ['--recovery', config['recovery'], '--reload-limit', str(config['reload_limit'])]
        args += ['--search-limit', str(config.get('search_limit', 32))]
    if source['allow_unknown_environment']:
        args.append('--allow-unknown-environment')
    return args


def status(config: dict[str, Any], names: list[str] | None = None) -> dict[str, Any]:
    output = Path(config['output'])
    validate_run(config)
    groups = []
    for source in _sources(config, names):
        dataset = output / 'datasets' / source['name']
        path = dataset / 'conversion-summary.json'
        rows = _read(path) if path.exists() else []
        groups.append(dict(name=source['name'], total=len(_read(dataset / 'manifest.json')['runs']),
                           processed=len(rows), samples=sum(r.get('samples', 0) for r in rows),
                           completed_combats=sum(r.get('completed_combats', 0) for r in rows),
                           full_runs=sum(bool(r.get('success')) for r in rows),
                           complete_recording_runs=sum(bool(r.get('success') or r.get('recording_complete')) for r in rows),
                           wins=sum(bool(r.get('success') and r.get('victory')) for r in rows)))
    return {'output': str(output), 'groups': groups}


def execute(config: dict[str, Any], root: Path, *, report_only: bool = False,
            names: list[str] | None = None) -> None:
    sources = _sources(config, names)
    inputs = None if report_only else check_inputs(config, root)
    output = Path(config['output'])
    if report_only and not (output / 'run.json').exists():
        raise ValueError('输出目录尚未运行，不能生成报告')
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('输出目录已有运行中的任务') from error
        if report_only:
            validate_run(config)
        else:
            assert inputs is not None
            prepare_run(config, root, inputs)
        _write(output / 'last-invocation.json', dict(config=config, sources=[s['name'] for s in sources],
                                                   command='report' if report_only else 'run'))
        env = dict(os.environ, PYTHONPATH=str(output / 'snapshot/src'), AUTOSPIRE_DOTNET=config['dotnet'])
        with make_progress() as progress:
            for source in sources:
                dataset = output / 'datasets' / source['name']
                total = len(_read(dataset / 'manifest.json')['runs'])
                task = progress.add_task(source['name'], total=total, samples=0, combats=0, full=0, wins=0, recordings=0)
                if not report_only:
                    progress.console.print(f"{source['name']} · 并发 {config['workers']} · 单条超时 {config['worker_timeout']} 秒")
                    run_with_progress(command(config, source, report=False), root=root, env=env,
                                      dataset=dataset, progress=progress, task=task)
                progress.update(task, description=source['name'] + ' · 校验报告')
                run_with_progress(command(config, source, report=True), root=root, env=env,
                                  dataset=dataset, progress=progress, task=task, report=True)
                progress.update(task, description=source['name'] + ' · 完成')
                progress.stop_task(task)
                print_report(dataset / 'replay-report.json', progress.console)

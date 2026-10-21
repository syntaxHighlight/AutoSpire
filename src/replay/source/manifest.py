"""Validate pinned source manifests before starting an IR batch."""

import json
import os
from pathlib import Path
from typing import Any

from game.runtime import runtime_files
from replay.snapshot import file_hash as _sha
from replay.source.profiles import replay_profile
from replay.source.storage import is_database, manifest_fingerprint, read_manifest, read_source


def _read(path: Path) -> Any:
    return json.loads(path.read_text())


def check_inputs(config: dict[str, Any], root: Path) -> dict[str, Any]:
    """Check every source before creating output or starting native processes."""
    dotnet = Path(config['dotnet'])
    if not dotnet.is_file() or not os.access(dotnet, os.X_OK):
        raise ValueError(f'dotnet 不存在或不可执行：{dotnet}')
    engine = Path(config['engine'])
    if Path(config['output']).resolve().is_relative_to(engine.resolve()):
        raise ValueError('输出目录不能位于引擎目录内')
    dependencies = runtime_files(engine)
    manifests, hashes, seen = {}, {}, set()
    assignments = {}
    if config.get('profiles'):
        profile_path = Path(config['profiles'])
        assignments = _read(profile_path)
        if not isinstance(assignments, dict):
            raise ValueError('解锁配置赋值必须是按来源 ID 索引的映射')
        hashes[str(profile_path)] = _sha(profile_path)
    for source in config['sources']:
        path = Path(source['manifest'])
        manifest = read_manifest(path)
        hashes[str(path)] = manifest_fingerprint(manifest) if is_database(path) else _sha(path)
        for row in manifest['runs']:
            if not isinstance(row, dict):
                raise ValueError(f'来源清单条目必须是映射：{path}')
            key = row.get('run_hash')
            if (not isinstance(key, str) or not key or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in key)
                    or key in seen):
                raise ValueError(f'来源 ID 重复或不合法：{key}')
            seen.add(key)
            if key in assignments:
                if not isinstance(assignments[key], dict):
                    raise ValueError(f'来源解锁配置必须是映射：{key}')
                row['replay_profile'] = assignments[key]
            replay_profile(row)
            raw = Path(row['path'])
            raw = raw if raw.is_absolute() else root / raw
            row['path'] = str(raw.resolve())
            try:
                if row.get('storage') == 'sqlite' or is_database(raw):
                    row['storage'] = 'sqlite'
                # Preflight pins integrity; semantic admission belongs to each
                # compiler job, so one later bad header cannot abort the cohort.
                read_source(row)
            except ValueError as error:
                raise ValueError(f'来源内容校验失败：{key}: {error}') from error
        manifests[source['name']] = manifest
    hashes[str(dotnet)] = _sha(dotnet)
    for path in dependencies.values():
        hashes[str(path)] = _sha(path)
    inputs = {'manifests': manifests, 'input_fingerprints': hashes, 'source_count': len(seen)}
    return inputs

"""Validate pinned source manifests before starting an IR batch."""

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from autospire.replay.profiles import replay_profile
from autospire.replay.snapshot import file_hash as _sha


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
    for relative in ('lib/sts2.dll', 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll',
                     'src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll'):
        if not (engine / relative).is_file():
            raise ValueError(f'引擎缺少文件：{engine / relative}')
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
            if key in assignments:
                if not isinstance(assignments[key], dict):
                    raise ValueError(f'来源解锁配置必须是映射：{key}')
                row['replay_profile'] = assignments[key]
            replay_profile(row)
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
    inputs = {'manifests': manifests, 'input_fingerprints': hashes, 'source_count': len(seen)}
    return inputs

"""Configuration for exporting pinned replay batches into training inputs."""

import math
import re
from dataclasses import dataclass
from pathlib import Path

import yaml  # type: ignore[import-untyped]


@dataclass(frozen=True)
class PreprocessConfig:
    batches: tuple[Path, ...]
    output: Path
    workers: int = 2
    timeout: float = 240
    include_prefixes: bool = True
    reuse: bool = True
    run_hashes: tuple[str, ...] = ()
    catalog: Path | None = None
    engine: Path | None = None
    dotnet: Path | None = None
    derived_only: bool = False
    data_jit: str = 'off'

    def __post_init__(self) -> None:
        if ((not self.batches and not self.derived_only)
                or len(set(self.batches)) != len(self.batches)):
            raise ValueError('batches must contain distinct replay batch directories')
        if type(self.derived_only) is not bool:
            raise ValueError('derived_only must be a boolean')
        if self.data_jit not in ('off', 'numba'):
            raise ValueError('data_jit must be off or numba')
        if self.derived_only and (self.run_hashes or self.engine is not None
                                  or self.catalog is not None or self.dotnet is not None):
            raise ValueError('derived-only preparation uses the complete finalized dataset')
        if type(self.workers) is not int or self.workers < 1:
            raise ValueError('workers must be a positive integer')
        if type(self.timeout) not in (int, float) or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('timeout must be a positive finite number')
        if type(self.include_prefixes) is not bool or type(self.reuse) is not bool:
            raise ValueError('include_prefixes and reuse must be booleans')
        if self.dotnet is not None and self.engine is None:
            raise ValueError('dotnet override requires an explicit preprocessing engine')
        if (len(set(self.run_hashes)) != len(self.run_hashes)
                or any(not re.fullmatch(r'[a-zA-Z0-9_-]+', key) for key in self.run_hashes)):
            raise ValueError('run_hashes must contain distinct source IDs')
        output = self.output.resolve()
        for batch in self.batches:
            source = batch.resolve()
            if output.is_relative_to(source) or source.is_relative_to(output):
                raise ValueError('preprocessing output must be separate from replay batches')

    def to_dict(self) -> dict[str, object]:
        return dict(batches=[str(path) for path in self.batches], output=str(self.output),
                    workers=self.workers, timeout=self.timeout,
                    include_prefixes=self.include_prefixes, reuse=self.reuse,
                    run_hashes=list(self.run_hashes),
                    catalog=str(self.catalog) if self.catalog is not None else None,
                    engine=str(self.engine) if self.engine is not None else None,
                    dotnet=str(self.dotnet) if self.dotnet is not None else None,
                    derived_only=self.derived_only, data_jit=self.data_jit)


def _path(value: object, root: Path) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError('expected a nonempty path')
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def load_config(path: Path, overrides: dict[str, object], *, root: Path) -> PreprocessConfig:
    """Resolve YAML and explicit overrides relative to the project root."""
    from training.config import ConfigLoader

    try:
        raw = yaml.load(_path(path, root).read_text(), Loader=ConfigLoader)
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f'cannot read preprocessing config {path}: {exc}') from exc
    if not isinstance(raw, dict) or any(not isinstance(key, str) for key in raw):
        raise ValueError('preprocessing config must be a mapping')
    values = raw | {key: value for key, value in overrides.items() if value is not None}
    if values.get('derived_only'):
        # Source configuration is irrelevant when converting a finalized output.
        for key, default in (('batches', []), ('catalog', None), ('engine', None),
                             ('dotnet', None), ('run_hashes', [])):
            if overrides.get(key) is None:
                values[key] = default
    allowed = {'batches', 'output', 'workers', 'timeout', 'include_prefixes', 'reuse',
               'run_hashes', 'catalog', 'engine', 'dotnet', 'derived_only', 'data_jit'}
    if values.keys() - allowed:
        raise ValueError(f'unknown preprocessing fields: {sorted(values.keys() - allowed)}')
    batches = values.get('batches', [] if values.get('derived_only') else None)
    if not isinstance(batches, (list, tuple)):
        raise ValueError('batches must be a list of replay batch directories')
    hashes = values.get('run_hashes', [])
    if not isinstance(hashes, (list, tuple)) or any(not isinstance(key, str) for key in hashes):
        raise ValueError('run_hashes must be a list of source IDs')
    return PreprocessConfig(
        batches=tuple(_path(value, root) for value in batches),
        output=_path(values.get('output'), root), workers=values.get('workers', 2),
        timeout=values.get('timeout', 240), include_prefixes=values.get('include_prefixes', True),
        reuse=values.get('reuse', True), run_hashes=tuple(hashes),
        catalog=_path(values['catalog'], root) if values.get('catalog') is not None else None,
        engine=_path(values['engine'], root) if values.get('engine') is not None else None,
        dotnet=_path(values['dotnet'], root) if values.get('dotnet') is not None else None,
        derived_only=values.get('derived_only', False), data_jit=values.get('data_jit', 'off'),
    )

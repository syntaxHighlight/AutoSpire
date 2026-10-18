"""Resolve the shared replay runner configuration independently of the current directory."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

_DEFAULTS: dict[str, Any] = {
    "workers": 2,
    "initialization": "off",
    "worker_timeout": 180,
    "initialization_history": "auto",
    "recovery": "auto",
    "reload_limit": 8,
    "search_limit": 32,
    "backtrack_limit": 256,
    "include_noncombat": True,
    "reuse": True,
    "session_reuse": False,
    "cache_adjacent": False,
    "search_reuse": False,
    "replay_evidence_profile": "full",
    "replay_wire_profile": "full",
    "probe_cache": None,
    "diagnostics": "off",
    "output_mode": "single",
    "snapshot_store": None,
}
_REQUIRED = {"engine", "dotnet", "output", "sources"}
_SOURCE_KEYS = {"name", "manifest", "allow_unknown_environment"}


def _keys(value: dict[Any, Any], allowed: set[str], label: str) -> None:
    unknown = [repr(key) for key in value if key not in allowed]
    if unknown:
        raise ValueError(f"{label}: unknown keys: {', '.join(sorted(unknown))}")


def _path(value: Any, *, root: Path, label: str) -> str:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{label} must be a nonempty path")
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else root / path).resolve())


def _boolean(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def load_config(
    path: Path, overrides: dict[str, Any], *, root: Path
) -> dict[str, Any]:
    """Read YAML, apply explicit CLI values, and return validated JSON-compatible values.

    All relative paths, including the configuration path, are relative to ``root``.
    Existence and executable checks belong to the runner's preflight.
    """
    root = root.resolve()
    config_path = Path(_path(path, root=root, label="config"))
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"cannot read replay config {config_path}: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError("replay config must be a YAML mapping")
    allowed = _REQUIRED | set(_DEFAULTS) | {"profiles", "initialization_history"}
    _keys(raw, allowed, "replay config")
    explicit = {key: value for key, value in overrides.items() if value is not None}
    _keys(explicit, allowed, "replay overrides")
    config = _DEFAULTS | raw | explicit
    missing = _REQUIRED - config.keys()
    if missing:
        raise ValueError(f"replay config missing required keys: {', '.join(sorted(missing))}")
    for key in ("engine", "dotnet", "output"):
        config[key] = _path(config[key], root=root, label=key)
    if config['output_mode'] not in ('single', 'runs'):
        raise ValueError('output_mode must be single or runs')
    if config['snapshot_store'] is not None:
        config['snapshot_store'] = _path(config['snapshot_store'], root=root, label='snapshot_store')
    if config["initialization_history"] not in ("auto", "off"):
        config["initialization_history"] = _path(config["initialization_history"], root=root, label="initialization_history")
    if config.get("profiles") is not None:
        config["profiles"] = _path(config["profiles"], root=root, label="profiles")
    if config['probe_cache'] is not None:
        config['probe_cache'] = _path(config['probe_cache'], root=root, label='probe_cache')
    if config["diagnostics"] not in ("off", "failures"):
        raise ValueError("diagnostics must be 'off' or 'failures'")
    for key in ("workers", "reload_limit", "search_limit", "backtrack_limit"):
        value = config[key]
        minimum = 0 if key in {"search_limit", "backtrack_limit"} else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    timeout = config["worker_timeout"]
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("worker_timeout must be a positive finite number")
    if config["replay_evidence_profile"] not in ("full", "core_v1"):
        raise ValueError("unsupported replay evidence profile")
    if config['replay_wire_profile'] not in ('full', 'compact_v1'):
        raise ValueError('unsupported replay wire profile')
    if config["initialization"] not in ("off", "infer"):
        raise ValueError("initialization must be off or infer")
    if config["recovery"] not in ("auto", "off"):
        raise ValueError("recovery must be 'auto' or 'off'")
    for key in ("include_noncombat", "reuse", "session_reuse", "cache_adjacent", "search_reuse"):
        config[key] = _boolean(config[key], key)
    if (config['session_reuse'] and config['initialization'] == 'infer'
            and config['initialization_history'] == 'auto'):
        raise ValueError('session_reuse requires initialization_history=off or a fixed history path')
    if config['session_reuse'] and config['workers'] > 3:
        raise ValueError('replay session reuse supports at most 3 native worker lanes')
    sources = config["sources"]
    if not isinstance(sources, list) or not sources:
        raise ValueError("sources must be a nonempty list")
    resolved_sources = []
    names: set[str] = set()
    for index, source in enumerate(sources):
        label = f"sources[{index}]"
        if not isinstance(source, dict):
            raise ValueError(f"{label} must be a mapping")
        _keys(source, _SOURCE_KEYS, label)
        name = source.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError(f"{label}.name must match [a-zA-Z0-9_-]+")
        if name in names:
            raise ValueError(f"duplicate source name: {name}")
        names.add(name)
        resolved_sources.append({
            "name": name,
            "manifest": _path(source.get("manifest"), root=root, label=f"{label}.manifest"),
            "allow_unknown_environment": _boolean(
                source.get("allow_unknown_environment", False),
                f"{label}.allow_unknown_environment",
            ),
        })
    config["sources"] = resolved_sources
    return config

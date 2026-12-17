"""Resolve the shared model and training defaults for CLI and benchmark commands."""

from pathlib import Path

PROJECT_CONFIG = Path("configs/autospire.yaml")


def preset_paths(project_config: Path = PROJECT_CONFIG, **overrides: Path | None) -> dict[str, Path]:
    from autospire.config import read_config, string

    defaults = read_config(project_config) if any(path is None for path in overrides.values()) else {}
    return {name: path if path is not None else (project_config.parent / string(defaults, name)).resolve()
            for name, path in overrides.items()}

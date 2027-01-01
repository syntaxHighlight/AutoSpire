"""Loader for the free-threaded PyO3 + rust-numpy `_spire_native` extension module."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys
from functools import cache
from pathlib import Path
from types import ModuleType


def default_extension_path(fork: Path | None = None) -> Path:
    base = fork if fork is not None else (Path(__file__).resolve().parents[3] / "vendor" / "spire-sim")
    return base / "target" / "campaign" / "release" / "_spire_native.so"


def _default_rust_frame_mib() -> int:
    """Scale default native frame budget to 25% of host RAM (capped at 64 GiB) for streaming pools."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return 2048
    if pages <= 0 or page_size <= 0:
        return 2048
    total_mib = (pages * page_size) >> 20
    return min(65536, max(2048, total_mib // 4))


def rust_frame_budget_bytes() -> int:
    raw = os.environ.get("AUTOSPIRE_RUST_FRAME_MIB")
    mib = int(raw) if raw is not None else _default_rust_frame_mib()
    if mib < 1:
        raise ValueError("Native worker and frame budgets must be positive")
    return mib << 20


def _resolve_extension_path(fork: str | Path | None) -> Path:
    if fork is None:
        return default_extension_path()
    candidate = Path(fork)
    if candidate.is_dir():
        return default_extension_path(candidate)
    return candidate


def load_native_extension(fork: str | Path | None = None) -> ModuleType:
    """Load `_spire_native.so` and assert that Python 3.14t stays GIL-disabled."""
    so_path = _resolve_extension_path(fork)
    if not so_path.is_file():
        raise FileNotFoundError(f"PyO3 native extension not found: {so_path}")
    return _load_module(so_path.resolve())


def crystal_sphere_pick(
    hidden_cells: list[tuple[int, int]],
    shown_cells: list[tuple[int, int, str]],
    remaining: int,
    total: int,
    *,
    fork: str | Path | None = None,
) -> tuple[int, int] | None:
    """Recommend the next Big-tool cell for the Crystal Sphere minigame."""
    ext = load_native_extension(fork)
    return ext.crystal_sphere_pick(hidden_cells, shown_cells, remaining, total)


@cache
def _load_module(so_path: Path) -> ModuleType:
    loader = importlib.machinery.ExtensionFileLoader("_spire_native", str(so_path))
    spec = importlib.util.spec_from_file_location("_spire_native", str(so_path), loader=loader)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to construct module spec for {so_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    is_gil_enabled = getattr(sys, "_is_gil_enabled", None)
    if callable(is_gil_enabled) and is_gil_enabled():
        raise RuntimeError("Loading _spire_native unexpectedly re-enabled the Python GIL")
    return module

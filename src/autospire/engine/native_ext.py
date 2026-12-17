"""Loader for the free-threaded PyO3 + rust-numpy `_spire_native` extension module."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
from functools import cache
from pathlib import Path
from types import ModuleType


def default_extension_path() -> Path:
    root = Path(__file__).resolve().parents[3]
    return root / "vendor" / "spire-sim" / "target" / "campaign" / "release" / "_spire_native.so"


@cache
def load_native_extension(path: str | Path | None = None) -> ModuleType:
    """Load `_spire_native.so` and assert that Python 3.14t stays GIL-disabled."""
    so_path = Path(path) if path is not None else default_extension_path()
    if not so_path.is_file():
        raise FileNotFoundError(f"PyO3 native extension not found: {so_path}")
    # ctypes uses libspire_native directly, while Python usually sees its
    # _spire_native.so symlink. Use the same module for the same allocator.
    return _load_module(so_path.resolve())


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

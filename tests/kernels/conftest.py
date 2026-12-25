"""Shared test fixtures for kernel unit tests."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Callable, Iterator
from types import ModuleType
from typing import Any

import pytest


@pytest.fixture
def import_triton_module(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], Any]]:
    """Import a Triton kernel module on CPU by stubbing ``triton`` when unavailable."""
    triton_missing = importlib.util.find_spec("triton") is None
    before = {name for name in sys.modules if name.startswith("kernels._triton_")}

    def _load(module_name: str) -> Any:
        if triton_missing and "triton" not in sys.modules:
            triton_stub = ModuleType("triton")
            tl_stub = ModuleType("triton.language")
            triton_stub.jit = lambda fn: fn  # type: ignore[attr-defined]
            triton_stub.next_power_of_2 = (  # type: ignore[attr-defined]
                lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length()
            )
            triton_stub.cdiv = lambda a, b: (a + b - 1) // b  # type: ignore[attr-defined]

            class _Constexpr:
                def __init__(self, value: Any = None) -> None:
                    self.value = value

            tl_stub.constexpr = _Constexpr  # type: ignore[attr-defined]
            triton_stub.language = tl_stub  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "triton", triton_stub)
            monkeypatch.setitem(sys.modules, "triton.language", tl_stub)
        return importlib.import_module(module_name)

    yield _load
    if triton_missing:
        for name in list(sys.modules):
            if name.startswith("kernels._triton_") and name not in before:
                sys.modules.pop(name, None)

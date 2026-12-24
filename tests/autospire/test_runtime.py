"""Tests for free-threaded runtime and PYTHON_GIL=0 guards."""

from __future__ import annotations

import sys

import pytest

from autospire.runtime import require_free_threaded_runtime, warn_if_gil_unpinned


def test_warn_if_gil_unpinned_warns_only_when_unpinned(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("PYTHON_GIL", raising=False)
    monkeypatch.setattr(sys, "_xoptions", {})
    assert warn_if_gil_unpinned() is True
    assert "PYTHON_GIL=0" in capsys.readouterr().err

    monkeypatch.setenv("PYTHON_GIL", "0")
    assert warn_if_gil_unpinned() is False
    assert capsys.readouterr().err == ""

    monkeypatch.delenv("PYTHON_GIL", raising=False)
    monkeypatch.setattr(sys, "_xoptions", {"gil": "0"})
    assert warn_if_gil_unpinned() is False
    assert capsys.readouterr().err == ""


def test_require_free_threaded_runtime_reports_python_gil_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "_is_gil_enabled", lambda: True)
    with pytest.raises(RuntimeError, match="PYTHON_GIL=0"):
        require_free_threaded_runtime()

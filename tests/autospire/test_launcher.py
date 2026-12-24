"""Tests for Colab launcher session discovery and error handling."""

from __future__ import annotations

import subprocess
from unittest.mock import patch

from autospire.launcher import _list_sessions


def test_list_sessions_returns_none_on_timeout_and_oserror() -> None:
    with patch("autospire.launcher.subprocess.run", side_effect=subprocess.TimeoutExpired(["colab", "sessions"], 30)):
        assert _list_sessions() is None
    with patch("autospire.launcher.subprocess.run", side_effect=OSError("missing colab")):
        assert _list_sessions() is None


def test_list_sessions_returns_none_on_unrecognized_nonempty_output() -> None:
    proc = subprocess.CompletedProcess(["colab", "sessions"], 0, stdout="Unexpected CLI banner\n", stderr="")
    with patch("autospire.launcher.subprocess.run", return_value=proc):
        assert _list_sessions() is None


def test_list_sessions_parses_empty_and_active_sessions() -> None:
    empty = subprocess.CompletedProcess(["colab", "sessions"], 0, stdout="No active sessions found on server.\n", stderr="")
    with patch("autospire.launcher.subprocess.run", return_value=empty):
        assert _list_sessions() == []

    active = subprocess.CompletedProcess(
        ["colab", "sessions"], 0, stdout="[my-gpu] gpu-12345 | Hardware: L4\n", stderr="",
    )
    with patch("autospire.launcher.subprocess.run", return_value=active):
        assert _list_sessions() == [("my-gpu", "gpu-12345")]

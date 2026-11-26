"""Validate the execution build and the process's active threading mode."""

import sys
import sysconfig


def require_free_threaded_runtime() -> None:
    if (
        sys.implementation.name != "cpython"
        or sys.version_info[:2] != (3, 14)
        or sysconfig.get_config_var("Py_GIL_DISABLED") != 1
        or sys._is_gil_enabled()
    ):
        raise RuntimeError("AutoSpire requires free-threaded CPython 3.14 with the GIL disabled")

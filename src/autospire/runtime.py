"""Validate the execution build and the process's active threading mode."""

import os
import sys
import sysconfig


def require_free_threaded_runtime() -> None:
    if (
        sys.implementation.name != "cpython"
        or sys.version_info[:2] != (3, 14)
        or sysconfig.get_config_var("Py_GIL_DISABLED") != 1
    ):
        raise RuntimeError("AutoSpire requires free-threaded CPython 3.14 with the GIL disabled")
    if sys._is_gil_enabled():
        raise RuntimeError(
            "AutoSpire requires free-threaded CPython 3.14 with the GIL disabled "
            "(set PYTHON_GIL=0 or pass -Xgil=0 so extensions like Triton cannot re-enable the GIL)",
        )


def warn_if_gil_unpinned() -> bool:
    if sysconfig.get_config_var("Py_GIL_DISABLED") != 1:
        return False
    if os.environ.get("PYTHON_GIL") == "0" or sys._xoptions.get("gil") == "0":
        return False
    print(
        "autospire: WARNING: PYTHON_GIL=0 (or -Xgil=0) is not set; "
        "loading Triton on CUDA will re-enable the GIL and severely degrade throughput.",
        file=sys.stderr,
    )
    return True

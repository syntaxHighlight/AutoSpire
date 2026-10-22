"""Current memory charged to this process; separate from allocator statistics."""

import ctypes
import os
import sys
from functools import cache
from typing import Protocol, cast


class _RUsageInfoV0(ctypes.Structure):
    # Darwin sys/resource.h: RUSAGE_INFO_V0. Later flavors append fields, so
    # request V0 explicitly and allocate exactly its stable 96-byte structure.
    _fields_ = [
        ('ri_uuid', ctypes.c_uint8 * 16),
        ('ri_user_time', ctypes.c_uint64),
        ('ri_system_time', ctypes.c_uint64),
        ('ri_pkg_idle_wkups', ctypes.c_uint64),
        ('ri_interrupt_wkups', ctypes.c_uint64),
        ('ri_pageins', ctypes.c_uint64),
        ('ri_wired_size', ctypes.c_uint64),
        ('ri_resident_size', ctypes.c_uint64),
        ('ri_phys_footprint', ctypes.c_uint64),
        ('ri_proc_start_abstime', ctypes.c_uint64),
        ('ri_proc_exit_abstime', ctypes.c_uint64),
    ]
    ri_resident_size: int
    ri_phys_footprint: int


class _RUsageQuery(Protocol):
    def __call__(self, pid: int, flavor: int, buffer: ctypes.c_void_p) -> int: ...


@cache
def _darwin_query() -> _RUsageQuery | None:
    try:
        library = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
        query = library.proc_pid_rusage
    except (OSError, AttributeError):
        return None
    query.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    query.restype = ctypes.c_int
    # The ctypes boundary is configured to the libproc C ABI above.
    return cast(_RUsageQuery, query)


def current_process_memory() -> dict[str, int]:
    """Read current main-process RSS and Darwin physical footprint in bytes.

    Unsupported platforms and failed native reads omit the metrics. These are
    current process values, not peaks or totals over child processes, and must
    not be added to each other or to device allocator measurements.
    """
    if sys.platform != 'darwin':
        return {}
    query = _darwin_query()
    if query is None:
        return {}
    usage = _RUsageInfoV0()
    if query(os.getpid(), 0, ctypes.c_void_p(ctypes.addressof(usage))) != 0:
        return {}
    if usage.ri_resident_size <= 0 or usage.ri_phys_footprint <= 0:
        return {}
    return dict(current_rss_bytes=usage.ri_resident_size,
                physical_footprint_bytes=usage.ri_phys_footprint)

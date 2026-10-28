"""Process accounting remains separate from RSS peaks and device allocations."""

import ctypes
import os
import sys
from unittest.mock import patch

import mlx.core as mx
import pytest

from training import process_memory, resources


def test_unsupported_platform_omits_current_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'platform', 'linux')
    with patch.object(process_memory, '_darwin_query') as query:
        assert process_memory.current_process_memory() == {}
    query.assert_not_called()


def test_missing_native_library_omits_current_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'platform', 'darwin')
    process_memory._darwin_query.cache_clear()
    try:
        with patch.object(ctypes, 'CDLL', side_effect=OSError('not available')):
            assert process_memory.current_process_memory() == {}
    finally:
        process_memory._darwin_query.cache_clear()


@pytest.mark.parametrize('result', [-1, 0])
def test_failed_or_empty_native_read_omits_metrics(
    monkeypatch: pytest.MonkeyPatch, result: int,
) -> None:
    monkeypatch.setattr(sys, 'platform', 'darwin')

    def query(pid: int, flavor: int, buffer: ctypes.c_void_p) -> int:
        return result

    monkeypatch.setattr(process_memory, '_darwin_query', lambda: query)
    assert process_memory.current_process_memory() == {}


def test_native_read_uses_current_pid_and_v0_accounting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'platform', 'darwin')

    def query(pid: int, flavor: int, buffer: ctypes.c_void_p) -> int:
        assert pid == os.getpid()
        assert flavor == 0
        assert ctypes.sizeof(process_memory._RUsageInfoV0) == 96
        usage = ctypes.cast(buffer, ctypes.POINTER(process_memory._RUsageInfoV0)).contents
        usage.ri_resident_size = 3 * 2**30
        usage.ri_phys_footprint = 5 * 2**30
        return 0

    monkeypatch.setattr(process_memory, '_darwin_query', lambda: query)
    assert process_memory.current_process_memory() == {
        'current_rss_bytes': 3 * 2**30,
        'physical_footprint_bytes': 5 * 2**30,
    }


@pytest.mark.skipif(sys.platform != 'darwin', reason='libproc is a macOS interface')
def test_real_darwin_process_memory_is_positive() -> None:
    values = process_memory.current_process_memory()
    assert set(values) == {'current_rss_bytes', 'physical_footprint_bytes'}
    assert all(0 < value < 2**63 for value in values.values())


def test_training_metrics_and_summary_keep_memory_accounts_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(resources, 'current_process_memory', lambda: {
        'current_rss_bytes': 3 * 2**30, 'physical_footprint_bytes': 5 * 2**30,
    })
    with patch.object(mx, 'get_active_memory', return_value=2**30), \
            patch.object(mx, 'get_cache_memory', return_value=4 * 2**30), \
            patch.object(mx, 'get_peak_memory', return_value=6 * 2**30):
        metrics = resources.resource_metrics('gpu')
    assert metrics['resources/process_peak_rss_bytes'] > 0
    assert metrics['resources/process_current_rss_bytes'] == 3 * 2**30
    assert metrics['resources/process_physical_footprint_bytes'] == 5 * 2**30
    summary = resources.resource_summary(metrics)
    assert summary['主进程当前 RSS GiB'] == '3.00'
    assert summary['主进程 footprint GiB'] == '5.00'
    assert summary['MLX 活跃分配 GiB'] == '1.00'
    assert summary['MLX 缓存 GiB'] == '4.00'
    assert summary['MLX 活跃分配峰值 GiB'] == '6.00'
    assert len(summary) == 6


def test_training_summary_omits_unavailable_current_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(resources, 'current_process_memory', lambda: {})
    metrics = resources.resource_metrics('cpu')
    assert set(metrics) == {'resources/process_peak_rss_bytes'}
    summary = resources.resource_summary(metrics)
    assert summary['主进程当前 RSS GiB'] == '不可用'
    assert summary['主进程 footprint GiB'] == '不可用'
    assert set(summary) == {'主进程峰值 RSS GiB', '主进程当前 RSS GiB', '主进程 footprint GiB'}

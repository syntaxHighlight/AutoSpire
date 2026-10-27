"""Process-footprint thresholds at safe training boundaries."""

import gc
import random
from collections.abc import Iterator

import pytest
import torch

from training.memory_guard import MemoryGuard, MemoryLimitExceeded, cleanup_device_memory

GIB = 1024**3


def readings(*values: int | None) -> Iterator[dict[str, int]]:
    for value in values:
        yield {} if value is None else {'physical_footprint_bytes': value * GIB}


def test_soft_cleanup_observes_cooldown_but_hard_limit_always_reclaims() -> None:
    samples = readings(17, 15, 18, 21, 19, 17, 14)
    cleanups: list[bool] = []
    guard = MemoryGuard(soft_gib=16, hard_gib=20, cleanup_cooldown_updates=50,
                        device='cpu', read_memory=lambda: next(samples),
                        cleanup=lambda: cleanups.append(True))
    first = guard.check(0, boundary='startup')
    assert first is not None
    assert (first.trigger, first.before_bytes, first.after_bytes, first.reclaimed_bytes) == (
        'soft', 17 * GIB, 15 * GIB, 2 * GIB)
    assert guard.check(1, boundary='before_update') is None
    hard = guard.check(1, boundary='after_update')
    assert hard is not None and hard.trigger == 'hard' and hard.after_bytes == 19 * GIB
    later = guard.check(51, boundary='after_update')
    assert later is not None and later.reclaimed_bytes == 3 * GIB
    assert len(cleanups) == 3


def test_hard_limit_still_exceeded_after_cleanup_stops_with_evidence() -> None:
    samples = readings(22, 21)
    guard = MemoryGuard(soft_gib=16, hard_gib=20, device='cpu',
                        read_memory=lambda: next(samples), cleanup=lambda: None)
    with pytest.raises(MemoryLimitExceeded) as raised:
        guard.check(7, boundary='after_update')
    event = raised.value.event
    assert event.hard_stop and event.update == 7 and event.boundary == 'after_update'
    assert event.reclaimed_bytes == GIB


def test_unavailable_sensor_fails_explicitly_and_disabled_guard_does_not_read() -> None:
    guard = MemoryGuard(soft_gib=16, hard_gib=20, device='cpu', read_memory=lambda: {})
    with pytest.raises(RuntimeError, match='physical_footprint_bytes unavailable'):
        guard.check(0, boundary='startup')
    disabled = MemoryGuard(soft_gib=0, hard_gib=0, device='cpu',
                           read_memory=lambda: pytest.fail('disabled guard read memory'))
    assert disabled.check(0, boundary='startup') is None


def test_below_soft_limit_needs_no_cleanup_and_cpu_cleanup_preserves_rng() -> None:
    guard = MemoryGuard(soft_gib=16, hard_gib=20, device='cpu',
                        read_memory=lambda: {'physical_footprint_bytes': 15 * GIB},
                        cleanup=lambda: pytest.fail('below-threshold cleanup'))
    assert guard.check(0, boundary='startup') is None
    rng = torch.get_rng_state().clone()
    python_rng = random.getstate()
    cleanup_device_memory('cpu')
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    assert random.getstate() == python_rng


def test_mps_cleanup_synchronizes_collects_then_releases_cache_without_device_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    monkeypatch.setattr(torch.mps, 'synchronize', lambda: calls.append('synchronize'))
    monkeypatch.setattr(gc, 'collect', lambda: calls.append('collect'))
    monkeypatch.setattr(torch.mps, 'empty_cache', lambda: calls.append('empty_cache'))
    cleanup_device_memory('mps')
    assert calls == ['synchronize', 'collect', 'empty_cache']
    calls.clear()
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    cleanup_device_memory('mps')
    assert calls == ['collect']

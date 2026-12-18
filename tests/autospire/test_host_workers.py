import os

import pytest

from autospire.host_workers import HostWorkers, host_workers


@pytest.mark.parametrize("cpus", [None, 1, 4, 7, 8, 12, 16, 24, 64])
def test_pools_share_available_cpus(monkeypatch, cpus):
    for pool in ("RUST", "SETTLE", "PREPARE"):
        monkeypatch.delenv(f"AUTOSPIRE_{pool}_WORKERS", raising=False)
    monkeypatch.setattr(os, "process_cpu_count", lambda: cpus)
    w = host_workers()
    assert min(w.rust, w.settle, w.prepare) >= 1
    assert w.rust <= 8 and w.settle <= (10 if cpus == 12 else 4) and w.prepare <= 4
    if cpus == 12:
        assert w == HostWorkers(8, 10, 2)


def test_controlled_worker_overrides(monkeypatch):
    monkeypatch.setattr(os, "process_cpu_count", lambda: 12)
    for pool, value in zip(("RUST", "SETTLE", "PREPARE"), (8, 4, 4), strict=True):
        monkeypatch.setenv(f"AUTOSPIRE_{pool}_WORKERS", str(value))
    assert host_workers() == HostWorkers(8, 4, 4)
    monkeypatch.setenv("AUTOSPIRE_PREPARE_WORKERS", "0")
    with pytest.raises(ValueError, match="positive"):
        host_workers()


def test_l4_partial_override_retains_settlement_budget(monkeypatch):
    monkeypatch.setattr(os, "process_cpu_count", lambda: 12)
    monkeypatch.setenv("AUTOSPIRE_RUST_WORKERS", "2")
    monkeypatch.delenv("AUTOSPIRE_SETTLE_WORKERS", raising=False)
    monkeypatch.delenv("AUTOSPIRE_PREPARE_WORKERS", raising=False)
    assert host_workers() == HostWorkers(2, 10, 2)

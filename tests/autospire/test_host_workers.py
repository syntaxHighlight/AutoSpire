import os

import pytest

from autospire.host_workers import HostWorkers, host_workers


@pytest.mark.parametrize("cpus", [None, 1, 4, 7, 8, 12, 16, 24, 25, 32, 64])
def test_pools_share_available_cpus(monkeypatch, cpus):
    for pool in ("RUST", "HOST", "SETTLE", "PREPARE"):
        monkeypatch.delenv(f"AUTOSPIRE_{pool}_WORKERS", raising=False)
    monkeypatch.setattr(os, "process_cpu_count", lambda: cpus)
    w = host_workers()
    assert min(w.rust, w.settle, w.prepare) >= 1
    assert w.rust <= 24 and w.host <= 8 and w.prepare == 1
    if cpus is not None and cpus >= 5:
        assert w.rust + w.host + 2 <= cpus


def test_pools_match_target_host_profiles(monkeypatch):
    for pool in ("RUST", "HOST", "SETTLE", "PREPARE"):
        monkeypatch.delenv(f"AUTOSPIRE_{pool}_WORKERS", raising=False)
    for cpus, expected in [
        (12, HostWorkers(6, 4, 1)),
        (25, HostWorkers(15, 8, 1)),
        (32, HostWorkers(22, 8, 1)),
        (48, HostWorkers(24, 8, 1)),
    ]:
        monkeypatch.setattr(os, "process_cpu_count", lambda c=cpus: c)
        assert host_workers() == expected


def test_pools_scale_monotonically_with_cpus(monkeypatch):
    for pool in ("RUST", "HOST", "SETTLE", "PREPARE"):
        monkeypatch.delenv(f"AUTOSPIRE_{pool}_WORKERS", raising=False)
    prev = HostWorkers(0, 0, 0)
    for cpus in range(4, 65):
        monkeypatch.setattr(os, "process_cpu_count", lambda c=cpus: c)
        cur = host_workers()
        assert cur.rust >= prev.rust
        assert cur.host >= prev.host
        assert cur.prepare == 1
        if cpus >= 5:
            assert cur.rust + cur.host + 2 <= cpus
        prev = cur


def test_controlled_worker_overrides(monkeypatch):
    monkeypatch.setattr(os, "process_cpu_count", lambda: 12)
    for pool, value in zip(("RUST", "SETTLE", "PREPARE"), (8, 4, 4), strict=True):
        monkeypatch.setenv(f"AUTOSPIRE_{pool}_WORKERS", str(value))
    assert host_workers() == HostWorkers(8, 4, 4)
    monkeypatch.setenv("AUTOSPIRE_PREPARE_WORKERS", "0")
    with pytest.raises(ValueError, match="positive"):
        host_workers()


def test_partial_override_preserves_other_stage_defaults(monkeypatch):
    monkeypatch.setattr(os, "process_cpu_count", lambda: 12)
    monkeypatch.setenv("AUTOSPIRE_RUST_WORKERS", "2")
    monkeypatch.delenv("AUTOSPIRE_HOST_WORKERS", raising=False)
    monkeypatch.delenv("AUTOSPIRE_SETTLE_WORKERS", raising=False)
    monkeypatch.delenv("AUTOSPIRE_PREPARE_WORKERS", raising=False)
    assert host_workers() == HostWorkers(2, 4, 1)
    monkeypatch.setenv("AUTOSPIRE_HOST_WORKERS", "3")
    assert host_workers() == HostWorkers(2, 3, 1)


def test_container_cpu_quota_and_effective_cpu_count(tmp_path, monkeypatch):
    from autospire.host_workers import container_cpu_quota, effective_cpu_count

    v2 = tmp_path / "cpu.max"
    v2.write_text("2500000 100000\n")
    assert container_cpu_quota(v2, tmp_path / "q", tmp_path / "p") == pytest.approx(25.0)

    v2.write_text("max 100000\n")
    v1_q, v1_p = tmp_path / "cfs_quota_us", tmp_path / "cfs_period_us"
    v1_q.write_text("1200000\n")
    v1_p.write_text("100000\n")
    assert container_cpu_quota(v2, v1_q, v1_p) == pytest.approx(12.0)

    monkeypatch.setattr("autospire.host_workers.container_cpu_quota", lambda: 25.0)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 208)
    assert effective_cpu_count() == 25

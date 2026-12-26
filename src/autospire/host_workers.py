"""Host worker budget shared by the simulator, rollout settlement and Actor packing."""

import math
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class HostWorkers:
    rust: int
    settle: int
    prepare: int

    @property
    def host(self) -> int:
        return self.settle


def container_cpu_quota(
    cgroup_v2_max: Path = Path("/sys/fs/cgroup/cpu.max"),
    cgroup_v1_quota: Path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
    cgroup_v1_period: Path = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
) -> float | None:
    """Return the container CPU quota in vCPUs from cgroup v2/v1, or None if unlimited/unavailable."""
    try:
        parts = cgroup_v2_max.read_text(encoding="ascii").strip().split()
        if len(parts) >= 2 and parts[0] != "max":
            quota, period = int(parts[0]), int(parts[1])
            if quota > 0 and period > 0:
                return quota / period
    except (OSError, ValueError):
        pass
    try:
        quota = int(cgroup_v1_quota.read_text(encoding="ascii").strip())
        period = int(cgroup_v1_period.read_text(encoding="ascii").strip())
        if quota > 0 and period > 0:
            return quota / period
    except (OSError, ValueError):
        pass
    return None


def effective_cpu_count() -> int:
    host_cpus = os.process_cpu_count() or 1
    quota = container_cpu_quota()
    if quota is None:
        return host_cpus
    return min(host_cpus, max(1, math.ceil(quota)))


def host_workers() -> HostWorkers:
    cpus = effective_cpu_count()
    # 4-lane CPU budget (rust + host + 2 <= cpus for cpus >= 4):
    # - host: shared host pool (rollout materialization, finalize/plan, RLOO prefetch, critic packing).
    # - rust: primary CPU compute pool (simulation, frame encoding, inlined settle).
    # - prepare: on-demand legacy actor packing pool (not reserved from rust budget) and
    #   CUDA ActorGraphs host ring sizing input (host_slots = max(4, prepare + 2)).
    prepare = 1
    host = min(4, max(2, cpus // 3))
    rust = min(24, max(1, cpus - host - 2)) if cpus >= 4 else max(1, cpus - 1)
    # Explicit overrides allow controlled sweeps, including oversubscription.
    if "AUTOSPIRE_HOST_WORKERS" in os.environ:
        host_val = int(os.environ["AUTOSPIRE_HOST_WORKERS"])
    elif "AUTOSPIRE_SETTLE_WORKERS" in os.environ:
        host_val = int(os.environ["AUTOSPIRE_SETTLE_WORKERS"])
    else:
        host_val = host
    workers = HostWorkers(
        int(os.environ.get("AUTOSPIRE_RUST_WORKERS", rust)),
        host_val,
        int(os.environ.get("AUTOSPIRE_PREPARE_WORKERS", prepare)),
    )
    if min(workers.rust, workers.settle, workers.prepare) < 1:
        raise ValueError("Host worker counts must be positive")
    return workers

"""Host worker budget shared by the simulator, rollout settlement and Actor packing."""

import os
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class HostWorkers:
    rust: int
    settle: int
    prepare: int


def host_workers() -> HostWorkers:
    cpus = os.process_cpu_count() or 1
    if cpus == 12:
        # Measured on the 12-vCPU L4 host with parallel root settlement.
        rust, settle, prepare = 3, 4, 1
    else:
        available = max(3, (cpus - 2) // 2)
        settle = min(2, max(1, available // 2))
        prepare = min(4, max(1, available // 5))
        rust = min(8, max(1, available - settle - prepare))
    # Explicit overrides allow controlled sweeps, including oversubscription.
    workers = HostWorkers(
        int(os.environ.get("AUTOSPIRE_RUST_WORKERS", rust)),
        int(os.environ.get("AUTOSPIRE_SETTLE_WORKERS", settle)),
        int(os.environ.get("AUTOSPIRE_PREPARE_WORKERS", prepare)),
    )
    if min(workers.rust, workers.settle, workers.prepare) < 1:
        raise ValueError("Host worker counts must be positive")
    return workers

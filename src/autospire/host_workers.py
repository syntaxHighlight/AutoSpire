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
        # Unified single-pool budget on 12-vCPU L4 host (5 rust + 4 settle + 2 prepare).
        rust, settle, prepare = 5, 4, 2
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

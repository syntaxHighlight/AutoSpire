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
    # The three stages overlap. These are pool ceilings, not reserved cores.
    rust = min(8, max(2, cpus - 4)) if cpus >= 6 else max(1, cpus - 1)
    settle = min(4, max(1, cpus // 3))
    prepare = min(4, cpus // 4) if cpus >= 8 else 1
    if cpus == 12:
        # L4 host measurements favour more concurrent settlement now that
        # the next root is compiled there. Two packers cover both replay slots.
        settle, prepare = 10, 2
    # Explicit overrides allow controlled sweeps, including oversubscription.
    workers = HostWorkers(
        int(os.environ.get("AUTOSPIRE_RUST_WORKERS", rust)),
        int(os.environ.get("AUTOSPIRE_SETTLE_WORKERS", settle)),
        int(os.environ.get("AUTOSPIRE_PREPARE_WORKERS", prepare)),
    )
    if min(workers.rust, workers.settle, workers.prepare) < 1:
        raise ValueError("Host worker counts must be positive")
    return workers

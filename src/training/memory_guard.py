"""Best-effort process footprint protection at graph-free workflow boundaries.

This samples the main process, not system memory, child processes or transient
peaks inside an update. Cleanup does not evict compiled artifacts or reset Dynamo.
"""

import gc
import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

import torch

from training.process_memory import current_process_memory

GIB = 1024**3


@dataclass(frozen=True)
class MemoryGuardEvent:
    update: int
    boundary: str
    trigger: str
    before_bytes: int
    after_bytes: int
    soft_limit_bytes: int
    hard_limit_bytes: int

    @property
    def reclaimed_bytes(self) -> int:
        return self.before_bytes - self.after_bytes

    @property
    def hard_stop(self) -> bool:
        return self.after_bytes >= self.hard_limit_bytes

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), 'reclaimed_bytes': self.reclaimed_bytes, 'hard_stop': self.hard_stop}


class MemoryLimitExceeded(RuntimeError):
    """Cleanup completed, but the last committed boundary cannot safely proceed."""

    def __init__(self, event: MemoryGuardEvent) -> None:
        self.event = event
        super().__init__(f'process physical footprint remains at {event.after_bytes / GIB:.2f} GiB '
                         f'(hard limit {event.hard_limit_bytes / GIB:.2f} GiB) after cleanup')


def cleanup_device_memory(device: str) -> None:
    """Synchronize outstanding work and release unreachable Python/device cache memory."""
    if device == 'mps' and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif device == 'cuda' and torch.cuda.is_available():
        torch.cuda.synchronize()
    gc.collect()
    if device == 'mps' and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device == 'cuda' and torch.cuda.is_available():
        torch.cuda.empty_cache()


class MemoryGuard:
    """Check current footprint; callers own safe boundaries and checkpoint/stop policy."""

    def __init__(
        self, *, soft_gib: float, hard_gib: float, device: str,
        cleanup_cooldown_updates: int = 50,
        read_memory: Callable[[], Mapping[str, int]] = current_process_memory,
        cleanup: Callable[[], None] | None = None,
    ) -> None:
        if (not all(math.isfinite(value) for value in (soft_gib, hard_gib))
                or not (soft_gib == hard_gib == 0 or 0 < soft_gib < hard_gib)):
            raise ValueError('memory_guard requires 0 < soft_gib < hard_gib, or both zero to disable')
        if type(cleanup_cooldown_updates) is not int or cleanup_cooldown_updates < 0:
            raise ValueError('memory_guard.cleanup_cooldown_updates must be nonnegative')
        # Convert the integral GiB part first, avoiding floating overflow for
        # otherwise finite user inputs and rounding positive sub-byte limits up.
        self.soft_bytes = int(soft_gib) * GIB + math.ceil((soft_gib % 1) * GIB)
        self.hard_bytes = int(hard_gib) * GIB + math.ceil((hard_gib % 1) * GIB)
        self.cooldown = cleanup_cooldown_updates
        self.read_memory = read_memory
        self.cleanup = cleanup if cleanup is not None else lambda: cleanup_device_memory(device)
        self.last_cleanup_update: int | None = None

    def _footprint(self) -> int:
        value = self.read_memory().get('physical_footprint_bytes')
        if value is None or value <= 0:
            raise RuntimeError('memory guard enabled but physical_footprint_bytes unavailable; '
                               'process footprint protection cannot run on this platform')
        return value

    def check(self, update: int, *, boundary: str) -> MemoryGuardEvent | None:
        if not self.hard_bytes:
            return None
        before = self._footprint()
        hard = before >= self.hard_bytes
        cooling = (self.last_cleanup_update is not None
                   and update - self.last_cleanup_update < self.cooldown)
        if before < self.soft_bytes or cooling and not hard:
            return None
        self.cleanup()
        self.last_cleanup_update = update
        event = MemoryGuardEvent(update, boundary, 'hard' if hard else 'soft', before,
                                 self._footprint(), self.soft_bytes, self.hard_bytes)
        if event.hard_stop:
            raise MemoryLimitExceeded(event)
        return event

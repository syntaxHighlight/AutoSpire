"""Connect boundary memory checks to run diagnostics without owning training progress."""

import argparse
import json
from pathlib import Path

from monitoring.terminal import TrainingUI
from monitoring.tracking import TrackingRun
from training.memory_guard import MemoryGuard, MemoryGuardEvent, MemoryLimitExceeded


class MemoryProtection:
    def __init__(self, args: argparse.Namespace, ui: TrainingUI, output: Path, *,
                 guard: MemoryGuard | None = None) -> None:
        self.guard = guard if guard is not None else MemoryGuard(
            soft_gib=args.memory_guard_soft_gib, hard_gib=args.memory_guard_hard_gib,
            cleanup_cooldown_updates=args.memory_guard_cleanup_cooldown_updates,
            device=args.device)
        self.ui = ui
        self.output = output

    def log(self, message: str) -> None:
        try:
            self.ui.log(message)
        except OSError:
            pass  # Reporting cannot prevent the checkpoint/stop path.

    def _record(self, event: MemoryGuardEvent) -> None:
        record = json.dumps(event.to_dict(), ensure_ascii=False)
        self.log(f'Memory guard: {record}')
        try:
            self.output.mkdir(parents=True, exist_ok=True)
            with (self.output / 'memory-guard.jsonl').open('a') as stream:
                stream.write(record + '\n')
        except OSError as error:
            self.log(f'Memory guard event log unavailable: {error}')

    def check(self, step: int, boundary: str, *, tracking: TrackingRun | None = None) -> None:
        try:
            event = self.guard.check(step, boundary=boundary)
        except MemoryLimitExceeded as error:
            self._record(error.event)
            raise
        if event is not None:
            self._record(event)
            if tracking is not None:
                tracking.log({f'memory_guard/{name}': value for name, value in event.to_dict().items()
                              if isinstance(value, (int, float))}, step=step)

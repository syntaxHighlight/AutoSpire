"""One bounded clock and attempt counter shared by compilation recovery paths."""

import time
from dataclasses import dataclass, field

from autospire.game.wire import BudgetExceeded as BudgetExceeded


@dataclass
class Budget:
    limit: int = 32
    seconds: float = 180
    used: int = 0
    reloads: int = 0
    started: float = field(default_factory=time.monotonic)

    def check(self) -> None:
        if time.monotonic() - self.started >= self.seconds:
            raise BudgetExceeded("budget_exhausted: compilation time limit")

    def consume(self) -> None:
        self.check()
        if self.used >= self.limit:
            raise BudgetExceeded("budget_exhausted: shared recovery/search attempt limit")
        self.used += 1

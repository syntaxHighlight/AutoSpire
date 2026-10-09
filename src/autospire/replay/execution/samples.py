"""Publish labels only after their complete source path has been proved."""

from copy import deepcopy
from typing import Any


def execution_order(sample: dict[str, Any]) -> tuple[int, int]:
    """Keep early parent inputs before their choices, including restored segments.

    Historical samples do not have execution coordinates; their source order
    remains the available ordering without modifying the saved artifact.
    """
    return (
        sample.get("submission_index", sample.get("submission_sequence", sample["sequence"])),
        sample.get("execution_ordinal", 0),
    )


class SampleTransaction:
    """Own combat and noncombat labels until their validation gate commits them.

    Snapshot properties return new containers: callers may inspect labels and pass
    them to evidence validators, while all label transfers remain atomic here.
    """

    def __init__(self, noncombat: tuple[dict[str, Any], ...] | list[dict[str, Any]] = ()):
        self._committed: list[dict[str, Any]] = []
        self._pending: list[dict[str, Any]] = []
        self._noncombat = deepcopy(list(noncombat))
        self._combat_start_cutoff = 0
        self.completed_combats = 0
        self.accepted_noncombat = 0
        self.discarded_attempt = 0

    @property
    def committed(self) -> list[dict[str, Any]]:
        return list(self._committed)

    @property
    def pending(self) -> list[dict[str, Any]]:
        return list(self._pending)

    @property
    def noncombat(self) -> list[dict[str, Any]]:
        return list(self._noncombat)

    @property
    def combat_start_cutoff(self) -> int:
        return self._combat_start_cutoff

    @property
    def discarded_pending(self) -> int:
        return len(self._pending) + self.discarded_attempt

    def record(self, sample: dict[str, Any], *, combat: bool) -> None:
        (self._pending if combat else self._noncombat).append(sample)

    def begin_combat(self) -> None:
        self._pending.clear()
        self._combat_start_cutoff = len(self._noncombat)

    def commit_combat(self) -> None:
        """The caller has proved combat_end callbacks or a full terminal death."""
        self._committed.extend(self._pending)
        self._pending.clear()
        self.completed_combats += 1

    def commit_noncombat(self, count: int, *, scope: str, sequence: int) -> None:
        for sample in self._noncombat[:count]:
            sample["validation_scope"] = scope
            sample["validated_at_sequence"] = sequence
            self._committed.append(sample)
        self.accepted_noncombat += count
        del self._noncombat[:count]
        self._combat_start_cutoff = max(0, self._combat_start_cutoff - count)

    def discard_attempt(self) -> None:
        """An owned restore has proved that this unfinished attempt is isolated."""
        self.discarded_attempt += len(self._pending)
        self._pending.clear()

    def publish(self, *, chronological: bool) -> list[dict[str, Any]]:
        if chronological:
            self._committed.sort(key=execution_order)
        return self.committed

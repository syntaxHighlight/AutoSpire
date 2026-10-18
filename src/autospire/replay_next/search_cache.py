"""Bounded ownership of paired native and Python search snapshots."""

import sys
from collections import deque
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

from autospire.replay_next.budget import Budget
from autospire.replay_next.search_state import BranchState


def _size(value: object, seen: set[int]) -> int:
    if id(value) in seen:
        return 0
    seen.add(id(value))
    total = sys.getsizeof(value)
    if isinstance(value, dict):
        total += sum(_size(k, seen) + _size(v, seen) for k, v in value.items())
    elif isinstance(value, (list, tuple, set, frozenset, deque)):
        total += sum(_size(v, seen) for v in value)
    elif is_dataclass(value) and not isinstance(value, type):
        if hasattr(value, '__dict__'):
            total += _size(vars(value), seen)
        else:
            total += sum(_size(getattr(value, field.name), seen) for field in fields(value))
    elif not isinstance(value, (str, bytes, int, float, bool, type(None))):
        raise TypeError('search snapshot contains a non-data owner')
    return total


@dataclass(frozen=True)
class SearchSnapshot:
    state: BranchState
    payload: str
    prefix_sha256: str


class SearchCache:
    def __init__(self, *, max_entries: int = 8, max_bytes: int = 64 * 1024 * 1024) -> None:
        if max_entries < 1 or max_bytes < 1:
            raise ValueError('search cache bounds must be positive')
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self._entries: deque[tuple[SearchSnapshot, int]] = deque()
        self.bytes = 0
        self.peak_bytes = 0
        self.evictions = 0

    def add(self, snapshot: SearchSnapshot) -> bool:
        size = _size(snapshot, set())
        if size > self.max_bytes:
            return False
        while self._entries and (len(self._entries) >= self.max_entries
                                 or self.bytes + size > self.max_bytes):
            _, previous = self._entries.popleft()
            self.bytes -= previous
            self.evictions += 1
        self._entries.append((snapshot, size))
        self.bytes += size
        self.peak_bytes = max(self.peak_bytes, self.bytes)
        return True

    def select(self, *, identity: str, start: dict[str, Any], plan: dict[str, int],
               before_index: int, budget: Budget, reload_limit: int) -> SearchSnapshot | None:
        candidates = (snapshot for snapshot, _ in self._entries
                      if snapshot.state.next_index <= before_index
                      and snapshot.state.matches(identity=identity, start=start, plan=plan)
                      and snapshot.state.affordable(budget, reload_limit=reload_limit))
        return max(candidates, key=lambda snapshot: snapshot.state.next_index, default=None)

    def clear(self) -> None:
        self._entries.clear()
        self.bytes = 0

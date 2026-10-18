"""Source-local bounded search reuse; snapshots never become executable IR."""

import time
from collections import Counter
from pathlib import Path
from typing import Any

from autospire.replay_next.budget import Budget
from autospire.replay_next.compilation.session import SourceCompiler
from autospire.replay_next.search_cache import SearchCache, SearchSnapshot
from autospire.replay_next.search_state import BranchState
from autospire.replay_next.verification import digest


class SearchReuse:
    def __init__(self, source: str, engine: Path, options: dict[str, Any]) -> None:
        from autospire.replay_next.artifacts import identities

        self.cache = SearchCache()
        self.source = source
        self.misses: Counter[str] = Counter()
        self.captures = self.restores = self.skipped_actions = 0
        self.capture_seconds = self.restore_seconds = 0.0
        self.identity_seconds = 0.0
        self._last_position: tuple[Any, ...] | None = None
        started = time.monotonic()
        try:
            self.identity: str | None = digest(dict(source=source, runtime=identities(engine), options=options))
        except (OSError, ValueError):
            self.identity = None
            self.misses['identity_unavailable'] += 1
        finally:
            self.identity_seconds = time.monotonic() - started

    def begin(self, *, reason: str, start: dict[str, Any], plan: dict[str, int],
              divergence_index: int | None, budget: Budget, reload_limit: int) -> SearchSnapshot | None:
        self._last_position = None
        if reason != 'binding_backtrack':
            self.cache.clear()
            if reason != 'initial':
                self.misses['initialization_changed'] += 1
            return None
        if self.identity is None or divergence_index is None:
            self.misses['identity_or_divergence_unavailable'] += 1
            return None
        selected = self.cache.select(identity=self.identity, start=start, plan=plan,
            before_index=divergence_index, budget=budget, reload_limit=reload_limit)
        if selected is None:
            self.misses['no_compatible_affordable_snapshot'] += 1
        return selected

    def capture(self, compiler: SourceCompiler, next_index: int) -> None:
        if self.identity is None or not compiler.instructions or compiler.executor.parent is not None:
            return
        checkpoint = compiler.executor.frame.get('replay_evidence', {}).get('reconstruction_checkpoint')
        if not isinstance(checkpoint, dict):
            return
        # The current native capability restores only an unchanged room entrance.
        # Probe once per owned entrance, never once per later action.
        position = (checkpoint.get('id'), checkpoint.get('epoch'), compiler.executor.continuity)
        if position == self._last_position:
            return
        self._last_position = position
        started = time.monotonic()
        try:
            prefix = compiler.transcript.digest
            response = compiler.executor.capture_search_checkpoint(source_sha256=self.source,
                prefix_sha256=prefix, execution_identity=self.identity)
            if not response['supported']:
                # Reasons are native-owned; aggregate unknown strings to keep reporting bounded.
                reason = response['reason']
                if reason not in self.misses and len(self.misses) >= 32:
                    reason = 'other_native_miss'
                self.misses[reason] += 1
                return
            state = BranchState.capture(compiler, next_index, identity=self.identity)
            if self.cache.add(SearchSnapshot(state, response['payload'], prefix)):
                self.captures += 1
            else:
                self.misses['snapshot_byte_limit'] += 1
        finally:
            self.capture_seconds += time.monotonic() - started

    def restore(self, compiler: SourceCompiler, snapshot: SearchSnapshot) -> int:
        assert self.identity is not None
        started = time.monotonic()
        try:
            references = compiler.executor.import_search_checkpoint(snapshot.payload,
                source_sha256=self.source, prefix_sha256=snapshot.prefix_sha256,
                execution_identity=self.identity)
            cursor = snapshot.state.restore(compiler, identity=self.identity, references=references)
            snapshot.state.charge(compiler.budget, reload_limit=compiler.reload_limit)
            self.restores += 1
            self.skipped_actions += sum(row['op'] == 'action' for row in compiler.instructions)
            return cursor
        except BaseException:
            compiler.executor.failed = True
            raise
        finally:
            self.restore_seconds += time.monotonic() - started

    def evidence(self) -> dict[str, Any]:
        return dict(version='autospire-search-reuse-v1', enabled=True,
            captures=self.captures, restores=self.restores, skipped_actions=self.skipped_actions,
            misses=dict(self.misses), bytes=self.cache.bytes, peak_bytes=self.cache.peak_bytes,
            evictions=self.cache.evictions, capture_seconds=self.capture_seconds,
            restore_seconds=self.restore_seconds, identity_seconds=self.identity_seconds)

    def close(self) -> None:
        self.cache.clear()

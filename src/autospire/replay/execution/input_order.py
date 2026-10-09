"""Track execution order independently of recorder order and effect completion."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from autospire.replay.evidence.source_inputs import (
    InputKey,
    SourceInput,
    classify_source,
    source_parameters,
)


def require(ok, message):
    if not ok:
        raise ValueError('input order: ' + message)


@dataclass
class _Progress:
    source: SourceInput
    ordinal: int | None = None
    submitted_at: int | None = None
    consumed_at: int | None = None
    finished_at: int | None = None
    derived: bool = False


class InputOrder:
    def __init__(self, rows):
        # Retain original positions; sequence numbers may repeat between epochs.
        self.rows = deepcopy(tuple(rows))
        self._records: dict[InputKey, _Progress] = {}
        self._next_ordinal = 0
        self._last_submit_index = -1
        self._scopes = []
        epoch, room, act, floor = 0, None, None, None
        for index, row in enumerate(self.rows):
            kind = row.get('t') if isinstance(row.get('t'), str) else None
            if kind in {None, 'header', 'resume', 'replay_resume', 'gap'}:
                epoch, room, act, floor = index, None, None, None
            if kind in {'room', 'act'}:
                room = index
            act, floor = row.get('act', act), row.get('floor', floor)
            self._scopes.append((epoch, room, act, floor))

    def _scope(self, index):
        require(type(index) is int and 0 <= index < len(self.rows), 'invalid source position')
        return self._scopes[index]

    def prepare(
        self, source_index, *, operation=None, submit_before_index=None, completion_index=None,
        parent=None, mechanical=False, scope=None, parameters=None,
    ) -> SourceInput:
        self._scope(source_index)
        row = self.rows[source_index]
        record = classify_source(row, source_index)
        if operation is None:
            require(record.role in {'input', 'choice_result'}, 'source row is not an input')
            operation = record.kind
        source = SourceInput(
            operation, source_index, record.source_sequence,
            source_index if submit_before_index is None else submit_before_index,
            source_index if completion_index is None else completion_index,
            parent.key if isinstance(parent, SourceInput) else parent, mechanical,
            self._scope(source_index) if scope is None else scope,
            source_parameters(
                {k: v for k, v in row.items() if k not in {'t', 's'}}
                if parameters is None else parameters
            ),
        )
        return self.bind(source)

    def bind(self, source: SourceInput, *, scope=None) -> SourceInput:
        require(isinstance(source, SourceInput), 'invalid source input')
        require(scope is None or source.scope == scope, 'input scope changed')
        source_scope = self._scope(source.source_index)
        for index in (source.submit_before_index, source.completion_index):
            require(self._scope(index) == source_scope, 'input crossed source scope')
        require(self.rows[source.source_index].get('s') == source.source_sequence,
                'source sequence changed')
        existing = self._records.get(source.key)
        if existing is not None:
            require(existing.source == source, 'conflicting source input identity')
            return existing.source
        if source.parent is not None:
            require(source.parent in self._records, 'unknown parent input')
            parent = self._records[source.parent]
            require(parent.source.scope == source.scope
                    and self._scope(parent.source.source_index) == source_scope,
                    'child crossed parent scope')
            require(parent.finished_at is None, 'parent effects already complete')
        self._records[source.key] = _Progress(source)
        return source

    def _progress(self, source):
        key = source.key if isinstance(source, SourceInput) else source
        require(key in self._records, 'unknown source input')
        progress = self._records[key]
        require(not isinstance(source, SourceInput) or progress.source == source,
                'source input identity changed')
        return progress

    def _at(self, progress, index):
        require(self._scope(index) == self._scope(progress.source.source_index),
                'input crossed source scope')

    def mark_submitted(self, source, *, at_index) -> int:
        progress = self._progress(source)
        self._at(progress, at_index)
        self.guard_source(at_index)
        require(progress.submitted_at is None, 'duplicate input submission')
        require(at_index <= progress.source.submit_before_index, 'input submitted too late')
        require(at_index >= self._last_submit_index, 'execution moved backwards')
        if progress.source.parent is not None:
            parent = self._records[progress.source.parent]
            require(parent.submitted_at is not None and parent.finished_at is None,
                    'child submitted without active parent')
        progress.ordinal, progress.submitted_at = self._next_ordinal, at_index
        self._next_ordinal += 1
        self._last_submit_index = at_index
        return progress.ordinal

    def satisfy_from_parent(self, source, *, at_index) -> int:
        """Attribute a derived source result to its already submitted native parent."""
        progress = self._progress(source)
        self._at(progress, at_index)
        require(progress.submitted_at is None, 'duplicate input submission')
        require(progress.source.parent is not None, 'derived input lacks parent')
        parent = self._records[progress.source.parent]
        require(parent.submitted_at is not None and parent.finished_at is None,
                'derived input lacks active submitted parent')
        require(at_index >= parent.submitted_at, 'derived input precedes parent submission')
        progress.ordinal, progress.submitted_at, progress.derived = parent.ordinal, at_index, True
        return progress.ordinal

    def consume_source(self, source, *, at_index):
        """Confirm the planned source completion row, separately from native effects.

        This may precede a deferred submission. source_index attributes the
        choice; completion_index identifies its recorder completion marker.
        """
        progress = self._progress(source)
        self._at(progress, at_index)
        require(progress.consumed_at is None, 'duplicate source completion')
        require(at_index == progress.source.completion_index, 'wrong source completion position')
        progress.consumed_at = at_index

    def finish_effects(self, source, *, at_index, before_source=False):
        """Confirm drained native effects at the actual scheduler position.

        A prior scope may drain while entering its immediately following source
        boundary, before that row has submitted any new native input. This is
        explicit; submission and source-marker consumption never cross scopes.
        """
        progress = self._progress(source)
        source_scope = self._scope(progress.source.source_index)
        if self._scope(at_index) != source_scope:
            require(
                before_source is True and at_index > 0
                and self.rows[at_index]['t'] in {
                    'header', 'room', 'act', 'resume', 'replay_resume', 'gap',
                }
                and self._scope(at_index - 1) == source_scope
                and self._last_submit_index < at_index,
                'input crossed source scope',
            )
        require(progress.finished_at is None, 'duplicate effect completion')
        require(progress.submitted_at is not None and progress.consumed_at is not None,
                'effects completed before submission or source completion')
        require(at_index >= max(progress.submitted_at, progress.consumed_at),
                'effects completed before input completion')
        require(all(p.finished_at is not None for p in self._records.values()
                    if p.source.parent == progress.source.key), 'unfinished child input')
        require(all(p.finished_at <= at_index for p in self._records.values()
                    if p.source.parent == progress.source.key), 'effects completed before child')
        progress.finished_at = at_index

    def lookup(self, source_index, operation=None) -> SourceInput | None:
        matches = [p.source for key, p in self._records.items()
                   if key[0] == source_index and (operation is None or key[1] == operation)]
        require(len(matches) <= 1, 'ambiguous source input lookup')
        return matches[0] if matches else None

    def require_idle(self, *, scope=None):
        require(all(p.finished_at is not None for p in self._records.values()
                    if scope is None or p.source.scope == scope), 'unfinished source input')

    def guard_source(self, index):
        """A new source scope cannot inherit unfinished inputs from the old one."""
        current = self._scope(index)
        require(all(p.finished_at is not None or self._scope(p.source.source_index) == current
                    for p in self._records.values()), 'unfinished input crossed source scope')

    def pending(self, operation=None, *, source_only=False) -> tuple[SourceInput, ...]:
        """Return unfinished inputs, or submitted inputs awaiting their source marker."""
        return tuple(
            p.source for p in self._records.values()
            if (operation is None or p.source.operation == operation)
            and (
                p.submitted_at is not None and p.consumed_at is None
                if source_only else p.finished_at is None
            )
        )

    def audit(self) -> list[dict[str, Any]]:
        return [dict(operation=p.source.operation, source_index=p.source.source_index,
                     source_sequence=p.source.source_sequence, ordinal=p.ordinal,
                     parent=p.source.parent, mechanical=p.source.mechanical,
                     submit_before_index=p.source.submit_before_index,
                     completion_index=p.source.completion_index,
                     submitted_at=p.submitted_at, consumed_at=p.consumed_at,
                     submitted=p.submitted_at is not None, source_consumed=p.consumed_at is not None,
                     effects_complete=p.finished_at is not None, finished_at=p.finished_at,
                     derived=p.derived)
                for p in self._records.values()]

"""Branch-owned Python state paired with a separately validated native snapshot.

No client, process, budget, source index or solver is copied. The caller owns
native import and must supply a fresh compiler with the same immutable inputs.
"""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from game.wire import ProtocolError
from replay.compilation.budget import Budget
from replay.compilation.candidates import ChoiceRequired
from replay.compilation.session import SourceCompiler
from replay.playback.verification import canonical_state, digest

_COMPILER = (
    'choices', 'binding_choices', 'effect_choices', 'end_kind', 'instructions',
    'deck', 'consumed', 'settled_combats', 'prefix', 'at', 'bookmarks', 'attempt',
    'discarded_attempts', 'discarded_paths', 'skip_until', 'crystal_choice', 'crystal_runs',
    'initialization_hints', 'initialization_probes',
)
_ALIGNMENT = (
    'active_reload', 'parents', 'completed', 'selections', 'selection_entry',
    'removed_potions', 'automatic_potions', 'last_action', 'ended_turns', 'accounted_turn_ends',
)
_COMBAT = ('cards', 'enemies', 'enemy_kinds', 'enemy_slots', 'enemy_hints', 'hints',
           'generations', 'active', 'card_scope')
_EXECUTOR = ('records', '_actions', '_automatic_actions', '_completed_combats',
             'parent', 'continuity', 'bookmarks', 'combat_cursor')
_TRANSCRIPT = ('digest', 'positions', 'steps', '_capture_continuities')


@dataclass(frozen=True)
class _Choice:
    key: str
    index: int
    options: tuple[int, ...]


def _fields(owner: object, names: tuple[str, ...]) -> dict[str, Any]:
    return {name: getattr(owner, name) for name in names}


def _references(value: Any) -> frozenset[str]:
    if isinstance(value, dict):
        own = frozenset((value['ref'],)) if isinstance(value.get('ref'), str) else frozenset()
        return own.union(*(_references(child) for child in value.values()))
    if isinstance(value, (list, tuple)):
        return frozenset().union(*(_references(child) for child in value))
    return frozenset()


def _remap(value: Any, references: dict[str, str]) -> Any:
    if isinstance(value, str):
        return references.get(value, value)
    if isinstance(value, dict):
        return {_remap(k, references): _remap(v, references) for k, v in value.items()}
    if isinstance(value, list):
        return [_remap(v, references) for v in value]
    if isinstance(value, tuple):
        return tuple(_remap(v, references) for v in value)
    if isinstance(value, set):
        return {_remap(v, references) for v in value}
    if isinstance(value, deque):
        return deque((_remap(v, references) for v in value), maxlen=value.maxlen)
    return value


@dataclass(frozen=True)
class BranchState:
    """An isolated branch value; restoring it never consumes or mutates it."""

    next_index: int
    _identity: str
    _state: dict[str, dict[str, Any]]
    _start: dict[str, Any]
    _observation_digest: str
    _bindings: dict[str, int]
    reload_cost: int
    _references: frozenset[str]

    @classmethod
    def capture(cls, compiler: SourceCompiler, next_index: int, *, identity: str) -> 'BranchState':
        executor = compiler.executor
        if executor.failed or executor.parent is not None:
            raise ProtocolError('search snapshot requires a completed healthy operation')
        if not 0 <= next_index <= len(compiler.logs):
            raise ValueError('search snapshot source cursor is out of range')
        if not identity:
            raise ValueError('search snapshot requires source and runtime identity')
        # Copy one data graph so aliases inside bookmarks/choices retain their
        # meaning, but no mutable node is shared with the ongoing branch.
        choices = list(compiler.choices)
        for bookmark in compiler.bookmarks.values():
            choices.extend(bookmark['choices'])
        memo: dict[int, Any] = {id(choice): _Choice(choice.key, choice.index, tuple(choice.options))
                                for choice in choices}
        state = deepcopy(dict(
            compiler=_fields(compiler, _COMPILER),
            alignment=_fields(compiler.alignment, _ALIGNMENT),
            combat=_fields(compiler.combat_inputs, _COMBAT),
            executor=_fields(executor, _EXECUTOR),
            transcript=_fields(compiler.transcript, _TRANSCRIPT),
        ), memo)
        # Source restores discard active choice points, but a fresh rebuild still
        # executes the abandoned commands before that restore. Their choices
        # must match too. Plans may already contain a future divergent choice;
        # only choices strictly before the saved source cursor constrain reuse.
        bindings = {key: value for key, value in compiler.plan.items()
                    if int(key.partition(':')[0]) < next_index}
        return cls(next_index, identity, state, deepcopy(executor.start),
                   digest(canonical_state(executor.frame)), bindings,
                   sum(row['op'] == 'restore' for row in compiler.instructions),
                   _references(executor.frame['autospire']))

    def matches(self, *, identity: str, start: dict[str, Any], plan: dict[str, int]) -> bool:
        """A changed choice may only occur after the entire captured prefix."""
        return (identity == self._identity and start == self._start
                and all(plan.get(key) == value for key, value in self._bindings.items()))

    def affordable(self, budget: Budget, *, reload_limit: int) -> bool:
        """Check before native import; otherwise replay from the opening normally."""
        budget.check()
        return (budget.used + self.reload_cost <= budget.limit
                and budget.reloads + self.reload_cost <= reload_limit)

    def charge(self, budget: Budget, *, reload_limit: int) -> None:
        if not self.affordable(budget, reload_limit=reload_limit):
            raise ProtocolError('search prefix was imported without sufficient logical budget')
        for _ in range(self.reload_cost):
            budget.consume()
            budget.reloads += 1

    def restore(self, compiler: SourceCompiler, *, identity: str,
                references: dict[str, str] | None = None) -> int:
        """Restore after native import, leaving the new plan and shared budget intact."""
        executor = compiler.executor
        if identity != self._identity:
            raise ProtocolError('search snapshot source or runtime differs')
        if executor.start != self._start:
            raise ProtocolError('search snapshot initialization differs')
        if not self.matches(identity=identity, start=executor.start, plan=compiler.plan):
            raise ProtocolError('search snapshot prefix choices differ')
        if executor.failed or executor.parent is not None or executor.records:
            raise ProtocolError('search snapshot requires an unused healthy executor')
        if digest(canonical_state(executor.frame)) != self._observation_digest:
            raise ProtocolError('search snapshot restored a different observation')
        receipt = executor.frame.get('replay_operation', {})
        if (receipt.get('completed') is not True
                or receipt.get('finished_combats', 0) != self._state['executor']['combat_cursor']):
            raise ProtocolError('search snapshot restored a different operation position')
        mapping = references or {}
        current_references = _references(executor.frame['autospire'])
        if any(mapping.get(ref, ref) not in current_references for ref in self._references):
            raise ProtocolError('search snapshot is missing an object reference mapping')
        state = deepcopy(self._state)
        restored_choices: dict[int, ChoiceRequired] = {}

        def choice_list(values: list[_Choice]) -> list[ChoiceRequired]:
            for choice in values:
                if id(choice) not in restored_choices:
                    restored_choices[id(choice)] = ChoiceRequired(choice.key, choice.index, list(choice.options))
            return [restored_choices[id(choice)] for choice in values]

        state['compiler']['choices'] = choice_list(state['compiler']['choices'])
        for bookmark in state['compiler']['bookmarks'].values():
            bookmark['choices'] = choice_list(bookmark['choices'])
        if references:
            if len(set(references.values())) != len(references):
                raise ProtocolError('search snapshot object references are not one-to-one')
            # Only live binding state changes identity. Historical commands,
            # choices and transcript digests describe the retained prefix.
            for field in ('deck', 'binding_choices'):
                state['compiler'][field] = _remap(state['compiler'][field], references)
            state['combat'] = _remap(state['combat'], references)
            for field in ('selections', 'removed_potions', 'automatic_potions'):
                state['alignment'][field] = _remap(state['alignment'][field], references)
        for name, owner in (
            ('compiler', compiler), ('alignment', compiler.alignment),
            ('combat', compiler.combat_inputs), ('executor', executor),
            ('transcript', compiler.transcript),
        ):
            for field, value in state[name].items():
                setattr(owner, field, value)
        # The new process's frame must not alias a cache from the old branch.
        compiler.transcript._frame = None
        compiler.transcript._state = None
        executor.observer = compiler.transcript.observe
        return self.next_index

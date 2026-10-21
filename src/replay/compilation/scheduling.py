"""Bounded candidate scheduling; source recovery stays inside each attempt."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from game.engine import ActionRejected, EngineError
from game.wire import ProtocolError
from replay.compilation.budget import Budget, BudgetExceeded
from replay.compilation.candidates import BindingError, CompilationError
from replay.compilation.session import SourceCompiler


@dataclass(frozen=True)
class Complete:
    """Source traversal finished, pending independent IR verification."""


@dataclass(frozen=True)
class Conflict:
    reason: str
    kind: str
    choice_keys: frozenset[str]
    initialization_domains: frozenset[str] = frozenset()
    subject: str | None = None


@dataclass(frozen=True)
class Fault:
    reason: str
    kind: str
    cause: Exception


@dataclass(frozen=True)
class Attempt:
    compiler: SourceCompiler | None
    outcome: Complete | Conflict | Fault


def fault(error: Exception) -> Fault:
    kind = ('budget' if isinstance(error, BudgetExceeded) else
            'source' if isinstance(error, CompilationError) else 'infrastructure')
    return Fault(str(error), kind, error)


def run_attempt(create: Callable[[], SourceCompiler]) -> Attempt:
    """Translate execution errors once; a source reload is not a new candidate."""
    try:
        compiler = create()
    except (EngineError, BudgetExceeded, ProtocolError) as error:
        return Attempt(None, fault(error))
    try:
        resume_index = compiler.resume_index
        while True:
            try:
                compiler.run(resume_index)
                return Attempt(compiler, Complete())
            except (ValueError, EngineError) as error:
                resume = compiler.abandoned_resume(error)
                if resume is not None:
                    resume_index = resume
                    continue
                if isinstance(error, BindingError):
                    outcome: Complete | Conflict | Fault = Conflict(
                        str(error), 'binding', frozenset(error.choice_keys),
                        frozenset(error.initialization_domains),
                        compiler.logs[compiler.at['index']].get('id')
                        or compiler.logs[compiler.at['index']].get('option_id'))
                elif isinstance(error, ActionRejected):
                    outcome = Conflict(str(error), 'native_rejection', frozenset(
                        c.key for c in compiler.choices if c.index == compiler.at['index']))
                else:
                    outcome = fault(error)
                return Attempt(compiler, outcome)
    finally:
        compiler.executor.close()


@dataclass(frozen=True)
class Scheduled:
    compiler: SourceCompiler
    outcome: Complete | Conflict | Fault
    at: dict[str, Any]
    backtracks: int
    conflicts: list[dict[str, Any]]
    initialization_retries: int
    attempts: list[dict[str, Any]]


@dataclass(frozen=True)
class BuildPlan:
    bindings: dict[str, int]
    locked: tuple[str, ...] | None = None
    reason: str = "initial"
    divergence_index: int | None = None


@dataclass(frozen=True)
class Recommendation:
    progress: int
    parent: tuple[str, ...]
    at: int
    domain: str
    subject: str | None
    preferred: bool = False

    def evidence(self) -> dict[str, Any]:
        return dict(parent_locked_epochs=list(self.parent), parent_prefix_index=self.progress,
                    at=self.at, domain=self.domain, subject=self.subject, generation_hint=self.preferred)


def schedule(execute: Callable[[BuildPlan], Attempt], *, budget: Budget,
             ranks: list[int], backtrack_limit: int, locked: tuple[str, ...] | None = None,
             alternatives: Callable[[tuple[str, ...], str], list[tuple[str, ...]]] | None = None) -> Scheduled:
    """Retry only existing, implicated choices; retain one whole best attempt."""
    if backtrack_limit < 0:
        raise ValueError('backtrack_limit must be nonnegative')
    plan: dict[str, int] = {}
    best: SourceCompiler | None = None
    latest: SourceCompiler | None = None
    best_outcome: Complete | Conflict | Fault | None = None
    best_at: dict[str, Any] | None = None
    backtracks = 0
    conflicts: list[dict[str, Any]] = []
    pending: dict[tuple[str, ...], Recommendation] = {}
    visited = {locked}
    initialization_retries = 0
    attempts: list[dict[str, Any]] = []
    recommendation: dict[str, Any] = dict(reason='initial')
    while True:
        started = time.monotonic()
        used_before, reloads_before = budget.used, budget.reloads
        result = execute(BuildPlan(dict(plan), locked,
            reason=recommendation["reason"], divergence_index=recommendation.get("divergence_index")))
        compiler, outcome = result.compiler, result.outcome
        progress = compiler.prefix.source_index if compiler is not None and compiler.prefix is not None else -1
        improved = progress > (best.prefix.source_index if best is not None and best.prefix is not None else -1)
        attempts.append(dict(
            locked_epochs=list(locked) if locked is not None else None, bindings=dict(plan),
            resolved_bindings=dict(compiler.plan) if compiler is not None else {},
            recommendation=recommendation, prefix_index=progress,
            improved=improved,
            at=dict(compiler.at) if compiler is not None else None,
            outcome=type(outcome).__name__.lower(), reason=None if isinstance(outcome, Complete) else outcome.reason,
            initialization_probes=list(compiler.initialization_probes) if compiler is not None else [],
            domains=sorted(outcome.initialization_domains) if isinstance(outcome, Conflict) else [],
            subject=outcome.subject if isinstance(outcome, Conflict) else None,
            seconds=time.monotonic()-started, budget_before=used_before, budget_after=budget.used,
            reloads=budget.reloads-reloads_before, reloads_before=reloads_before, reloads_after=budget.reloads,
            remaining_attempts=budget.limit-budget.used,
            remaining_seconds=max(0.0, budget.seconds-time.monotonic()+budget.started),
            pending=len(pending)))
        if compiler is None:
            if not isinstance(outcome, Fault):
                raise ValueError('attempt without compiler must be a fault')
            if best is None:
                raise outcome.cause
            break
        latest = compiler
        if compiler.prefix is not None and (best is None or best.prefix is None
                or compiler.prefix.source_index > best.prefix.source_index):
            best = compiler
            best_outcome, best_at = outcome, dict(compiler.at)
        if isinstance(outcome, Complete):
            best = compiler
            best_outcome, best_at = outcome, dict(compiler.at)
            break
        if isinstance(outcome, Fault):
            break
        conflicts.append(dict(at=dict(compiler.at), reason=outcome.reason,
                              choice_keys=sorted(outcome.choice_keys),
                              initialization_domains=sorted(outcome.initialization_domains),
                              subject=outcome.subject,
                              locked_epochs=list(locked) if locked is not None else None))
        if alternatives is not None and locked is not None:
            progress = compiler.prefix.source_index if compiler.prefix is not None else -1
            for domain in sorted(outcome.initialization_domains):
                candidates = alternatives(locked, domain)
                hints = compiler.initialization_hints.get(domain, [])
                candidates.sort(key=lambda candidate: candidate not in hints)
                for candidate in candidates:
                    if candidate not in visited:
                        # A later consumed-object conflict is a more promising
                        # repair than alternatives queued at an earlier stop.
                        # Dict order retains history/tie order, even on promotion.
                        if candidate not in pending or (progress, candidate in hints) > (
                                pending[candidate].progress, pending[candidate].preferred):
                            pending[candidate] = Recommendation(progress, locked, compiler.at['index'],
                                                                domain, outcome.subject, candidate in hints)
        next_plan = None
        for position in range(len(compiler.choices) - 1, -1, -1):
            choice = compiler.choices[position]
            if ranks[compiler.at['index']] - ranks[choice.index] > backtrack_limit:
                break
            if choice.key not in outcome.choice_keys:
                continue
            selected = compiler.plan[choice.key]
            alternative = choice.options.index(selected) + 1
            if alternative < len(choice.options):
                next_plan = {c.key: compiler.plan[c.key] for c in compiler.choices[:position]}
                next_plan[choice.key] = choice.options[alternative]
                break
        initializing = next_plan is None
        if initializing and not pending:
            break
        try:
            budget.consume()
        except BudgetExceeded as error:
            outcome = fault(error)
            break
        if initializing:
            locked = max(pending, key=lambda candidate: (pending[candidate].progress, pending[candidate].preferred))
            reason = 'deepest_parent'
            recommendation = dict(reason=reason, **pending[locked].evidence())
            del pending[locked]
            visited.add(locked)
            plan = {}
            initialization_retries += 1
        else:
            assert next_plan is not None
            plan = next_plan
            recommendation = dict(reason='binding_backtrack', divergence_index=choice.index, parent_prefix_index=progress,
                                  parent_locked_epochs=list(locked) if locked is not None else None,
                                  at=compiler.at['index'])
            backtracks += 1
    assert latest is not None
    at = dict(latest.at)
    if best_outcome is not None and best_at is not None and not isinstance(outcome, Fault):
        outcome, at = best_outcome, best_at
    return Scheduled(best or latest, outcome, at, backtracks, conflicts, initialization_retries, attempts)

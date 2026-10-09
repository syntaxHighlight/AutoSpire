"""Bounded input search by independent replays, without retaining native objects."""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence, TypeVar, cast

from .acceptance import assess_candidate

T = TypeVar('T')
Execution = tuple[dict[str, Any], list[dict[str, Any]]]


def _freeze(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


class InputAmbiguity(ValueError):
    def __init__(self, site: Any, candidate_keys: Sequence[Any], message: str):
        super().__init__(message)
        self.site = json.loads(_freeze(site))
        self.candidate_keys = tuple(json.loads(_freeze(key)) for key in candidate_keys)
        self.message = message

    def as_dict(self) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(_freeze({
            'site': self.site, 'candidate_keys': list(self.candidate_keys),
            'message': self.message,
        })))


class SearchBudgetExceeded(ValueError):
    pass


@dataclass
class SearchBudget:
    limit: int = 32
    replays: int = 0
    engine_starts: int = 0
    baseline_engine_starts: int = 0
    exhausted: bool = False

    def __post_init__(self) -> None:
        if type(self.limit) is not int or self.limit < 0:
            raise ValueError('input search: limit must be a nonnegative integer')

    def reserve_replay(self) -> None:
        if self.replays >= self.limit:
            self.exhausted = True
            raise SearchBudgetExceeded('input search: replay budget exhausted')
        self.replays += 1

    def reserve_engine(self) -> None:
        if self.engine_starts >= self.limit:
            self.exhausted = True
            raise SearchBudgetExceeded('input search: engine start budget exhausted')
        self.engine_starts += 1


@dataclass(frozen=True)
class _Choice:
    site: str
    candidates: tuple[str, ...]
    selected: str


class SearchAttempt:
    def __init__(self, plan: tuple[_Choice, ...] = (), *, budget: SearchBudget | None = None,
                 retry: bool = False):
        self.plan, self.budget, self.retry = plan, budget, retry
        self.position = 0
        self.request: InputAmbiguity | None = None
        self.resolved: dict[str, _Choice] = {}
        self.mismatch: str | None = None
        self.budget_exhausted = False
        self.execution_error: dict[str, str] | None = None

    def _mismatch(self, detail: str) -> None:
        self.mismatch = 'input search: replay mismatch: ' + detail
        raise ValueError(self.mismatch)

    def resolve(self, site: Any, candidates: Sequence[T], *, key: Callable[[T], Any],
                message: str) -> T:
        frozen_site = _freeze(site)
        expected = self.plan[self.position] if self.position < len(self.plan) else None
        previous = self.resolved.get(frozen_site)
        if not candidates:
            if previous is not None or expected is not None and expected.site == frozen_site:
                self._mismatch('candidate keys changed')
            raise ValueError(message)
        keys = tuple(_freeze(key(candidate)) for candidate in candidates)
        if len(set(keys)) != len(keys):
            self._mismatch('duplicate candidate keys')
        if previous is not None:
            if previous.candidates != keys:
                self._mismatch('candidate keys changed')
            return candidates[keys.index(previous.selected)]
        if expected is not None and expected.site == frozen_site:
            if expected.candidates != keys:
                self._mismatch('candidate keys changed')
            self.position += 1
            self.resolved[frozen_site] = expected
            return candidates[keys.index(expected.selected)]
        if len(candidates) == 1:
            self.resolved[frozen_site] = _Choice(frozen_site, keys, keys[0])
            return candidates[0]
        if expected is not None:
            self._mismatch('site changed')
        self.request = InputAmbiguity(site, [json.loads(value) for value in keys], message)
        raise self.request


_current: ContextVar[SearchAttempt | None] = ContextVar('input_search_attempt', default=None)


@contextmanager
def activate(attempt: SearchAttempt) -> Iterator[SearchAttempt]:
    token = _current.set(attempt)
    try:
        yield attempt
    finally:
        _current.reset(token)


def resolve_input(site: Any, candidates: Sequence[T], *, key: Callable[[T], Any],
                  message: str) -> T:
    return (_current.get() or SearchAttempt()).resolve(site, candidates, key=key, message=message)


def input_replay_mismatch(detail: str) -> None:
    """Report resolver inconsistencies as search failures, not source contradictions."""
    (_current.get() or SearchAttempt())._mismatch(detail)


def before_engine_start() -> None:
    attempt = _current.get()
    if attempt is None or attempt.budget is None:
        return
    if not attempt.retry:
        attempt.budget.baseline_engine_starts += 1
        return
    try:
        attempt.budget.reserve_engine()
    except SearchBudgetExceeded:
        attempt.budget_exhausted = True
        raise


def mark_execution_error(error: Exception) -> dict[str, str] | None:
    """Separate source constraint failures from incomplete engine executions.

    Source validators raise plain ValueError. Transport errors, including
    ProtocolError's ValueError subclass, and unexpected exceptions do not prove
    a candidate impossible. Keep their type through layers that return results.
    """
    if type(error) is ValueError or isinstance(error, (InputAmbiguity, SearchBudgetExceeded)):
        return None
    marker = {'type': type(error).__name__, 'message': str(error)}
    attempt = _current.get()
    if attempt is not None:
        attempt.execution_error = marker
    return marker


def _request_matches(attempt: SearchAttempt, execution: Execution) -> bool:
    return (attempt.request is not None
            and execution[0].get('input_ambiguity') == attempt.request.as_dict())


def _children(attempt: SearchAttempt) -> list[tuple[_Choice, ...]]:
    assert attempt.request is not None
    request = attempt.request
    keys = tuple(_freeze(key) for key in request.candidate_keys)
    return [attempt.plan + (_Choice(_freeze(request.site), keys, selected),) for selected in keys]


def run_search(factory: Callable[[], Execution], budget: SearchBudget,
               strategy: str, *, ascension: int = 0) -> Execution:
    first = SearchAttempt(budget=budget)
    with activate(first):
        baseline = factory()
    first_exhausted = first.budget_exhausted or baseline[0].get('input_search_budget_exhausted')
    if not first_exhausted and (first.request is None or budget.limit == 0):
        return baseline
    incomplete_error = first.execution_error or baseline[0].get('input_search_incomplete')
    status = ('exhausted' if first_exhausted else
              'execution_error' if incomplete_error else 'replay_mismatch')
    selected = baseline
    pending = (list(reversed(_children(first)))
               if not first_exhausted and not incomplete_error
               and _request_matches(first, baseline) else [])
    attempts = 0
    prefix_error = None
    prefix_difference = None
    exhausted_by = 'candidate_enumeration' if first_exhausted else None
    while pending:
        try:
            budget.reserve_replay()
        except SearchBudgetExceeded:
            status = 'exhausted'
            exhausted_by = 'replays'
            break
        attempt = SearchAttempt(pending.pop(), budget=budget, retry=True)
        with activate(attempt):
            execution = factory()
        attempts += 1
        if attempt.budget_exhausted or execution[0].get('input_search_budget_exhausted'):
            status = 'exhausted'
            exhausted_by = 'engine_starts' if attempt.budget_exhausted else 'candidate_enumeration'
            break
        execution_error = attempt.execution_error or execution[0].get('input_search_incomplete')
        if execution_error:
            status = 'execution_error'
            incomplete_error = execution_error
            break
        assessment = assess_candidate(baseline, execution, ascension=ascension)
        if assessment.preservation_error is not None:
            status = 'replay_mismatch'
            prefix_error = assessment.preservation_error
            prefix_difference = assessment.prefix_difference
            # Drift in already committed evidence is an execution failure,
            # not a contradiction that can eliminate an input candidate.
            break
        if attempt.mismatch is not None or attempt.position != len(attempt.plan):
            status = 'replay_mismatch'
            break
        if attempt.request is not None:
            if _request_matches(attempt, execution):
                pending.extend(reversed(_children(attempt)))
            else:
                status = 'replay_mismatch'
                break
            continue
        if assessment.complete:
            selected, status = execution, 'feasible'
            break
    else:
        if (not first_exhausted and not incomplete_error
                and _request_matches(first, baseline)):
            status = 'no_solution'
    result = dict(selected[0])
    result['input_search'] = {
        'strategy': strategy, 'status': status, 'attempts': attempts,
        'policy': 'first_validated_path',
        'solutions': int(status == 'feasible'), 'limit': budget.limit,
        'replays': budget.replays, 'engine_starts': budget.engine_starts,
        'baseline_engine_starts': budget.baseline_engine_starts,
        'exhausted': status == 'exhausted', 'samples_spliced': False,
        **({'exhausted_by': exhausted_by} if status == 'exhausted' else {}),
        **({'reason': prefix_error} if prefix_error is not None else {}),
        **({'prefix_difference': prefix_difference}
           if prefix_difference is not None else {}),
        **({'execution_error': incomplete_error} if incomplete_error is not None else {}),
    }
    return result, selected[1]

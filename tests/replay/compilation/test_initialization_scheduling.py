"""Spend a bounded search on promising local repairs before stale alternatives."""
from types import SimpleNamespace

import pytest

from replay.compilation.budget import Budget
from replay.compilation.initialization import _source_evidence
from replay.compilation.scheduling import Attempt, BuildPlan, Complete, Conflict, schedule


def test_later_content_conflict_gets_repair_before_older_frontier():
    seen = []
    def execute(plan):
        seen.append(plan.locked)
        position = 20 if plan.locked in {('a',), ('a', 'card')} else 10
        compiler = SimpleNamespace(prefix=SimpleNamespace(source_index=position),
            at={'index': position}, choices=[], plan={},
                                   initialization_hints={}, initialization_probes=[])
        outcome = (Complete() if plan.locked == ('a', 'card') else
                   Conflict('missing object', 'binding', frozenset(),
                            frozenset({'card' if position == 20 else 'relic'})))
        return Attempt(compiler, outcome)
    def alternatives(locked, domain):
        return [('a',), ('b',)] if locked == () else [('a', 'card')] if locked == ('a',) else []
    result = schedule(execute, budget=Budget(limit=2), ranks=list(range(30)),
                      backtrack_limit=256, locked=(), alternatives=alternatives)
    assert isinstance(result.outcome, Complete), seen
    assert seen == [(), ('a',), ('a', 'card')]


def test_initial_screen_uses_only_selected_chest_relic_before_reload():
    logs = [dict(t='header'),
            dict(t='room', act=1, floor=3, depth=1, kind='treasure', room_type='treasure', coord='0,2'),
            dict(t='decision', act=1, floor=3, decision_id=2, decision_type='treasure', options=[
                dict(option_index=0, option_kind='relic', option_id='GREMLIN_HORN'),
                dict(option_index=1, option_kind='relic', option_id='UNSELECTED')]),
            dict(t='outcome', act=1, floor=3, decision_id=2, decision_type='treasure', outcome='select',
                 option_id='GREMLIN_HORN', selected_option_indices=[0]),
            dict(t='gap'),
            dict(t='resolve', reward_kind='RelicReward', id='AFTER_GAP')]
    _, relics, _ = _source_evidence(logs)
    assert relics == {'GREMLIN_HORN'}


def test_promote_existing_candidate_without_duplicate_attempts():
    seen = []
    def execute(plan):
        seen.append(plan.locked)
        position = 20 if plan.locked == ('a',) else 10
        compiler = SimpleNamespace(prefix=SimpleNamespace(source_index=position),
                                   at={'index': position}, choices=[], plan={},
                                   initialization_hints={}, initialization_probes=[])
        return Attempt(compiler, Conflict('missing', 'binding', frozenset(), frozenset({'relic'})))
    def alternatives(locked, domain):
        return [('a',), ('b',), ('c',)] if locked == () else [('c',), ('a',)]
    result = schedule(execute, budget=Budget(limit=3), ranks=list(range(30)),
                      backtrack_limit=256, locked=(), alternatives=alternatives)
    assert seen == [(), ('a',), ('c',), ('b',)]
    assert result.compiler.prefix.source_index == 20
    assert result.initialization_retries == 3
    assert [t['recommendation']['reason'] for t in result.attempts] == [
        'initial', 'deepest_parent', 'deepest_parent', 'deepest_parent']
    assert [t['prefix_index'] for t in result.attempts] == [10, 20, 10, 10]
    assert [t['improved'] for t in result.attempts] == [True, True, False, False]
    assert [t['budget_before'] for t in result.attempts] == [0, 1, 2, 3]
    assert result.attempts[2]['recommendation']['parent_locked_epochs'] == ['a']
    assert result.attempts[2]['recommendation']['parent_prefix_index'] == 20


@pytest.mark.parametrize('problem', ['skip', 'wrong_id', 'wrong_floor', 'multiple', 'boundary'])
def test_unowned_or_unselected_treasure_is_not_a_screening_constraint(problem):
    logs = [dict(t='header'),
            dict(t='room', act=1, floor=3, depth=1, kind='treasure', room_type='treasure', coord='0,2'),
            dict(t='decision', act=1, floor=3, decision_id=2, decision_type='treasure', options=[
                dict(option_index=0, option_kind='relic', option_id='GREMLIN_HORN')]),
            dict(t='outcome', act=1, floor=3, decision_id=2, decision_type='treasure', outcome='select',
                 option_id='GREMLIN_HORN', selected_option_indices=[0])]
    if problem == 'skip':
        logs[-1]['outcome'] = 'skip'
    elif problem == 'wrong_id':
        logs[-1]['option_id'] = 'OTHER'
    elif problem == 'wrong_floor':
        logs[-1]['floor'] = 4
    elif problem == 'multiple':
        logs[-1]['selected_option_indices'] = [0, 0]
    else:
        logs.insert(-1, dict(t='gap'))
    assert _source_evidence(logs)[1] == set()


@pytest.mark.parametrize('hint_progress', [10, 20])
def test_later_generation_hint_reorders_already_queued_candidates_without_losing_frontier(hint_progress: int) -> None:
    seen: list[tuple[str, ...] | None] = []

    def execute(plan: BuildPlan) -> Attempt:
        seen.append(plan.locked)
        position = hint_progress if plan.locked == ('a',) else 10
        hints = [('c',)] if plan.locked == ('a',) else [('a',)]
        compiler = SimpleNamespace(prefix=SimpleNamespace(source_index=position),
                                   at={'index': position}, choices=[], plan={},
                                   initialization_hints={'colorless': hints}, initialization_probes=[])
        return Attempt(compiler, Conflict('missing', 'binding', frozenset(), frozenset({'colorless'})))

    result = schedule(execute, budget=Budget(limit=3), ranks=list(range(30)),
                      backtrack_limit=256, locked=(),
                      alternatives=lambda locked, domain: [('a',), ('b',), ('c',)])
    assert seen == [(), ('a',), ('c',), ('b',)]
    assert result.attempts[2]['recommendation']['parent_prefix_index'] == hint_progress
    assert result.attempts[2]['recommendation']['generation_hint']

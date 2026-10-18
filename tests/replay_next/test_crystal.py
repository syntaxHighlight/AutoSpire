"""Constraint search matches exhaustive tiny-board semantics, not historical clicks."""

from copy import deepcopy
from itertools import permutations

import pytest

from autospire.replay_next.budget import Budget, BudgetExceeded
from autospire.replay_next.candidates import BindingError, CompilationError
from autospire.replay_next.crystal import Board, CrystalSearch, Item, requirements, visit_end
from autospire.replay_next.preparation import SourcePreparation


def test_ready_candidates_never_fill_a_page_by_solving() -> None:
    from autospire.replay_next.crystal import HybridCrystalSearch

    board = Board(frozenset({0, 1}), 1, (
        Item((0,), 'Gold', None, 10), Item((1,), 'Gold', None, 30)))
    search = HybridCrystalSearch(board, {'Gold': 1})
    assert search.ready_candidates(0, 64) == []
    first = search.candidate(0, Budget(seconds=10))
    ready = search.ready_candidates(0, 64)
    assert ready[0] == first
    assert search.ready_candidates(len(ready), 64) == []
    assert search.ready_candidates(0, 1) == [first]


def signature(board, path):
    clicks = {c.index: c for c in board.clicks()}
    visible = set(range(121)) - board.hidden
    completed = []
    for index in path:
        click = clicks[index]
        if click.center in visible:
            return None
        for cell in click.cells:
            visible.add(cell)
            for i, item in enumerate(board.items):
                if i not in completed and set(item.cells) <= visible:
                    completed.append(i)
    return tuple(completed)


@pytest.mark.parametrize('remaining', [1, 2, 3])
def test_solver_enumerates_exactly_reachable_ordered_effects(remaining):
    board = Board(frozenset({0, 1, 11, 12}), remaining, (
        Item((0,), 'Gold', None, 10), Item((1,), 'Gold', None, 10),
        Item((11, 12), 'Gold', None, 30)))
    expected = {effect for path in permutations([c.index for c in board.clicks()], remaining)
                if (effect := signature(board, path)) is not None}
    search = CrystalSearch(board, {})
    actual = set()
    while True:
        try:
            path = search.candidate(len(actual), Budget(seconds=30))
        except BindingError:
            break
        effect = signature(board, path)
        assert len(path) == remaining and effect is not None
        assert effect not in actual  # All geometric variants blocked, not just the last path.
        actual.add(effect)
    assert actual == expected


def test_extra_unconsumed_rewards_remain_candidates():
    board = Board(frozenset({0, 1}), 1, (
        Item((0,), 'Curse', None, 0), Item((1,), 'Gold', None, 10)))
    search = CrystalSearch(board, {'Curse': 1})
    assert signature(board, search.candidate(0, Budget())) == (0,)
    second = signature(board, search.candidate(1, Budget()))
    assert set(second) == {0, 1}
    with pytest.raises(BindingError, match='exhausted'):
        search.candidate(20, Budget())


def test_impossible_requirement_is_not_a_timeout():
    search = CrystalSearch(Board(frozenset({0}), 1, (Item((0,), 'Gold', None, 10),)),
                           {'CardReward:Rare': 1})
    with pytest.raises(BindingError, match='exhausted'):
        search.candidate(0, Budget())
    assert search.exhausted


def test_expired_budget_stops_before_solver():
    search = CrystalSearch(Board(frozenset({0}), 1, (Item((0,), 'Gold', None, 10),)), {})
    with pytest.raises(BudgetExceeded):
        search.candidate(0, Budget(seconds=0))


def test_native_potion_preview_can_require_an_extra_unclaimed_potion():
    board = Board(frozenset({0, 1}), 2, (
        Item((0,), 'Potion', 'Common', 0), Item((1,), 'Potion', 'Rare', 0)))
    previews = [dict(order=[1], models=['POTION.WRONG']),
                dict(order=[0, 1], models=['POTION.UNCLAIMED', 'POTION.WANTED']),
                dict(order=[1, 0], models=['POTION.WRONG', 'POTION.UNCLAIMED'])]
    search = CrystalSearch(board, {'Potion:Rare': 1}, potion_previews=previews,
                           required_potions=('POTION.WANTED',))
    assert signature(board, search.candidate(0, Budget())) == (0, 1)
    with pytest.raises(BindingError, match='exhausted'):
        search.candidate(1, Budget())


def test_generation_order_hint_ranks_but_never_removes_other_orders():
    board = Board(frozenset({0, 1}), 2, (
        Item((0,), 'CardReward', 'Common', 0), Item((1,), 'CardReward', 'Rare', 0)))
    search = CrystalSearch(board, {'CardReward': 2}, preferred_card_order=('Common', 'Rare'))
    assert signature(board, search.candidate(0, Budget())) == (0, 1)
    assert signature(board, search.candidate(1, Budget())) == (1, 0)
    with pytest.raises(BindingError, match='exhausted'):
        search.candidate(2, Budget())


def test_solver_unknown_is_budget_exhaustion_not_proof_of_no_path(monkeypatch):
    import z3
    search = CrystalSearch(Board(frozenset({0}), 1, (Item((0,), 'Gold', None, 10),)), {})
    monkeypatch.setattr(search.solver, 'check', lambda: z3.unknown)
    with pytest.raises(BudgetExceeded, match='constraint solver'):
        search.candidate(0, Budget())
    assert not search.exhausted


def native_frame():
    return dict(replay_evidence=dict(crystal_sphere_version=1, crystal_sphere=dict(
        width=11, height=11, hidden=[0, 1], remaining=1,
        items=[dict(x=0, y=0, width=1, height=1, kind='Gold', rarity=None, gold=10)])))


@pytest.mark.parametrize('change', ['version', 'overlap', 'coordinate', 'budget', 'boolean'])
def test_invalid_private_geometry_fails_explicitly(change):
    frame = native_frame()
    data = frame['replay_evidence']['crystal_sphere']
    if change == 'version':
        frame['replay_evidence']['crystal_sphere_version'] = 2
    elif change == 'overlap':
        data['items'] *= 2
    elif change == 'coordinate':
        data['items'][0]['x'] = -1
    elif change == 'budget':
        data['remaining'] = 7
    else:
        data['hidden'][0] = True
    with pytest.raises(CompilationError):
        Board.read(frame)


@pytest.mark.parametrize('boundary', [dict(t='remap', in_process=True), dict(t='header'),
                                     dict(t='gap'), dict(t='room_exit'), dict(t='room', floor=3),
                                     dict(t='room', floor=2)])
def test_visit_does_not_use_rewards_from_after_reload_or_exit(boundary):
    rows = [dict(t='header'), dict(t='outcome', decision_type='event', outcome='chosen'),
            dict(t='acquire', id='DOUBT'), boundary,
            dict(t='resolve', reward_kind='GoldReward', gold=30)]
    logs = [dict(act=1, floor=2, s=i) | row for i, row in enumerate(rows)]
    original = deepcopy(logs)
    end = visit_end(logs, 1)
    assert end == 3
    assert requirements(logs, 1, end, {}, SourcePreparation(logs)) == {'Curse': 1}
    assert logs == original


def test_skipped_card_reward_is_required_but_unselected_offer_is_not():
    rows = [dict(t='header'), dict(t='outcome', decision_type='event', outcome='chosen'),
        dict(t='decision', decision_id=3, decision_type='card_reward', source='reward',
             options=[dict(option_index=0, option_id='A', instance_id=7, up=0)]),
        dict(t='decision', decision_id=4, decision_type='card_reward', source='reward',
             options=[dict(option_index=0, option_id='B', instance_id=8, up=0)]),
        dict(t='outcome', decision_id=3, decision_type='card_reward', outcome='skip')]
    logs = [dict(act=1, floor=2, s=i) | row for i, row in enumerate(rows)]
    assert requirements(logs, 1, len(logs), {'CARD.A': 'Rare', 'CARD.B': 'Common'},
                        SourcePreparation(logs)) == {'CardReward:Rare': 1}


def test_hybrid_falls_back_after_heuristic_miss_without_losing_effects(monkeypatch):
    import autospire.replay_next.crystal_bitmap as bitmap
    from autospire.replay_next.crystal import HybridCrystalSearch
    from autospire.replay_next.crystal_bitmap import BitmapResult

    monkeypatch.setattr(bitmap, 'search_bitmap', lambda *a, **kw:
                        BitmapResult((), 'time_limit', 0, 0, 0, 0.0))
    board = Board(frozenset({0, 1}), 2, (Item((0,), 'Gold', None, 10), Item((1,), 'Gold', None, 10)))
    search = HybridCrystalSearch(board, {'Gold': 2})
    actual = {signature(board, search.candidate(i, Budget())) for i in range(2)}
    assert actual == {(0, 1), (1, 0)}
    with pytest.raises(BindingError, match='exhausted'):
        search.candidate(2, Budget())


def test_hybrid_blocks_beam_effects_before_exact_fallback():
    from autospire.replay_next.crystal import HybridCrystalSearch

    board = Board(frozenset({0, 1}), 2, (Item((0,), 'Gold', None, 10), Item((1,), 'Gold', None, 10)))
    search = HybridCrystalSearch(board, {'Gold': 2})
    assert {signature(board, search.candidate(i, Budget())) for i in range(2)} == {(0, 1), (1, 0)}
    with pytest.raises(BindingError, match='exhausted'):
        search.candidate(2, Budget())
    assert search.smt is not None and not search.smt.paths


def test_unknown_relaxes_optional_bounds_and_retries_without_claiming_unsat(monkeypatch):
    import z3

    board = Board(frozenset({0, 1}), 2, (
        Item((0,), 'CardReward', 'Common', 0), Item((1,), 'CardReward', 'Rare', 0)))
    search = CrystalSearch(board, {'CardReward': 1}, preferred_card_order=('Common', 'Rare'))
    original = search.solver.check
    timeouts = []
    set_parameters = search.solver.set
    monkeypatch.setattr(search.solver, 'set', lambda **kw:
                        (timeouts.append(kw['timeout']), set_parameters(**kw))[-1])
    calls = 0
    def check():
        nonlocal calls
        calls += 1
        return z3.unknown if calls <= 2 else original()
    monkeypatch.setattr(search.solver, 'check', check)
    assert signature(board, search.candidate(0, Budget(seconds=90))) is not None
    assert timeouts[:3] == [5000, 15000, 30000]
    assert [c['result'] for c in search.checks[:3]] == ['unknown', 'unknown', 'sat']
    assert not search.exhausted

"""Check heuristic candidates against independent, exhaustive click simulation."""

from itertools import permutations

import pytest

from autospire.replay_next.budget import Budget, BudgetExceeded
from autospire.replay_next.candidates import CompilationError
from autospire.replay_next.crystal import Board, Item
from autospire.replay_next.crystal_bitmap import search_bitmap


def signature(board, path):
    visible = set(range(121)) - board.hidden
    completed = [i for i, item in enumerate(board.items) if set(item.cells) <= visible]
    clicks = {click.index: click for click in board.clicks()}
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
@pytest.mark.parametrize('hidden,items', [
    ({0, 1, 11, 12}, (Item((0,), 'Gold', None, 10), Item((1,), 'Gold', None, 10),
                      Item((11, 12), 'Gold', None, 30))),
    ({0, 1, 2, 3, 4}, (Item((0, 1), 'Gold', None, 30), Item((2,), 'Potion', 'Rare', 0),
                        Item((3, 4), 'CardReward', 'Common', 0))),
])
def test_wide_beam_matches_all_tiny_board_effects(remaining, hidden, items):
    board = Board(frozenset(hidden), remaining, items)
    expected = {effect for path in permutations([c.index for c in board.clicks()], remaining)
                if (effect := signature(board, path)) is not None}
    result = search_bitmap(board, {}, Budget(seconds=10), width=100_000,
                           seconds=10, max_candidates=100_000)
    assert result.stop_reason == 'complete'
    assert {c.completed for c in result.candidates} == expected
    assert len(result.candidates) == len(expected)
    for candidate in result.candidates:
        assert len(candidate.path) == remaining
        assert signature(board, candidate.path) == candidate.completed


def test_potion_preview_requires_unclaimed_potion_and_preserves_order():
    board = Board(frozenset({0, 1}), 2, (
        Item((0,), 'Potion', 'Common', 0), Item((1,), 'Potion', 'Rare', 0)))
    previews = [dict(order=[1], models=['POTION.WRONG']),
                dict(order=[0, 1], models=['POTION.UNCLAIMED', 'POTION.WANTED']),
                dict(order=[1, 0], models=['POTION.WRONG', 'POTION.UNCLAIMED'])]
    result = search_bitmap(board, {'Potion:Rare': 1}, Budget(), potion_previews=previews,
                           required_potions=('POTION.WANTED',))
    assert [c.completed for c in result.candidates] == [(0, 1)]
    assert signature(board, result.candidates[0].path) == (0, 1)


def test_hint_ranks_but_does_not_exclude_reward_orders():
    board = Board(frozenset({0, 1, 2}), 3, (
        Item((0,), 'CardReward', 'Common', 0), Item((1,), 'Gold', None, 10),
        Item((2,), 'CardReward', 'Rare', 0)))
    result = search_bitmap(board, {'CardReward': 2}, Budget(), preferred_card_order=('Common', 'Rare'))
    orders = [c.completed for c in result.candidates]
    assert orders and orders[0].index(0) < orders[0].index(2)
    assert any(order.index(2) < order.index(0) for order in orders)
    # Gold placement changes RNG even if card rarity order stays unchanged.
    assert (0, 1, 2) in orders and (1, 0, 2) in orders and (0, 2, 1) in orders


def test_counts_and_extra_unconsumed_rewards_remain_candidates():
    board = Board(frozenset({0, 1, 2}), 2, (
        Item((0,), 'Gold', None, 10), Item((1,), 'Gold', None, 10),
        Item((2,), 'Curse', None, 0)))
    result = search_bitmap(board, {'Gold:10': 2}, Budget())
    assert result.candidates
    assert all({0, 1} <= set(c.completed) for c in result.candidates)
    assert any(2 in c.completed for c in result.candidates)
    assert any(2 not in c.completed for c in result.candidates)


@pytest.mark.parametrize('kwargs,reason', [
    ({'seconds': 0}, 'time_limit'),
    ({'max_generated': 1}, 'node_limit'),
    ({'max_states': 1}, 'state_limit'),
])
def test_local_bounds_do_not_claim_unsatisfiable(kwargs, reason):
    board = Board(frozenset({0, 1, 11, 12}), 2, (Item((0,), 'Gold', None, 10),))
    budget = Budget()
    result = search_bitmap(board, {}, budget, **kwargs)
    assert result.stop_reason == reason
    assert not result.candidates
    assert budget.used == budget.reloads == 0
    assert result.generated <= kwargs.get('max_generated', 500_000)
    assert result.peak_states <= kwargs.get('max_states', 100_000)


def test_final_level_limit_retains_already_validated_candidates():
    board = Board(frozenset({0, 1}), 1, (Item((0,), 'Gold', None, 10),))
    result = search_bitmap(board, {'Gold': 1}, Budget(), max_generated=1)
    assert result.stop_reason == 'node_limit'
    assert result.candidates
    assert signature(board, result.candidates[0].path) == result.candidates[0].completed


def test_shared_budget_remains_authoritative():
    board = Board(frozenset({0}), 1, (Item((0,), 'Gold', None, 10),))
    with pytest.raises(BudgetExceeded):
        search_bitmap(board, {}, Budget(seconds=0))


def test_empty_heuristic_result_is_not_an_unsat_certificate():
    board = Board(frozenset({0}), 1, (Item((0,), 'Gold', None, 10),))
    result = search_bitmap(board, {'CardReward:Rare': 1}, Budget())
    assert result.stop_reason == 'complete'
    assert not result.candidates
    assert not hasattr(result, 'exhausted')


@pytest.mark.parametrize('preview', [None, [dict(order=[0, 0], models=['A', 'A'])],
                                     [dict(order=[1], models=['A'])]])
def test_missing_or_invalid_native_potion_previews_fail_explicitly(preview):
    board = Board(frozenset({0}), 1, (Item((0,), 'Potion', 'Common', 0),))
    with pytest.raises(CompilationError, match='potion preview'):
        search_bitmap(board, {}, Budget(), required_potions=('A',), potion_previews=preview)


def test_final_geometry_limit_and_top_k_preserve_baseline_representatives() -> None:
    board = Board(frozenset({0, 1, 11, 12}), 2, (
        Item((0,), 'Gold', None, 10), Item((1,), 'Gold', None, 10),
        Item((11, 12), 'Gold', None, 30)))
    limited = search_bitmap(board, {}, Budget(seconds=10), max_states=10)
    assert (limited.stop_reason, limited.expanded, limited.generated, limited.peak_states) == (
        'state_limit', 8, 25, 10)
    assert [(c.path, c.completed) for c in limited.candidates] == [
        ((0, 22), (0,)), ((2, 22), (1,)), ((0, 2), (0, 1)), ((2, 0), (1, 0)),
        ((0, 23), (0, 1, 2)), ((0, 3), (0, 2, 1)),
        ((2, 23), (1, 0, 2)), ((2, 1), (1, 2, 0)),
    ]
    top = search_bitmap(board, {}, Budget(seconds=10), max_candidates=2)
    assert [(c.path, c.completed) for c in top.candidates] == [((0, 22), (0,)), ((2, 22), (1,))]

from typing import Any

import pytest

from autospire.replay_next.crystal_rewards import consumed_offers, offers_match, preview_matches
from autospire.replay_next.preparation import SourcePreparation


@pytest.mark.parametrize('mode', ['first_match', 'match', 'cross_page', 'all_reject', 'limit',
    'unsupported_row', 'unsupported_batch', 'bad_count', 'transport', 'timeout'])
def test_crystal_selection_batches_existing_paths_and_keeps_first_match(
    monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    from copy import deepcopy
    from pathlib import Path

    from autospire.game.engine import EngineError
    from autospire.replay_next import execution
    from autospire.replay_next.budget import Budget, BudgetExceeded
    from autospire.replay_next.candidates import BindingError, CompilationError
    from autospire.replay_next.compilation.session import SourceCompiler
    from autospire.replay_next.execution import Executor

    frame = dict(decision='crystal_sphere', minigame='crystal_sphere',
        autospire=dict(schema='autospire-observation-v2', revision='1',
            state=dict(type='decision', decision='crystal_sphere', player={}, context={})),
        replay_evidence=dict(crystal_sphere_version=1,
            crystal_sphere=dict(width=11, height=11, hidden=[0, 1, 11, 12], remaining=2,
                rarities={}, reward_preview_version=1, items=[
                    dict(x=x, y=y, width=1, height=1, kind='Relic', gold=0)
                    for x, y in [(0, 0), (1, 0), (0, 1), (1, 1)]])))
    if mode == 'limit':
        board = frame['replay_evidence']['crystal_sphere']
        board.update(hidden=[0, 1, 2, 11, 12, 13], remaining=3,
            items=[dict(x=x, y=y, width=1, height=1, kind='Relic', gold=0)
                   for y in range(2) for x in range(3)])
    requests: list[dict[str, Any]] = []
    budget = Budget(seconds=10)
    match_index = {'first_match': 0, 'cross_page': 10, 'all_reject': 1000, 'limit': 1000}.get(mode, 1)

    class NativeTransport:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.clicks = 0
            self.previewed = 0

        def request(self, command: dict[str, Any]) -> dict[str, Any]:
            requests.append(command)
            if command['cmd'] == 'replay_crystal_rewards':
                if mode == 'transport':
                    raise EngineError('transport failed')
                if mode == 'timeout':
                    budget.seconds = 0
                if mode == 'unsupported_batch':
                    return dict(type='crystal_reward_preview', version=1, supported=False, reason='hooks')
                # Later malformed rows must not override the first match.
                rows = [None if index > match_index else dict(supported=True, cards=[],
                    relics=['RELIC.WANTED'] if index == match_index else [])
                    for index in range(self.previewed, self.previewed + len(command['orders']))]
                self.previewed += len(rows)
                response = dict(type='crystal_reward_preview', version=1, supported=True,
                    rows=rows)
                if mode == 'bad_count':
                    response['rows'] = []
                if mode == 'unsupported_row':
                    response['rows'][0] = dict(supported=False, reason='curse_reveal')
                return response
            result = deepcopy(frame)
            if command['cmd'] == 'replay_action':
                self.clicks += 1
                result['replay_operation'] = dict(executed=True, completed=True, finished_combats=0)
                if self.clicks == 2:
                    result.pop('minigame')
            return result

        def close(self) -> None:
            pass

    monkeypatch.setattr(execution, 'EngineClient', NativeTransport)
    logs = [dict(t='header', s=0), dict(t='act', s=1, act=1, floor=1),
            dict(t='outcome', s=2, act=1, floor=1),
            dict(t='resolve', s=3, act=1, floor=1, reward_kind='RelicReward', id='WANTED'),
            dict(t='end', s=4, act=1, floor=1)]
    executor = Executor(Path('/fake-native'), dict(cmd='start_run'), retain_observations=False)
    compiler = SourceCompiler(logs, executor, budget)
    failure = {'transport': EngineError, 'bad_count': CompilationError,
               'timeout': BudgetExceeded, 'all_reject': BindingError, 'limit': BindingError}.get(mode)
    if failure is not None:
        with pytest.raises(failure):
            compiler.resolve_crystal(2)
        assert not compiler.instructions
    else:
        compiler.resolve_crystal(2)
    previews = [r for r in requests if r['cmd'] == 'replay_crystal_rewards']
    assert len(previews[0]['orders']) == 1
    assert all(1 <= len(r['orders']) <= 8 for r in previews)
    if mode == 'match':
        assert len(previews) == 2 and len(previews[1]['orders']) > 1
    if mode == 'cross_page':
        assert len(previews) == 3
    if mode == 'first_match':
        assert len(previews) == 1
    if mode == 'limit':
        assert compiler.crystal_runs[0]['preview_rejected'] == 128
        assert sum(len(r['orders']) for r in previews) == 128
    if failure is None:
        expected_rank = 0 if mode.startswith('unsupported') else match_index
        assert compiler.crystal_runs[0]['candidate'] == expected_rank
        assert compiler.crystal_runs[0]['preview_rejected'] == expected_rank
        assert len(compiler.instructions) == 2
    assert compiler.budget.used == compiler.budget.reloads == 0


def test_complete_consumed_offer_checks_unpicked_cards_and_upgrades():
    logs = [dict(t='header'), dict(t='outcome', decision_type='event', outcome='chosen'),
        dict(t='decision', decision_id=1, decision_type='card_reward', source='reward',
             n_presented=2, options=[dict(option_index=0, option_id='A', instance_id=1, up=0, selectable=True),
                                     dict(option_index=1, option_id='B', instance_id=2, up=1, selectable=True)]),
        dict(t='acquire', decision_id=1, source='reward', id='A', c=1, option_index=0)]
    logs = [dict(act=1, floor=2, s=i) | e for i, e in enumerate(logs)]
    expected = consumed_offers(logs, 1, len(logs), SourcePreparation(logs))
    assert expected == [[dict(kind='CARD.A', upgrade=0), dict(kind='CARD.B', upgrade=1)]]
    assert offers_match(expected, expected)
    assert not offers_match(expected, [[dict(kind='CARD.A', upgrade=0), dict(kind='CARD.C', upgrade=1)]])
    assert not offers_match(expected, [[dict(kind='CARD.A', upgrade=0), dict(kind='CARD.B', upgrade=0)]])
    logs[2].pop('n_presented')
    assert not consumed_offers(logs, 1, len(logs), SourcePreparation(logs))


def test_generation_order_and_extra_unconsumed_offers():
    a, b, c = [[dict(kind=f'CARD.{name}', upgrade=0)] for name in 'ABC']
    assert offers_match([a, b], [c, a, c, b])
    assert not offers_match([a, b], [b, a])
    assert not offers_match([a, a], [a])


def test_unsupported_preview_does_not_reject_a_candidate():
    expected = [[dict(kind='CARD.A', upgrade=0)]]
    assert preview_matches(dict(type='crystal_reward_preview', version=1, supported=False), expected) is None
    assert preview_matches(dict(type='crystal_reward_preview', version=1, supported=True,
                                rows=[dict(supported=False)]), expected) is None


def test_batch_rows_are_checked_in_order_without_inspecting_later_faults() -> None:
    import pytest

    from autospire.replay_next.candidates import CompilationError

    expected = [[dict(kind='CARD.A', upgrade=0)]]
    response = dict(type='crystal_reward_preview', version=1, supported=True,
                    rows=[dict(supported=True, cards=expected), None])
    assert preview_matches(response, expected, row_index=0, row_count=2) is True
    with pytest.raises(CompilationError, match='preview'):
        preview_matches(response, expected, row_index=1, row_count=2)
    with pytest.raises(CompilationError, match='rows'):
        preview_matches(response, expected, row_count=1)


def test_preview_missing_card_preserves_initialization_recovery(monkeypatch):
    error, session = exhausted_preview(monkeypatch, candidates=1)
    assert error.initialization_domains == {'card'}
    assert session.crystal_runs[0]['preview_rejected'] == 1
    assert not session.choices  # No full-source binding retry was manufactured.
    assert session.budget.reloads == session.budget.used == 0


def test_geometric_exhaustion_does_not_invent_initialization_conflict(monkeypatch):
    error, session = exhausted_preview(monkeypatch, candidates=0)
    assert error.initialization_domains == set()
    assert session.crystal_runs[0]['preview_rejected'] == 0


def exhausted_preview(monkeypatch, *, candidates):
    """Exercise the real selection loop; substitute only native I/O and geometry."""
    from types import SimpleNamespace

    import pytest

    from autospire.replay_next.budget import Budget
    from autospire.replay_next.candidates import BindingError
    from autospire.replay_next.compilation import session as module

    class Search:
        diagnostics = {}

        def ready_candidates(self, rank, limit):
            return [(0,)] * min(limit, candidates - rank)

        def candidate(self, rank, budget):
            if rank >= candidates:
                raise BindingError('source_insufficient: crystal sphere candidates exhausted')
            return (0,)

    frame = dict(minigame='crystal_sphere', replay_evidence=dict(crystal_sphere_version=1,
        crystal_sphere=dict(width=11, height=11, hidden=[0], remaining=1, rarities={},
            reward_preview_version=1, items=[dict(x=0, y=0, width=1, height=1,
                kind='CardReward', rarity='Common', gold=0)])))
    session = module.SourceCompiler.__new__(module.SourceCompiler)
    session.executor = SimpleNamespace(frame=frame, client=SimpleNamespace(request=lambda command:
        dict(type='crystal_reward_preview', version=1, supported=True, rows=[dict(supported=True,
            cards=[[dict(kind='CARD.WRONG', upgrade=0)]], relics=[])])))
    session.logs = [dict(t='outcome', act=1, floor=1), dict(t='end', act=1, floor=1)]
    session.alignment = SimpleNamespace(preparation=None)
    session.crystal_searches = {}
    session.crystal_context = None
    session.plan = {}
    session.crystal_runs = []
    session.budget = Budget()
    session.choices = []
    session.crystal_choice = None
    monkeypatch.setattr(module, 'HybridCrystalSearch', lambda *args, **kwargs: Search())
    monkeypatch.setattr(module, 'requirements', lambda *args: {'CardReward:Common': 1})
    monkeypatch.setattr(module, 'card_order_hint', lambda *args: ())
    monkeypatch.setattr(module, 'consumed_offers', lambda *args: [[dict(kind='CARD.A', upgrade=0)]])
    with pytest.raises(BindingError, match='candidates exhausted') as caught:
        session.resolve_crystal(0)
    return caught.value, session

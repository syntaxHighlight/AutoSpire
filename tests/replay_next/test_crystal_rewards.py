from autospire.replay_next.crystal_rewards import consumed_offers, offers_match, preview_matches
from autospire.replay_next.preparation import SourcePreparation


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

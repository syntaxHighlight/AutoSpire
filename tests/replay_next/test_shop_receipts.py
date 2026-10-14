"""A post-purchase price is accepted only with its quote and native receipt."""

from types import SimpleNamespace

import pytest

from autospire.replay_next.compilation.actions import SourceActions
from autospire.replay_next.preparation import SourcePreparation


def purchase_rows():
    return [dict(t='shop', act=1, floor=2, relics=[dict(id='MEMBERSHIP_CARD', slot=2,
                 stocked=True, cost=157)]),
            dict(t='room', act=1, floor=2, kind='merchant'),
            dict(t='relic', act=1, floor=2, id='MEMBERSHIP_CARD'),
            dict(t='buy', act=1, floor=2, kind='relic', slot=2, id='MEMBERSHIP_CARD',
                 cost_current=78, cost_resource='gold', gold_on_hand=172)]


@pytest.mark.parametrize('barrier', ['buy', 'room_exit', 'remap', 'header', 'potion_start'])
def test_pre_purchase_quote_cannot_cross_another_input_or_visit(barrier):
    logs = purchase_rows()
    logs.insert(2, dict(t=barrier, act=1, floor=2))
    assert SourcePreparation(logs).purchase_offer(4) is None


def test_quote_can_precede_its_merchant_room_notification():
    logs = purchase_rows()
    assert SourcePreparation(logs).purchase_offer(3) is logs[0]
    logs[0]['floor'] = 1
    assert SourcePreparation(logs).purchase_offer(3) is None


@pytest.mark.parametrize('fault', [None, 'entry_ref', 'price_before', 'price_after', 'gold_after',
                                  'success', 'action', 'missing'])
def test_purchase_does_not_require_source_resource_receipts(fault):
    logs = purchase_rows()
    choice = dict(ref='entry', kind='RELIC.MEMBERSHIP_CARD', action='buy_relic',
                  enabled=True, index=2, argument='relic_index', price=157)
    frame = dict(autospire=dict(choices=[choice]))
    receipt = dict(entry_ref='entry', action='buy_relic', success=True,
                   price_before=157, price_after=78, gold_after=172)
    if fault == 'missing':
        receipt = None
    elif fault:
        receipt[fault] = 'wrong'
    executor = SimpleNamespace(frame=frame)

    def action(name, **args):
        assert name == 'buy_relic' and args == dict(relic_index=2)
        executor.frame = dict(replay_evidence=dict(merchant_purchase=receipt))

    session = SimpleNamespace(executor=executor,
                              alignment=SimpleNamespace(preparation=SourcePreparation(logs)),
                              action=action)
    actions = SourceActions(session)
    actions.choose = lambda candidates, label: candidates[0]
    actions.buy(logs[-1], 3)

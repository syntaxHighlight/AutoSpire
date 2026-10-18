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


def removal_rows():
    return [dict(t='shop', gold=124, removal_cost=100, removal_stocked=True,
                 relics=[dict(id='GHOST_SEED', slot=2, stocked=True, cost=182)]),
            dict(t='room', kind='merchant'),
            dict(t='decision', decision_id=7, decision_type='deck_select_remove', source='deck_select'),
            dict(t='pick', decision_id=7, decision_type='deck_select_remove', selector='human',
                 n_picked=1, cards=[dict(c=15, id='STRIKE_SILENT', option_index=1)]),
            dict(t='remove', decision_id=7, c=15, id='STRIKE_SILENT', option_index=1),
            dict(t='buy', kind='relic', id='GHOST_SEED', cost_current=100,
                 cost_resource='gold', gold_on_hand=24),
            dict(t='shop', gold=24, removal_cost=100, removal_stocked=False,
                 relics=[dict(id='GHOST_SEED', slot=2, stocked=True, cost=182)]),
            dict(t='room_exit'),
            dict(t='outcome', decision_id=7, decision_type='deck_select_remove',
                 outcome='select', selected_option_indices=[1], n_selected=1)]


@pytest.mark.parametrize('fault', [None, 'stock', 'gold', 'price', 'remove', 'barrier',
                                  'native', 'uncompleted', 'stale'])
def test_mislabeled_removal_receipt_requires_source_and_native_ownership(fault):
    from autospire.replay_next.alignment import SourceAlignment

    logs = [dict(e, act=1, floor=4) for e in removal_rows()]
    if fault == 'stock':
        logs[6]['relics'][0]['stocked'] = False
    elif fault == 'gold':
        logs[6]['gold'] = 25
    elif fault == 'price':
        logs[5]['cost_current'] = 182
    elif fault == 'remove':
        logs[4]['c'] = 16
    elif fault == 'barrier':
        logs[4] = dict(t='remap', act=1, floor=4, in_process=True)
    alignment = SourceAlignment(logs)
    alignment.complete(3)
    alignment.last_action = 3
    if fault == 'uncompleted':
        alignment.completed.clear()
    if fault == 'stale':
        alignment.last_action = 4
    receipt = dict(action='remove_card', success=fault != 'native', price_before=100,
                   gold_after=24)
    frame = dict(decision='shop', replay_evidence=dict(merchant_purchase=receipt),
                 autospire=dict(choices=[]))
    calls = []
    actions = SourceActions(SimpleNamespace(alignment=alignment, executor=SimpleNamespace(frame=frame)))
    actions.buy = lambda event, index: calls.append(index)
    actions.process(logs[5], 5)
    assert calls == ([] if fault is None else [5])

"""Merchant potion execution uses native effects without merchant UI nodes."""

import os
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not os.environ.get('AUTOSPIRE_ENGINE'), reason='local engine not configured')]


@pytest.fixture
def client():
    with EngineClient(Path(os.environ['AUTOSPIRE_ENGINE']), allow_debug=True) as engine:
        engine.request(dict(cmd='start_run', character='Ironclad', seed='autospire-probe-01', ascension=0))
        engine.request(dict(cmd='action', action='choose_option', args=dict(option_index=0)))
        engine.request(dict(cmd='set_player', gold=1000, potions=['FOUL_POTION', 'FOUL_POTION', 'FIRE_POTION']))
        yield engine


def test_merchant_potion_consumes_each_instance_grants_native_gold_and_keeps_shop_usable(client):
    state = client.request(dict(cmd='enter_room', type='shop'))
    inventory = state['autospire']['choices']
    for remaining in (2, 1):
        space = ActionSpace.from_response(state)
        uses = [c for c in space.commands if c[0] == 'use_potion']
        assert len(uses) == remaining, 'FOUL_POTION must be usable in the merchant room'
        gold = state['player']['gold']
        state = client.submit(uses[0], revision=space.revision)
        assert state['decision'] == 'shop'
        assert state['player']['gold'] == gold + 100
        assert len(state['autospire']['potions']) == remaining
        # Freeing a slot enables potion purchases; inventory and prices stay native.
        assert [{k: v for k, v in c.items() if k != 'enabled'} for c in state['autospire']['choices']] == [
            {k: v for k, v in c.items() if k != 'enabled'} for c in inventory]
        assert any(c[0] == 'buy_potion' for c in ActionSpace.from_response(state).commands)
    space = ActionSpace.from_response(state)
    assert not any(c[0] == 'use_potion' for c in space.commands)  # Combat-only potion remains.
    purchase = next(c for c in space.commands if c[0] == 'buy_card')
    price = next(c['price'] for c in inventory if c['ref'] == purchase[1])
    gold = state['player']['gold']
    state = client.submit(purchase, revision=space.revision)
    assert state['player']['gold'] == gold - price
    space = ActionSpace.from_response(state)
    leave = next(c for c in space.commands if c[0] == 'leave_room')
    assert client.submit(leave, revision=space.revision)['decision'] == 'map_select'


@pytest.mark.parametrize('room', ['rest', 'event'])
def test_merchant_potion_is_not_enabled_in_other_rooms(client, room):
    args = dict(cmd='enter_room', type=room)
    if room == 'event':
        args['event'] = 'FAKE_MERCHANT'
    state = client.request(args)
    assert not any(c[0] == 'use_potion' for c in ActionSpace.from_response(state).commands)
    assert len(state['autospire']['potions']) == 3
    assert state['player']['gold'] == 1000

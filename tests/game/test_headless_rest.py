"""Rest continuation follows native successful choices, including optional exits."""

import os
from pathlib import Path

import pytest

from autospire.game.engine import EngineClient
from autospire.game.wire import ProtocolError

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not os.environ.get('AUTOSPIRE_ENGINE'), reason='local engine not configured')]


def can_leave(state):
    return any(a['command']['action'] == 'leave_room' for a in state['autospire']['legal_actions'])


@pytest.mark.parametrize('leave_optional', [False, True])
def test_rest_exit_requires_success_and_preserves_optional_choices(leave_optional):
    with EngineClient(Path(os.environ['AUTOSPIRE_ENGINE']), allow_debug=True) as client:
        client.request(dict(cmd='start_run', character='Ironclad', seed='optional-rest'))
        client.request(dict(cmd='autospire_debug_obtain_relic', relic='MINIATURE_TENT'))
        client.request(dict(cmd='set_player', hp=20))
        state = client.request(dict(cmd='enter_room', type='rest'))
        assert not can_leave(state)
        with pytest.raises(ProtocolError, match='illegal decision command'):
            client.request(dict(cmd='action', action='leave_room', args={}))
        smith = next(o['index'] for o in state['options'] if o['option_id'] == 'SMITH')
        client.request(dict(cmd='action', action='choose_option', args=dict(option_index=smith)))
        state = client.request(dict(cmd='action', action='select_cards', args=dict(indices='')))
        assert state['decision'] == 'rest_site'
        assert not can_leave(state)  # Canceling an upgrade is not a completed rest.
        client.request(dict(cmd='action', action='choose_option', args=dict(option_index=smith)))
        state = client.request(dict(cmd='action', action='select_cards', args=dict(indices='0')))
        assert state['decision'] == 'rest_site'
        assert can_leave(state)
        heal = next(o['index'] for o in state['options'] if o['option_id'] == 'HEAL')
        if leave_optional:
            state = client.request(dict(cmd='action', action='leave_room', args={}))
        else:
            state = client.request(dict(cmd='action', action='choose_option', args=dict(option_index=heal)))
        assert state['decision'] == 'map_select'
        assert (state['player']['hp'] == 20) if leave_optional else (state['player']['hp'] > 20)
        state = client.request(dict(cmd='enter_room', type='rest'))
        assert not can_leave(state)  # Completion belongs to that room only.

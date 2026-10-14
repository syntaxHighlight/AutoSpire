"""Combat-pile choices pause native turn setup before draw modifiers resolve."""

import os
from pathlib import Path

import pytest

from autospire.game.engine import EngineClient

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not os.environ.get('AUTOSPIRE_ENGINE'), reason='local engine not configured')]


@pytest.mark.parametrize('extra_draw', [False, True])
def test_pile_selection_preserves_native_turn_start_pause(extra_draw):
    with EngineClient(Path(os.environ['AUTOSPIRE_ENGINE']), allow_debug=True) as client:
        client.request(dict(cmd='start_run', character='Regent', seed='pile-pause', replay_evidence=True))
        client.request(dict(cmd='set_player', hp=1000, max_hp=1000,
                            deck=['FOREGONE_CONCLUSION'] * 6 + ['GLOW'] * 6))
        state = client.request(dict(cmd='enter_room', type='combat', encounter='SHRINKER_BEETLE_WEAK'))
        for kind in (['GLOW', 'FOREGONE_CONCLUSION'] if extra_draw else ['FOREGONE_CONCLUSION']):
            card = next(c for c in state['autospire']['cards']
                        if c['zone'] == 'hand' and c['kind'] == 'CARD.' + kind)
            state = client.request(dict(cmd='action', action='play_card', args=dict(card_index=card['index'])))
        state = client.request(dict(cmd='action', action='end_turn', args={}))
        assert state['decision'] == 'card_select'
        before = len(state['replay_evidence']['drawn_cards'])
        state = client.request(dict(cmd='action', action='select_cards', args=dict(indices='0,1')))
        assert state['decision'] == 'combat_play' and state['round'] == 2
        # Native AfterSideTurnStart clears the one-turn draw power while the
        # preceding BeforeHandDraw selection is paused, just as in the UI.
        assert len(state['replay_evidence']['drawn_cards']) - before == 5
        assert sum(c['zone'] == 'hand' for c in state['autospire']['cards']) == 7

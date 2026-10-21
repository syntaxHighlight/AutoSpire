"""A real missing Entropy choice, with unchanged RNG and no live preview mutation."""

import json
import os
from pathlib import Path

import pytest

from replay.playback.execution import Executor


@pytest.mark.integration
def test_colorless_preview_matches_actual_draw_and_keeps_live_state() -> None:
    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine:
        pytest.skip('requires the patched native engine')
    fixture = json.loads((Path(__file__).parents[2] / 'fixtures/replay_colorless_potion.json').read_text())
    for extra, expected in [([], ['CARD.PURITY', 'CARD.RESTLESSNESS', 'CARD.MIND_BLAST']),
                            (['COLORLESS4_EPOCH', 'COLORLESS5_EPOCH'],
                             ['CARD.ULTIMATE_DEFEND', 'CARD.ENTROPY', 'CARD.AUTOMATION'])]:
        start = dict(fixture['start'], replay_locked_epochs=sorted(fixture['start']['replay_locked_epochs'] + extra))
        executor = Executor(Path(engine), start)
        try:
            for op in fixture['instructions']:
                executor.execute(op)
            before = executor.client.current
            counters = executor.frame['replay_evidence']['opening_rng']['rng_state']
            assert counters['combat_card_generation'] == 0
            preview = executor.client.request(dict(cmd='replay_colorless_options', potion_index=0))
            assert preview['supported'], preview
            assert executor.client.current is before
            assert executor.client.request(dict(cmd='replay_colorless_options', potion_index=0)) == preview
            assert preview['rng_counter'] == 0
            matching = [r['locked_epochs'] for r in preview['rows'] if 'ENTROPY' in r['generated_ids']]
            assert matching == [['COLORLESS4_EPOCH', 'COLORLESS5_EPOCH']]
            executor.execute(dict(op='action', action='use_potion', args=dict(potion_index=0)))
            assert [c['kind'] for c in executor.frame['autospire']['cards'] if c['zone'] == 'offer'] == expected
        finally:
            executor.close()

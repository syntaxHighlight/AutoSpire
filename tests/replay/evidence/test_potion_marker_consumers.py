"""Existing adapters consume real hook markers without relaxing their checks."""
import os
from collections import Counter
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.replay.evidence.creatures import CreatureTimeline
from autospire.replay.evidence.effect_potion import EffectPotionWindow, plan_legacy_effect_potion
from autospire.replay.evidence.potion_marker import marker_cursor_histories
from autospire.replay.evidence.potion_selection import (
    plan_legacy_potion_selection,
    validate_legacy_potion_prompt,
    validate_legacy_potion_selection,
)
from autospire.replay.evidence.potion_use import (
    plan_legacy_energy_potion,
    validate_legacy_energy_potion,
)
from autospire.replay.evidence.power_potion import (
    plan_legacy_power_potion,
    validate_legacy_power_potion,
)
from tests.replay.evidence.test_potion_use_evidence import begin, submit


@pytest.fixture(scope='module')
def engine():
    if not os.environ.get('AUTOSPIRE_ENGINE'):
        pytest.skip('requires isolated potion-use evidence engine')
    return Path(os.environ['AUTOSPIRE_ENGINE']).resolve()


@pytest.mark.integration
@pytest.mark.parametrize('kind', ['ENERGY_POTION', 'FLEX_POTION', 'ATTACK_POTION'])
def test_existing_adapter_accepts_actual_native_marker(engine, kind):
    # These controlled source-shaped events test consumer compatibility, not
    # extraction yield or the correctness of an archived recording.
    with EngineClient(engine, allow_debug=True) as client:
        before = begin(client, [kind])
        room = {'t': 'room', 'kind': 'combat', 's': 1,
                **{key: before['context'][key] for key in ('act', 'floor')}}
        location = {key: room[key] for key in ('act', 'floor')}
        potion = before['autospire']['potions'][0]
        after = submit(client, before, 'use_potion', potion['ref'])
        if kind == 'ENERGY_POTION':
            event = {'t': 'potion_used', 'id': kind, 's': 10, **location}
            proof = plan_legacy_energy_potion(event, recorder_version=6, state=before,
                room=room, expected_potions=Counter({kind: 1}))
            validate_legacy_energy_potion(proof, before, after, character='IRONCLAD')
        elif kind == 'FLEX_POTION':
            logs = [{'t': 'power', 'id': power, 's': 10 + i, 'src': 'player',
                     'tgt': 'IRONCLAD', 'n': 5, **location}
                    for i, power in enumerate(('STRENGTH_POWER', 'FLEX_POTION_POWER'))]
            logs.append({'t': 'potion_used', 'id': kind, 's': 12, **location})
            proof = plan_legacy_power_potion(logs, 0, recorder_version=6, character='IRONCLAD',
                state=before, room=room, expected_potions=Counter({kind: 1}))
            validate_legacy_power_potion(proof, before, after)
        else:
            prompt = after
            selected_ref = next(iter(ActionSpace.from_response(prompt).selection.candidates))
            card = next(c for c in prompt['autospire']['cards'] if c['ref'] == selected_ref)
            card_kind = card['kind'].split('.', 1)[1]
            logs = [
                {'t': 'pick', 's': 10, 'selector': 'human', 'n_picked': 1,
                 'cards': [{'c': 99, 'id': card_kind, 'up': card['upgrade']}], **location},
                {'t': 'generate', 's': 11, 'c': 99, 'id': card_kind, **location},
                {'t': 'potion_used', 's': 12, 'id': kind, **location},
            ]
            proof = plan_legacy_potion_selection(logs, 0, recorder_version=6, state=before,
                room=room, expected_potions=Counter({kind: 1}), known_card_ids=set())
            assert validate_legacy_potion_prompt(proof, before, prompt) == selected_ref
            after = submit(client, prompt, 'select_cards', selected_ref, 'finish')
            validate_legacy_potion_selection(proof, before, after, selected_ref=selected_ref)
        assert len(after['replay_evidence']['potion_uses']) == 1


@pytest.mark.integration
def test_effect_consumer_stops_before_real_belt_buckle_reaction(engine):
    with EngineClient(engine, allow_debug=True) as client:
        before = begin(client, ['WEAK_POTION'], relics=['BELT_BUCKLE'])
        old = before['replay_evidence']
        location = {key: before['context'][key] for key in ('act', 'floor')}
        ledger = CreatureTimeline(old['creature_combat_ref'], old['energy_player_ref'],
                                  location['act'], location['floor'])
        ledger.observe(old)
        opening = old['opening_enemies']
        ledger.bind_opening([{'cid': i + 1, 'id': e['kind'].split('.', 1)[1],
                             'hp': e['hp'], 'max_hp': e['max_hp']}
                            for i, e in enumerate(opening)], opening,
                            opening_cursor=old['creature_opening_cursor'])
        ledger.require_idle()
        start_cursor = ledger.cursor
        target = before['autospire']['enemies'][0]
        cid = next(cid for cid, ref in ledger.bindings.items() if ref == target['ref'])
        source = [
            {'t': 'power', 's': 10, 'src': 'player', 'tgt': target['kind'].split('.', 1)[1],
             'tgt_cid': cid, 'id': 'WEAK_POWER', 'n': 3, **location},
            {'t': 'potion_used', 's': 11, 'id': 'WEAK_POTION', **location},
        ]
        proof = plan_legacy_effect_potion(source, 0, recorder_version=6, state=before,
            room={'t': 'room', 'kind': 'combat', 's': 1, **location},
            expected_potions=Counter(WEAK_POTION=1), bindings=ledger.bindings)
        after = client.submit(proof.command, revision=proof.revision)
        histories = marker_cursor_histories(after['replay_evidence']['potion_uses'][-1])
        live_cursors = {key: len(old[history]) for key, history in histories.items()
                        if key not in {'hp_cursor', 'player_damage_cursor', 'energy_cursor'}}
        window = EffectPotionWindow(proof, before, after, ledger, live_cursors)
        marker = window.marker_cursors
        assert marker['creature_cursor'] == start_cursor + 1
        assert len(after['replay_evidence']['creature_events']) == start_cursor + 2
        assert after['replay_evidence']['creature_events'][-1]['power_kind'] == 'POWER.DEXTERITY_POWER'
        assert ledger.cursor == start_cursor
        ledger.observe(after['replay_evidence'])
        ledger.consume(source[0])
        cursors = {**window.cursors, 'creature_cursor': ledger.cursor}
        window.consume_source(source[0], 0, cursors)
        window.consume_source(source[1], 1, cursors)
        with pytest.raises(ValueError, match='unconsumed'):
            window.require_drained()
        reaction = {'t': 'power', 's': 12, 'src': 'effect', 'tgt': 'IRONCLAD',
                    'id': 'DEXTERITY_POWER', 'n': 2, **location}
        ledger.consume(reaction)
        window.consume_source(reaction, 2, {**cursors, 'creature_cursor': ledger.cursor})
        window.require_drained()

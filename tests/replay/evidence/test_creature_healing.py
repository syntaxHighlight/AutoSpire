"""Legacy omitted healing must have ordered native write evidence."""
from copy import deepcopy

import pytest

from autospire.replay.evidence.creatures import CreatureTimeline
from tests.replay.evidence.test_creatures import hit, row, source_hit


def healing(cursor=0, **changes):
    return row('heal', cursor, target_ref='enemy', target_kind='MONSTER.WRIGGLER',
               before=0, after=6, delta=6, max_hp=10, before_is_alive=False,
               after_is_alive=True, operation='heal_internal', requested='6',
               stage='after_current_hp_write') | changes


def timeline(rows, hp=0, version=2):
    ledger = CreatureTimeline('combat', 'player', 1, 8)
    ledger.observe({'creature_history_version': version, 'creature_combat_ref': 'combat',
                    'creature_events': rows})
    ledger.bind_opening([{'cid': 1, 'id': 'WRIGGLER', 'hp': hp, 'max_hp': 10}],
                        [{'ref': 'enemy', 'kind': 'MONSTER.WRIGGLER', 'hp': hp, 'max_hp': 10}],
                        opening_cursor=0)
    return ledger


def test_revive_preserves_instance_and_applies_once():
    ledger = timeline([healing(), hit('enemy', 1)])
    ledger.consume(source_hit(1))
    ledger.require_idle()
    ledger.require_idle()
    assert ledger.hp == {'enemy': 3}
    assert ledger.bindings == {1: 'enemy'}
    assert not ledger.spawns


@pytest.mark.parametrize('changes', [
    {'before': 1}, {'delta': 7}, {'after': 11}, {'before': False},
    {'target_ref': 'other'}, {'target_kind': 'MONSTER.OTHER'},
    {'target_is_player': True}, {'target_is_enemy': False},
    {'stage': 'after_listener'}, {'operation': 'assignment'},
    {'before_is_alive': True}, {'after_is_alive': False},
    {'event': 'hp_assignment'},
])
def test_unproved_healing_does_not_replace_hp(changes):
    ledger = timeline([healing(**changes)])
    with pytest.raises(ValueError):
        ledger.require_idle()
    assert ledger.hp == {'enemy': 0}
    assert ledger.cursor == 0


def test_heal_cannot_skip_unmatched_damage():
    ledger = timeline([hit('enemy', 0), healing(1)], hp=3)
    with pytest.raises(ValueError, match='unmatched'):
        ledger.require_idle()
    assert ledger.hp['enemy'] == 3
    ledger.consume(source_hit(1))
    ledger.require_idle()
    assert ledger.hp['enemy'] == 6


def test_v1_cannot_claim_healing_capability():
    ledger = timeline([healing()], version=1)
    with pytest.raises(ValueError, match='healing'):
        ledger.require_idle()


def test_history_version_cannot_change_midcombat():
    ledger = timeline([])
    with pytest.raises(ValueError, match='domain'):
        ledger.observe({'creature_history_version': 1, 'creature_combat_ref': 'combat',
                        'creature_events': []})


def test_heal_history_cannot_be_rewritten():
    ledger = timeline([healing()])
    ledger.require_idle()
    changed = deepcopy(ledger.rows)
    changed[0]['after'] = 7
    with pytest.raises(ValueError, match='history changed'):
        ledger.observe({'creature_history_version': 2, 'creature_combat_ref': 'combat',
                        'creature_events': changed})

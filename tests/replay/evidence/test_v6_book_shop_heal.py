"""Real Book/shop window proves the requested amount before accepting a clamp."""
import gzip
import json
from copy import deepcopy
from pathlib import Path

import pytest

import autospire.replay.evidence.v6_hp as module


@pytest.fixture
def native():
    p = Path(__file__).parents[2] / 'fixtures/replay/book-shop-heal/54316-native.json.gz'
    return json.loads(gzip.decompress(p.read_bytes()))


def plan(native):
    logs = module.normalize_legacy_hp(native['source_rows'])
    index = next(i for i, e in enumerate(logs) if e['s'] == 1357)
    return module.plan_book_shop_heal(logs, index, recorder_version=6,
        state=native['before'], room=logs[1], expected_hp=54)


def test_actual_request20_has_one_clamped16_write_after_normal_legal_buy(native):
    original = deepcopy(native)
    window = plan(native)
    assert window.hp_event['hp'] == 74 and window.hp_event['d'] == 20
    assert window.buy_event['s'] == 1358
    window.begin(window.command, 1358, native['before'])
    audit = window.complete(native['after'])
    assert audit['native_hp'] == 70 and audit['native_delta'] == 16
    assert audit['source_hp'] == 74 and audit['source_delta'] == 20
    assert audit['native_hp_cursor'] == 8 and audit['source_card_id'] == 262
    assert audit['permanent_card_ref'] not in {c['ref'] for c in native['before']['autospire']['cards'] if c['zone'] == 'deck'}
    assert native == original
    with pytest.raises(ValueError, match='already'):
        window.begin(window.command, 1358, native['before'])
    with pytest.raises(ValueError, match='already'):
        window.complete(native['after'])


@pytest.mark.parametrize('fault', ['amount', 'proposal', 'source_card', 'source_gap', 'source_buy',
                                 'book_counter', 'book_stats', 'baseline'])
def test_inconsistent_source_request_cannot_create_owned_window(native, fault):
    hp = next(e for e in native['source_rows'] if e['s'] == 1357)
    acquire = next(e for e in native['source_rows'] if e['s'] == 1356)
    book = next(r for r in native['before']['autospire']['relics'] if r['kind'] == 'RELIC.BOOK_OF_FIVE_RINGS')
    if fault == 'amount':
        hp['d'] = 21
    elif fault == 'proposal':
        hp['hp'] = 75
    elif fault == 'source_card':
        acquire['id'] = 'FOOTWORK'
    elif fault == 'source_gap':
        acquire['s'] = 1354
    elif fault == 'source_buy':
        next(e for e in native['source_rows'] if e['s'] == 1358)['slot'] = 3
    elif fault == 'book_counter':
        book['counter'] = 3
    elif fault == 'book_stats':
        book['stats']['heal'] = '21'
    elif fault == 'baseline':
        native['before']['player']['hp'] = 53
    with pytest.raises(ValueError):
        plan(native)


@pytest.mark.parametrize('fault', ['extra_write', 'prefix', 'max_hp', 'foreign_player', 'write_delta',
                                 'write_floor', 'hp_final', 'card_ref', 'foreign_card_ref', 'card_kind', 'extra_card',
                                 'retained_card', 'book_ref', 'book_counter', 'book_stats', 'phase', 'gold'])
def test_actual_window_must_explain_every_write_and_own_the_card_and_relic(native, fault):
    window = plan(native)
    window.begin(window.command, 1358, native['before'])
    state = native['after']
    ev = state['replay_evidence']
    book = next(r for r in state['autospire']['relics'] if r['kind'] == 'RELIC.BOOK_OF_FIVE_RINGS')
    old_refs = {c['ref'] for c in native['before']['autospire']['cards'] if c['zone'] == 'deck'}
    added = next(c for c in state['autospire']['cards'] if c['zone'] == 'deck' and c['ref'] not in old_refs)
    if fault == 'extra_write':
        ev['player_hp_changes'].append(dict(ev['player_hp_changes'][-1], cursor=9))
    elif fault == 'prefix':
        ev['player_hp_changes'][0]['before'] += 1
    elif fault == 'max_hp':
        state['player']['max_hp'] = 74
    elif fault == 'foreign_player':
        ev['player_hp_changes'][-1]['player_ref'] = 'foreign'
    elif fault == 'write_delta':
        ev['player_hp_changes'][-1]['delta'] = 20
    elif fault == 'write_floor':
        ev['player_hp_changes'][-1]['floor'] = 23
    elif fault == 'hp_final':
        state['player']['hp'] = 69
    elif fault == 'card_ref':
        added['ref'] = next(iter(old_refs))
    elif fault == 'foreign_card_ref':
        added['ref'] = 'same-name-unowned-ref'
    elif fault == 'card_kind':
        added['kind'] = 'CARD.FOOTWORK'
    elif fault == 'extra_card':
        state['autospire']['cards'].append(dict(added, ref='second'))
    elif fault == 'retained_card':
        next(c for c in state['autospire']['cards'] if c['ref'] in old_refs)['upgrade'] += 1
    elif fault == 'book_ref':
        book['ref'] = 'foreign'
    elif fault == 'book_counter':
        book['counter'] = 1
    elif fault == 'book_stats':
        book['stats']['heal'] = '21'
    elif fault == 'phase':
        state['decision'] = 'map_select'
    elif fault == 'gold':
        state['player']['gold'] += 1
    with pytest.raises(ValueError):
        window.complete(state)
    with pytest.raises(ValueError, match='already'):
        window.complete(state)


def test_unfinished_or_unowned_purchase_cannot_complete(native):
    window = plan(native)
    with pytest.raises(ValueError, match='actual input'):
        window.complete(native['after'])
    with pytest.raises(ValueError):
        window.begin(('leave_room',), 1358, native['before'])
    with pytest.raises(ValueError):
        window.begin(window.command, 1359, native['before'])
    with pytest.raises(ValueError, match='pending source'):
        window.require_source(dict(window.buy_event, s=1359))
    before = deepcopy(native['before'])
    before['player']['max_hp'] += 1
    with pytest.raises(ValueError, match='actual input differs'):
        window.begin(window.command, 1358, before)


def test_other_heals_and_versions_keep_the_exact_path(native):
    logs = module.normalize_legacy_hp(native['source_rows'])
    assert module.plan_book_shop_heal(logs, 3, recorder_version=7, state=native['before'],
                                     room=logs[1], expected_hp=54) is None
    logs[3]['src'] = None
    assert module.plan_book_shop_heal(logs, 3, recorder_version=6, state=native['before'],
                                     room=logs[1], expected_hp=54) is None

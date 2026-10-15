"""Build portable native paths through the source-to-IR public interface."""

import gzip
import hashlib
import json
import os
from pathlib import Path

import pytest

from autospire.replay_next.compiler import compile_replay


def source_and_engine(run_hash='6f7d841fbdf0bb23'):
    manifest = Path('data/replay-regression-40.json')
    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine or not manifest.exists():
        pytest.skip('requires pinned replay cohort and native engine')
    source = next(s for s in json.loads(manifest.read_text())['runs']
                  if s['run_hash'] == run_hash)
    return source, Path(engine)


def changed_source(tmp_path, source, logs):
    raw = b'\n'.join(json.dumps(row).encode() for row in logs) + b'\n'
    path = tmp_path / 'source.jsonl.gz'
    path.write_bytes(gzip.compress(raw))
    return dict(source, path=str(path), sha256=hashlib.sha256(raw).hexdigest())


@pytest.mark.integration
def test_selection_uses_recorded_order_before_ambiguous_same_named_cards():
    source, engine = source_and_engine('6c56122fd052325e')
    result = compile_replay(source, engine, search_limit=64, reload_limit=40,
                            backtrack_limit=256, time_budget=180)
    selected = next(i for i in result['program']['instructions']
                    if i['metadata']['at']['index'] == 3817 and i['op'] == 'action')
    assert selected['action'] == 'select_cards'
    assert selected['args'] == {'indices': '6'}
    assert result['completed_combats'] >= 23, result.get('error')
    assert result['search_backtracks'] == 0


@pytest.mark.integration
def test_source_state_disagreement_does_not_block_executable_commands(tmp_path):
    source, engine = source_and_engine()
    logs = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    logs[127]['hp'] += 1  # Known source healing snapshot, not an action parameter.
    result = compile_replay(changed_source(tmp_path, source, logs), engine,
                            search_limit=64, time_budget=120)
    assert result['program']['format'] == 'autospire-replay-ir-v5', result.get('error')
    assert all(i['op'] in {'action', 'capture', 'restore'} for i in result['program']['instructions'])
    assert result['native_result'] == 'victory', result.get('error')


@pytest.mark.integration
def test_unconsumed_opening_objects_do_not_gate_a_path(tmp_path):
    source, engine = source_and_engine()
    logs = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    opening = next(e for e in logs if e['t'] == 'combat_start')
    opening['enemies'][0]['hp'] += 99
    order = next(e for e in logs if e['t'] == 'draw_order')
    order['order_c'].append(999999)  # Unconsumed declaration has no native counterpart.
    logs = logs[:40] + [logs[-1]]
    result = compile_replay(changed_source(tmp_path, source, logs), engine,
                            search_limit=64, time_budget=120)
    assert result.get('actions', 0) >= 5, result.get('error')
    assert result['native_result'] is None


@pytest.mark.integration
def test_unselected_event_option_is_not_a_state_check(tmp_path):
    source, engine = source_and_engine()
    logs = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    offer = next(e for e in logs if e['t'] == 'decision' and e.get('decision_type') == 'event')
    offer['options'][0]['selectable'] = not offer['options'][0]['selectable']
    logs = logs[:14] + [logs[-1]]
    result = compile_replay(changed_source(tmp_path, source, logs), engine, time_budget=30)
    assert result.get('actions') == 2, result.get('error')


@pytest.mark.integration
def test_purchase_uses_native_price_not_source_resource_snapshot(tmp_path):
    source, engine = source_and_engine()
    logs = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    purchase = next(i for i, event in enumerate(logs) if event['t'] == 'buy')
    logs[purchase]['cost_current'] = 9999
    logs[purchase]['gold_on_hand'] = 9999
    logs = logs[:purchase + 1] + [logs[-1]]
    result = compile_replay(changed_source(tmp_path, source, logs), engine,
                            search_limit=64, time_budget=90)
    assert result['error'] == 'source_eof', result.get('error')
    last = result['program']['instructions'][-1]
    assert last['action'] == 'buy_card'
    assert last['args'] == {'card_index': 4}


@pytest.mark.integration
def test_incomplete_nested_operation_is_excluded_from_published_prefix(tmp_path):
    source, engine = source_and_engine()
    logs = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    logs = logs[:264] + [logs[-1]]  # Event action at 263 opens selection at 265.
    result = compile_replay(changed_source(tmp_path, source, logs), engine,
                            search_limit=64, time_budget=90)
    actions = [i for i in result['program']['instructions'] if i['op'] == 'action']
    assert actions[-1]['metadata']['at']['index'] < 263
    assert result['records'][-1]['completed'] is True


@pytest.mark.integration
def test_same_named_card_correspondence_is_not_a_historical_identity_requirement(tmp_path):
    source, engine = source_and_engine()
    logs = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    order = next(e for e in logs if e['t'] == 'draw_order')['order_c']
    a, b = order.index(13), order.index(16)
    order[a], order[b] = order[b], order[a]  # A different correspondence may still form a usable path.
    logs = logs[:123] + [logs[-1]]
    result = compile_replay(changed_source(tmp_path, source, logs), engine,
                            search_limit=64, time_budget=90)
    assert result['error'] == 'source_eof', result.get('error')
    assert result['program']['instructions'][-1]['metadata']['at']['index'] == 121

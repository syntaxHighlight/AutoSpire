"""Source initialization is selected before IR construction and frozen for playback."""
import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from autospire.replay_next.compiler import compile_replay
from autospire.replay_next.preparation import SourcePreparation
from autospire.replay_next.verification import verify_program

ROOT = Path(__file__).parents[2]


@pytest.mark.integration
@pytest.mark.parametrize('run_hash', ['114f6253c1d592cf', '9e3473e709042739'])
def test_source_evidence_selects_concrete_start_and_independent_replay(tmp_path, run_hash):
    engine = os.environ.get('AUTOSPIRE_ENGINE')
    path = ROOT / f'.local/data/replays-v7/raw/{run_hash}.jsonl.gz'
    if not engine or not path.exists():
        pytest.skip('requires pinned v7 source and real engine')
    data = gzip.decompress(path.read_bytes())
    source = dict(run_hash=run_hash, path=str(path),
                  sha256=hashlib.sha256(data).hexdigest(), build_id='v0.111.0')
    result = compile_replay(source, Path(engine), initialization='infer', time_budget=180)
    start = result['program']['start']
    assert start['replay_locked_epochs']
    if run_hash == '114f6253c1d592cf':
        assert 'DEFECT6_EPOCH' in start['replay_locked_epochs']
        assert 'DEFECT3_EPOCH' not in start['replay_locked_epochs']
    else:
        assert result['reload_attempts'] >= 2
    assert result['completed_combats'] > 0
    assert result['program']['metadata']['initialization']['origin'] == 'inferred'
    assert verify_program(result['program'], Path(engine))['digest'] == result['digest']


@pytest.mark.parametrize('reload_kind', ['remap', 'header'])
@pytest.mark.parametrize('barrier', [None, 'different_room', 'nested_combat', 'gap', 'room_exit'])
def test_initialization_crosses_only_owned_neow_reloads(reload_kind, barrier):
    from autospire.replay_next.initialization import _source_evidence

    neow = dict(t='room', act=1, floor=1, kind='event', room_type='event',
                depth=1, point_type='ancient', coord='3,0', id='NEOW')
    combat = dict(t='room', act=1, floor=2, kind='combat', room_type='monster',
                  depth=1, point_type='monster', coord='0,1', id='TOADPOLES_WEAK')
    reload = dict(t=reload_kind, act=1, floor=1, in_process=True)
    logs = [dict(t='header'), neow]
    if barrier == 'nested_combat':
        logs += [dict(combat, depth=2, floor=1), dict(t='combat_start')]
    elif barrier in {'gap', 'room_exit'}:
        logs += [dict(t=barrier, act=1, floor=1, depth=1)]
    resumed = dict(neow, id='OTHER') if barrier == 'different_room' else neow
    # Repeated reloads must retain the original visit's save ownership.
    for _ in range(2):
        logs += [reload, dict(t='resume'), resumed]
    logs += [combat]
    rooms, _, _ = _source_evidence(logs)
    assert rooms == ([combat] if barrier is None else [])


@pytest.mark.integration
def test_inference_is_bounded_preserves_ambiguity_and_uses_actual_ascension():
    from autospire.replay_next.initialization import infer_initialization

    engine = os.environ.get('AUTOSPIRE_ENGINE')
    path = ROOT / '.local/data/replays-v7/raw/dfc9a457c51fcfeb.jsonl.gz'
    if not engine or not path.exists():
        pytest.skip('requires pinned v7 source and real engine')
    logs = [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
    header = logs[0]
    start = dict(character=header['character'].title(), seed=header['seed'], ascension=header['ascension'],
                 first_act=next(e['name'] for e in logs if e['t'] == 'act'))
    locked, evidence = infer_initialization(logs, start, Path(engine), timeout=30)
    assert locked is not None and 'IRONCLAD6_EPOCH' in locked
    assert 'IRONCLAD3_EPOCH' not in locked
    assert evidence['equivalence_classes'] in {34, 64}
    assert evidence['probe_count'] <= 64 + 768
    assert evidence['matched_prefix'] > evidence['default_prefix']
    assert locked in evidence['candidates']
    assert evidence['ascension'] == header['ascension']
    # No metadata means no inferred first-run/history assumptions.
    unsupported = [dict(logs[0], game_mode='custom'), *logs[1:]]
    assert infer_initialization(unsupported, start, Path(engine), timeout=30)[0] is None


@pytest.mark.integration
@pytest.mark.parametrize('locked', [['DEFECT3_EPOCH'], ['IRONCLAD3_EPOCH'] * 2, ['NEOW_EPOCH'], 'all'])
def test_explicit_start_rejects_invalid_context_before_mutation(locked, tmp_path):
    from tests.replay.recovery.test_checkpoint import Native

    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine:
        pytest.skip('requires real engine')
    native = Native(Path(engine), tmp_path / 'native.log')
    start = dict(cmd='start_run', character='Ironclad', seed='locked-context', replay_evidence=True)
    try:
        native.call(dict(start, replay_locked_epochs=locked), error=True)
        assert native.call(start)['type'] != 'error'
    finally:
        native.close()


@pytest.mark.integration
@pytest.mark.parametrize("reload_record", [{"t": "header", "reloads": 1}, {"t": "remap", "in_process": True}])
def test_reload_ends_initialization_queue_evidence(reload_record):
    from autospire.replay_next.initialization import infer_initialization

    engine = os.environ.get('AUTOSPIRE_ENGINE')
    path = ROOT / '.local/data/replays-v7/raw/114f6253c1d592cf.jsonl.gz'
    if not engine or not path.exists():
        pytest.skip('requires pinned v7 source and real engine')
    logs = [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
    first = next(i for i, e in enumerate(logs) if e['t'] == 'room' and e.get('room_type') == 'monster')
    interrupted = logs[:first + 1] + [reload_record, dict(logs[first], floor=999, id='UNRELATED')]
    start = dict(character='Defect', seed=logs[0]['seed'], ascension=0, first_act='OVERGROWTH')
    _, evidence = infer_initialization(interrupted, start, Path(engine), timeout=30)
    assert evidence['observed_combats'] == 1


def test_content_candidates_preserve_unrelated_initialization_inputs():
    from autospire.replay_next.initialization import content_candidates

    locked = ('EVENT3_EPOCH', 'IRONCLAD3_EPOCH', 'IRONCLAD5_EPOCH')
    members = [['EVENT3_EPOCH', 'IRONCLAD3_EPOCH'], ['EVENT3_EPOCH', 'IRONCLAD6_EPOCH'],
               ['IRONCLAD6_EPOCH']]
    assert content_candidates(locked, 'relic', 'Ironclad', members) == [
        ('IRONCLAD5_EPOCH', 'IRONCLAD6_EPOCH'),
        ('EVENT3_EPOCH', 'IRONCLAD5_EPOCH', 'IRONCLAD6_EPOCH')]
    cards = content_candidates(locked, 'card', 'Ironclad', members)
    assert len(cards) == 7 and len(set(cards)) == 7
    assert all('EVENT3_EPOCH' in c and 'IRONCLAD3_EPOCH' in c for c in cards)
    assert content_candidates(locked, 'unknown', 'Ironclad', members) == []


def test_default_encounters_keep_content_alternatives_available(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.replay_next import initialization

    commands: list[dict[str, Any]] = []

    class Probe:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def request(self, command: dict[str, Any]) -> dict[str, Any]:
            commands.append(command)
            return dict(type='replay_initialization_candidates', version=2,
                        projection=command['projection'], rows=[
                dict(locked_epochs=ids, before_rooms=1, after_rooms=2, relics=['GREMLIN_HORN'], acts=[dict(
                    normal_encounters=['ENCOUNTER.TEST'], elite_encounters=[], ancient='EVENT.NEOW')])
                for ids in command['candidates']])

        def close(self) -> None:
            pass

    monkeypatch.setattr(initialization, 'EngineClient', Probe)
    logs = [dict(t='header', game_mode='standard', player_count=1, modifiers=[]),
            dict(t='room', act=1, floor=1, depth=1, kind='event', room_type='event',
                 point_type='ancient', coord='0,0', id='NEOW'),
            dict(t='room', act=1, floor=2, depth=1, kind='combat', room_type='monster',
                 point_type='monster', coord='0,1', id='TEST')]
    start = dict(character='Ironclad', seed='default-content', ascension=0, first_act='OVERGROWTH')
    locked, evidence = initialization.infer_initialization(logs, start, Path('unused'), timeout=1)
    assert locked == [], 'default encounter matching must not disable content retries'
    assert evidence['candidates'] and [] in evidence['candidates']
    assert evidence['matched_prefix'] == evidence['default_prefix'] == 1
    assert evidence['selected'] == []
    requested = [tuple(ids) for command in commands for ids in command['candidates']]
    assert len(requested) == len(set(requested)), 'repeated representatives need no second native probe'


def test_content_evidence_uses_owned_normal_receipts_before_recovery():
    from autospire.replay_next.initialization import _content_evidence
    from autospire.replay_next.preparation import SourcePreparation

    logs = [dict(t='header'),
            dict(t='room', act=1, floor=2, depth=1, kind='merchant', room_type='shop'),
            dict(t='shop', act=1, floor=2),
            dict(t='buy', act=1, floor=2, kind='card', id='PURCHASE'),
            dict(t='room', act=1, floor=3, depth=1, kind='event', room_type='event'),
            dict(t='resolve', act=1, floor=3, reward_kind='PotionReward', id='SPECIAL'),
            dict(t='room', act=1, floor=4, depth=1, kind='combat', room_type='monster'),
            dict(t='decision', act=1, floor=4, decision_id=2, source='reward',
                 decision_type='card_reward', options=[dict(instance_id=7, option_id='REWARD', selectable=True)]),
            dict(t='acquire', act=1, floor=4, c=7, id='REWARD', source='reward'),
            dict(t='resolve', act=1, floor=4, reward_kind='PotionReward', id='POTION'),
            dict(t='gap'),
            dict(t='resolve', act=1, floor=4, reward_kind='PotionReward', id='AFTER_GAP')]
    assert _content_evidence(logs, SourcePreparation(logs)) == [
        dict(index=3, domain='card', id='PURCHASE'),
        dict(index=8, domain='card', id='REWARD'),
        dict(index=9, domain='potion', id='POTION')]


def test_native_pool_support_orders_retries_without_losing_prefix_fallback():
    from itertools import product

    from autospire.replay_next.initialization import _support_hints, rank_content_candidates

    nodes = ['DEFECT2_EPOCH', 'DEFECT5_EPOCH', 'DEFECT7_EPOCH']
    rows = [dict(locked_epochs=[n for n, bit in zip(nodes, bits) if bit],
                 ids=['BASE'] + ([] if bits[0] else ['CONSUMING_SHADOW']))
            for bits in product((0, 1), repeat=3)]
    support = _support_hints({'card': rows}, [
        dict(index=10, domain='card', id='CONSUMING_SHADOW'),
        dict(index=20, domain='card', id='SPECIAL_CARD_OUTSIDE_NORMAL_POOL')])
    candidates = [('DEFECT2_EPOCH',), ('DEFECT5_EPOCH',), ('DEFECT2_EPOCH', 'POTION1_EPOCH')]
    assert rank_content_candidates(candidates, support) == [candidates[1], candidates[0], candidates[2]]
    assert set(rank_content_candidates(candidates, support)) == set(candidates)


def test_treasure_order_hint_preserves_independent_content_and_unknown_candidates():
    from autospire.replay_next.initialization import rank_treasure_candidates

    a = ('RELIC1_EPOCH',)
    b = ('RELIC2_EPOCH',)
    unknown = ('RELIC3_EPOCH',)
    positions = [dict(locked_epochs=a, position=10), dict(locked_epochs=b, position=0)]
    with_card = tuple(sorted([*b, 'IRONCLAD2_EPOCH']))
    candidates = [a, unknown, with_card, b]
    assert rank_treasure_candidates(candidates, positions, 'Ironclad') == [with_card, b, a, unknown]
    assert rank_treasure_candidates(candidates, [], 'Ironclad') == candidates


@pytest.mark.parametrize('earlier', ['event', 'merchant', 'elite', 'relic_reward', 'treasure'])
def test_treasure_order_hint_does_not_cross_other_pool_consumers(earlier):
    from autospire.replay_next.initialization import _source_evidence

    room_kind = 'monster' if earlier == 'relic_reward' else earlier
    room = dict(t='room', act=1, floor=1, depth=1, room_type=room_kind, kind=room_kind)
    logs = [dict(t='header'), room]
    if earlier == 'relic_reward':
        logs.append(dict(t='decision', decision_id=1, decision_type='relic_reward'))
    logs += [dict(t='room', act=1, floor=2, depth=1, room_type='treasure', kind='treasure'),
             dict(t='decision', act=1, floor=2, decision_id=2, decision_type='treasure', options=[
                 dict(option_index=0, option_kind='relic', option_id='GREMLIN_HORN')]),
             dict(t='outcome', act=1, floor=2, decision_id=2, decision_type='treasure',
                  outcome='select', selected_option_indices=[0])]
    hints = []
    _source_evidence(logs, opening_treasures=hints)
    assert hints == []


@pytest.mark.parametrize('fault', [None, 'upgrade_effect', 'reload', 'ownership', 'extra_input', 'missing_grant'])
def test_opening_grants_require_one_owned_uninterrupted_neow_choice(fault):
    from autospire.replay_next.initialization import _opening_evidence

    logs = [dict(t='header'),
            dict(t='decision', act=1, floor=1, decision_id=1, decision_type='event',
                 event_id='NEOW', options=[dict(option_index=2,
                     option_id='NEOW.pages.INITIAL.options.LARGE_CAPSULE', selectable=True)]),
            dict(t='room', act=1, floor=1, depth=1, kind='event', id='NEOW'),
            dict(t='outcome', act=1, floor=1, decision_id=1, decision_type='event',
                 outcome='chosen', option_index=2, option_id='NEOW.pages.INITIAL.options.LARGE_CAPSULE'),
            *[dict(t='relic', act=1, floor=1, decision_id=1, id=r)
              for r in ['LARGE_CAPSULE', 'PRAYER_WHEEL', 'ART_OF_WAR']],
            dict(t='event_proceed', act=1, floor=1)]
    if fault == 'upgrade_effect':
        logs.insert(7, dict(t='upgrade', act=1, floor=1, decision_id=1, id='DEFEND_SILENT'))
    elif fault == 'reload':
        logs.insert(4, dict(t='header'))
    elif fault == 'ownership':
        logs[5]['decision_id'] = 2
    elif fault == 'extra_input':
        logs.insert(5, dict(t='pick', act=1, floor=1, cards=[]))
    elif fault == 'missing_grant':
        logs.pop(5)
    evidence = _opening_evidence(logs, SourcePreparation(logs))
    assert (evidence is not None) == (fault in {None, 'upgrade_effect'})
    if evidence:
        assert evidence['relics'] == ['LARGE_CAPSULE', 'PRAYER_WHEEL', 'ART_OF_WAR']


@pytest.mark.integration
@pytest.mark.parametrize('run_hash,remaining', [('8b0cdd3ef1dfaf87', 4), ('1132b4d6997121f5', 4)])
def test_actual_opening_grants_screen_initialization_before_combat(run_hash, remaining):
    from autospire.replay_next.initialization import infer_initialization

    engine = os.environ.get('AUTOSPIRE_ENGINE')
    source = ROOT / f'.local/data/replays-v7/raw/{run_hash}.jsonl.gz'
    if not engine or not source.exists():
        pytest.skip('requires pinned v7 source and native engine')
    logs = [json.loads(line) for line in gzip.decompress(source.read_bytes()).splitlines()]
    start = dict(character=logs[0]['character'].title(), seed=logs[0]['seed'],
                 ascension=logs[0]['ascension'], first_act=next(e['name'] for e in logs if e['t'] == 'act'))
    locked, evidence = infer_initialization(logs, start, Path(engine), timeout=30)
    assert evidence['opening_probe_count'] > remaining
    assert len(evidence['candidates']) == remaining
    assert evidence['candidates'] == evidence['opening_matches']
    assert locked in evidence['opening_matches']
    assert evidence['ambiguous'] is True
    assert 'opening_probe_fallback' not in evidence


@pytest.mark.parametrize('probe_result', ['match', 'no_match', 'pending'])
def test_opening_screening_retains_alternatives_when_probe_cannot_certify(
    monkeypatch: pytest.MonkeyPatch, probe_result: str,
) -> None:
    from autospire.game.engine import EngineError
    from autospire.replay_next import initialization

    monkeypatch.setattr(initialization, '_groups', lambda *_: {(0,): [[], ['RELIC1_EPOCH']]})
    monkeypatch.setattr(initialization, '_opening_evidence', lambda *_: dict(
        index=7, choice='LARGE_CAPSULE', relics=['LARGE_CAPSULE', 'A', 'B']))

    class Probe:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.closed = False

        def request(self, command: dict[str, Any]) -> dict[str, Any]:
            if 'opening_choice' in command and probe_result == 'pending':
                raise EngineError('pending selection')
            return dict(type='replay_initialization_candidates', version=2,
                        projection=command['projection'], rows=[dict(
                locked_epochs=ids, before_rooms=1, after_rooms=2, relics=[], acts=[dict(ancient='EVENT.NEOW',
                    normal_encounters=['ENCOUNTER.TEST'], elite_encounters=[])],
                opening_relics=['LARGE_CAPSULE', 'A', 'B'] if probe_result == 'match'
                    and 'RELIC1_EPOCH' in ids else []) for ids in command['candidates']])

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(initialization, 'EngineClient', Probe)
    logs = [dict(t='header', game_mode='standard', player_count=1, modifiers=[]),
            dict(t='room', act=1, floor=1, depth=1, kind='event', room_type='event',
                 point_type='ancient', id='NEOW'),
            dict(t='room', act=1, floor=2, depth=1, room_type='monster', id='TEST')]
    selected, evidence = initialization.infer_initialization(logs, dict(character='Defect',
        seed='test', ascension=0, first_act='OVERGROWTH'), Path('unused'), timeout=1)
    if probe_result == 'match':
        assert selected == ['RELIC1_EPOCH']
        assert len(evidence['candidates']) == 4  # DARV/OROBAS remain ambiguous.
    else:
        assert selected == [] and len(evidence['candidates']) == 8
        assert 'opening_probe_fallback' in evidence

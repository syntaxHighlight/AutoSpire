"""Source admission and complete replay inputs stay independent of the model runtime."""

import hashlib
import json
from pathlib import Path

import pytest

from game.actions import ActionSpace
from training.data.replay import prepare_trace_inputs


def bind_package(path, row, records):
    from replay.playback.verification import digest
    from replay.runtime import verification_key

    name = row['run_hash']
    program = dict(format='autospire-replay-ir-v5',
        start=dict(cmd='start_run', character='Ironclad', seed=name, ascension=0,
                   first_act='Overgrowth', unlock_profile='all', replay_checkpoints=True,
                   replay_evidence=True, replay_reconstruction=True, replay_reward_checkpoints=False),
        metadata=dict(source=dict(id=name, player=name, seed=name, character='IRONCLAD', ascension=0,
            sha256=hashlib.sha256((path / row['source']).read_bytes()).hexdigest())),
        instructions=[dict(op='action', action=r['command']['action'], args=r['command']['args'],
                           metadata=r.get('metadata', {})) if r['kind']=='action' else
                      dict(op=r['kind'], name=r['name'], **({'mode':'room'} if r['kind']=='capture' else {}))
                      for r in records])
    package = dict(format='autospire-executed-ir-v3', program=program, ir_sha256=digest(program),
                   verification=dict(key=verification_key(program, {}), identity={},
                       guarantees=dict(structure=True, native_actions=True, independent_replay=False)))
    (path / row['package']).write_text(json.dumps(package))


def dataset(path):
    path.mkdir()
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/card-selection.json').read_text())
    command = ActionSpace.from_response(raw['before']).command(tuple(raw['action']),
                revision=raw['before']['autospire']['revision'])
    # Deliberately synthetic state-preserving transition; only loader/trainer behavior is tested.
    records = [dict(kind='action', order=i, executed=True, completed=True, continuity=0,
                    command={**command, 'cmd': 'replay_action'}, metadata={},
                    observation=raw['before'], after=raw['before']) for i in range(2)]
    rows = []
    for name in ('a', 'b'):
        target = path / f'{name}.json'
        target.write_text(json.dumps(records))
        row = dict(run_hash=name, player_group=hashlib.sha256(name.encode()).hexdigest(),
                   seed_hash=hashlib.sha256(name.encode()).hexdigest(), ascension=0,
                   records=target.name, sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                   source=f'{name}.source.jsonl', package=f'{name}.package.json')
        header = dict(t='header', replay_version=7, build_id='v0.111.0', player_count=1,
                      character='IRONCLAD', seed=name, ascension=0, floor=0, modifiers=[],
                      game_mode='standard', mods=[])
        (path / row['source']).write_text('\n'.join(json.dumps(e) for e in (
            header, dict(t='act', name='Overgrowth'), dict(t='end', capture_status='complete'))))
        bind_package(path, row, records)
        rows.append(row)
    (path / 'trace-manifest.json').write_text(json.dumps(dict(format='autospire-traces-v1', runs=rows)))
    return rows






def test_training_entry_rejects_a_gap_in_native_history(tmp_path: Path) -> None:

    source = tmp_path / 'data'
    rows = dataset(source)
    path = source / rows[0]['records']
    records = json.loads(path.read_text())
    records[1]['observation']['player']['gold'] = 999
    path.write_text(json.dumps(records))
    rows[0]['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    (source / 'trace-manifest.json').write_text(json.dumps(dict(format='autospire-traces-v1', runs=rows)))
    with pytest.raises(ValueError, match='non-continuous'):
        prepare_trace_inputs(source)


def test_automatic_controls_preserve_history_without_becoming_labels(tmp_path: Path) -> None:
    from training.data.replay import prepare_trace_inputs

    source = tmp_path / 'data'
    rows = dataset(source)
    for row in rows:
        path = source / row['records']
        actions = json.loads(path.read_text())
        automatic = json.loads(json.dumps(actions[0]))
        automatic['metadata']['origin'] = 'automatic'
        records = [actions[0], dict(kind='capture', name='x'), dict(kind='restore', name='x'),
                   automatic, actions[1]]
        for i, record in enumerate(records):
            record['order'] = i
        path.write_text(json.dumps(records))
        row['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        bind_package(source, row, records)
    (source / 'trace-manifest.json').write_text(json.dumps(dict(format='autospire-traces-v1', runs=rows)))
    prepared = prepare_trace_inputs(source)
    assert [len(t) for t in prepared.trajectories] == [2, 2]


def test_training_rejects_unscreened_or_midrun_histories(tmp_path: Path) -> None:

    source = tmp_path / 'data'
    rows = dataset(source)
    source_name = rows[0].pop('source')
    (source / 'trace-manifest.json').write_text(json.dumps(dict(format='autospire-traces-v1', runs=rows)))
    with pytest.raises(ValueError, match='screening'):
        prepare_trace_inputs(source)
    rows[0]['source'] = source_name
    path = source / rows[0]['records']
    records = json.loads(path.read_text())[1:]
    records[0]['order'] = 0
    path.write_text(json.dumps(records))
    rows[0]['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    (source / 'trace-manifest.json').write_text(json.dumps(dict(format='autospire-traces-v1', runs=rows)))
    with pytest.raises(ValueError, match='run start'):
        prepare_trace_inputs(source)


def test_native_package_does_not_override_source_admission(tmp_path: Path) -> None:

    source = tmp_path / 'data'
    rows = dataset(source)
    row = rows[0]
    original = (source / row['source']).read_text()
    records = json.loads((source / row['records']).read_text())
    for reason in ('unknown_environment', 'excluded_console_commands', 'excluded_missing_run_start'):
        events = [json.loads(line) for line in original.splitlines()]
        if reason == 'unknown_environment':
            events[0]['mods'] = None
        elif reason == 'excluded_console_commands':
            events.insert(1, dict(t='console'))
        else:
            events[0]['floor'] = 3
        (source / row['source']).write_text('\n'.join(json.dumps(e) for e in events))
        bind_package(source, row, records)
        with pytest.raises(ValueError, match=reason):
            prepare_trace_inputs(source)

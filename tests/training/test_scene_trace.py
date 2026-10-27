"""Scene/Trace training, evaluation and complete replay inputs."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from cli import train
from game.actions import ActionSpace
from policy.scene_trace import SceneTracePolicy


def test_evaluation_cache_preserves_teacher_history_metrics() -> None:
    from unittest.mock import patch

    from encoding.tensors import Vocabulary
    from game.observation import ObservationAdapter
    from policy.scene_trace import SceneTraceConfig, TraceStep
    from training.trainer import evaluate

    torch.set_num_threads(2)
    torch.manual_seed(79)
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/card-selection.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    step = TraceStep(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([observation]), dimension=16, heads=2,
        scene_layers=1, trace_layers=2, trace_loops=2, summary_tokens=2,
    )).eval()
    trajectories = [(step, step, step), (step,)]
    with patch.object(model.trace, 'incremental', wraps=model.trace.incremental) as incremental:
        cached = evaluate(model, trajectories)
        assert incremental.call_count > 0
        incremental.reset_mock()
        reference = evaluate(model, trajectories, use_cache=False)
        assert incremental.call_count == 0
    assert cached == reference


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


@pytest.mark.parametrize('loop_count', [1, 2])
def test_training_entry_trains_full_histories_saves_and_resumes(
    tmp_path: Path, loop_count: int,
) -> None:
    source, output = tmp_path / 'data', tmp_path / 'output'
    dataset(source)
    config = tmp_path / 'architecture.yaml'
    config.write_text(
        'trace:\n  architecture: scene-trace\nmodel:\n  dimension: 16\n  heads: 2\n'
        '  scene_layers: 1\n  trace_layers: 1\n  summary_tokens: 2\n'
        f'  scene_loops: {loop_count}\n  trace_loops: {loop_count}\n'
        'training:\n  epochs: 1\n  batch_size: 1\n'
    )
    args = ['--config', str(config),
        '--set', f'data.dataset={source}',
        '--set', f'output.directory={output}',
            '--set', 'runtime.cpu_threads=2',
            '--set', 'logging.tensorboard=false',
            '--set', 'model.scene.fields.identity_width=5',
            '--set', 'model.scene.fields.category_width=7',
            '--set', 'model.scene.fields.number_width=6',
            '--set', 'model.scene.fields.attribute_width=11',
            '--set', 'evaluation.enabled=false',
            '--set', f"optimizer.name={'adamw' if loop_count == 1 else 'muon'}"]
    assert train.main(args) == 0
    restored = SceneTracePolicy.from_pretrained(output / 'model')
    assert restored.policy_config.scene_loops == loop_count
    assert restored.policy_config.trace_loops == loop_count
    assert all(torch.isfinite(p).all() for p in restored.parameters())
    report = json.loads((output / 'bootstrap-metrics.json').read_text())
    assert report['architecture'] == 'scene-trace-v16'
    assert report['trace_backbone'] == json.loads(
        (output / 'model' / 'config.json').read_text())['trace_backbone']
    assert report['trace_backbone'] == json.loads(
        (output / 'resolved-config.json').read_text())['trace_backbone']
    assert report['config']['scene_layers'] == report['config']['trace_layers'] == 1
    assert report['train_runs'] == 2
    assert 'validation_runs' not in report
    assert report['epochs'][0]['effective_actions'] == 4
    assert report['epochs'][0]['optimizer_updates'] == 2
    assert 'validation' not in report['epochs'][0]
    assert report['epochs'][0]['autonomous_evaluation'] is None
    assert train.main(args + ['--set', 'training.epochs=2', '--resume', 'latest']) == 0
    report = json.loads((output / 'bootstrap-metrics.json').read_text())
    assert len(report['epochs']) == 2
    assert report['config']['scene_layers'] == report['config']['trace_layers'] == 1
    assert report['config']['scene_loops'] == report['config']['trace_loops'] == loop_count
    assert 'encoder_layers' not in report['config'] and 'decoder_layers' not in report['config']
    for path in ('model.scene.repeats', 'model.trace.repeats'):
        with pytest.raises(ValueError, match='incompatible trace training checkpoint'):
            train.main(args + ['--set', 'training.epochs=3', '--resume', 'latest', '--set',
                                   f'{path}={3 - loop_count}'])

    checkpoint = output / 'checkpoints' / 'trace-latest.pt'
    state = torch.load(checkpoint, weights_only=True)
    assert {name: state['signature'][name] for name in (
        'identity_embedding_dim', 'category_embedding_dim', 'number_embedding_dim',
        'attribute_dimension',
    )} == dict(identity_embedding_dim=5, category_embedding_dim=7, number_embedding_dim=6,
              attribute_dimension=11)
    state['signature']['model_architecture'] = 'scene-trace-v14'
    old_fusion_checkpoint = tmp_path / 'old-attachment-fusion.pt'
    torch.save(state, old_fusion_checkpoint)
    with pytest.raises(ValueError, match='incompatible trace training checkpoint'):
        train.main(args + ['--set', 'training.epochs=3', '--resume', str(old_fusion_checkpoint)])
    state = torch.load(checkpoint, weights_only=True)
    state['version'] = 'scene-trace-training-v3'
    old_checkpoint = tmp_path / 'old-scene-architecture.pt'
    torch.save(state, old_checkpoint)
    with pytest.raises(ValueError, match='incompatible trace training checkpoint'):
        train.main(args + ['--set', 'training.epochs=3', '--resume', str(old_checkpoint)])
    for field in ('scene_layers', 'trace_layers', 'scene_loops', 'trace_loops',
                  'trace_backbone', 'schema'):
        state = torch.load(checkpoint, weights_only=True)
        state['signature'].pop(field)
        old_checkpoint = tmp_path / f'old-{field}.pt'
        torch.save(state, old_checkpoint)
        with pytest.raises(ValueError, match='incompatible trace training checkpoint'):
            train.main(args + ['--set', 'training.epochs=3', '--resume', str(old_checkpoint)])


def test_accumulation_matches_joint_batch_and_forced_actions_skip_update():
    from dataclasses import replace

    from encoding.tensors import Vocabulary
    from game.observation import ObservationAdapter
    from policy.scene_trace import SceneTraceConfig, TraceStep
    from training.trainer import update

    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/card-selection.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    step = TraceStep(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))
    config = SceneTraceConfig(Vocabulary.from_observations([observation]), dimension=16, heads=2,
                              summary_tokens=2, trace_layers=1)
    torch.manual_seed(9)
    a = SceneTracePolicy(config)
    b = SceneTracePolicy(config)
    b.load_state_dict(a.state_dict())
    first, second = torch.optim.SGD(a.parameters(), lr=0.01), torch.optim.SGD(b.parameters(), lr=0.01)
    combined = update(a, [first], [[(step,), (step, step)]])
    accumulated = update(b, [second], [[(step,)], [(step, step)]])
    assert combined['effective_actions'] == accumulated['effective_actions'] == 3
    with torch.no_grad():
        one = a.score(a.encode([[step]]), [('select_cards',)], [step.space])
        two = b.score(b.encode([[step]]), [('select_cards',)], [step.space])
    torch.testing.assert_close(one.logits, two.logits, atol=1e-6, rtol=1e-5)
    forced = replace(step, space=ActionSpace('forced', {('end_turn',):
                         {'cmd': 'action', 'action': 'end_turn', 'args': {}}}), action=('end_turn',))
    optimizer = torch.optim.AdamW(a.parameters(), weight_decay=0.1)
    before = a.score(a.encode([[step]]), [('select_cards',)], [step.space]).logits.detach()
    result = update(a, [optimizer], [[(forced,)]])
    assert result['updated'] == result['effective_actions'] == 0
    after = a.score(a.encode([[step]]), [('select_cards',)], [step.space]).logits.detach()
    torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_training_entry_rejects_a_gap_in_native_history(tmp_path):
    import pytest

    source = tmp_path / 'data'
    rows = dataset(source)
    path = source / rows[0]['records']
    records = json.loads(path.read_text())
    records[1]['observation']['player']['gold'] = 999
    path.write_text(json.dumps(records))
    rows[0]['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    (source / 'trace-manifest.json').write_text(json.dumps(dict(format='autospire-traces-v1', runs=rows)))
    with pytest.raises(ValueError, match='non-continuous'):
        train.main(['--set', 'model.architecture=scene-trace', '--set', f'data.dataset={source}',
                        '--set', f"output.directory={tmp_path / 'out'}",
                        '--set', 'logging.tensorboard=false'])


def test_automatic_controls_preserve_history_without_becoming_labels(tmp_path):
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


def test_training_rejects_unscreened_or_midrun_histories(tmp_path):
    import pytest

    source = tmp_path / 'data'
    rows = dataset(source)
    source_name = rows[0].pop('source')
    (source / 'trace-manifest.json').write_text(json.dumps(dict(format='autospire-traces-v1', runs=rows)))
    args = ['--set', 'model.architecture=scene-trace', '--set', f'data.dataset={source}',
            '--set', f"output.directory={tmp_path / 'out'}", '--set', 'logging.tensorboard=false']
    with pytest.raises(ValueError, match='screening'):
        train.main(args)
    rows[0]['source'] = source_name
    path = source / rows[0]['records']
    records = json.loads(path.read_text())[1:]
    records[0]['order'] = 0
    path.write_text(json.dumps(records))
    rows[0]['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    (source / 'trace-manifest.json').write_text(json.dumps(dict(format='autospire-traces-v1', runs=rows)))
    with pytest.raises(ValueError, match='run start'):
        train.main(args)


def test_native_package_does_not_override_source_admission(tmp_path):
    import pytest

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
            train.main(['--set', 'model.architecture=scene-trace',
                '--set', f'data.dataset={source}',
                            '--set', f"output.directory={tmp_path / 'out'}",
                            '--set', 'logging.tensorboard=false'])

"""Persistent trajectory data at the loader and training boundaries."""

import gc
import gzip
import hashlib
import json
import weakref
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from game.actions import ActionSpace
from training.data.dataset import TraceDataset


def corpus(directory: Path, count: int = 2) -> None:
    directory.mkdir()
    fixtures = Path(__file__).parents[2] / 'fixtures' / 'protocol'
    rows = []
    for index in range(count):
        name = ('map', 'card-selection')[index % 2]
        fixture: dict[str, Any] = json.loads((fixtures / f'{name}.json').read_text())
        raw = fixture['before']
        space = ActionSpace.from_response(raw)
        action = tuple(fixture['action']) if 'action' in fixture else next(iter(space.commands))
        command = space.command(action, revision=space.revision)
        records = [dict(kind='action', order=order, executed=True, observation=raw, after=raw,
                        command=command) for order in range(2)]
        content = json.dumps(records).encode()
        (directory / f'{index}.json').write_bytes(content)
        run = name if index < 2 else f'{name}-{index}'
        rows.append(dict(run_hash=run, player_group=run, seed_hash=run, ascension=0,
                         records=f'{index}.json', sha256=hashlib.sha256(content).hexdigest()))
    (directory / 'trace-manifest.json').write_text(json.dumps(
        dict(format='autospire-traces-v1', runs=rows)))


def boundary(raw: dict[str, Any], ascension: int) -> str:
    return json.dumps(raw, sort_keys=True)


@pytest.mark.parametrize('count', [1, 2])
@pytest.mark.parametrize('player_group', [None, 'same-player'])
def test_all_trajectories_train_even_in_one_group(
    tmp_path: Path, count: int, player_group: str | None,
) -> None:
    source = tmp_path / 'source'
    corpus(source, count=count)
    path = source / 'trace-manifest.json'
    manifest = json.loads(path.read_bytes())
    for row in manifest['runs']:
        row.update(player_group=player_group, seed_hash='same-seed')
    path.write_text(json.dumps(manifest))
    dataset = TraceDataset.prepare(source, boundary=boundary, measurement_only=True)
    assert dataset.train == tuple(range(count)) and dataset.validation == ()
    assert [len(dataset.trajectories[index]) for index in dataset.train] == [2] * count


def test_persisted_trajectories_preserve_actions_observations_and_identity(tmp_path: Path) -> None:
    source = tmp_path / 'source'
    corpus(source)
    cache = tmp_path / 'cache'
    first = TraceDataset.prepare(source, boundary=boundary, measurement_only=True,
                                 cache_directory=cache, validation_version='fixture-v1')
    second = TraceDataset.prepare(source, boundary=boundary, measurement_only=True,
                                  cache_directory=cache, validation_version='fixture-v1')
    assert second.fingerprint == first.fingerprint
    assert (second.train, second.validation) == (first.train, first.validation)
    assert second.vocabulary.fingerprint() == first.vocabulary.fingerprint()
    assert len(list(cache.glob('*.jsonl.gz'))) == 2
    for original, restored in zip(first.trajectories, second.trajectories, strict=True):
        assert restored == original
        for step in restored:
            assert step.structure is step.space.structure
            assert step.demonstration is not None
            assert step.demonstration.structure is step.structure


def test_invalid_source_reports_trajectory_and_original_record(tmp_path: Path) -> None:
    source = tmp_path / 'source'
    corpus(source)
    manifest = json.loads((source / 'trace-manifest.json').read_bytes())
    path = source / '0.json'
    records = json.loads(path.read_bytes())
    records[1]['command']['action'] = 'invalid'
    path.write_text(json.dumps(records))
    manifest['runs'][0]['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    (source / 'trace-manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='trajectory map, record 1'):
        TraceDataset.prepare(source, boundary=boundary, measurement_only=True)


def test_valid_json_index_corruption_cannot_change_the_vocabulary(tmp_path: Path) -> None:
    source = tmp_path / 'source'
    corpus(source)
    TraceDataset.prepare(source, boundary=boundary, measurement_only=True)
    path = source / '.trace-cache' / 'index.json'
    index = json.loads(path.read_bytes())
    index['trajectories'][0]['categories']['card:model_id'] = ['corrupted']
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match='cache index'):
        TraceDataset.prepare(source, boundary=boundary, measurement_only=True)


@pytest.mark.parametrize('damage', ['missing', 'truncated', 'changed'])
def test_damaged_trajectory_cache_never_silently_drops_a_run(tmp_path: Path, damage: str) -> None:
    source = tmp_path / 'source'
    corpus(source)
    TraceDataset.prepare(source, boundary=boundary, measurement_only=True,
                         validation_version='fixture-v1')
    path = next((source / '.trace-cache').glob('*.jsonl.gz'))
    if damage == 'missing':
        path.unlink()
    else:
        content = path.read_bytes()
        path.write_bytes(content[:50] if damage == 'truncated' else b'broken' + content[6:])
    with pytest.raises(ValueError, match='trajectory .*invalid preprocessing cache'):
        TraceDataset.prepare(source, boundary=boundary, measurement_only=True,
                             validation_version='fixture-v1')


def test_warm_cache_cannot_bypass_source_admission_or_custom_continuity(tmp_path: Path) -> None:
    source = tmp_path / 'source'
    corpus(source)
    rejected = False
    calls = 0

    def admission(row: dict[str, Any], records: list[dict[str, Any]]) -> bytes:
        nonlocal calls
        calls += 1
        if rejected:
            raise ValueError('source no longer admitted')
        return b'bound-source-evidence'

    TraceDataset.prepare(source, boundary=boundary, admission=admission,
                         validation_version='fixture-v1')
    assert calls == 2
    rejected = True
    with pytest.raises(ValueError, match='source no longer admitted'):
        TraceDataset.prepare(source, boundary=boundary, admission=admission,
                             validation_version='fixture-v1')
    assert calls == 3
    TraceDataset.prepare(source, boundary=boundary, measurement_only=True)
    counter = 0

    def changed_boundary(raw: dict[str, Any], ascension: int) -> str:
        nonlocal counter
        counter += 1
        return str(counter)

    with pytest.raises(ValueError, match='non-continuous'):
        TraceDataset.prepare(source, boundary=changed_boundary, measurement_only=True)


def test_versions_evidence_and_source_content_rebuild_without_cache_location_identity(
    tmp_path: Path,
) -> None:
    source = tmp_path / 'source'
    corpus(source)
    cache = tmp_path / 'cache'
    first = TraceDataset.prepare(source, boundary=boundary, measurement_only=True,
                                 cache_directory=cache, validation_version='one')
    keys = {p.name for p in cache.glob('*.jsonl.gz')}
    second = TraceDataset.prepare(source, boundary=boundary, measurement_only=True,
                                  cache_directory=cache, validation_version='two')
    assert len({p.name for p in cache.glob('*.jsonl.gz')} - keys) == 2
    elsewhere = TraceDataset.prepare(source, boundary=boundary, measurement_only=True,
                                     cache_directory=tmp_path / 'other')
    assert first.fingerprint == second.fingerprint == elsewhere.fingerprint
    manifest = json.loads((source / 'trace-manifest.json').read_bytes())
    path = source / '0.json'
    records = json.loads(path.read_bytes())
    records[0]['observation']['player']['gold'] += 1
    # Changing both boundaries preserves this synthetic state-preserving path.
    records[0]['after'] = records[0]['observation']
    records[1]['observation'] = records[0]['observation']
    records[1]['after'] = records[0]['observation']
    path.write_text(json.dumps(records))
    manifest['runs'][0]['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    (source / 'trace-manifest.json').write_text(json.dumps(manifest))
    changed = TraceDataset.prepare(source, boundary=boundary, measurement_only=True,
                                   cache_directory=cache, validation_version='two')
    assert changed.fingerprint != first.fingerprint
    assert changed.trajectories[0][0].observation != first.trajectories[0][0].observation


def test_unpublished_temporary_files_are_not_considered_complete(tmp_path: Path) -> None:
    source = tmp_path / 'source'
    corpus(source)
    cache = tmp_path / 'cache'
    cache.mkdir()
    (cache / '.interrupted.tmp').write_bytes(b'partial gzip data')
    prepared = TraceDataset.prepare(source, boundary=boundary, measurement_only=True,
                                    cache_directory=cache)
    assert len(prepared.trajectories) == 2
    assert [len(trajectory) for trajectory in prepared.trajectories] == [2, 2]


def test_online_and_disk_preprocessing_preserve_loss_gradients_and_evaluation(tmp_path: Path) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from mlx.utils import tree_flatten

    from policy.mlx_config import MLXPolicyConfig
    from policy.mlx_flow import training_noise
    from policy.mlx_model import MLXPolicy
    from training.mlx_learning import evaluate_bc

    source = tmp_path / 'source'
    corpus(source)
    TraceDataset.prepare(source, boundary=boundary, measurement_only=True,
                         validation_version='fixture-v1')
    cached = TraceDataset.prepare(source, boundary=boundary, measurement_only=True,
                                  validation_version='fixture-v1')
    reference = [tuple(replace(step, structure=None, demonstration=None, reference_table=None)
                       for step in trajectory) for trajectory in cached.trajectories]
    mx.random.seed(19)
    model = MLXPolicy(cached.vocabulary, MLXPolicyConfig(
        dimension=16, scene_heads=2, trace_dimension=64, trace_loops=1,
        flow_dimension=16, flow_heads=2, flow_layers=1, flow_steps=2))
    memory = model.trajectory_features(reference)
    noises = [training_noise(features.layout, step.action, mx.random.key(index))
              for index, (step, features) in enumerate(zip(memory.steps, memory.decisions, strict=True))]
    online_loss, online = nn.value_and_grad(model, lambda m: m.bc_trajectory_loss(reference, noises))(model)
    disk_loss, disk = nn.value_and_grad(model, lambda m: m.bc_trajectory_loss(cached.trajectories, noises))(model)
    np.testing.assert_allclose(np.asarray(disk_loss), np.asarray(online_loss), atol=2e-6, rtol=2e-6)
    for (name, gradient), (other, expected) in zip(tree_flatten(disk), tree_flatten(online), strict=True):
        assert name == other
        np.testing.assert_allclose(np.asarray(gradient), np.asarray(expected), atol=2e-6, rtol=2e-5)
    assert evaluate_bc(model, reference) == evaluate_bc(model, cached.trajectories)


def test_preprocessing_schema_and_admission_evidence_invalidate_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import training.data.cache as cache_module

    source = tmp_path / 'source'
    corpus(source)
    evidence = b'one'

    def admission(row: dict[str, Any], records: list[dict[str, Any]]) -> bytes:
        return evidence

    first = TraceDataset.prepare(source, boundary=boundary, admission=admission,
                                 validation_version='same')
    cache = source / '.trace-cache'
    assert len(list(cache.glob('*.jsonl.gz'))) == 2
    monkeypatch.setattr(cache_module, 'PREPROCESSING_VERSION', 'next-semantics')
    second = TraceDataset.prepare(source, boundary=boundary, admission=admission,
                                  validation_version='same')
    assert len(list(cache.glob('*.jsonl.gz'))) == 4
    assert second.fingerprint == first.fingerprint
    evidence = b'two'
    third = TraceDataset.prepare(source, boundary=boundary, admission=admission,
                                 validation_version='same')
    assert len(list(cache.glob('*.jsonl.gz'))) == 6
    assert third.fingerprint != first.fingerprint


@pytest.mark.parametrize('damage', ['structure', 'demonstration'])
def test_validated_cache_payload_rejects_illegal_structure_and_demonstration(
    tmp_path: Path, damage: str,
) -> None:
    source = tmp_path / 'source'
    corpus(source)
    TraceDataset.prepare(source, boundary=boundary, measurement_only=True,
                         validation_version='fixture-v1')
    cache = source / '.trace-cache'
    index = json.loads((cache / 'index.json').read_bytes())
    entry = index['trajectories'][0]
    path = cache / (entry['identity'] + '.jsonl.gz')
    lines = [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
    if damage == 'structure':
        lines[1]['structure']['nodes'][0]['edges'][0][1] = 999999
    else:
        lines[1]['branching'] = [999999]
    raw = b''.join(json.dumps(line, sort_keys=True, separators=(',', ':')).encode() + b'\n'
                   for line in lines)
    content = gzip.compress(raw, mtime=0)
    path.write_bytes(content)
    # Deliberately repair transport hashes to exercise semantic validation itself.
    entry['sha256'] = hashlib.sha256(content).hexdigest()
    entry['compressed_bytes'], entry['uncompressed_bytes'] = len(content), len(raw)
    index['sha256'] = hashlib.sha256(json.dumps(index['trajectories'], sort_keys=True,
        separators=(',', ':')).encode() + b'\n').hexdigest()
    (cache / 'index.json').write_text(json.dumps(index))
    with pytest.raises(ValueError, match='trajectory map, record 0: invalid preprocessing cache'):
        prepared = TraceDataset.prepare(source, boundary=boundary, measurement_only=True,
                                        validation_version='fixture-v1')
        prepared.trajectories[0]


def test_loaded_trajectories_are_released_when_the_caller_releases_them(tmp_path: Path) -> None:
    source = tmp_path / 'source'
    corpus(source)
    prepared = TraceDataset.prepare(source, boundary=boundary, measurement_only=True)
    trajectory = prepared.trajectories[0]
    step = weakref.ref(trajectory[0])
    assert step() is not None
    del trajectory
    gc.collect()
    assert step() is None
    # Repeated reads remain complete and independent of earlier object lifetimes.
    assert [len(trajectory) for trajectory in prepared.trajectories] == [2, 2]

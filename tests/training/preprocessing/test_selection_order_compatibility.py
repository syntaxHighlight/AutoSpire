"""Finalized pre-selection-order corpora remain source-free training inputs."""

import hashlib
import json
import zlib
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.trace_input import TraceStep
from training.data.cache import CacheEntry, merged_vocabulary
from training.data.sql_cache import persist_staged_trajectory, register_vocabulary, stage_trajectory
from training.preprocessing import store
from training.preprocessing.loading import index_fingerprint, load_dataset


def _v1_structure_payload(content: bytes) -> bytes:
    with np.load(BytesIO(content), allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    metadata = json.loads(arrays['metadata'].tobytes())
    for record in metadata['steps']:
        structure = record['structure']
        structure['schema'] = 'autospire-action-structure-v1'
        if structure['selection'] is not None:
            structure['selection'].pop('selection_order')
            structure['selection'].pop('selection_order_schema')
    arrays['metadata'] = np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8)
    with BytesIO() as stream:
        np.savez(stream, allow_pickle=False, **arrays)
        return stream.getvalue()


@pytest.fixture
def finalized_v1_selection(tmp_path: Path) -> tuple[Path, CacheEntry]:
    fixture = json.loads((Path(__file__).parents[2] /
                          'fixtures/protocol/card-selection.json').read_bytes())
    before = fixture['before']
    space = ActionSpace.from_response(before)
    assert space.selection is not None
    # Two legal selected instances, deliberately submitted in reverse numeric order.
    selected = tuple(sorted(space.selection.candidates, key=space.selection.candidates.__getitem__))
    action = ('select_cards', *selected[:2][::-1], 'finish')
    step = TraceStep(ObservationAdapter(game_build='24724944', ascension=0).encode(before),
                     space, action)
    staged = stage_trajectory('a' * 64, 'legacy-selection', [step], [0])
    raw = _v1_structure_payload(zlib.decompress(staged.content))
    content = zlib.compress(raw, level=1)
    entry = replace(staged.entry, sha256=hashlib.sha256(raw).hexdigest(),
                    uncompressed_bytes=len(raw), compressed_bytes=len(content))
    vocabulary = merged_vocabulary([entry])
    entry = replace(entry, vocabulary_fingerprint=vocabulary.fingerprint())
    item = dict(run_hash=entry.run_hash, identity=entry.identity,
                row=dict(run_hash=entry.run_hash, seed_hash='legacy-seed'), provenance={},
                state='succeeded', entry=entry.to_dict(), error=None, reused=False)
    versions = store.versions()
    versions['preprocessing']['actions'] = 'autospire-action-structure-v1'
    store.initialize(tmp_path)
    with store.connect(tmp_path, readonly=False) as connection:
        persist_staged_trajectory(connection, replace(entry, vocabulary_fingerprint=None), content)
        register_vocabulary(connection, vocabulary)
        store.put(connection, item)
        store.set_metadata(connection, dict(format=store.FORMAT, complete=True, finalized=True,
            versions=versions, identity='legacy-finalized', index_fingerprint=index_fingerprint([item]),
            vocabulary=asdict(vocabulary), vocabulary_fingerprint=vocabulary.fingerprint()))
    return tmp_path, entry


def test_finalized_v1_corpus_loads_unknown_selection_without_rewriting_sql(
    finalized_v1_selection: tuple[Path, CacheEntry],
) -> None:
    directory, _ = finalized_v1_selection
    database = directory / store.DATABASE_NAME
    original = database.read_bytes()
    dataset = load_dataset(directory)
    trajectory = dataset.trajectories[0]
    assert len(trajectory) == 1
    step = trajectory[0]
    assert step.structure is not None and step.structure.selection_order == 'unknown'
    assert step.action is not None and step.space.selection is not None
    selected = tuple(sorted(step.space.selection.candidates,
                            key=step.space.selection.candidates.__getitem__))
    assert step.action == ('select_cards', *selected[:2][::-1], 'finish')
    assert step.space.command(step.action, revision=step.space.revision)['args']['indices'] == '1,0'
    assert database.read_bytes() == original


@pytest.mark.parametrize(('saved_action', 'current_action'), [
    ('autospire-action-structure-v0', 'autospire-action-structure-v2'),
    ('autospire-action-structure-v3', 'autospire-action-structure-v2'),
    ('autospire-action-structure-v1', 'autospire-action-structure-v3'),
    ('autospire-action-structure-v2', 'autospire-action-structure-v3'),
])
def test_finalized_action_compatibility_rejects_every_other_version_pair(
    finalized_v1_selection: tuple[Path, CacheEntry], monkeypatch: pytest.MonkeyPatch,
    saved_action: str, current_action: str,
) -> None:
    from training.data import cache

    directory, _ = finalized_v1_selection
    with store.connect(directory, readonly=False) as connection:
        versions = store.metadata(connection)['versions']
        versions['preprocessing']['actions'] = saved_action
        store.set_metadata(connection, dict(versions=versions))
    monkeypatch.setattr(cache, 'ACTION_STRUCTURE_SCHEMA', current_action)
    with pytest.raises(ValueError, match='versions changed'):
        load_dataset(directory)


@pytest.mark.parametrize('field', [
    'scene', 'prepared', 'semantics', 'reference_layout', 'validation', 'source_validation',
])
def test_finalized_v1_action_compatibility_preserves_other_version_checks(
    finalized_v1_selection: tuple[Path, CacheEntry], field: str,
) -> None:
    directory, _ = finalized_v1_selection
    with store.connect(directory, readonly=False) as connection:
        versions = store.metadata(connection)['versions']
        destination = versions if field in {'validation', 'source_validation'} else versions[
            'preprocessing']
        destination[field] = 'changed-version'
        store.set_metadata(connection, dict(versions=versions))
    with pytest.raises(ValueError, match='versions changed'):
        load_dataset(directory)


def test_finalized_v1_action_compatibility_preserves_index_integrity(
    finalized_v1_selection: tuple[Path, CacheEntry],
) -> None:
    directory, _ = finalized_v1_selection
    with store.connect(directory, readonly=False) as connection:
        store.set_metadata(connection, dict(index_fingerprint='changed-index'))
    with pytest.raises(ValueError, match='index content changed'):
        load_dataset(directory)


def test_legacy_derived_artifact_is_preserved_while_v1_arrays_supply_unknown_order(
    finalized_v1_selection: tuple[Path, CacheEntry],
) -> None:
    directory, entry = finalized_v1_selection
    binding = dict(schema='autospire-training-derived-v2', source=entry.identity,
                   sha256=entry.sha256, steps=entry.steps,
                   vocabulary=entry.vocabulary_fingerprint,
                   algorithm='autospire-training-inputs-v1')
    wire = json.dumps(binding, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    path = directory / 'derived' / f'{hashlib.sha256(wire).hexdigest()}.npz'
    path.parent.mkdir()
    # Even an unreadable superseded artifact must stay untouched. Its old binding
    # cannot authorize parsing it or conceal errors in the authoritative SQL.
    path.write_bytes(b'old derived artifact')
    database = directory / store.DATABASE_NAME
    original = database.read_bytes()
    dataset = load_dataset(directory)
    step = dataset.trajectories[0][0]
    assert step.structure is not None and step.structure.selection_order == 'unknown'
    assert list(path.parent.iterdir()) == [path]
    assert path.read_bytes() == b'old derived artifact'
    assert database.read_bytes() == original

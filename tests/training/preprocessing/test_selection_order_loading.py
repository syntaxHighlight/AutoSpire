"""Finalized inputs retain unknown selection order without runtime conversion."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.trace_input import TraceStep
from training.data.cache import merged_vocabulary
from training.data.sql_cache import persist_staged_trajectory, register_vocabulary, stage_trajectory
from training.preprocessing import store
from training.preprocessing.loading import index_fingerprint, load_dataset


@pytest.fixture
def finalized_selection(tmp_path: Path) -> Path:
    fixture = json.loads((Path(__file__).parents[2] /
                          'fixtures/protocol/card-selection.json').read_bytes())
    before = fixture['before']
    space = ActionSpace.from_response(before)
    assert space.selection is not None
    selected = tuple(sorted(space.selection.candidates, key=space.selection.candidates.__getitem__))
    step = TraceStep(ObservationAdapter(game_build='24724944', ascension=0).encode(before),
                     space, ('select_cards', *selected[:2][::-1], 'finish'))
    staged = stage_trajectory('a' * 64, 'selection', [step], [0])
    vocabulary = merged_vocabulary([staged.entry])
    entry = replace(staged.entry, vocabulary_fingerprint=vocabulary.fingerprint())
    item = dict(run_hash=entry.run_hash, identity=entry.identity,
                row=dict(run_hash=entry.run_hash, seed_hash='selection-seed'), provenance={},
                state='succeeded', entry=entry.to_dict(), error=None, reused=False)
    store.initialize(tmp_path)
    with store.connect(tmp_path, readonly=False) as connection:
        persist_staged_trajectory(connection, staged.entry, staged.content)
        register_vocabulary(connection, vocabulary)
        store.put(connection, item)
        store.set_metadata(connection, dict(format=store.FORMAT, complete=True, finalized=True,
            versions=store.versions(), identity='finalized', index_fingerprint=index_fingerprint([item]),
            vocabulary=asdict(vocabulary), vocabulary_fingerprint=vocabulary.fingerprint()))
    return tmp_path


def test_finalized_inputs_keep_unknown_selection_order_without_rewriting_sql(
    finalized_selection: Path,
) -> None:
    database = finalized_selection / store.DATABASE_NAME
    original = database.read_bytes()
    step = load_dataset(finalized_selection).trajectories[0][0]
    assert step.structure is not None and step.structure.selection_order == 'unknown'
    assert step.action is not None
    assert step.space.command(step.action, revision=step.space.revision)['args']['indices'] == '1,0'
    assert database.read_bytes() == original


def test_finalized_inputs_preserve_index_integrity(finalized_selection: Path) -> None:
    with store.connect(finalized_selection, readonly=False) as connection:
        store.set_metadata(connection, dict(index_fingerprint='changed-index'))
    with pytest.raises(ValueError, match='index content changed'):
        load_dataset(finalized_selection)

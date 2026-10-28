"""Repeated preprocessing work and its validation boundaries."""

import gzip
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

import pytest

from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.action_structure import ActionStructure
from game.actions import ActionSpace
from game.observation import Entity, Observation, ProtocolError, Relation
from policy.trace_input import TraceStep, scene_reference_table
from training.data.cache import (
    prepare_model_inputs,
    preprocessing_version,
    read_trajectory,
    write_trajectory,
)
from training.data.dataset import NoDecisionTrajectory, _validated_steps


def trajectory(name: str = 'card-selection', count: int = 1
               ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    fixture = json.loads((Path(__file__).parents[2] /
                          f'fixtures/protocol/{name}.json').read_bytes())
    raw = fixture['before']
    space = ActionSpace.from_response(raw)
    action = tuple(fixture.get('action', next(iter(space.commands), ())))
    command = space.command(action, revision=space.revision)
    return {'run_hash': name, 'ascension': 0}, [
        dict(kind='action', order=i, executed=True, observation=raw, after=raw, command=command)
        for i in range(count)]


def boundary(raw: dict[str, Any], ascension: int) -> str:
    return json.dumps(raw, sort_keys=True)


@pytest.mark.parametrize('name', ['card-selection', 'map', 'combat-extended'])
def test_validation_and_write_build_each_scene_refs_and_demonstration_once(
    tmp_path: Path, name: str,
) -> None:
    row, records = trajectory(name, 3)
    with (
        patch.object(SceneInputAdapter, 'encode', wraps=SceneInputAdapter().encode) as scenes,
        patch('training.data.dataset.scene_reference_table', wraps=scene_reference_table) as refs,
        patch('training.data.cache.scene_reference_table', wraps=scene_reference_table) as cache_refs,
        patch.object(ActionStructure, 'align_demonstration', autospec=True,
                     side_effect=ActionStructure.align_demonstration) as demonstrations,
    ):
        steps, orders = _validated_steps(row, records, boundary)
        entry = write_trajectory(tmp_path, 'a' * 64, name, steps, orders)
    assert scenes.call_count == len(steps)
    assert refs.call_count + cache_refs.call_count == len(steps)
    assert demonstrations.call_count == len(steps)
    restored = read_trajectory(tmp_path, entry)
    for original, actual in zip(steps, restored, strict=True):
        assert actual.observation == original.observation
        assert actual.action == original.action
        assert actual.scene == original.scene
        assert actual.reference_table == original.reference_table
        assert actual.demonstration == original.demonstration


def test_preparing_inputs_reuses_work_from_validated_cache_read(tmp_path: Path) -> None:
    row, records = trajectory(count=3)
    steps, orders = _validated_steps(row, records, boundary)
    entry = write_trajectory(tmp_path, 'a' * 64, 'fixture', steps, orders)
    vocabulary = Vocabulary.from_observations(s.observation for s in steps)
    versions = preprocessing_version()
    with (
        patch('training.data.cache.preprocessing_version', return_value=versions),
        patch.object(SceneInputAdapter, 'encode', wraps=SceneInputAdapter().encode) as scenes,
        patch('training.data.cache.scene_reference_table', wraps=scene_reference_table) as refs,
        patch.object(ActionStructure, 'align_demonstration', autospec=True,
                     side_effect=ActionStructure.align_demonstration) as demonstrations,
    ):
        prepared = prepare_model_inputs(tmp_path, entry, vocabulary)
    assert scenes.call_count == len(steps)
    assert refs.call_count == len(steps)
    assert demonstrations.call_count == len(steps)
    assert all(s.prepared is not None for s in read_trajectory(tmp_path, prepared))


def test_external_steps_produce_identical_payload(tmp_path: Path) -> None:
    row, records = trajectory()
    steps, orders = _validated_steps(row, records, boundary)
    first = write_trajectory(tmp_path, 'a' * 64, 'fixture', steps, orders)
    external = [TraceStep(s.observation, s.space, s.action) for s in steps]
    second = write_trajectory(tmp_path, 'b' * 64, 'fixture', external, orders)
    payloads = [gzip.decompress((tmp_path / e.filename).read_bytes()).splitlines()[1:]
                for e in (first, second)]
    assert payloads[0] == payloads[1]


def test_terminal_scene_is_built_once_and_preserved(tmp_path: Path) -> None:
    row, records = trajectory('map')
    records[-1]['after'] = json.loads((Path(__file__).parents[2] /
                                      'fixtures/protocol/terminal.json').read_bytes())['state']
    with (
        patch.object(SceneInputAdapter, 'encode', wraps=SceneInputAdapter().encode) as scenes,
        patch.object(ActionStructure, 'align_demonstration', autospec=True,
                     side_effect=ActionStructure.align_demonstration) as demonstrations,
    ):
        steps, orders = _validated_steps(row, records, boundary)
        entry = write_trajectory(tmp_path, 'a' * 64, 'fixture', steps, orders)
    assert scenes.call_count == 2
    assert demonstrations.call_count == 1
    assert orders == [0, 1]
    terminal = read_trajectory(tmp_path, entry)[-1]
    assert terminal.action is None and terminal.demonstration is None
    assert terminal.scene == steps[-1].scene
    assert terminal.space.terminal


def test_unbound_demonstration_is_revalidated(tmp_path: Path) -> None:
    row, records = trajectory()
    steps, orders = _validated_steps(row, records, boundary)
    step = steps[0]
    assert step.demonstration is not None
    step = replace(step, demonstration=replace(step.demonstration))
    with patch.object(ActionStructure, 'align_demonstration', autospec=True,
                      side_effect=ActionStructure.align_demonstration) as aligned:
        entry = write_trajectory(tmp_path, 'a' * 64, 'fixture', [step], orders)
    assert aligned.call_count == 1
    assert read_trajectory(tmp_path, entry)[0].demonstration == step.demonstration


@pytest.mark.parametrize('damage', ['scene', 'references', 'demonstration', 'structure'])
@pytest.mark.parametrize('cached', [False, True])
def test_inconsistent_external_steps_are_rejected(
    tmp_path: Path, damage: str, cached: bool,
) -> None:
    row, records = trajectory()
    steps, orders = _validated_steps(row, records, boundary)
    if cached:
        entry = write_trajectory(tmp_path, 'b' * 64, 'fixture', steps, orders)
        steps = list(read_trajectory(tmp_path, entry))
    step = steps[0]
    assert step.scene is not None and step.demonstration is not None
    assert step.structure is not None
    scene, demonstration, structure = step.scene, step.demonstration, step.structure
    if damage == 'scene':
        step = replace(step, scene=replace(scene, scene_type='map_select'))
    elif damage == 'references':
        step = replace(step, reference_table=('missing',))
    elif damage == 'demonstration':
        step = replace(step, demonstration=replace(demonstration, branching_positions=(999,)))
    else:
        step = replace(step, structure=replace(structure, revision='another'))
    with pytest.raises(ValueError):
        write_trajectory(tmp_path, 'a' * 64, 'fixture', [step], orders)
    assert not (tmp_path / ('a' * 64 + '.jsonl.gz')).exists()
    assert not list(tmp_path.glob('*.tmp'))


@pytest.mark.parametrize('field', ['categories', 'numbers'])
def test_mutating_validated_entity_dictionaries_cannot_bypass_validation(
    tmp_path: Path, field: str,
) -> None:
    row, records = trajectory()
    steps, orders = _validated_steps(row, records, boundary)
    entity = steps[0].observation.entities[0]
    if field == 'categories':
        entity.categories['unexpected'] = 'mutation'
    else:
        entity.numbers.clear()
    with pytest.raises(ValueError, match='mutated'):
        write_trajectory(tmp_path, 'b' * 64, 'fixture', steps, orders)
    assert not (tmp_path / ('b' * 64 + '.jsonl.gz')).exists()


@pytest.mark.parametrize('automatic', [False, True])
def test_valid_trajectories_without_decisions_have_a_specific_value_error(automatic: bool) -> None:
    row, records = trajectory()
    if automatic:
        records[0]['metadata'] = {'origin': 'automatic'}
    else:
        records = []
    with pytest.raises(NoDecisionTrajectory, match='trace contains no decision actions') as error:
        _validated_steps(row, records, boundary)
    assert isinstance(error.value, ValueError)


def test_invalid_automatic_record_is_not_classified_as_no_decisions() -> None:
    row, records = trajectory()
    records[0]['metadata'] = {'origin': 'automatic'}
    records[0]['executed'] = False
    with pytest.raises(ValueError, match='unexecuted') as error:
        _validated_steps(row, records, boundary)
    assert not isinstance(error.value, NoDecisionTrajectory)


class CountedReference(str):
    comparisons: ClassVar[int] = 0
    __hash__ = str.__hash__

    def __eq__(self, other: object) -> bool:
        type(self).comparisons += 1
        return super().__eq__(other)


def test_observation_edge_validation_has_linear_reference_work() -> None:
    size = 300
    observation = Observation('24724944', 'autospire-v1', tuple(
        Entity(CountedReference(f'node-{i}'), 'card', {}, {}) for i in range(size)), tuple(
        Relation(CountedReference(f'node-{i}'), 'link', CountedReference(f'node-{(i+1) % size}'))
        for i in range(size)))
    CountedReference.comparisons = 0
    observation.validate()
    assert CountedReference.comparisons <= 4 * size


@pytest.mark.parametrize('damage', ['duplicate', 'source', 'target'])
def test_observation_validation_preserves_reference_errors(damage: str) -> None:
    entities = (Entity('a', 'card', {}, {}), Entity('b', 'card', {}, {}))
    relation = Relation('a', 'link', 'b')
    if damage == 'duplicate':
        entities = (entities[0], entities[0])
    elif damage == 'source':
        relation = replace(relation, source='missing')
    else:
        relation = replace(relation, target='missing')
    with pytest.raises(ProtocolError, match='duplicate' if damage == 'duplicate' else 'dangling'):
        Observation('24724944', 'autospire-v1', entities, (relation,)).validate()

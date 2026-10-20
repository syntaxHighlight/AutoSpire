"""Map updates share the normal Scene encoding and keep legal destinations addressable."""

import json
from dataclasses import replace
from pathlib import Path

import torch

from encoding.arrays import ArraySceneInput
from encoding.map_input import scene_map_input
from encoding.scene_encoder import SceneInputEncoder
from encoding.scene_input import BLOCK_ORDER, BlockStatus, SceneInputAdapter
from encoding.tensors import EntityEncoder, Vocabulary, collate
from game.observation import Entity, Number, Observation, ObservationAdapter, Relation
from game.wire import Availability


def map_observation() -> Observation:
    data = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/map.json').read_text())
    return ObservationAdapter(game_build='24724944', ascension=0).encode(data['before'])


def test_repeated_map_keeps_current_and_legal_destinations_in_the_scene() -> None:
    observation = map_observation()
    current = 'map:0:2:0'
    destination = 'map:0:3:0'
    observation = replace(observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'current': Number(
            int(entity.ref == current), Availability.KNOWN)})
        if entity.entity_type == 'map_node' else entity for entity in observation.entities))
    vocabulary = Vocabulary.from_observations([observation])
    arrays = ArraySceneInput.from_scene(SceneInputAdapter().encode(observation), vocabulary)
    first, version = scene_map_input(arrays, vocabulary, None, required_refs=(destination,))
    repeated, next_version = scene_map_input(arrays, vocabulary, version,
                                            required_refs=(destination,))
    assert version is not None and next_version == version
    assert len(first.map_indices) > 2
    assert tuple(repeated.references[i] for i in repeated.map_indices.tolist()) == (
        current, destination)
    assert repeated.block_states[len(BLOCK_ORDER)].item() == list(BlockStatus).index(
        BlockStatus.NO_UPDATE)
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2)
    vectors = model.forward_arrays([first, repeated])
    assert vectors.map_references[1] == (current, destination)
    assert torch.isfinite(vectors.summaries).all()


def test_static_updates_and_act_changes_repeat_map_but_dynamic_changes_and_refs_do_not() -> None:
    observation = map_observation()
    vocabulary = Vocabulary.from_observations([observation])

    def arrays(source: Observation) -> ArraySceneInput:
        return ArraySceneInput.from_scene(SceneInputAdapter().encode(source), vocabulary)

    first, version = scene_map_input(arrays(observation), vocabulary, None)
    names = {entity.ref: f'renamed-{i}' for i, entity in enumerate(observation.entities)}
    renamed = replace(observation, entities=tuple(
        replace(entity, ref=names[entity.ref], numbers={
            **entity.numbers, **({'visited': Number(1, Availability.KNOWN)}
                                if entity.entity_type == 'map_node' else {})})
        for entity in observation.entities), relations=tuple(
            Relation(names[edge.source], edge.kind, names[edge.target])
            for edge in observation.relations))
    repeated, unchanged = scene_map_input(arrays(renamed), vocabulary, version)
    assert unchanged == version and len(repeated.map_indices) == 1
    node = next(entity for entity in observation.entities if entity.entity_type == 'map_node')
    unknown_position = replace(observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'row': Number(None, Availability.UNKNOWN)})
        if entity.ref == node.ref else entity for entity in observation.entities))
    changed, new_version = scene_map_input(arrays(unknown_position), vocabulary, version)
    assert new_version != version and len(changed.map_indices) == len(first.map_indices)
    next_act = replace(observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'act': Number(2, Availability.KNOWN)})
        if entity.entity_type == 'context' else entity for entity in observation.entities))
    changed, new_version = scene_map_input(arrays(next_act), vocabulary, version)
    assert new_version != version and len(changed.map_indices) == len(first.map_indices)
    edge_changed = replace(observation, relations=observation.relations[:-1])
    changed, new_version = scene_map_input(arrays(edge_changed), vocabulary, version)
    assert new_version != version and len(changed.map_indices) == len(first.map_indices)


def test_map_coordinates_include_act_and_unknown_position_is_not_zero() -> None:
    observation = map_observation()
    next_act = replace(observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'act': Number(2, Availability.KNOWN)})
        if entity.entity_type == 'context' else entity for entity in observation.entities))
    unknown = replace(observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'row': Number(None, Availability.UNKNOWN)})
        if entity.entity_type == 'map_node' else entity for entity in observation.entities))
    vocabulary = Vocabulary.from_observations([observation])
    encoder = EntityEncoder(vocabulary, dimension=16)
    vectors = encoder(collate([observation, next_act, unknown], vocabulary))
    node = next(i for i, entity in enumerate(observation.entities)
                if entity.entity_type == 'map_node')
    assert not torch.allclose(vectors[0, node], vectors[1, node])
    assert not torch.allclose(vectors[0, node], vectors[2, node])


def test_invisible_map_is_distinct_and_local_subtrees_keep_exact_relations() -> None:
    observation = map_observation()
    destination = 'map:0:3:0'
    detail = Entity('map-detail', 'attribute', {'kind': 'terrain', 'source': 'visible'},
                    {'amount': Number(2)})
    observation = replace(observation, entities=(*observation.entities, detail),
                          relations=(*observation.relations,
                                     Relation(detail.ref, 'attribute_of', destination)))
    invisible = replace(observation, entities=tuple(
        entity for entity in observation.entities if entity.entity_type in {'context', 'player'}),
        relations=())
    vocabulary = Vocabulary.from_observations([observation])

    def arrays(source: Observation) -> ArraySceneInput:
        return ArraySceneInput.from_scene(SceneInputAdapter().encode(source), vocabulary)

    full, version = scene_map_input(arrays(observation), vocabulary, None)
    unseen, retained_version = scene_map_input(arrays(invisible), vocabulary, version)
    assert retained_version == version
    assert unseen.block_states[len(BLOCK_ORDER)].item() == list(BlockStatus).index(BlockStatus.UNKNOWN)
    local, same_version = scene_map_input(full, vocabulary, version, required_refs=(destination,))
    assert same_version == version and detail.ref in local.references
    edges = [(local.references[source], vocabulary.relations[kind], local.references[target])
             for source, kind, target in local.relations.tolist()]
    assert (detail.ref, 'attribute_of', destination) in edges
    assert all(source in local.references and target in local.references for source, _, target in edges)
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2)
    vectors = model.forward_arrays([unseen, local])
    assert vectors.map_references[0] == ()
    assert destination in vectors.map_references[1]

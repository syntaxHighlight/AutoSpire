"""Bound Scene padding while preserving the former single-batch policy result."""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from autospire.encoding.scene_encoder import SceneVectors
from autospire.encoding.scene_input import SceneInput, SceneInputAdapter
from autospire.encoding.tensors import Vocabulary
from autospire.game.actions import ActionSpace, CardSelection
from autospire.game.observation import Entity, ObservationAdapter, Relation, integer
from autospire.policy.scene_trace import (
    _SCENE_BATCH_ATTENTION_CELLS,
    _SCENE_BATCH_ENTITY_SLOTS,
    _SCENE_BATCH_SIZE,
    SceneTraceConfig,
    SceneTracePolicy,
    TraceMemory,
    TraceStep,
    _scene_batches,
)


def _step(name: str) -> TraceStep:
    raw = json.loads((Path(__file__).parents[1] / f'fixtures/protocol/{name}.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    return TraceStep(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))


def _larger(step: TraceStep, count: int) -> TraceStep:
    card = next(e for e in step.observation.entities if e.entity_type == 'card')
    cards = tuple(replace(card, ref=f'extra-card-{i}') for i in range(count))
    return replace(step, observation=replace(step.observation,
                                            entities=(*step.observation.entities, *cards)))


def _attached(step: TraceStep) -> TraceStep:
    power = Entity('selectable-power', 'power',
                   {'kind': 'POWER.TEST', 'stack_type': 'counter', 'power_type': 'buff'},
                   {'amount': integer(1)})
    attribute = Entity('nested-attribute', 'attribute', {'kind': 'strength', 'source': 'instance'},
                       {'amount': integer(2)})
    observation = replace(
        step.observation, entities=(*step.observation.entities, power, attribute),
        relations=(*step.observation.relations, Relation(power.ref, 'effect_of', 'player'),
                   Relation(attribute.ref, 'attribute_of', power.ref)),
    )
    space = ActionSpace('test', {}, CardSelection({power.ref: 0, attribute.ref: 1}, 0, 1))
    return TraceStep(observation, space, ('select_cards', attribute.ref, 'finish'))


def _mixed() -> tuple[tuple[TraceStep, ...], ...]:
    small = _step('card-selection')
    mapped = _step('map')
    dynamic = replace(mapped, observation=replace(mapped.observation, entities=tuple(
        replace(e, numbers={**e.numbers, 'visited': integer(1)})
        if e.entity_type == 'map_node' else e for e in mapped.observation.entities
    )))
    topology = replace(mapped, observation=replace(mapped.observation, entities=tuple(
        replace(e, categories={**e.categories, 'kind': 'changed-visible-map-kind'})
        if e.entity_type == 'map_node' else e for e in mapped.observation.entities
    )))
    return ((small, mapped, dynamic, topology, _attached(small)),
            (_larger(small, 70), small, _attached(small)))


def _policy(trajectories: Sequence[Sequence[TraceStep]], loops: int = 1) -> SceneTracePolicy:
    torch.set_num_threads(2)
    return SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([s.observation for t in trajectories for s in t]),
        dimension=16, heads=2, scene_layers=2, trace_layers=1, summary_tokens=2,
        scene_loops=loops, trace_loops=loops,
    ))


def _single_batch(model: SceneTracePolicy,
                  trajectories: Sequence[Sequence[TraceStep]]) -> TraceMemory:
    """Original padded encode, kept independent of the bucket implementation."""
    flat = [step for trajectory in trajectories for step in trajectory]
    scenes = model.scene([SceneInputAdapter().encode(s.observation) for s in flat])
    keys = torch.cat((scenes.records, scenes.block_headers, scenes.maps), dim=1)
    valid = torch.cat((scenes.mask, torch.ones(scenes.block_headers.shape[:2],
                       dtype=torch.bool, device=model.device), scenes.map_mask), dim=1)
    summaries, _ = model.summarize(model.summary_queries[None].expand(len(flat), -1, -1),
                                  keys, keys, key_padding_mask=~valid, need_weights=False)
    references = tuple(scenes.references[i] + scenes.map_references[i]
                       + scenes.attachment_references[i] for i in range(len(flat)))
    objects = tuple(torch.cat((scenes.records[i, :len(scenes.references[i])],
                               scenes.maps[i, :len(scenes.map_references[i])],
                               scenes.attachments[i, :len(scenes.attachment_references[i])]))
                    for i in range(len(flat)))
    indices = []
    start = 0
    for trajectory in trajectories:
        indices.append(tuple(range(start, start + len(trajectory))))
        start += len(trajectory)
    maps = tuple(scenes.maps[i, :len(scenes.map_references[i])] for i in range(len(flat)))
    return TraceMemory(tuple(tuple(t) for t in trajectories), maps, summaries, tuple(indices),
                       objects, tuple(model.pointer_key(o) for o in objects), references)


@pytest.mark.parametrize('loops', [1, 3])
def test_bucketed_policy_matches_single_batch_outputs_loss_and_all_gradients(loops: int) -> None:
    trajectories = _mixed()
    torch.manual_seed(19)
    bucketed = _policy(trajectories, loops)
    reference = _policy(trajectories, loops)
    reference.load_state_dict(bucketed.state_dict())
    memory = bucketed.encode(trajectories)
    original = _single_batch(reference, trajectories)
    assert memory.scene_indices == original.scene_indices
    assert memory.references == original.references
    torch.testing.assert_close(memory.summaries, original.summaries, atol=2e-6, rtol=2e-5)
    for maps, expected in zip(memory.maps, original.maps, strict=True):
        torch.testing.assert_close(maps, expected, atol=2e-6, rtol=2e-5)
    for objects, expected in zip(memory.objects, original.objects, strict=True):
        torch.testing.assert_close(objects, expected, atol=2e-6, rtol=2e-5)
    actual, supervision = bucketed.supervise(memory), reference.supervise(original)
    assert actual.choices == supervision.choices
    assert actual.scores.tokens == supervision.scores.tokens
    assert actual.action_count == supervision.action_count
    torch.testing.assert_close(actual.targets, supervision.targets)
    torch.testing.assert_close(actual.scores.logits, supervision.scores.logits, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual.loss, supervision.loss, atol=2e-6, rtol=2e-5)
    torch.autograd.backward(actual.loss)
    torch.autograd.backward(supervision.loss)
    for (name, parameter), (other_name, other) in zip(
        bucketed.named_parameters(), reference.named_parameters(), strict=True,
    ):
        assert name == other_name
        if parameter.grad is None or other.grad is None:
            assert parameter.grad is None and other.grad is None, name
        else:
            torch.testing.assert_close(parameter.grad, other.grad, atol=3e-6, rtol=2e-4,
                                       msg=lambda message: f'{name}: {message}')
    # Prefix views must keep the restored global scene indices, including maps.
    for b, trajectory in enumerate(trajectories):
        actual_scores = bucketed.score(memory.prefix(b, len(trajectory)), [()],
                                       [trajectory[-1].space])
        reference_scores = reference.score(original.prefix(b, len(trajectory)), [()],
                                            [trajectory[-1].space])
        assert actual_scores.tokens == reference_scores.tokens
        torch.testing.assert_close(actual_scores.logits, reference_scores.logits,
                                   atol=2e-6, rtol=2e-5)


def test_scene_batches_bound_padding_and_retain_every_scene_in_original_order() -> None:
    small = _step('card-selection')
    large = _larger(small, 180)
    trajectories = ((small, large) * 34, (large, small, large))
    model = _policy(trajectories)
    batches: list[tuple[int, int, int]] = []
    original_forward = model.scene.forward

    def capture(inputs: Sequence[SceneInput]) -> SceneVectors:
        batches.append((len(inputs), max(len(s.all_entities) for s in inputs),
                        max(len(s.records) for s in inputs)))
        return original_forward(inputs)

    with patch.object(model.scene, 'forward', side_effect=capture), torch.no_grad():
        memory = model.encode(trajectories)
    assert len(batches) > 2
    assert sum(size for size, _, _ in batches) == 71
    assert all(size <= _SCENE_BATCH_SIZE for size, _, _ in batches)
    assert all(size * entities <= _SCENE_BATCH_ENTITY_SLOTS for size, entities, _ in batches)
    assert all(size * records**2 <= _SCENE_BATCH_ATTENTION_CELLS
               for size, _, records in batches)
    flat = [s for trajectory in trajectories for s in trajectory]
    scenes = [SceneInputAdapter().encode(s.observation) for s in flat]
    assert memory.references == tuple(
        tuple(r.entity.ref for r in (*s.records, *s.map_block.records))
        + tuple(e.ref for r in s.records for e in r.entities[1:]) for s in scenes)
    assert [len(o) for o in memory.objects] == [len(s.observation.entities) for s in flat]
    padded_slots = sum(size * entities for size, entities, _ in batches)
    padded_attention = sum(size * records**2 for size, _, records in batches)
    assert padded_slots < len(flat) * len(large.observation.entities)
    assert padded_attention < len(flat) * len(large.observation.entities)**2
    assert all(m.ndim == 2 and len(m) == len(s.map_block.records)
               for m, s in zip(memory.maps, scenes, strict=True))


def test_single_scene_exceeding_batch_budget_is_not_truncated() -> None:
    step = _larger(_step('card-selection'), 520)
    trajectories = ((step,),)
    model = _policy(trajectories)
    scene = SceneInputAdapter().encode(step.observation)
    assert len(scene.records)**2 > _SCENE_BATCH_ATTENTION_CELLS
    assert _scene_batches([scene, scene]) == ((0,), (1,))
    with torch.no_grad():
        memory = model.encode(trajectories)
        assert len(memory.objects[0]) == len(step.observation.entities)
        assert torch.isfinite(model.loss(memory))


def test_attachment_heavy_scene_batches_also_obey_field_budget() -> None:
    step = _step('card-selection')
    powers = tuple(Entity(f'bulk-power-{i}', 'power',
                          {'kind': 'POWER.TEST', 'stack_type': 'counter', 'power_type': 'buff'},
                          {'amount': integer(i)}) for i in range(600))
    observation = replace(
        step.observation, entities=(*step.observation.entities, *powers),
        relations=(*step.observation.relations,
                   *(Relation(e.ref, 'effect_of', 'player') for e in powers)),
    )
    small = SceneInputAdapter().encode(step.observation)
    heavy = SceneInputAdapter().encode(observation)
    assert len(small.records) == len(heavy.records)
    inputs = (small, heavy) * 33
    batches = _scene_batches(inputs)
    assert sorted(i for batch in batches for i in batch) == list(range(len(inputs)))
    assert all(tuple(sorted(batch)) == batch for batch in batches)
    assert all(len(batch) * max(len(inputs[i].all_entities) for i in batch)
               <= _SCENE_BATCH_ENTITY_SLOTS for batch in batches)
    # Field padding must split a group even though its Scene attention fits.
    heavy_batches = [batch for batch in batches if batch[0] % 2]
    assert len(heavy_batches) > 1
    assert max(len(batch) for batch in heavy_batches) < _SCENE_BATCH_SIZE

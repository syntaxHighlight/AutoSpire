"""Bound full Scene attention while preserving single-batch policy results."""

import json
from collections.abc import Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from encoding.arrays import ArraySceneInput
from encoding.owner_layout import OwnerLayout, prepare_owner_layout
from encoding.scene_encoder import SceneVectors, scene_entity_width
from encoding.scene_input import BLOCK_ORDER, SceneInputAdapter
from encoding.tensors import Vocabulary
from game.actions import ActionSpace, CardSelection
from game.observation import Entity, ObservationAdapter, Relation, integer
from policy.scene_trace import (
    _SCENE_BATCH_ATTENTION_CELLS,
    _SCENE_BATCH_ENTITY_SLOTS,
    _SCENE_BATCH_SIZE,
    SceneTraceConfig,
    SceneTracePolicy,
    TraceMemory,
    TraceStep,
    _scene_batches,
    array_trace_step,
)
from tests.policy.test_batched_complete_actions import _examples, _models


def _array_scene_with_entities(count: int) -> ArraySceneInput:
    empty = torch.empty(0, dtype=torch.int64)
    return ArraySceneInput(
        'vocabulary', tuple(f'ref-{index}' for index in range(count)), {},
        torch.empty((0, 3), dtype=torch.int64), empty, torch.zeros(count, dtype=torch.int64),
        empty, empty, empty, 'test',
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
    """Force one padded Scene batch while keeping the public input semantics."""
    count = sum(not step.space.terminal for row in trajectories for step in row)
    with patch('policy.scene_trace._scene_batches', return_value=(tuple(range(count)),)):
        return model.encode(trajectories)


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
    original_forward = model.scene.forward_arrays

    def capture(inputs: Sequence[ArraySceneInput], *,
                padded_entities: int | None = None,
                layouts: Sequence[OwnerLayout] | None = None) -> SceneVectors:
        assert layouts is not None
        entities = (max(layout.interaction_count for layout in layouts)
                    if padded_entities is None else padded_entities)
        assert all(layout.interaction_count <= entities for layout in layouts)
        batches.append((len(inputs), entities, entities + len(BLOCK_ORDER) + 1
                        + model.policy_config.summary_tokens))
        return original_forward(inputs, padded_entities=padded_entities, layouts=layouts)

    with patch.object(model.scene, 'forward_arrays', side_effect=capture), torch.no_grad():
        memory = model.encode(trajectories)
    assert len(batches) > 2
    assert sum(size for size, _, _ in batches) == 71
    assert all(size <= _SCENE_BATCH_SIZE for size, _, _ in batches)
    assert all(size * entities <= _SCENE_BATCH_ENTITY_SLOTS for size, entities, _ in batches)
    assert all(size == 1 or size * model.policy_config.heads * tokens**2
               <= _SCENE_BATCH_ATTENTION_CELLS for size, _, tokens in batches)
    flat = [s for trajectory in trajectories for s in trajectory]
    layouts = [prepare_owner_layout(array_trace_step(step, model.vocabulary).array_scene,
                                   model.vocabulary, referenced_refs=step.space.structure.references,
                                   owner_slots=model.policy_config.owner_slots) for step in flat]
    for refs, step, layout in zip(memory.references, flat, layouts, strict=True):
        assert set(refs) <= {entity.ref for entity in step.observation.entities}
        assert set(layout.record_references + layout.attachment_references) <= set(refs)
        assert not {layout.references[i] for i in layout.field_indices} & set(refs)
        assert set(step.space.structure.references) <= set(refs)
    assert [len(objects) for objects in memory.objects] == [len(refs) for refs in memory.references]
    padded_slots = sum(size * entities for size, entities, _ in batches)
    padded_attention = sum(size * model.policy_config.heads * tokens**2
                           for size, _, tokens in batches)
    global_width = scene_entity_width(max(layout.interaction_count for layout in layouts),
                                      model.policy_config.summary_tokens)
    assert padded_slots < len(flat) * global_width
    max_tokens = global_width + len(BLOCK_ORDER) + 1 + model.policy_config.summary_tokens
    assert padded_attention < len(flat) * model.policy_config.heads * max_tokens**2
    assert all(m.ndim == 2 and len(m) == 0 for m in memory.maps)


def test_single_scene_exceeding_batch_budget_is_not_truncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget = 262144
    monkeypatch.setattr('policy.scene_trace._SCENE_BATCH_ATTENTION_CELLS', budget)
    step = _larger(_step('card-selection'), 520)
    trajectories = ((step,),)
    model = _policy(trajectories)
    scene = array_trace_step(step, model.vocabulary).array_scene
    layout = prepare_owner_layout(scene, model.vocabulary,
                                  referenced_refs=step.space.structure.references,
                                  owner_slots=model.policy_config.owner_slots)
    count = layout.interaction_count
    tokens = count + len(BLOCK_ORDER) + 1 + model.policy_config.summary_tokens
    assert model.policy_config.heads * tokens**2 > budget
    assert _scene_batches([scene, scene], summary_tokens=model.policy_config.summary_tokens,
                          heads=model.policy_config.heads, counts=[count, count]) == ((0,), (1,))
    with torch.no_grad():
        memory = model.encode(trajectories)
        assert memory.references[0] == (layout.record_references + layout.map_references
                                        + layout.attachment_references)
        assert len(memory.objects[0]) == len(layout.main_indices)
        assert set(step.space.structure.references) <= set(memory.references[0])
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
    flat = [index for batch in batches for index in batch]
    assert flat == sorted(range(len(inputs)), key=lambda index: len(inputs[index].all_entities))
    assert all(len(batch) * max(len(inputs[i].all_entities) for i in batch)
               <= _SCENE_BATCH_ENTITY_SLOTS for batch in batches)
    # Attachments now occupy attention positions as well as field slots.
    heavy_batches = [batch for batch in batches if any(index % 2 for index in batch)]
    assert len(heavy_batches) > 1
    assert max(len(batch) for batch in heavy_batches) < _SCENE_BATCH_SIZE
    assert all(len(batch) == 1 or len(batch) * (
        max(len(inputs[index].all_entities) for index in batch) + len(BLOCK_ORDER) + 1 + 1
    )**2 <= _SCENE_BATCH_ATTENTION_CELLS for batch in heavy_batches)


def test_scene_batches_use_exact_attention_boundary_and_map_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    count, summaries, heads = 14, 3, 2
    tokens = count + len(BLOCK_ORDER) + 1 + summaries
    exact_cells = 2 * heads * tokens**2
    monkeypatch.setattr('policy.scene_trace._SCENE_BATCH_ENTITY_SLOTS', count * 2)
    monkeypatch.setattr('policy.scene_trace._SCENE_BATCH_ATTENTION_CELLS', exact_cells)
    scenes = [_array_scene_with_entities(count), _array_scene_with_entities(count)]
    assert _scene_batches(scenes, summary_tokens=summaries, heads=heads) == ((0, 1),)

    # Omitting the map header, summaries, or head multiplier must reject two rows.
    for undercounted_cells in (2 * heads * (tokens - 1)**2,
                                2 * heads * (tokens - summaries)**2,
                                2 * tokens**2):
        monkeypatch.setattr('policy.scene_trace._SCENE_BATCH_ATTENTION_CELLS', undercounted_cells)
        assert _scene_batches(scenes, summary_tokens=summaries, heads=heads) == ((0,), (1,))
    assert _scene_batches([], summary_tokens=summaries, heads=heads) == ()


def test_scene_batches_keep_over_budget_singletons_intact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr('policy.scene_trace._SCENE_BATCH_ENTITY_SLOTS', 1)
    monkeypatch.setattr('policy.scene_trace._SCENE_BATCH_ATTENTION_CELLS', 1)
    scenes = [_array_scene_with_entities(40), _array_scene_with_entities(3)]
    assert _scene_batches(scenes, summary_tokens=2, heads=4) == ((1,), (0,))


def test_scene_batches_cross_previous_power_of_two_boundary_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr('policy.scene_trace._SCENE_BATCH_ENTITY_SLOTS', 8192)
    monkeypatch.setattr('policy.scene_trace._SCENE_BATCH_ATTENTION_CELLS', 4_194_304)
    scenes = [_array_scene_with_entities(128), _array_scene_with_entities(129)]
    assert _scene_batches(scenes, summary_tokens=2, heads=2) == ((0, 1),)


def test_scene_batches_stably_sort_and_cover_all_indices() -> None:
    counts = (8, 2, 4, 2, 8, 4)
    scenes = [_array_scene_with_entities(count) for count in counts]
    batches = _scene_batches(scenes)
    flattened = [index for batch in batches for index in batch]
    assert flattened == sorted(range(len(counts)), key=counts.__getitem__)


def test_scene_batches_budget_physical_padding_and_keep_oversized_singletons() -> None:
    # Two six-entity Scenes have 23 real tokens but execute 32-token buckets
    # (14 block headers, one map header, and two summary tokens).
    scenes = [_array_scene_with_entities(6)] * 2
    assert _scene_batches(scenes, summary_tokens=2, heads=2,
                          entity_slots=30, attention_cells=4096) == ((0, 1),)
    assert _scene_batches(scenes, summary_tokens=2, heads=2,
                          entity_slots=29, attention_cells=4096) == ((0,), (1,))
    assert _scene_batches(scenes, summary_tokens=2, heads=2,
                          entity_slots=30, attention_cells=4095) == ((0,), (1,))


@pytest.mark.parametrize('amp', [False, True])
@pytest.mark.parametrize('checkpointed', [False, True])
def test_scene_padding_preserves_full_supervision_and_all_parameter_gradients(
    amp: bool, checkpointed: bool,
) -> None:
    rows = _examples()
    model, _ = _models(rows)
    reference = deepcopy(model)
    model.set_activation_checkpointing(checkpointed)
    reference.set_activation_checkpointing(checkpointed)
    unpadded = reference.scene.forward_arrays

    def without_padding(inputs: Sequence[ArraySceneInput], *,
                        padded_entities: int | None = None,
                        layouts: Sequence[OwnerLayout] | None = None) -> SceneVectors:
        return unpadded(inputs, layouts=layouts)

    with torch.autocast('cpu', dtype=torch.bfloat16) if amp else nullcontext():
        actual = model.supervise(model.encode(rows))
        with patch.object(reference.scene, 'forward_arrays', side_effect=without_padding):
            expected = reference.supervise(reference.encode(rows))
    assert actual.choices == expected.choices
    assert actual.scores.tokens == expected.scores.tokens
    assert actual.action_count == expected.action_count
    assert actual.value_count == expected.value_count
    assert actual.value_position_count == expected.value_position_count
    torch.testing.assert_close(actual.targets, expected.targets, rtol=0, atol=0)
    tolerance = dict(rtol=0.02, atol=0.003) if amp else dict(rtol=3e-5, atol=3e-6)
    torch.testing.assert_close(actual.scores.logits, expected.scores.logits, **tolerance)
    torch.testing.assert_close(actual.loss, expected.loss, **tolerance)
    torch.testing.assert_close(actual.value_loss, expected.value_loss, **tolerance)
    gradients = torch.autograd.grad(actual.loss + actual.value_loss, tuple(model.parameters()),
                                    allow_unused=True)
    original = torch.autograd.grad(expected.loss + expected.value_loss,
                                   tuple(reference.parameters()), allow_unused=True)
    for (name, _), gradient, old in zip(model.named_parameters(), gradients, original, strict=True):
        assert (gradient is None) == (old is None), name
        if gradient is not None and old is not None:
            torch.testing.assert_close(gradient, old, **tolerance,
                                       msg=lambda message: f'{name}: {message}')

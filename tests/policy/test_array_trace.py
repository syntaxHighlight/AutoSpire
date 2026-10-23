"""Array-backed inputs preserve Scene/Trace behavior without rebuilding scenes."""

import copy
import json
from collections.abc import Sequence
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from encoding.arrays import ArraySceneInput
from encoding.owner_layout import OwnerLayout, prepare_owner_layout
from encoding.prepared import PreparedSceneInput
from encoding.scene_encoder import SceneVectors
from encoding.scene_input import BLOCK_ORDER, SceneInput, SceneInputAdapter
from encoding.tensors import Vocabulary
from game.action_structure import ActionStructure
from game.actions import ActionSpace, CardSelection
from game.observation import Entity, ObservationAdapter, ProtocolError, Relation, integer
from policy.scene_trace import (
    _SCENE_BATCH_ATTENTION_CELLS,
    _SCENE_BATCH_ENTITY_SLOTS,
    _SCENE_BATCH_SIZE,
    ArrayTraceStep,
    PolicyStep,
    SceneTraceConfig,
    SceneTracePolicy,
    TraceMemory,
    TraceStep,
    _map_version,
    _scene_batches,
    array_trace_step,
    scene_reference_table,
)
from tests.policy.test_scene_trace import examples


def _step(name: str = 'card-selection') -> TraceStep:
    raw = json.loads((Path(__file__).parents[1] / f'fixtures/protocol/{name}.json').read_text())
    state = raw['state'] if name == 'terminal' else raw['before']
    return TraceStep(ObservationAdapter(game_build='24724944', ascension=0).encode(state),
                     ActionSpace.from_response(state),
                     None if name == 'terminal' else tuple(raw['action']))


def _larger(step: TraceStep, count: int) -> TraceStep:
    card = next(e for e in step.observation.entities if e.entity_type == 'card')
    cards = tuple(replace(card, ref=f'array-extra-card-{i}') for i in range(count))
    return replace(step, observation=replace(step.observation,
                                            entities=(*step.observation.entities, *cards)))


def _trajectories() -> tuple[tuple[TraceStep, ...], ...]:
    mapped = _step('map')
    dynamic = replace(mapped, observation=replace(mapped.observation, entities=tuple(
        replace(e, numbers={**e.numbers, 'visited': integer(1), 'current': integer(1)})
        if e.entity_type == 'map_node' else e for e in mapped.observation.entities
    )))
    topology = replace(mapped, observation=replace(mapped.observation, entities=tuple(
        replace(e, categories={**e.categories, 'kind': 'changed-visible-map-kind'})
        if e.entity_type == 'map_node' else e for e in mapped.observation.entities
    )))
    step = _step()
    map_refs = {e.ref for e in step.observation.entities if e.entity_type == 'map_node'}
    absent = replace(step, observation=replace(
        step.observation, entities=tuple(e for e in step.observation.entities if e.ref not in map_refs),
        relations=tuple(r for r in step.observation.relations
                        if r.source not in map_refs and r.target not in map_refs)))
    power = Entity('array-power', 'power',
                   {'kind': 'POWER.TEST', 'stack_type': 'counter', 'power_type': 'buff'},
                   {'amount': integer(1)})
    attribute = Entity('array-attribute', 'attribute', {'kind': 'strength', 'source': 'instance'},
                       {'amount': integer(2)})
    attached = TraceStep(replace(
        step.observation, entities=(*step.observation.entities, power, attribute),
        relations=(*step.observation.relations, Relation(power.ref, 'effect_of', 'player'),
                   Relation(attribute.ref, 'attribute_of', power.ref))),
        ActionSpace('array-attached', {}, CardSelection({power.ref: 0, attribute.ref: 1}, 0, 1)),
        ('select_cards', attribute.ref, 'finish'))
    observations, spaces, actions = examples()
    return ((mapped, dynamic, absent, mapped, topology, attached, _step('terminal')),
            (_larger(step, 70), step),
            *((TraceStep(o, s, a),) for o, s, a in zip(observations, spaces, actions, strict=True)))


def _policy(trajectories: Sequence[Sequence[TraceStep]], loops: int = 1) -> SceneTracePolicy:
    torch.manual_seed(19)
    torch.set_num_threads(2)
    return SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([s.observation for t in trajectories for s in t]),
        dimension=16, heads=2, scene_layers=2, trace_layers=1, summary_tokens=2,
        scene_loops=loops, trace_loops=loops,
    ))


def _assert_memory(actual: TraceMemory, expected: TraceMemory) -> None:
    assert actual.scene_indices == expected.scene_indices
    assert actual.references == expected.references
    assert actual.scene_types == expected.scene_types
    torch.testing.assert_close(actual.summaries, expected.summaries, atol=2e-6, rtol=2e-5)
    for values, reference in ((actual.maps, expected.maps), (actual.objects, expected.objects)):
        for value, other in zip(values, reference, strict=True):
            torch.testing.assert_close(value, other, atol=2e-6, rtol=2e-5)


def _assert_action(model: SceneTracePolicy, reference: SceneTracePolicy,
                   memory: TraceMemory, expected: TraceMemory,
                   action: tuple[str, ...], other: tuple[str, ...]) -> None:
    space = memory.trajectories[0][-1].space
    if space.terminal:
        assert action == other == ()
        return
    space.command(action, revision=space.revision)
    if action == other:
        return
    # Identical fixture cards can tie exactly. Separate padded batches change
    # float32 reductions, so compare the chosen maximum and logits at each
    # prefix rather than requiring an identical tie break between equal cards.
    for j, token in enumerate(action):
        scores = model.score(memory, [action[:j]], [space])
        baseline = reference.score(expected, [action[:j]], [space])
        assert scores.tokens == baseline.tokens
        torch.testing.assert_close(scores.logits, baseline.logits, atol=2e-6, rtol=2e-5)
        index = baseline.tokens[0].index(token)
        torch.testing.assert_close(baseline.logits[0, index], baseline.logits[0].max(),
                                   atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('loops', [1, 2])
def test_array_and_mixed_batches_match_raw_outputs_loss_and_all_gradients(
    mixed: bool, loops: int,
) -> None:
    trajectories = _trajectories()
    model = _policy(trajectories, loops)
    reference = copy.deepcopy(model)
    inputs: list[list[PolicyStep]] = [
        [step if mixed and (b + t) % 2 else array_trace_step(step, model.vocabulary)
         for t, step in enumerate(trajectory)] for b, trajectory in enumerate(trajectories)]
    memory, expected = model.encode(inputs), reference.encode(trajectories)
    _assert_memory(memory, expected)
    actual, other = model.supervise(memory), reference.supervise(expected)
    assert actual.choices == other.choices
    assert actual.scores.tokens == other.scores.tokens
    assert actual.action_count == other.action_count
    torch.testing.assert_close(actual.targets, other.targets)
    torch.testing.assert_close(actual.scores.logits, other.scores.logits, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual.loss, other.loss, atol=2e-6, rtol=2e-5)
    torch.autograd.backward(actual.loss)
    torch.autograd.backward(other.loss)
    for (name, parameter), (other_name, other_parameter) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True,
    ):
        assert name == other_name
        if parameter.grad is None or other_parameter.grad is None:
            assert parameter.grad is None and other_parameter.grad is None, name
        else:
            torch.testing.assert_close(parameter.grad, other_parameter.grad, atol=3e-6, rtol=2e-4,
                                       msg=lambda message: f'{name}: {message}')
    model.eval()
    reference.eval()
    spaces = [t[-1].space for t in trajectories]
    decoded, other_decoded = model.act(memory, spaces), reference.act(expected, spaces)
    for b, (action, other_action) in enumerate(zip(decoded, other_decoded, strict=True)):
        _assert_action(model, reference, memory.prefix(b, len(trajectories[b])),
                       expected.prefix(b, len(trajectories[b])), action, other_action)
    other_trajectory = reference.act_trajectory(expected)
    for use_cache in (False, True):
        predicted = model.act_trajectory(memory, use_cache=use_cache)
        for t, (action, other_action) in enumerate(zip(predicted, other_trajectory, strict=True)):
            _assert_action(model, reference, memory.prefix(0, t + 1), expected.prefix(0, t + 1),
                           action, other_action)
    for b, trajectory in enumerate(trajectories):
        if trajectory[-1].space.terminal:
            continue
        scores = model.score(memory.prefix(b, len(trajectory)), [()], [trajectory[-1].space])
        other_scores = reference.score(expected.prefix(b, len(trajectory)), [()],
                                       [trajectory[-1].space])
        assert scores.tokens == other_scores.tokens
        torch.testing.assert_close(scores.logits, other_scores.logits, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('prepared', [False, True])
def test_conversion_reuses_bound_supervision_and_converts_scene_once(prepared: bool) -> None:
    raw = _step('map')
    vocabulary = Vocabulary.from_observations([raw.observation])
    scene = SceneInputAdapter().encode(raw.observation)
    structure = raw.space.structure
    assert raw.action is not None
    demonstration = structure.align_demonstration(raw.action)
    step = replace(raw, scene=scene, structure=structure, demonstration=demonstration,
                   reference_table=scene_reference_table(scene),
                   prepared=PreparedSceneInput.from_scene(scene, vocabulary) if prepared else None)
    constructor = 'from_prepared' if prepared else 'from_scene'
    with patch.object(ArraySceneInput, constructor,
                      wraps=getattr(ArraySceneInput, constructor)) as convert:
        converted = array_trace_step(step, vocabulary)
    convert.assert_called_once()
    assert converted.space is step.space
    assert converted.structure is structure
    assert converted.demonstration is demonstration
    assert converted.reference_table == step.reference_table
    assert converted.map_version == _map_version(raw.observation)
    assert not hasattr(converted, 'observation') and not hasattr(converted, 'scene')
    with pytest.raises(FrozenInstanceError):
        setattr(converted, 'map_version', None)


def test_conversion_remaps_global_prepared_input_to_stage_vocabulary() -> None:
    step = _step()
    model = _policy([[step]])
    vocabulary = model.vocabulary
    # Extra globally observed symbols shift both category and relation IDs.
    global_vocabulary = replace(
        vocabulary, categories={**vocabulary.categories, 'card:kind': (
            'CARD.000_GLOBAL_ONLY', *vocabulary.categories['card:kind'])},
        relations=('000-global-only-relation', *vocabulary.relations))
    scene = SceneInputAdapter().encode(step.observation)
    prepared = PreparedSceneInput.from_scene(scene, global_vocabulary)
    expected_arrays = ArraySceneInput.from_scene(scene, vocabulary)
    assert prepared.vocabulary_fingerprint != vocabulary.fingerprint()
    assert any(not torch.equal(torch.tensor(group.categories), expected_arrays.groups[kind].categories)
               for kind, group in prepared.groups.items())
    assert not torch.equal(torch.tensor(prepared.relations), expected_arrays.relations)
    with patch.object(ArraySceneInput, 'from_prepared',
                      side_effect=AssertionError('global IDs cannot be reused in a local vocabulary')):
        converted = array_trace_step(replace(step, scene=scene, prepared=prepared), vocabulary)
    assert converted.array_scene.vocabulary_fingerprint == vocabulary.fingerprint()
    for kind, group in expected_arrays.groups.items():
        torch.testing.assert_close(converted.array_scene.groups[kind].categories, group.categories)
    torch.testing.assert_close(converted.array_scene.relations, expected_arrays.relations)
    memory, raw_memory = model.encode([[converted]]), model.encode([[step]])
    _assert_memory(memory, raw_memory)
    actual, expected = model.supervise(memory), model.supervise(raw_memory)
    assert actual.scores.tokens == expected.scores.tokens
    torch.testing.assert_close(actual.scores.logits, expected.scores.logits)
    torch.testing.assert_close(actual.loss, expected.loss)


def test_array_encoding_and_supervision_do_not_rebuild_or_realign_inputs() -> None:
    trajectory = _trajectories()[0]
    model = _policy([trajectory])
    arrays = [array_trace_step(step, model.vocabulary) for step in trajectory]
    with (patch.object(SceneInputAdapter, 'encode', side_effect=AssertionError('scene rebuild')),
          patch.object(SceneInput, 'to_dict', side_effect=AssertionError('scene hash')),
          patch.object(PreparedSceneInput, 'from_scene', side_effect=AssertionError('preparation')),
          patch.object(PreparedSceneInput, 'validate_scene', side_effect=AssertionError('validation')),
          patch.object(ActionStructure, 'align_demonstration', side_effect=AssertionError('alignment')),
          patch('policy.scene_trace.scene_reference_table', side_effect=AssertionError('layout')),
          patch('policy.scene_trace._map_version', side_effect=AssertionError('map rebuild'))):
        for _ in range(2):
            memory = model.encode([arrays])
            assert memory.trajectories[0][:-1] == tuple(arrays[:-1])
            assert memory.trajectories[0][-1].space.terminal
            assert memory.trajectories[0][-1].terminal_outcome in (0.0, 1.0)
            assert torch.isfinite(model.loss(memory))
        model.eval()
        assert model.act_trajectory(memory) == model.act_trajectory(memory, use_cache=False)
        version = None
        chunks = []
        for i, step in enumerate(arrays):
            if not step.space.terminal:
                vectors, version = model._scene_inputs(memory, memory.scene_indices[0][i], step, version)
                chunks.append(len(vectors))
        assert chunks[:5] == [1, 1, 1, 1, 1]


def test_array_buckets_obey_full_entity_and_attention_budgets() -> None:
    small = _step()
    large = _larger(small, 180)
    model = _policy([(small, large)])
    arrays = [array_trace_step(step, model.vocabulary) for step in (small, large)] * 34
    array_scenes = [step.array_scene for step in arrays]
    layouts = [prepare_owner_layout(step.array_scene, model.vocabulary,
                                   referenced_refs=step.structure.references,
                                   owner_slots=model.policy_config.owner_slots) for step in arrays]
    counts = [layout.interaction_count for layout in layouts]
    scenes = [SceneInputAdapter().encode(step.observation) for step in (small, large)] * 34
    assert _scene_batches(array_scenes, summary_tokens=2, heads=2, counts=counts) == _scene_batches(
        scenes, summary_tokens=2, heads=2, counts=counts)
    batches: list[tuple[int, int, int]] = []
    original = model.scene.forward_arrays

    def capture(inputs: Sequence[ArraySceneInput], *,
                padded_entities: int | None = None,
                layouts: Sequence[OwnerLayout] | None = None) -> SceneVectors:
        assert layouts is not None
        entities = (max(layout.interaction_count for layout in layouts)
                    if padded_entities is None else padded_entities)
        assert all(layout.interaction_count <= entities for layout in layouts)
        batches.append((len(inputs), entities, entities + len(BLOCK_ORDER) + 1 + 2))
        return original(inputs, padded_entities=padded_entities, layouts=layouts)

    with (patch.object(model.scene, 'forward_arrays', side_effect=capture),
          patch.object(model, '_encode_scene_batch', side_effect=AssertionError('legacy encode')),
          torch.no_grad()):
        memory = model.encode([arrays])
    assert sum(size for size, _, _ in batches) == len(arrays)
    assert all(size <= _SCENE_BATCH_SIZE for size, _, _ in batches)
    assert all(size * entities <= _SCENE_BATCH_ENTITY_SLOTS for size, entities, _ in batches)
    assert all(size == 1 or size * model.policy_config.heads * tokens**2
               <= _SCENE_BATCH_ATTENTION_CELLS for size, _, tokens in batches)
    assert [len(objects) for objects in memory.objects] == [len(refs) for refs in memory.references]
    for item, layout, refs, step in zip(array_scenes, layouts, memory.references, arrays, strict=True):
        assert set(refs) <= set(item.references)
        assert set(layout.record_references + layout.attachment_references) <= set(refs)
        assert not {item.references[i] for i in layout.field_indices} & set(refs)
        assert set(step.structure.references) <= set(refs)


def test_mixed_raw_and_array_batches_have_the_same_public_scores() -> None:
    step = _step()
    model = _policy([[step]])
    arrays = array_trace_step(step, model.vocabulary)
    memory = model.encode([[arrays, step, arrays, step]])
    reference = model.encode([[step] * 4])
    assert memory.scene_indices == ((0, 1, 2, 3),)
    assert isinstance(memory.trajectories[0][0], ArrayTraceStep)
    assert isinstance(memory.trajectories[0][1], TraceStep)
    actual, expected = model.supervise(memory), model.supervise(reference)
    assert actual.scores.tokens == expected.scores.tokens
    torch.testing.assert_close(actual.scores.logits, expected.scores.logits)
    torch.testing.assert_close(actual.loss, expected.loss)


def test_array_limits_legal_prefixes_and_trajectory_boundaries_are_retained() -> None:
    step = _step()
    model = _policy([[step]])
    arrays = array_trace_step(step, model.vocabulary)
    with pytest.raises(ProtocolError, match='empty trajectory'):
        model.encode([[]])
    with pytest.raises(ProtocolError, match='completed actions'):
        model.encode([[replace(arrays, action=None), arrays]])
    limited = SceneTracePolicy(replace(model.policy_config, max_entities=1))
    with pytest.raises(ProtocolError, match='entity resource limit'):
        limited.encode([[arrays]])
    memory = model.encode([[arrays]])
    with pytest.raises(ProtocolError, match='illegal action prefix'):
        model.score(memory, [('select_cards', 'missing-entity')], [step.space])
    with pytest.raises(ProtocolError, match='does not match'):
        model.score(memory, [()], [replace(step.space, revision='other')])
    terminal = _step('terminal')
    terminal_model = _policy([[step, terminal]])
    end = array_trace_step(terminal, terminal_model.vocabulary)
    with pytest.raises(ProtocolError, match='terminal observation'):
        terminal_model.encode([[end, arrays]])
    unlabelled = replace(arrays, action=None, demonstration=None)
    terminal_model.eval()
    terminal_memory = terminal_model.encode([[end]])
    assert terminal_model.act(terminal_memory, [end.space]) == [()]
    assert torch.isfinite(terminal_model.loss(terminal_memory))
    model.eval()
    assert model.act(model.encode([[unlabelled]]), [step.space]) == model.act(memory, [step.space])


def test_conversion_validates_legacy_bindings_at_the_input_boundary() -> None:
    step = _step()
    vocabulary = Vocabulary.from_observations([step.observation])
    with pytest.raises(ProtocolError, match='reference table'):
        array_trace_step(replace(step, reference_table=('wrong-layout',)), vocabulary)
    with pytest.raises(ProtocolError, match='illegal action prefix'):
        array_trace_step(replace(step, action=('select_cards', 'missing-entity')), vocabulary)

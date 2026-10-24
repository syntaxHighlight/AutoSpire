"""Real field -> Scene -> Trace -> both heads, including current object bypass."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor

from encoding.tensors import PROTOCOL_CATEGORIES, PROTOCOL_RELATIONS, Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter, ProtocolError, integer
from policy.complete_action import CompleteAction
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep
from training.model_graph import _example, _ModelGraph, export_model_graph


def _policy(*, action_dimension: int = 0, value_dimension: int = 0,
            trace_width: int = 0) -> SceneTracePolicy:
    torch.manual_seed(7)
    vocabulary = Vocabulary({
        **PROTOCOL_CATEGORIES,
        'context:room_type': ('Monster',),
        'player:kind': ('CHARACTER.IRONCLAD',),
        'map_node:kind': ('monster',),
    }, PROTOCOL_RELATIONS)
    return SceneTracePolicy(SceneTraceConfig(
        vocabulary, dimension=8, heads=2, scene_layers=2, trace_layers=1,
        summary_tokens=2, scene_loops=2, trace_loops=2, max_trace_tokens=64,
        action_head_dimension=action_dimension, value_head_dimension=value_dimension,
        trace_width=trace_width,
    )).eval()


def _reference(model: SceneTracePolicy, example: tuple[TraceStep, ...]
               ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Independent policy path, with dense pre-grammar scores as a reference."""
    memory = model.encode([example])
    hidden, _ = model._sequence(memory, [()])
    context = hidden[0, -1]
    operation = model._conditioned_query(memory, len(example) - 1, context, ())
    head = model.action_head
    step = example[-1]
    assert step.action is not None
    action = CompleteAction.from_tokens(step.action, step.space.structure)
    prefix: tuple[str, ...] = (action.operation,)
    rows = []
    for item in action.references or (None,):
        query = model._conditioned_query(memory, len(example) - 1, context, prefix)
        rows.append(head.scores(query, head.objects(memory.objects[-1])))
        if item is not None:
            prefix = (*prefix, item.reference)
        if action.operation == 'select_cards':
            break
    value_logits = model.value_head(hidden[0])
    probabilities = value_logits.float().sigmoid()
    return (head.scores(operation, head.operations.weight)[None], torch.stack(rows), value_logits,
            probabilities.mean(-1), probabilities.var(-1, correction=0))


@pytest.mark.parametrize('action_dimension,value_dimension,trace_width',
                         [(0, 0, 0), (8, 4, 0), (8, 4, 32)])
def test_export_reloads_matches_policy_and_preserves_caller(
    tmp_path: Path, action_dimension: int, value_dimension: int, trace_width: int,
) -> None:
    model = _policy(action_dimension=action_dimension, value_dimension=value_dimension,
                    trace_width=trace_width).train()
    with torch.no_grad():
        model.value_head.output.weight.zero_()
        model.value_head.output.bias.copy_(torch.tensor([0.1, 0.2, 0.8, 0.9]).logit())
    # Mixed submodule modes must also survive export.
    model.trace.eval()
    modes = [module.training for module in model.modules()]
    original_weights = {key: value.clone() for key, value in model.state_dict().items()}
    destination = export_model_graph(model, tmp_path / 'model-graph')
    assert destination == tmp_path / 'model-graph' / 'scene-trace.pt2'
    assert modes == [module.training for module in model.modules()]
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, original_weights[key], rtol=0, atol=0)

    program = torch.export.load(destination)
    assert program.example_inputs is not None
    args, kwargs = program.example_inputs
    with torch.no_grad():
        actual = program.module()(*args, **kwargs)
        expected = _reference(model.eval(), _example(model))
    for original, exported in zip(expected, actual, strict=True):
        torch.testing.assert_close(original, exported)
    assert actual[2].shape == (3, 4)
    torch.testing.assert_close(actual[3], torch.full((3,), 0.5))
    torch.testing.assert_close(actual[4], torch.full((3,), 0.125))

    metadata = json.loads(destination.with_suffix('.json').read_text())
    assert metadata['unique_parameter_count'] == sum(p.numel() for p in model.parameters())
    assert metadata['config'] == json.loads(json.dumps(model.policy_config.to_dict()))
    assert metadata['vocabulary_fingerprint'] == model.vocabulary.fingerprint()
    assert metadata['scene_count'] == 2
    assert metadata['entity_kinds'] == ['context', 'map_node', 'player']
    assert 'not general inference' in metadata['purpose']
    assert metadata['outputs'] == ['operation_logits', 'current_scene_object_logits',
                                   'scene_action_value_logits', 'value_probability_mean',
                                   'value_probability_variance']
    assert metadata['value_outputs_per_position'] == 4
    assert any('Crystal-sphere scenes' in limitation for limitation in metadata['limitations'])


@pytest.mark.parametrize('action_dimension,value_dimension', [(0, 0), (8, 4)])
def test_changed_fields_reach_both_heads_after_disk_reload(
    tmp_path: Path, action_dimension: int, value_dimension: int,
) -> None:
    model = _policy(action_dimension=action_dimension, value_dimension=value_dimension)
    example = _example(model)
    # Change only the current observation, keeping the history and layout fixed.
    current = example[-1]
    changed = (*example[:-1], replace(current, observation=replace(
        current.observation, entities=tuple(
            replace(entity, numbers={**entity.numbers, 'hp': integer(5)})
            if entity.entity_type == 'player' else entity
            for entity in current.observation.entities))))
    path = export_model_graph(model, tmp_path / 'policy.pt2', example=example)
    program = torch.export.load(path)
    loaded = program.module()
    with torch.no_grad():
        original = loaded(_ModelGraph(model, example).inputs)
        modified = loaded(_ModelGraph(model, changed).inputs)
        expected = _reference(model, changed)
    for index, (baseline, actual, reference) in enumerate(zip(original, modified, expected, strict=True)):
        if index < 3:
            assert not torch.allclose(baseline, actual, atol=1e-7, rtol=1e-7)
        torch.testing.assert_close(actual, reference)


def test_graph_preserves_summary_trace_and_scene_pointer_paths(tmp_path: Path) -> None:
    program = torch.export.load(export_model_graph(_policy(), tmp_path))
    # Use the actual exported graph topology, not parameter names alone: the
    # pointer-key branch must descend from fields + Scene without passing Trace.
    nodes = list(program.graph.nodes)
    assert any(node.name.startswith('scene_interaction_layers_0_') for node in nodes)
    assert any(node.name.startswith('trace_layers_0_') for node in nodes)
    assert any(node.meta.get('stack_trace') for node in nodes if node.op == 'call_function')
    assert [spec.arg.name for spec in program.graph_signature.output_specs] == [
        'operation_logits', 'current_scene_object_logits', 'scene_action_value_logits',
        'value_probability_mean', 'value_probability_variance']
    pointers = next(node for node in nodes
                    if node.op == 'placeholder' and node.target == 'p_policy_action_head_score_key_weight')

    def ancestors(node: torch.fx.Node) -> set[torch.fx.Node]:
        found: set[torch.fx.Node] = set()
        pending = list(node.all_input_nodes)
        while pending:
            parent = pending.pop()
            if parent not in found:
                found.add(parent)
                pending.extend(parent.all_input_nodes)
        return found

    output = next(node for node in nodes if node.op == 'output')
    output_sources = ancestors(output)
    key_projection = next(node for node in pointers.users if node in output_sources
                          and any('interaction' in str(source.meta.get('nn_module_stack', {}))
                                  for source in ancestors(node)))
    key_sources = ancestors(key_projection)
    assert any(node.op == 'placeholder' and 'player__hp__quantity' in str(node.target)
               for node in key_sources)
    assert any('interaction' in str(node.meta.get('nn_module_stack', {})) for node in key_sources)
    assert not any('policy.trace' in str(node.meta.get('nn_module_stack', {}))
                   for node in key_sources)
    assert key_projection in output_sources
    assert any('policy.trace' in str(node.meta.get('nn_module_stack', {}))
               for node in output_sources)
    assert any('policy.action_encoder' in str(node.meta.get('nn_module_stack', {}))
               for node in output_sources)
    used_parameters = {str(node.target) for node in output_sources if node.op == 'placeholder'}
    for name in ('action_encoder', 'action_head_objects', 'action_head_score_key',
                 'action_head_score_query', 'action_head_condition', 'value_head'):
        assert any(name in parameter for parameter in used_parameters)


def test_missing_example_category_fails_without_changing_vocabulary(tmp_path: Path) -> None:
    model = _policy()
    # A protocol/catalog-only model may not contain scene-specific categories.
    model.vocabulary.categories.pop('map_node:kind')
    fingerprint = model.vocabulary.fingerprint()
    with pytest.raises(ProtocolError, match='pass example='):
        export_model_graph(model, tmp_path)
    assert model.vocabulary.fingerprint() == fingerprint
    assert not (tmp_path / 'scene-trace.pt2').exists()


def test_export_preserves_source_conditioned_target_queries(tmp_path: Path) -> None:
    fixture = Path(__file__).parents[1] / 'fixtures/protocol/combat-extended.json'
    raw = json.loads(fixture.read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    sources = [entity.ref for entity in observation.entities if entity.entity_type == 'card'][:2]
    targets = [entity.ref for entity in observation.entities if entity.entity_type == 'enemy'][:2]
    first_source, second_source = sources
    target = targets[0]
    observation = replace(observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'cost': integer(9)})
        if entity.ref == second_source else entity for entity in observation.entities))
    space = ActionSpace('export-target-query', {
        ('play_card', source, destination): {'cmd': 'action', 'action': 'play_card',
                                           'args': {'card': source, 'target': destination}}
        for source in sources for destination in targets})
    step = TraceStep(observation, space, ('play_card', first_source, target))
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([step.observation]), dimension=8, heads=2,
        scene_layers=1, trace_layers=1, summary_tokens=2)).eval()
    example = (step, step)
    program = torch.export.load(export_model_graph(model, tmp_path, example=example))
    with torch.no_grad():
        actual = program.module()(_ModelGraph(model, example).inputs)
        expected = _reference(model, example)
        changed = _reference(model, (step, replace(
            step, action=('play_card', second_source, target))))
    for exported, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(exported, reference)
    assert actual[1].shape[0] == 2
    torch.testing.assert_close(expected[1][0], changed[1][0])
    assert not torch.allclose(expected[1][1], changed[1][1], atol=1e-6, rtol=1e-6)


def test_invalid_destination_and_empty_example_are_rejected(tmp_path: Path) -> None:
    model = _policy()
    with pytest.raises(ValueError, match='directory or a .pt2'):
        export_model_graph(model, tmp_path / 'model.onnx')
    with pytest.raises(ValueError, match='nonterminal final decision'):
        export_model_graph(model, tmp_path, example=[])


@pytest.mark.parametrize('placement', ['only', 'history', 'current'])
def test_crystal_examples_are_rejected_before_exporting_an_incorrect_graph(
    tmp_path: Path, placement: str,
) -> None:
    from tests.policy.test_crystal_policy import crystal_step
    from tests.policy.test_scene_trace import example

    crystal, ordinary = crystal_step(), example()
    steps = ((crystal,) if placement == 'only' else
             (crystal, ordinary) if placement == 'history' else (ordinary, crystal))
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([step.observation for step in steps]),
        dimension=8, heads=2, scene_layers=1, trace_layers=1, summary_tokens=2,
    )).eval()
    destination = tmp_path / 'unsupported-graph'
    with pytest.raises(ProtocolError, match='does not support crystal'):
        export_model_graph(model, destination, example=steps)
    assert not destination.exists()

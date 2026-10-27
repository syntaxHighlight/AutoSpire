"""Diagram references and configuration must remain faithful without running policy."""

import base64
import copy
import json
from pathlib import Path

import pytest
import torch

from encoding.tensors import Vocabulary
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy
from training.model_overview import export_model_overview


def _record(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    assert all(isinstance(key, str) for key in value)
    return {key: item for key, item in value.items()}


def _records(value: object) -> list[dict[str, object]]:
    assert isinstance(value, list)
    return [_record(item) for item in value]


def _strings(value: object) -> list[str]:
    assert isinstance(value, list)
    assert all(isinstance(item, str) for item in value)
    return [str(item) for item in value]


def _integer(value: object) -> int:
    assert isinstance(value, int)
    return value


def _load(path: Path) -> dict[str, object]:
    return _record(json.loads(path.read_text()))


def _operation(node: dict[str, object]) -> str:
    details = {item['key']: item['value'] for item in _records(node['metadata_props'])}
    return str(details['operation'])


def _attributes(node: dict[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}
    for attr in _records(node['attribute']):
        if attr['type'] == 'STRING':
            assert isinstance(attr['s'], str)
            result[str(attr['name'])] = base64.b64decode(attr['s'], validate=True).decode()
        else:
            result[str(attr['name'])] = attr.get('i', attr.get('f'))
    return result


@pytest.mark.parametrize('dimension,summaries,loops,ffn', [(8, 2, 1, 0), (12, 3, 3, 48)])
@pytest.mark.parametrize('backend', ['sdpa', 'gdn2'])
def test_hierarchy_references_shapes_and_real_shared_stack(
    tmp_path: Path, dimension: int, summaries: int, loops: int, ffn: int, backend: str,
) -> None:
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations(()), dimension=dimension, heads=2, trace_heads=2,
        scene_layers=2, trace_layers=3, summary_tokens=summaries,
        scene_loops=loops, trace_loops=loops + 1,
        scene_ffn_dimension=ffn, trace_ffn_dimension=ffn * 2,
        trace_backend=backend,
    ))
    document = _load(export_model_overview(model, tmp_path))
    graph = _record(document['graph'])
    functions = {str(func['name']): func for func in _records(document['functions'])}
    nodes = _records(graph['node'])
    calls = {_operation(node): node for node in nodes if node['domain'] == 'autospire.diagram'}
    sources = {_operation(node): node for node in nodes if node['domain'] != 'autospire.diagram'}
    assert set(calls) == set(functions) - {'CrystalChannels'} == {
        'Scene', 'SummaryConcat', 'CompleteAction', 'HistoryAssembly',
        'Trace', 'ConditionalAction', 'SharedValue',
    }
    source_outputs = {
        'FieldTables': 'field_tables', 'BlockTables': 'block_tables',
        'SummaryQueries': 'summary_queries', 'SubjectTables': 'subject_tables',
        'OperationTable': 'operation_table', 'ActionRoles': 'action_role_table',
        'QueryRoles': 'query_role_table',
    }
    assert set(sources) == set(source_outputs)
    for name, output in source_outputs.items():
        assert sources[name]['input'] == []
        assert sources[name]['output'] == [output]
    assert [value['name'] for value in _records(graph['input'])] == [
        'category_ids', 'numeric_fields', 'block_status', 'entity_valid', 'relations',
        'action_layout', 'prefix_layout',
    ]

    # Validate SSA closure, call arity and live edges in every scope, including
    # module expansion. This catches broken Netron navigation and false bypasses.
    for scope in [graph, *functions.values()]:
        is_main = scope is graph
        inputs = ([str(item['name']) for item in _records(scope['input'])] if is_main
                  else _strings(scope['input']))
        outputs = ([str(item['name']) for item in _records(scope['output'])] if is_main
                   else _strings(scope['output']))
        available = set(inputs)
        used = set(outputs)
        for node in _records(scope['node']):
            node_inputs, node_outputs = _strings(node['input']), _strings(node['output'])
            assert set(node_inputs) <= available
            assert not set(node_outputs) & available
            available.update(node_outputs)
            used.update(node_inputs)
            if node['domain'] == 'autospire.diagram':
                function = functions[str(node['op_type'])]
                assert len(node_inputs) == len(_strings(function['input']))
                assert len(node_outputs) == len(_strings(function['output']))
            _attributes(node)  # STRING attributes must be valid base64 for JsonReader.
        assert set(outputs) <= available
        assert available <= used
        assert 'not executable ONNX' in str(scope['doc_string'])

    for name, stack, layer_count, repeat_count, gate in [
        ('Scene', model.scene.interaction.layers, 2, loops, 'linear1'),
        ('Trace', model.trace.layers, 3, loops + 1, 'mlp.gate_proj'),
    ]:
        nodes = _records(functions[name]['node'])
        shared = [node for node in nodes if node['op_type'] == 'SharedStack']
        assert len(shared) == 1  # Repetition must not fabricate independent parameters.
        attrs = _attributes(shared[0])
        assert attrs['unique_layers'] == layer_count
        assert attrs['loops'] == repeat_count
        details = {item['key']: item['value'] for item in _records(shared[0]['metadata_props'])}
        assert details['effective_layer_evaluations'] == str(layer_count * repeat_count)
        assert attrs['unique_parameters'] == sum(p.numel() for p in stack.parameters())
        assert json.loads(str(attrs['ffn_dimensions'])) == [
            layer.get_submodule(gate).get_parameter('weight').shape[0] for layer in stack]

    shapes = {str(value['name']): [dim.get('dim_value', dim.get('dim_param')) for dim in
              _records(_record(_record(_record(value['type'])['tensor_type'])['shape'])['dim'])]
              for value in _records(graph['value_info'])}
    assert shapes['summaries'] == ['S', summaries, dimension]
    assert shapes['summary_tokens'] == ['S', 1, dimension * summaries]
    assert shapes['hidden'] == ['Q', dimension * summaries]
    assert shapes['summary_queries'] == [summaries, dimension]
    assert shapes['operation_table'] == list(model.action_head.operations.weight.shape)
    assert shapes['action_role_table'] == list(model.action_encoder.roles.weight.shape)
    assert 'relation_table' not in shapes
    assert 'field_tables' not in shapes and 'block_tables' not in shapes
    for name, shape in [
        ('SummaryQueries', model.scene.summary_queries.shape),
        ('OperationTable', model.action_head.operations.weight.shape),
        ('ActionRoles', model.action_encoder.roles.weight.shape),
    ]:
        assert _attributes(sources[name])['shape'] == f'{shape[0]} x {shape[1]}'
    for name in ('FieldTables', 'BlockTables'):
        assert 'shape' not in _attributes(sources[name])

    expected_inputs = {
        'Scene': ['category_ids', 'numeric_fields', 'block_status', 'entity_valid', 'relations',
                  'field_tables', 'block_tables', 'summary_queries', 'subject_tables'],
        'SummaryConcat': ['summaries'],
        'CompleteAction': ['objects', 'action_layout', 'operation_table', 'action_role_table'],
        'HistoryAssembly': ['summary_tokens', 'action_tokens'],
        'Trace': ['trace_inputs', 'padding'],
        'ConditionalAction': ['hidden', 'objects', 'prefix_layout', 'operation_table',
                              'query_role_table'],
        'SharedValue': ['value_hidden'],
    }
    for name, inputs in expected_inputs.items():
        assert calls[name]['input'] == functions[name]['input'] == inputs
    assert not any('logits' in value for node in calls.values() for value in _strings(node['input']))

    local = {name: {_operation(node): node for node in _records(function['node'])}
             for name, function in functions.items()}
    for scope_name, routing, routing_outputs in [
        ('Scene', '[index] SceneRouting', ['entity_layout', 'object_layout', 'map_layout', 'scene_kind']),
        ('HistoryAssembly', '[index] HistoryRouting', ['history_layout']),
        ('Trace', '[index] QueryIndex', ['query_layout']),
        ('ConditionalAction', '[index] QueryIndex', ['query_layout']),
    ]:
        assert local[scope_name][routing]['input'] == []
        assert local[scope_name][routing]['output'] == routing_outputs
    scene = local['Scene']
    assert scene['FieldEncoder']['input'] == [
        'category_ids', 'numeric_fields', 'entity_layout', 'entity_valid', 'field_tables']
    assert scene['HeaderSummaryAssembly']['input'] == [
        'fields', 'block_status', 'entity_layout', 'entity_valid', 'block_tables', 'summary_queries']
    assert scene['GatherSceneRows']['input'] == ['encoded_scene', 'object_layout', 'map_layout']
    assert local['CompleteAction']['GatherActionComponents']['input'] == [
        'objects', 'action_layout', 'operation_table']
    assert local['CompleteAction']['RoleOrderCount']['input'] == [
        'action_fields', 'action_layout', 'action_role_table']
    assert local['HistoryAssembly']['AssembleSuppliedHistory']['input'] == [
        'summary_tokens', 'action_tokens', 'history_layout']
    assert local['Trace']['GatherPredictionPositions']['input'] == ['normalized', 'query_layout']
    assert local['ConditionalAction']['CurrentSceneRead']['input'] == [
        'hidden', 'object_values', 'prefix_layout', 'query_layout', 'operation_table', 'query_role_table']
    assert 'MapInput' not in functions
    assert 'Strict Scene-Action alternation' in str(
        local['HistoryAssembly']['AssembleSuppliedHistory']['doc_string'])
    value_nodes = local['SharedValue']
    assert _attributes(value_nodes['SwiGLUScalarReturn'])['outputs_per_position'] == 1
    assert _strings(functions['SharedValue']['output']) == ['remaining_returns']
    output_shapes = {str(value['name']): [dim.get('dim_value', dim.get('dim_param')) for dim in
               _records(_record(_record(_record(value['type'])['tensor_type'])['shape'])['dim'])]
               for value in _records(graph['output'])}
    assert output_shapes['remaining_returns'] == ['V']


def test_independent_head_dimensions_describe_projection_and_narrow_matching(tmp_path: Path) -> None:
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations(()), dimension=8, heads=2, summary_tokens=4,
        action_head_dimension=16, value_head_dimension=8,
    ))
    document = _load(export_model_overview(model, tmp_path))
    functions = {str(func['name']): func for func in _records(document['functions'])}
    calls = {_operation(node): node for node in _records(_record(document['graph'])['node'])}
    action = {_operation(node): node for node in _records(functions['ConditionalAction']['node'])}
    projection = action['ContextProjection']
    assert projection['input'] == ['hidden']
    assert projection['output'] == ['action_context']
    assert _attributes(projection)['input_dimension'] == 32
    assert _attributes(projection)['output_dimension'] == 16
    assert _strings(action['CurrentSceneRead']['input'])[0] == 'action_context'
    assert _attributes(action['CurrentSceneRead'])['dimension'] == 16
    assert _attributes(action['CandidateMatch'])['scale'] == 16 ** -0.5
    assert str(_attributes(calls['OperationTable'])['shape']).endswith(' x 16')
    assert str(_attributes(calls['QueryRoles'])['shape']).endswith(' x 16')
    assert _attributes(calls['ConditionalAction'])['dimension'] == 16

    complete = {_operation(node): node for node in _records(functions['CompleteAction']['node'])}
    assert _attributes(complete['InputProjection'])['input_dimension'] == 16
    assert _attributes(complete['OutputProjection'])['output_dimension'] == 32
    value = {_operation(node): node for node in _records(functions['SharedValue']['node'])}
    assert _attributes(value['InputProjection'])['input_dimension'] == 32
    assert _attributes(value['InputProjection'])['output_dimension'] == 8
    assert value['SwiGLUScalarReturn']['input'] == ['value_features']
    assert _attributes(value['SwiGLUScalarReturn'])['dimension'] == 8
    assert _attributes(calls['SharedValue'])['dimension'] == 8
    assert sum(_integer(_attributes(value[name])['unique_parameters'])
               for name in ('InputProjection', 'SwiGLUScalarReturn')) == sum(
                   parameter.numel() for parameter in model.value_head.parameters())


def test_crystal_channels_join_the_same_scene_stack_and_counts_cover_actual_parameters(
    tmp_path: Path,
) -> None:
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations(()), dimension=12, field_dimension=8,
        heads=2, trace_heads=2, summary_tokens=2, crystal_channels=3,
    ))
    document = _load(export_model_overview(model, tmp_path))
    functions = {str(func['name']): func for func in _records(document['functions'])}
    scene = {_operation(node): node for node in _records(functions['Scene']['node'])}
    crystal = {_operation(node): node for node in _records(functions['CrystalChannels']['node'])}
    assert _attributes(scene['FieldEncoder'])['dimension'] == 8
    assert _attributes(scene['OwnerAggregation'])['scene_dimension'] == 12
    assert _attributes(crystal['FlattenBoardChannels'])['channel_tokens'] == 3
    assert 'crystal_channels' in _strings(scene['SelectSceneInputs']['input'])
    assert 'crystal_resources' in _strings(scene['SelectSceneInputs']['input'])
    assert scene['SelectSceneInputs']['output'] == ['scene_tokens', 'scene_valid']
    assert scene['SharedStack']['input'] == ['scene_tokens', 'scene_valid']
    assert not any(_operation(node) == 'SharedStack'
                   for node in _records(functions['CrystalChannels']['node']))
    metadata = {str(item['key']): str(item['value'])
                for item in _records(document['metadata_props'])}
    assert int(metadata['unique_parameters']) == sum(p.numel() for p in model.parameters())
    graph_nodes = {_operation(node): node for node in _records(_record(document['graph'])['node'])}
    combined = {id(p): p for module in (model.scene, model.crystal_encoder)
                for p in module.parameters()}
    assert _attributes(graph_nodes['Scene'])['unique_parameters'] == sum(
        p.numel() for p in combined.values())
    conditional = {_operation(node): node
                   for node in _records(functions['ConditionalAction']['node'])}
    assert _attributes(conditional['CrystalToolXY'])['stages'] == 3
    assert _attributes(graph_nodes['ConditionalAction'])['unique_parameters'] == sum(
        p.numel() for module in (model.action_head, model.crystal_head) for p in module.parameters())


@pytest.mark.parametrize('backend', ['auto', 'sdpa', 'tilelang'])
def test_subject_content_and_attention_backend_are_described_without_execution(
    tmp_path: Path, backend: str,
) -> None:
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations(()), dimension=8, heads=2, summary_tokens=2,
    ))
    model.set_scene_attention_backend(backend)
    document = _load(export_model_overview(model, tmp_path))
    functions = {str(func['name']): func for func in _records(document['functions'])}
    scene = {_operation(node): node for node in _records(functions['Scene']['node'])}
    source_nodes = {_operation(node): node
                    for node in _records(_record(document['graph'])['node'])}
    assert 'RelationTable' not in source_nodes
    assert 'DirectionalRelationBias' not in scene
    aggregation = scene['SubjectRelations']
    assert _attributes(aggregation)['unique_parameters'] == sum(
        parameter.numel() for parameter in model.scene.subject_relations.parameters())
    note = str(aggregation['doc_string'])
    for fact in ('Candidate', 'offered_by', 'offer', 'member_of', 'bundle',
                 'outgoing', 'row/column', 'counts'):
        assert fact in note
    assert _attributes(scene['SharedStack'])['attention_backend'] == backend
    assert 'invalid keys' in str(scene['SharedStack']['doc_string'])
    inventory = {str(item['key']): str(item['value'])
                 for item in _records(source_nodes['SubjectTables']['metadata_props'])}
    assert 'scene.subject_relations.candidate.weight' in inventory['embedding_inventory']


def test_gdn2_overview_describes_recurrent_gates_and_independent_state(tmp_path: Path) -> None:
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations(()), dimension=8, heads=2, summary_tokens=2,
        trace_backend='gdn2', trace_layers=2, trace_loops=3,
        gdn2_heads=3, gdn2_key_dimension=5, gdn2_value_dimension=7,
    ))
    document = _load(export_model_overview(model, tmp_path))
    graph = _record(document['graph'])
    trace_call = next(node for node in _records(graph['node']) if _operation(node) == 'Trace')
    assert _attributes(trace_call)['heads'] == 3
    trace = next(function for function in _records(document['functions'])
                 if function['name'] == 'Trace')
    nodes = {_operation(node): node for node in _records(trace['node'])}
    assert not {'RoPE', 'AbsolutePositions', 'CausalPaddingMask'} & nodes.keys()
    stack = nodes['SharedStack']
    assert stack['input'] == ['trace_inputs', 'padding']
    attributes = _attributes(stack)
    assert attributes['token_mixer'] == 'GDN-2'
    assert attributes['heads'] == 3
    assert attributes['key_dimension'] == 5
    assert attributes['value_dimension'] == 7
    assert attributes['state_shape'] == '[B, 3, 5, 7] per loop/layer'
    assert attributes['unique_layers'] == 2
    assert attributes['loops'] == 3
    note = str(stack['doc_string'])
    for fact in ('causal recurrence', 'erase', 'write', 'decay', 'L2', 'SiLU', 'SwiGLU'):
        assert fact in note
    assert 'replay' in note and 'padding' in note
    assert nodes['FinalRMSNorm']['input'] == ['decoded', 'padding']
    assert trace['output'] == ['hidden', 'value_hidden']


@pytest.mark.parametrize('backend', ['sdpa', 'gdn2'])
def test_export_preserves_caller_and_needs_no_scene_vocabulary(tmp_path: Path, backend: str) -> None:
    model = SceneTracePolicy(SceneTraceConfig(Vocabulary.from_observations(()),
                                            dimension=8, heads=2, summary_tokens=2,
                                            trace_backend=backend))
    model.train()
    model.trace.eval()
    first = next(model.parameters())
    first.grad = torch.ones_like(first)
    modes = [module.training for module in model.modules()]
    state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    parameters = [(id(p), p._version, p.device, p.dtype, p.requires_grad) for p in model.parameters()]
    config = copy.deepcopy(model.policy_config.to_dict())
    rng = torch.random.get_rng_state().clone()

    # No forward, tracing, CPU/eval move or vocabulary-compatible example needed.
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('overview must not execute the model')

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model, 'encode', forbidden)
        patch.setattr(model, 'forward', forbidden)
        path = export_model_overview(model, tmp_path / 'nested' / 'policy.onnx.json')
    assert path == tmp_path / 'nested' / 'policy.onnx.json'
    assert modes == [module.training for module in model.modules()]
    assert parameters == [(id(p), p._version, p.device, p.dtype, p.requires_grad)
                          for p in model.parameters()]
    assert model.policy_config.to_dict() == config
    assert first.grad is not None
    torch.testing.assert_close(first.grad, torch.ones_like(first))
    torch.testing.assert_close(torch.random.get_rng_state(), rng, rtol=0, atol=0)
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, state[name], rtol=0, atol=0)
    metadata = {str(item['key']): item['value'] for item in _records(_load(path)['metadata_props'])}
    assert metadata['unique_parameters'] == str(sum(p.numel() for p in model.parameters()))
    with pytest.raises(ValueError, match='directory or an .onnx.json'):
        export_model_overview(model, tmp_path / 'unsupported.pt2')


@pytest.mark.parametrize('bundle_state', ['mixed', 'frozen'])
def test_embedding_annotations_follow_freezing_and_exclude_numeric_projections(
    tmp_path: Path, bundle_state: str,
) -> None:
    model = SceneTracePolicy(SceneTraceConfig(Vocabulary.from_observations(()),
                                            dimension=8, heads=2, summary_tokens=2))
    model.action_head.operations.weight.requires_grad_(False)
    model.scene.summary_queries.requires_grad_(False)
    model.scene.fields.category_embeddings.requires_grad_(False)
    model.scene.block_types.requires_grad_(False)
    if bundle_state == 'frozen':
        model.scene.fields.number_embedding.requires_grad_(False)
        model.scene.block_states.requires_grad_(False)
        model.scene.subject_relations.requires_grad_(False)
        model.action_encoder.roles.requires_grad_(False)
        model.action_head.roles.requires_grad_(False)
    document = _load(export_model_overview(model, tmp_path))
    functions = {str(func['name']): func for func in _records(document['functions'])}
    sources = {_operation(node): node for node in _records(_record(document['graph'])['node'])}
    for name, state in {
        'OperationTable': 'frozen', 'SummaryQueries': 'frozen',
        'FieldTables': bundle_state, 'BlockTables': bundle_state,
        'ActionRoles': 'frozen' if bundle_state == 'frozen' else 'trainable',
        'QueryRoles': 'frozen' if bundle_state == 'frozen' else 'trainable',
        'SubjectTables': 'frozen' if bundle_state == 'frozen' else 'trainable',
    }.items():
        attrs = _attributes(sources[name])
        assert attrs['embeddings'] == state
        badge = {'frozen': 'F', 'trainable': 'T', 'mixed': 'M'}[state]
        assert sources[name]['op_type'] == f'[E:{badge}] {name}'
        if state == 'frozen':
            assert attrs['trainable_embeddings'] == 0
    fields = sources['FieldTables']
    attrs = _attributes(fields)
    expected = sum(child.weight.numel() for parent in (
        model.scene.fields.category_embeddings, model.scene.fields.number_embedding)
        for child in parent.modules()
        if isinstance(child, torch.nn.Embedding) and child.weight.requires_grad)
    assert attrs['trainable_embeddings'] == expected
    details = {item['key']: item['value'] for item in _records(fields['metadata_props'])}
    inventory = str(details['embedding_inventory'])
    assert 'category_embeddings.identity.weight' in inventory
    assert '.buckets.weight' in inventory and '.status.weight' in inventory
    assert '.projection.' not in inventory
    for function in functions.values():
        for node in _records(function['node']):
            assert 'embeddings' not in _attributes(node)
            assert not str(node['op_type']).startswith('[E:')
    trace = {_operation(node): node for node in _records(functions['Trace']['node'])}
    assert _attributes(trace['RoPE'])['encoding'] == 'fixed'
    assert _attributes(trace['AbsolutePositions'])['encoding'] == 'fixed'


def test_badges_are_visible_titles_and_function_references_stay_valid(tmp_path: Path) -> None:
    model = SceneTracePolicy(SceneTraceConfig(Vocabulary.from_observations(()),
                                            dimension=8, heads=2, summary_tokens=2))
    document = _load(export_model_overview(model, tmp_path))
    functions = _records(document['functions'])
    graph = _record(document['graph'])
    scopes = [graph, *functions]
    parameter_sources = {
        'FieldTables', 'BlockTables', 'SummaryQueries', 'SubjectTables',
        'OperationTable', 'ActionRoles', 'QueryRoles',
    }
    marked: list[str] = []
    for scope in scopes:
        for node in _records(scope['node']):
            attrs = _attributes(node)
            if 'embeddings' in attrs or attrs.get('encoding') == 'fixed':
                title = str(node['op_type'])
                assert title.startswith(('[E:T] ', '[fixed] '))
                assert len(title) <= 21  # Netron truncates longer titles.
                assert node['name'] == title  # Also visible with Show Names enabled.
                marked.append(title)
            if scope is graph and _operation(node) in parameter_sources:
                assert attrs['embeddings'] == 'trainable'
                assert node['input'] == []
            else:
                assert 'embeddings' not in attrs
                assert not str(node['op_type']).startswith('[E:')
            if node['op_type'] == '[index] QueryIndex':
                assert len(str(node['op_type'])) <= 21
    assert set(marked) == {
        *(f'[E:T] {name}' for name in parameter_sources), '[fixed] RoPE', '[fixed] SeqPositions',
    }

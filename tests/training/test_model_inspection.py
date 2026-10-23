"""The combined Netron container retains real graph dependencies and provenance."""

import json
from collections import Counter
from pathlib import Path

import torch
from torch import nn

from encoding.tensors import PROTOCOL_CATEGORIES, PROTOCOL_RELATIONS, Vocabulary
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy
from tests.training.test_model_overview import _attributes, _load, _record, _records, _strings
from training.model_inspection import _operators, export_model_inspection


def _policy() -> SceneTracePolicy:
    vocabulary = Vocabulary({**PROTOCOL_CATEGORIES, 'context:room_type': ('Monster',),
                             'player:kind': ('CHARACTER.IRONCLAD',),
                             'map_node:kind': ('monster',)}, PROTOCOL_RELATIONS)
    return SceneTracePolicy(SceneTraceConfig(
        vocabulary, dimension=8, heads=2, scene_layers=1, trace_layers=1,
        summary_tokens=2, max_trace_tokens=64)).eval()


def test_captured_operators_preserve_targets_inputs_shapes_and_sources() -> None:
    module = nn.Sequential(nn.Linear(3, 4), nn.SiLU(), nn.Linear(4, 2)).eval()
    program = torch.export.export(module, (torch.ones(2, 3),))
    function = _operators(program)
    nodes = _records(function['node'])
    expected = [node for node in program.graph.nodes if node.op == 'call_function']
    actual = [node for node in nodes if node['op_type'] not in ('Parameter', 'InputTensor')]
    assert Counter(str(node.target) for node in expected) == Counter(
        str(_attributes(node)['torch_target']) for node in actual)
    by_name = {str(node['name']): node for node in nodes}
    for node in expected:
        serialized = by_name[node.name]
        assert serialized['input'] == [item.name for item in node.all_input_nodes]
        assert serialized['output'] == [node.name]
        assert _attributes(serialized)['tensor'] == f'{list(node.meta["val"].shape)} torch.float32'
        details = {entry['key']: entry['value'] for entry in _records(serialized['metadata_props'])}
        assert details['module_path']
    source = next(node for node in nodes if node['op_type'] == 'InputTensor')
    assert _attributes(source)['kind'] == 'USER_INPUT'
    assert _attributes(source)['tensor'] == '[2, 3] torch.float32'
    assert 'dense CPU reference' in str(function['doc_string'])


def test_combined_document_is_one_self_contained_navigable_netron_graph(tmp_path: Path) -> None:
    model = _policy().train()
    state = {key: value.clone() for key, value in model.state_dict().items()}
    modes = [module.training for module in model.modules()]
    path = export_model_inspection(model, tmp_path)
    assert path.name == 'scene-trace-inspection.onnx.json'
    assert list(tmp_path.iterdir()) == [path]
    document = _load(path)
    graph = _record(document['graph'])
    assert [node['op_type'] for node in _records(graph['node'])] == [
        'ArchitectureOverview', 'FixedCPUForward']
    functions = {str(function['name']): function for function in _records(document['functions'])}
    assert {'ArchitectureOverview', 'FixedCPUForward', 'Scene', 'Trace', 'SharedValue'} <= set(functions)
    # All function calls have navigable definitions and matching formal signatures.
    for scope in [graph, *functions.values()]:
        if scope is graph:
            available = {str(item['name']) for item in _records(scope['input'])}
            outputs = {str(item['name']) for item in _records(scope['output'])}
        else:
            available = set(_strings(scope['input']))
            outputs = set(_strings(scope['output']))
        for node in _records(scope['node']):
            inputs, results = _strings(node['input']), _strings(node['output'])
            assert set(inputs) <= available
            assert not set(results) & available
            available.update(results)
            if node['domain'] == 'autospire.diagram':
                called = functions[str(node['op_type'])]
                assert len(inputs) == len(_strings(called['input']))
                assert len(results) == len(_strings(called['output']))
        assert outputs <= available
    nodes = _records(functions['FixedCPUForward']['node'])
    assert any('scene_interaction' in str(node['name']) for node in nodes)
    assert any('trace_layers' in str(node['name']) for node in nodes)
    assert any(str(node['op_type']).startswith('aten::') for node in nodes)
    metadata = {str(item['key']): str(item['value'])
                for item in _records(document['metadata_props'])}
    assert json.loads(metadata['config']) == json.loads(json.dumps(model.policy_config.to_dict()))
    assert json.loads(metadata['scene_count']) == 2
    assert 'not the packed training' in json.loads(metadata['execution'])
    assert modes == [module.training for module in model.modules()]
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)

"""The MLX schematic reports actual dimensions and complete physical counts."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from encoding.vocabulary import Vocabulary
from policy.flow_iql import FlowIQLModel
from policy.mlx_config import MLXPolicyConfig
from policy.parameters import parameter_metadata
from training.model_overview import export_model_overview, model_overview_document


def test_model_overview_has_shared_trace_and_complete_q_heads(tmp_path: Path) -> None:
    model = FlowIQLModel(Vocabulary.from_observations(()), MLXPolicyConfig(
        dimension=16, scene_heads=2, trace_dimension=32, trace_loops=3,
        flow_dimension=16, flow_heads=2, flow_layers=1))
    document = json.loads(export_model_overview(model, tmp_path).read_text())
    metadata = {row['key']: json.loads(row['value']) for row in document['metadata_props']}
    assert metadata['parameters'] == parameter_metadata(model)
    assert metadata['config']['trace_loops'] == 3
    names = {node['op_type'] for node in document['graph']['node']}
    assert {'CausalTrace', 'TwinQ', 'Value', 'FlowEndpoint', 'Interleave'} <= names
    assert 'not executable' in document['doc_string']


def test_overview_assigns_every_physical_parameter_once_and_connects_all_outputs(
        tmp_path: Path) -> None:
    config = MLXPolicyConfig(dimension=16, scene_heads=2, query_layers=2, scene_repeats=3,
                             trace_dimension=32, trace_loops=3,
                             flow_dimension=16, flow_heads=2, flow_layers=1)
    model = FlowIQLModel(Vocabulary.from_observations(()), config)
    document = json.loads(export_model_overview(model, tmp_path).read_text())
    metadata = {row['key']: json.loads(row['value']) for row in document['metadata_props']}
    accounting = metadata['node_parameters']
    tensors = [(path, size) for node in accounting.values() for path, size in node['tensors'].items()]
    actual = model.parameter_arrays()
    assert len(tensors) == len({path for path, _ in tensors})
    assert dict(tensors) == {path: value.size for path, value in actual.items()}
    total = metadata['parameters']['total_parameters']
    assert sum(node['parameters'] for node in accounting.values()) == total
    assert sum(node['percent'] for node in accounting.values()) == pytest.approx(100.)
    for node in accounting.values():
        assert node['parameters'] == sum(node['tensors'].values())
        assert node['percent'] == pytest.approx(100 * node['parameters'] / total)
    assert set(accounting['SummaryProjection']['tensors']) == {'policy.scene.output.weight'}
    assert set(accounting['QActionProjection']['tensors']) == {'policy.q_action_encoder.weight'}
    assert set(accounting['HistoryInputAdapters']['tensors']) == {
        'policy.scene_input.weight', 'policy.action_input.weight', 'policy.event_types.weight'}
    assert all(path.startswith('policy.scene.writeback.')
               for path in accounting['EntityWriteback']['tensors'])
    assert all(path.startswith('q_head.') for path in accounting['TwinQ']['tensors'])

    graph = document['graph']
    available = {row['name'] for row in graph['input']}
    produced = set()
    consumed = set()
    for node in graph['node']:
        assert set(node['input']) <= available
        assert not set(node['output']) & available
        produced.update(node['output'])
        consumed.update(node['input'])
        available.update(node['output'])
        attrs = {attr['name']: attr for attr in node['attribute']}
        count = accounting[node['op_type']]
        assert attrs['parameters']['i'] == count['parameters']
        assert attrs['percent']['f'] == round(count['percent'], 2)
    outputs = {row['name'] for row in graph['output']}
    assert outputs <= produced
    assert produced <= consumed | outputs
    nodes = {node['op_type']: node for node in graph['node']}
    assert nodes['QActionProjection']['input'] == ['action_vectors']
    assert nodes['TwinQ']['input'] == ['scene_states', 'q_actions']
    assert nodes['Interleave']['input'] == ['scene_events', 'action_events']


def test_overview_distinguishes_shared_depth_and_symbolic_packed_shapes(tmp_path: Path) -> None:
    config = MLXPolicyConfig(dimension=16, scene_heads=2, query_layers=2, scene_repeats=3,
                             trace_dimension=32, trace_layers=2, trace_loops=3,
                             flow_dimension=16, flow_heads=4, flow_layers=1)
    vocabulary = Vocabulary.from_observations(())
    document = json.loads(export_model_overview(FlowIQLModel(vocabulary, config), tmp_path).read_text())
    graph = document['graph']
    nodes = {node['op_type']: {attr['name']: attr for attr in node['attribute']}
             for node in graph['node']}
    for name in ('QueryScene', 'CausalTrace'):
        assert nodes[name]['independent_layers']['i'] == 2
        assert nodes[name]['shared_passes']['i'] == 3
        assert nodes[name]['effective_layers']['i'] == 6
    assert nodes['EntityWriteback']['passes']['i'] == 1
    assert nodes['QueryScene']['heads']['i'] == 2
    assert nodes['FlowEndpoint']['heads']['i'] == 4
    assert nodes['CausalTrace']['heads']['i'] == 16
    shapes = {value['name']: [dim.get('dim_value', dim.get('dim_param'))
                            for dim in value['type']['tensor_type']['shape']['dim']]
              for value in [*graph['input'], *graph['value_info'], *graph['output']]}
    assert shapes['final_queries'] == ['scenes', 4, 16]
    assert shapes['entities'] == ['packed_entities', 16]
    assert shapes['scene_summary'] == ['scenes', 32]
    assert shapes['events'] == shapes['trace_states'] == ['trace_batch', 'event_positions', 32]
    assert shapes['noisy_action'] == ['flow_batch', 'action_slots']
    assert shapes['endpoint_logits'] == ['packed_candidates', 'action_slots']
    assert {value for node in graph['node'] for value in node['output']} <= shapes.keys()

    once = model_overview_document(FlowIQLModel(vocabulary,
        replace(config, scene_repeats=1, trace_loops=1)))
    once_metadata = once['metadata_props']
    assert isinstance(once_metadata, list)
    once_counts = {row['key']: json.loads(row['value']) for row in once_metadata}['node_parameters']
    repeated_counts = {row['key']: json.loads(row['value'])
                       for row in document['metadata_props']}['node_parameters']
    assert once_counts == repeated_counts

"""Netron schematic of the sole MLX model, with physical parameter accounting."""

import base64
import json
from dataclasses import asdict
from pathlib import Path

from policy.flow_iql import FlowIQLModel
from policy.mlx_gdn import GDN_DIMENSION, GDN_HEADS
from policy.parameters import parameter_metadata

_DOMAIN = 'autospire.diagram'
_OPS = 'autospire.diagram.steps'
_IMPORTS = [{'domain': _DOMAIN, 'version': 1}, {'domain': _OPS, 'version': 1}]
_NOTICE = ('Architecture schematic, not executable ONNX. Shared Scene/Trace passes reuse weights. '
           'Counts describe the complete online model; EMA and activations are excluded. '
           'Shapes use symbolic packed/group dimensions; host routing, masks and indices are implicit.')
type _Record = dict[str, object]
type _Shape = list[int | str]

# Each physical array belongs to exactly one diagram node. Explicit scopes make
# newly introduced weights fail visibly instead of disappearing from the graph.
_PARAMETER_SCOPES = {
    'FieldsAndRelations': ('policy.scene.fields', 'policy.scene.subjects', 'policy.scene.blocks',
                          'policy.scene.block_status', 'policy.scene.scene_types',
                          'policy.scene.entity_norm', 'policy.scene.block_projection'),
    'QueryScene': ('policy.scene.queries', 'policy.scene.layers'),
    'SummaryProjection': ('policy.scene.output',),
    'EntityWriteback': ('policy.scene.writeback',),
    'CompleteAction': ('policy.action_encoder',),
    'HistoryInputAdapters': ('policy.scene_input', 'policy.action_input', 'policy.event_types'),
    'CausalTrace': ('policy.trace',),
    'FlowEndpoint': ('policy.flow',),
    'Value': ('policy.value_head',),
    'QActionProjection': ('policy.q_action_encoder',),
    'TwinQ': ('q_head',),
}


def _parameter_inventory(model: FlowIQLModel) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {name: {} for name in _PARAMETER_SCOPES}
    seen: set[int] = set()
    for path, value in model.parameter_arrays().items():
        if id(value) in seen:
            continue
        matches = [name for name, scopes in _PARAMETER_SCOPES.items()
                   if any(path == scope or path.startswith(scope + '.') for scope in scopes)]
        if len(matches) != 1:
            raise ValueError(f'overview parameter must belong to exactly one node: {path}')
        result[matches[0]][path] = value.size
        seen.add(id(value))
    return result


def _node(op: str, inputs: list[str], outputs: list[str], *,
          name: str | None = None, call: bool = False, note: str = '',
          **attributes: str | int | float) -> _Record:
    attrs: list[_Record] = []
    # Netron's Show Attributes renders these compact facts on each node. Keep
    # verbose implementation details in its sidebar metadata instead.
    details: list[dict[str, str]] = [{'key': 'operation', 'value': op}]
    sidebar_keys = {'module_path', 'weights', 'rope_parameters', 'embedding_inventory',
                    'effective_layer_evaluations', 'entity_offset', 'epsilon', 'bias',
                    'parameter_paths'}
    for key, value in attributes.items():
        if key in sidebar_keys:
            details.append({'key': key, 'value': str(value)})
            continue
        if isinstance(value, str):
            attrs.append({'name': key, 'type': 'STRING',
                          's': base64.b64encode(value.encode()).decode('ascii')})
        elif isinstance(value, int):
            attrs.append({'name': key, 'type': 'INT', 'i': value})
        else:
            attrs.append({'name': key, 'type': 'FLOAT', 'f': value})
    label = op
    return {'name': name or label, 'domain': _DOMAIN if call else _OPS,
            'op_type': label, 'input': inputs, 'output': outputs,
            'attribute': attrs, 'metadata_props': details, 'doc_string': note}


def _value(name: str, shape: _Shape, elem_type: int = 1, note: str = '') -> _Record:
    return {'name': name, 'doc_string': note, 'type': {'tensor_type': {
        'elem_type': elem_type, 'shape': {'dim': [
            {'dim_value': dim} if isinstance(dim, int) else {'dim_param': dim}
            for dim in shape]}}}}


def _function(name: str, inputs: list[str], outputs: list[str], nodes: list[_Record],
              *, parameters: int = 0, note: str = '') -> _Record:
    return {'name': name, 'domain': _DOMAIN, 'input': inputs, 'output': outputs,
            'node': nodes, 'attribute': [], 'opset_import': _IMPORTS,
            'doc_string': f'{_NOTICE}\nUnique parameters in this scope: {parameters}. {note}'}



def model_overview_document(model: FlowIQLModel) -> dict[str, object]:
    config = model.policy.policy_config
    inventory = _parameter_inventory(model)
    total = sum(size for tensors in inventory.values() for size in tensors.values())
    nodes = [
        _node('FieldsAndRelations', ['public_scene'], ['local_entities'],
              network='Embeddings / numeric MLP / local relations', width=config.dimension),
        _node('QueryScene', ['local_entities'], ['final_queries'],
              network='Segmented cross-attention / query SDPA / SwiGLU',
              queries=config.summary_queries, independent_layers=config.query_layers,
              shared_passes=config.scene_repeats,
              effective_layers=config.query_layers * config.scene_repeats,
              heads=config.scene_heads, width=config.dimension),
        _node('SummaryProjection', ['final_queries'], ['scene_summary'],
              network='Flatten queries / Linear', input_width=config.summary_queries * config.dimension,
              output_width=config.trace_dimension),
        _node('EntityWriteback', ['local_entities', 'final_queries'], ['entities'],
              network='Packed cross-attention / residual SwiGLU', passes=1,
              heads=config.scene_heads, width=config.dimension),
        _node('CompleteAction', ['entities', 'completed_actions'], ['action_vectors'],
              network='Typed embeddings / ordered or set pooling', width=config.trace_dimension),
        _node('HistoryInputAdapters', ['scene_summary', 'action_vectors'],
              ['scene_events', 'action_events'], network='Two Linear / Scene-Action type embeddings',
              width=config.trace_dimension),
        _node('Interleave', ['scene_events', 'action_events'], ['events'],
              layout='S0,A0,S1,A1,...; current action follows its Scene readout'),
        _node('CausalTrace', ['events'], ['trace_states'], network='GDN / causal convolution / SwiGLU',
              width=config.trace_dimension, independent_layers=config.trace_layers,
              shared_passes=config.trace_loops,
              effective_layers=config.trace_layers * config.trace_loops,
              heads=GDN_HEADS, key_width=GDN_DIMENSION, value_width=GDN_DIMENSION,
              position='No absolute position or RoPE'),
        _node('SceneReadout', ['trace_states'], ['scene_states'],
              network='Gather Scene event positions'),
        _node('FlowEndpoint', ['scene_states', 'entities', 'noisy_action', 'time'], ['endpoint_logits'],
              network='AdaLN / action SDPA / SwiGLU / packed pointer',
              width=config.flow_dimension, heads=config.flow_heads,
              independent_layers=config.flow_layers, sampling_steps=config.flow_steps),
        _node('Value', ['scene_states'], ['v'], network='Linear + SiLU + Linear',
              hidden_width=model.policy.value_head.input.weight.shape[0]),
        _node('QActionProjection', ['action_vectors'], ['q_actions'],
              network='Linear', width=config.trace_dimension),
        _node('TwinQ', ['scene_states', 'q_actions'], ['q1', 'q2'],
              network='Two independent Linear / SiLU / Linear',
              hidden_width=model.q_head.q1.input.weight.shape[0]),
    ]
    accounting = {}
    for node in nodes:
        name = str(node['op_type'])
        tensors = inventory.get(name, {})
        count = sum(tensors.values())
        percent = 100 * count / total
        accounting[name] = dict(parameters=count, percent=percent, tensors=tensors)
        # Attributes are visible with Netron's Show Attributes; the exact tensor
        # inventory remains in the sidebar and document metadata.
        attributes, details = node['attribute'], node['metadata_props']
        assert isinstance(attributes, list) and isinstance(details, list)
        attributes.extend([dict(name='parameters', type='INT', i=count),
                           dict(name='percent', type='FLOAT', f=round(percent, 2))])
        details.append(dict(key='parameter_paths', value=json.dumps(tensors)))
    values = [
        _value('local_entities', ['packed_entities', config.dimension]),
        _value('final_queries', ['scenes', config.summary_queries, config.dimension]),
        _value('scene_summary', ['scenes', config.trace_dimension]),
        _value('entities', ['packed_entities', config.dimension]),
        _value('action_vectors', ['completed_actions', config.trace_dimension]),
        _value('scene_events', ['scenes', config.trace_dimension]),
        _value('action_events', ['completed_actions', config.trace_dimension]),
        _value('events', ['trace_batch', 'event_positions', config.trace_dimension]),
        _value('trace_states', ['trace_batch', 'event_positions', config.trace_dimension]),
        _value('scene_states', ['scenes', config.trace_dimension]),
        _value('q_actions', ['completed_actions', config.trace_dimension]),
    ]
    return dict(ir_version=10, producer_name='AutoSpire MLX schematic',
                opset_import=_IMPORTS, functions=[], doc_string=_NOTICE,
                metadata_props=[dict(key='config', value=json.dumps(asdict(config))),
                                dict(key='parameters', value=json.dumps(parameter_metadata(model))),
                                dict(key='node_parameters', value=json.dumps(accounting))],
                graph=dict(name='MLXArchitecture', doc_string=_NOTICE, node=nodes,
                           input=[_value('public_scene', ['scenes'], elem_type=8,
                                         note='Abstract public Scene records; not a numeric tensor.'),
                                  _value('completed_actions', ['completed_actions'], elem_type=8,
                                         note='Abstract complete public action IR records.'),
                                  _value('noisy_action', ['flow_batch', 'action_slots'], elem_type=6),
                                  _value('time', ['flow_batch'])],
                           value_info=values,
                           output=[_value('endpoint_logits', ['packed_candidates', 'action_slots'],
                                          note='Packed candidate rows across a Flow group; slots '
                                               'are group-padded. Layout and masks are implicit.'),
                                   *[_value(name, ['scenes']) for name in ('v', 'q1', 'q2')]]))


def export_model_overview(model: FlowIQLModel, destination: Path) -> Path:
    path = destination if destination.name.endswith('.onnx.json') else destination / 'mlx-overview.onnx.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model_overview_document(model), ensure_ascii=False, indent=2))
    return path

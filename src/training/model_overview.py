"""Netron schematic of the sole MLX model, with physical parameter accounting."""

import base64
import json
from dataclasses import asdict
from pathlib import Path

from policy.flow_iql import FlowIQLModel
from policy.parameters import parameter_metadata

_DOMAIN = 'autospire.diagram'
_OPS = 'autospire.diagram.steps'
_IMPORTS = [{'domain': _DOMAIN, 'version': 1}, {'domain': _OPS, 'version': 1}]
_NOTICE = ('Architecture schematic, not executable ONNX. Shared Trace passes reuse weights. '
           'Counts describe the complete online model; EMA and activations are excluded.')
type _Record = dict[str, object]
type _Shape = list[int | str]


def _node(op: str, inputs: list[str], outputs: list[str], *,
          name: str | None = None, call: bool = False, note: str = '',
          **attributes: str | int | float) -> _Record:
    attrs: list[_Record] = []
    # Netron's Show Attributes renders these compact facts on each node. Keep
    # verbose implementation details in its sidebar metadata instead.
    details: list[dict[str, str]] = [{'key': 'operation', 'value': op}]
    sidebar_keys = {'module_path', 'weights', 'rope_parameters', 'embedding_inventory',
                    'effective_layer_evaluations', 'entity_offset', 'epsilon', 'bias'}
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
    nodes = [
        _node('FieldsAndRelations', ['public_scene'], ['entities'],
              network='Embeddings + numeric MLP + local relation aggregation', width=config.dimension),
        _node('QueryScene', ['entities'], ['scene_summary'],
              network='Bidirectional SDPA + RMSNorm + SwiGLU', queries=config.summary_queries,
              layers=config.query_layers, width=config.dimension),
        _node('CompleteAction', ['entities', 'completed_actions'], ['action_vectors'],
              network='Typed embeddings + ordered pooling / permutation-invariant set pooling'),
        _node('Interleave', ['scene_summary', 'action_vectors'], ['events'],
              layout='S0,A0,S1,A1,...,S_last; current action excluded from its readout'),
        _node('CausalTrace', ['events'], ['scene_states'], network='GDN + causal convolution + SwiGLU',
              width=config.trace_dimension, independent_layers=config.trace_layers,
              shared_passes=config.trace_loops, heads=16, key_width=128, value_width=128,
              position='No absolute position or RoPE'),
        _node('FlowEndpoint', ['scene_states', 'entities', 'noisy_action', 'time'], ['endpoint_logits'],
              network='AdaLN / action-only bidirectional SDPA / SwiGLU + pointer', width=config.flow_dimension,
              layers=config.flow_layers, sampling_steps=config.flow_steps),
        _node('Value', ['scene_states'], ['v'], network='Linear + SiLU + Linear',
              hidden_width=model.policy.value_head.input.weight.shape[0]),
        _node('TwinQ', ['scene_states', 'action_vectors'], ['q1', 'q2'],
              network='Complete-action projection + two independent Linear/SiLU/Linear readouts',
              hidden_width=model.q_head.q1.input.weight.shape[0]),
    ]
    return dict(ir_version=10, producer_name='AutoSpire MLX schematic',
                opset_import=_IMPORTS, functions=[], doc_string=_NOTICE,
                metadata_props=[dict(key='config', value=json.dumps(asdict(config))),
                                dict(key='parameters', value=json.dumps(parameter_metadata(model)))],
                graph=dict(name='MLXArchitecture', doc_string=_NOTICE, node=nodes,
                           input=[_value(name, ['dynamic']) for name in
                                  ('public_scene', 'completed_actions', 'noisy_action', 'time')],
                           output=[_value(name, ['decisions']) for name in ('endpoint_logits', 'v', 'q1', 'q2')]))


def export_model_overview(model: FlowIQLModel, destination: Path) -> Path:
    path = destination if destination.name.endswith('.onnx.json') else destination / 'mlx-overview.onnx.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model_overview_document(model), ensure_ascii=False, indent=2))
    return path

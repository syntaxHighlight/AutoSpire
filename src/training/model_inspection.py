"""One Netron document for the schematic hierarchy and captured CPU operators."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

from policy.scene_trace import SceneTracePolicy, TraceStep
from training.model_graph import capture_model_graph
from training.model_overview import _function, _node, _value, model_overview_document

_NOTICE = (
    'Inspection container, not executable ONNX. ArchitectureOverview is a schematic; '
    'FixedCPUForward represents the actual torch.export operators captured for the '
    'supplied fixed ordinary-scene example. Expand either function in Netron or use '
    'the graph selector. Operator dependencies, scopes, shapes and scalar arguments '
    'come from that ExportedProgram, not a hand-written operator approximation. '
    'Tensor values and weights are not serialized in this view. CPU evaluation only: '
    'GDN-2 uses the dense CPU reference. This does not capture packed training, '
    'backward, optimizer updates, online caches, MPS kernels or crystal execution.'
)


def _description(value: object) -> str:
    if isinstance(value, Tensor):
        return f'{list(value.shape)} {value.dtype}'
    if isinstance(value, (list, tuple)):
        return '(' + ', '.join(_description(item) for item in value) + ')'
    return str(value)


def _scope(node: torch.fx.Node) -> str:
    stack = node.meta.get('nn_module_stack', {})
    if isinstance(stack, dict) and stack:
        last = stack[next(reversed(stack))]
        if isinstance(last, tuple) and last and isinstance(last[0], str):
            return last[0].removeprefix('policy.')
    return ''


def _tensor_value(name: str, value: Tensor) -> dict[str, object]:
    element_types = {torch.float32: 1, torch.uint8: 2, torch.int8: 3, torch.int16: 5,
                     torch.int32: 6, torch.int64: 7, torch.bool: 9, torch.float16: 10,
                     torch.float64: 11, torch.bfloat16: 16}
    return _value(name, [dim if isinstance(dim, int) else str(dim) for dim in value.shape],
                  element_types[value.dtype])


def _operators(program: torch.export.ExportedProgram) -> dict[str, object]:
    signature = {spec.arg.name: spec for spec in program.graph_signature.input_specs
                 if hasattr(spec.arg, 'name')}
    nodes: list[dict[str, object]] = []
    output_names: list[str] = []
    values: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    for node in program.graph.nodes:
        if node.op == 'output':
            output_names = [item.name for item in node.all_input_nodes]
            continue
        if not node.users:
            continue
        value = _description(node.meta.get('val'))
        tensor = node.meta.get('val')
        if isinstance(tensor, Tensor):
            values.append(_tensor_value(node.name, tensor))
        if node.op == 'placeholder':
            spec = signature[node.name]
            kind = spec.kind.name
            label = 'InputTensor' if kind == 'USER_INPUT' else 'Parameter' if kind == 'PARAMETER' \
                else 'Buffer' if kind == 'BUFFER' else 'CapturedConstant'
            record = _node(label, [], [node.name], name=node.name,
                           kind=kind, tensor=value, source=str(spec.target or node.target),
                           note='ExportedProgram input source; values are omitted from this view.')
        else:
            target = str(node.target)
            counts[target] += 1
            # Netron shortens dotted operator names to their last component.
            # Keep the complete torch overload readable on the graph itself.
            label = target.replace('.', '::')
            function_name = getattr(node.target, '__name__', None)
            if not isinstance(node.target, torch._ops.OpOverload) and isinstance(function_name, str):
                label = function_name
            record = _node(label, [item.name for item in node.all_input_nodes], [node.name],
                           name=node.name, module_path=_scope(node), tensor=value,
                           torch_target=target,
                           arguments=str(node.args), keyword_arguments=str(node.kwargs),
                           note=f'Actual torch.export {node.op}: {target}. '
                                'Argument names refer to the connected FX values.')
        nodes.append(record)
    function = _function('FixedCPUForward', [], output_names, nodes, note=_NOTICE)
    function['value_info'] = values
    function['doc_string'] = _NOTICE + '\nOperator counts:\n' + '\n'.join(
        f'{name}: {count}' for name, count in sorted(counts.items()))
    return function


def export_model_inspection(model: SceneTracePolicy, destination: Path, *,
                            example: Sequence[TraceStep] | None = None) -> Path:
    """Export both inspect views in a single hierarchical Netron JSON artifact."""
    if destination.is_dir() or not destination.suffix:
        path = destination / 'scene-trace-inspection.onnx.json'
    elif destination.name.endswith('.onnx.json'):
        path = destination
    else:
        raise ValueError('model inspection destination must be a directory or an .onnx.json file')
    program, metadata = capture_model_graph(model, example=example)
    document = model_overview_document(model)
    overview = document['graph']
    functions = document['functions']
    assert isinstance(overview, dict) and isinstance(functions, list)
    inputs, outputs, nodes = overview['input'], overview['output'], overview['node']
    assert isinstance(inputs, list) and isinstance(outputs, list) and isinstance(nodes, list)
    overview_function = _function(
        'ArchitectureOverview', [str(item['name']) for item in inputs],
        [str(item['name']) for item in outputs], nodes,
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        note='Symbolic architecture view. Expand individual module functions for details.')
    operator_function = _operators(program)
    operator_outputs = operator_function['output']
    assert isinstance(operator_outputs, list)
    captured_outputs = []
    by_name = {node.name: node for node in program.graph.nodes}
    for name in operator_outputs:
        value = by_name[str(name)].meta.get('val')
        assert isinstance(value, Tensor)
        captured_outputs.append(_tensor_value('captured_' + str(name), value))
    functions.extend([overview_function, operator_function])
    document['graph'] = {
        'name': 'Model inspection', 'doc_string': _NOTICE,
        'input': inputs,
        'node': [
            _node('ArchitectureOverview', [str(item['name']) for item in inputs],
                  [str(item['name']) for item in outputs], call=True,
                  note='Symbolic hierarchy. Expand this function to see the complete overview.'),
            _node('FixedCPUForward', [], ['captured_' + str(name) for name in operator_outputs],
                  call=True, note=_NOTICE),
        ],
        'output': [*outputs, *captured_outputs],
    }
    document['producer_name'] = 'AutoSpire unified model inspection'
    document['doc_string'] = _NOTICE
    properties = document['metadata_props']
    assert isinstance(properties, list)
    properties.extend([
        {'key': 'inspection', 'value': _NOTICE},
        *[{'key': str(key), 'value': json.dumps(value, ensure_ascii=False, indent=2)}
          for key, value in metadata.items()],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')
    return path

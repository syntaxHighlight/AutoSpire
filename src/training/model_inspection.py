"""One Netron container with the MLX schematic and native fixed-example operators."""

import json
from collections.abc import Sequence
from pathlib import Path

from policy.flow_iql import FlowIQLModel
from policy.trace_input import TraceStep
from training.model_graph import capture_model_graph
from training.model_overview import _function, _node, model_overview_document


def export_model_inspection(model: FlowIQLModel, destination: Path, *,
                            example: Sequence[TraceStep] | None = None) -> Path:
    operators, metadata = capture_model_graph(model, example=example)
    document = model_overview_document(model)
    schematic = document['graph']
    assert isinstance(schematic, dict)
    functions = []
    for name, graph in [('ArchitectureOverview', schematic), ('FixedMLXForward', operators)]:
        function = _function(name, [str(row['name']) for row in graph['input']],
                             [str(row['name']) for row in graph['output']], graph['node'],
                             note=str(graph['doc_string']))
        functions.append(function)
    document['functions'] = functions
    document['graph'] = dict(name='MLXInspection', input=[], output=[],
        node=[_node(name, [], [], call=True) for name in ('ArchitectureOverview', 'FixedMLXForward')])
    path = destination if destination.name.endswith('.onnx.json') else destination / 'mlx-inspection.onnx.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix('.dot').write_text(str(metadata.pop('native_dot')))
    document['metadata_props'] = [dict(key='capture', value=json.dumps(metadata))]
    path.write_text(json.dumps(document, indent=2))
    return path

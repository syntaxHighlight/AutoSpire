"""Capture native MLX lazy operators for a fixed public-trajectory example.

DOT comes directly from MLX. The Netron container only translates its dependency
edges, without approximating kernel internals or claiming an executable export.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import asdict
from io import StringIO
from pathlib import Path

import mlx.core as mx

from encoding.vocabulary import LAYOUTS
from game.actions import ActionSpace
from game.observation import Entity, Observation, ProtocolError, integer
from policy.flow_iql import FlowIQLModel
from policy.mlx_model import MLXPolicy
from policy.parameters import parameter_metadata
from policy.trace_input import TraceStep
from training.model_overview import _IMPORTS, _node, _value

_NOTICE = ('Native MLX lazy operator graph for a fixed example, not executable ONNX. '
           'Python scene routing and action grammar are specialized. Fused/native kernels '
           'remain opaque primitives. No backward, optimizer update or online session commit. '
           'Parameter values are omitted; shapes and operator names are native DOT labels.')


def _example(model: MLXPolicy) -> tuple[TraceStep, ...]:
    """Use existing vocabulary IDs only; never extend a training vocabulary."""
    vocabulary = model.vocabulary

    def entity(kind: str, ref: str, overrides: dict[str, str]) -> Entity:
        categories = {}
        for field in LAYOUTS[kind].categories:
            key = f'{kind}:{field}'
            values = vocabulary.categories.get(key, ())
            value = overrides.get(field, values[0] if values else '')
            if value not in values:
                raise ProtocolError(
                    f'model graph example requires vocabulary category {key}; '
                    'pass example= with vocabulary-compatible TraceStep objects')
            categories[field] = value
        numbers = {field: integer(0) for field in LAYOUTS[kind].numbers}
        if kind == 'player':
            numbers.update(hp=integer(60), max_hp=integer(80), max_energy=integer(3))
        return Entity(ref, kind, categories, numbers)

    entities = [entity('context', 'context', {'phase': 'map_select'}),
                entity('player', 'player', {}), entity('map_node', 'map:0', {})]
    action = ('select_map_node', 'map:0')
    command = {'cmd': 'action', 'action': 'select_map_node', 'args': {'row': 0, 'col': 0}}
    observation = Observation(vocabulary.game_build, vocabulary.protocol, tuple(entities), ())
    # ActionSpace validates its own grammar when encode aligns this action.
    space = ActionSpace('model-graph-example', {action: command})
    step = TraceStep(observation, space, action)
    return (step, step)


def _dot_graph(dot: str) -> dict[str, object]:
    operators = dict(re.findall(r'\{ (\d+) \[label ="([^"]*)", shape=rectangle\]; \}', dot))
    inputs: dict[str, list[str]] = {key: [] for key in operators}
    outputs: dict[str, list[str]] = {key: [] for key in operators}
    for line in dot.splitlines():
        edge = re.fullmatch(r'("[^"]+"|\d+) -> ("[^"]+"|\d+)', line.strip())
        if edge is None:
            continue
        source, target = edge.groups()
        if target in inputs:
            inputs[target].append(source.strip('"'))
        elif source in outputs:
            outputs[source].append(target.strip('"'))
    if not operators:
        raise ValueError('native MLX graph contains no captured operators')
    sources = re.findall(r'\{ rank=source; "([^"]+)"; \}', dot)
    sinks = re.findall(r'\{ rank=sink; "([^"]+)"; \}', dot)
    return dict(name='FixedMLXForward', doc_string=_NOTICE,
                node=[_node(name, inputs[key], outputs[key], name=f'{name}_{key}')
                      for key, name in operators.items()],
                input=[_value(name, ['native']) for name in sources],
                output=[_value(name, ['native']) for name in sinks])


def capture_model_graph(model: FlowIQLModel, *, example: Sequence[TraceStep] | None = None
                        ) -> tuple[dict[str, object], dict[str, object]]:
    steps = tuple(example) if example is not None else _example(model.policy)
    if not steps or steps[-1].space.terminal:
        raise ValueError('model graph example requires a nonterminal final decision')
    # Materialize initialization so the graph contains the model, not random weight construction.
    mx.eval(model.parameter_arrays())
    features = model.features([steps], recompute=False)
    q = model.predict_q(features)
    endpoint = model.policy.flow_endpoint_logits_batch(features.decisions,
        [mx.zeros((len(item.layout.roles),), dtype=mx.int32) for item in features.decisions],
        [mx.array(.5) for _ in features.decisions])
    values = dict(v=model.predict_v(features), q1=q.q1, q2=q.q2)
    values.update({f'endpoint_{index}': value for index, value in enumerate(endpoint)})
    stream = StringIO()
    mx.export_to_dot(stream, **values)
    dot = stream.getvalue()
    graph = _dot_graph(dot)
    # The same graph must execute successfully before it is presented as captured.
    mx.eval(values)
    metadata: dict[str, object] = dict(format='mlx-native-dot', purpose=_NOTICE,
        config=asdict(model.policy.policy_config), parameters=parameter_metadata(model),
        vocabulary_fingerprint=model.policy.vocabulary.fingerprint(),
        decisions=len(features.decisions), trace_positions=features.event_count,
        outputs={name: dict(shape=list(value.shape), dtype=str(value.dtype))
                 for name, value in values.items()}, native_dot=dot)
    return graph, metadata


def export_model_graph(model: FlowIQLModel, destination: Path, *,
                       example: Sequence[TraceStep] | None = None) -> Path:
    graph, metadata = capture_model_graph(model, example=example)
    path = destination if destination.name.endswith('.onnx.json') else destination / 'mlx-operators.onnx.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix('.dot').write_text(str(metadata.pop('native_dot')))
    document = dict(ir_version=10, producer_name='AutoSpire native MLX operators',
                    opset_import=_IMPORTS, graph=graph, functions=[], doc_string=_NOTICE,
                    metadata_props=[dict(key='capture', value=json.dumps(metadata))])
    path.write_text(json.dumps(document, indent=2))
    return path

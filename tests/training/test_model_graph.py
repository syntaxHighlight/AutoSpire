"""Native graph capture preserves model state and exposes real operator dependencies."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from encoding.vocabulary import Vocabulary
from policy.flow_iql import FlowIQLModel
from policy.mlx_config import MLXPolicyConfig
from policy.trace_input import TraceStep
from tests.policy.test_mlx_policy import decision
from training.model_graph import capture_model_graph, export_model_graph


def graph_fixture() -> tuple[FlowIQLModel, tuple[TraceStep, ...]]:
    raw = decision()
    step = TraceStep(raw.observation, raw.space, raw.action)
    model = FlowIQLModel(Vocabulary.from_observations([step.observation]), MLXPolicyConfig(
        dimension=16, scene_heads=2, trace_dimension=32, trace_loops=1,
        flow_dimension=16, flow_heads=2, flow_layers=1))
    return model, (step, step)


def test_capture_native_operators_preserves_weights_and_keys(tmp_path: Path) -> None:
    model, steps = graph_fixture()
    before = model.parameter_arrays()
    key = np.array(model.policy.training_key)
    rng = np.array(getattr(mx.random.state, '__getitem__')(0))
    graph, metadata = capture_model_graph(model, example=steps)
    assert metadata['decisions'] == 2 and metadata['trace_positions'] == 3
    assert graph['node'] and 'native_dot' in metadata
    assert 'q1' in str(metadata['outputs']) and 'endpoint_1' in str(metadata['outputs'])
    assert all(value is model.parameter_arrays()[name] for name, value in before.items())
    np.testing.assert_array_equal(key, np.array(model.policy.training_key))
    np.testing.assert_array_equal(rng, np.array(getattr(mx.random.state, '__getitem__')(0)))
    path = export_model_graph(model, tmp_path, example=steps)
    assert path.with_suffix('.dot').read_text().startswith('digraph')
    document = json.loads(path.read_text())
    assert document['graph']['node'] and 'not executable' in document['doc_string']

"""The MLX schematic reports actual dimensions and complete physical counts."""

import json
from pathlib import Path

from encoding.vocabulary import Vocabulary
from policy.flow_iql import FlowIQLModel
from policy.mlx_config import MLXPolicyConfig
from policy.parameters import parameter_metadata
from training.model_overview import export_model_overview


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

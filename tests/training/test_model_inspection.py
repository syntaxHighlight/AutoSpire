"""Both model inspection views remain accessible in a single Netron container."""

import json
from pathlib import Path

from tests.training.test_model_graph import graph_fixture
from training.model_inspection import export_model_inspection


def test_combined_inspection_exposes_both_views(tmp_path: Path) -> None:
    model, steps = graph_fixture()
    path = export_model_inspection(model, tmp_path, example=steps)
    document = json.loads(path.read_text())
    assert {row['name'] for row in document['functions']} == {'ArchitectureOverview', 'FixedMLXForward'}
    assert len(document['graph']['node']) == 2
    assert path.with_suffix('.dot').exists()

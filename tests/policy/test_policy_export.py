import importlib.util
import json
from pathlib import Path

import pytest
import torch

from autospire.encoding.tensors import Vocabulary
from autospire.game.actions import ActionSpace
from autospire.game.observation import ObservationAdapter
from autospire.policy.model import PolicyConfig, PolicyModel

_spec = importlib.util.spec_from_file_location(
    "export_policy_graph", Path(__file__).parents[2] / "scripts/maintenance/export_policy_graph.py",
)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


def test_export_contains_executable_encoder_decoder_and_matches_checkpoint(tmp_path):
    torch.set_num_threads(2)
    raw = json.loads((Path(__file__).parents[1] / "fixtures/protocol/card-selection.json").read_text())["before"]
    observation = ObservationAdapter(game_build="24724944", ascension=0).encode(raw)
    vocabulary = Vocabulary.from_observations([observation])
    model = PolicyModel(PolicyConfig(
        vocabulary=vocabulary, dimension=16, encoder_layers=1,
        identity_embedding_dim=12, category_embedding_dim=4, number_embedding_dim=6,
    )).eval()
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"policy_config": model.policy_config.to_dict(), "model": model.state_dict()},
               checkpoint)
    restored = _module.load_model(checkpoint)
    output = tmp_path / "graph.pt2"
    space = ActionSpace.from_response(raw)
    _module.export_graph(restored, observation, space, ("select_cards",), output)
    graph = torch.export.load(output)
    nodes = str(graph.graph)
    assert "scaled_dot_product_attention" in nodes
    assert "index_add" in nodes
    assert "pointer_query" in nodes and "decoder" in nodes and "encoder" in nodes
    metadata = json.loads(output.with_suffix(".json").read_text())
    assert metadata["candidates"] == list(space.options(("select_cards",)))
    assert metadata["policy_config"]["identity_embedding_dim"] == 12
    with pytest.raises(ValueError, match="already exists"):
        _module.export_graph(restored, observation, space, ("select_cards",), output)


def test_old_checkpoint_explains_missing_graph_metadata(tmp_path):
    checkpoint = tmp_path / "old.pt"
    torch.save({"model": {}}, checkpoint)
    with pytest.raises(ValueError, match="older training checkpoint"):
        _module.load_model(checkpoint)

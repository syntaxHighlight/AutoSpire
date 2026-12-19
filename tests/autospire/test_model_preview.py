import json
import sys
from pathlib import Path

import pytest

from autospire.cli import main
from autospire.representation import preview as model_preview


def test_preview_resolves_the_network_without_importing_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "autospire.yaml").write_text("model: model<&>.yaml\ntraining: missing-training.yaml\n")
    model = config_dir / "model<&>.yaml"
    model.write_text(
        "width: 64\nheads: 4\nhistorySlots: 3\nhistoryLayers: 2\nsceneLayers: ABA | CD\n"
        "historyWidth: 24\nhistoryHeads: 3\nembeddingWidth: 32\nprecision: bfloat16\n"
        "noncombatMapDepth: 3\n"
        "critic: {readoutLayers: 0}\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "autospire.training.online", None)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "netron", None)

    assert main(["preview"]) == 0
    output = Path(capsys.readouterr().out.strip())
    assert output == tmp_path / ".local/previews/model<&>-training.netron"
    document = output.read_text(encoding="utf-8")
    assert document.startswith('{\n  "signature": "netron:')
    graph = json.loads(document)
    assert graph["description"] == "model<&>.yaml (training)"
    metadata = {entry["name"]: entry["value"] for entry in graph["metadata"]}
    assert "Known trainable parameters" in metadata and "Trainable parameters" not in metadata
    module, = graph["modules"]
    nodes = {node["name"]: node for node in module["nodes"]}
    attributes = {name: {item["name"]: item["value"] for item in node["attributes"]} for name, node in nodes.items()}
    assert attributes["Public entities"]["embedding_width"] == 32
    assert attributes["Public entities"]["output_width"] == 64
    assert attributes["Public entities"]["unbound_parameters"] == "32 × entity vocabulary rows"
    assert nodes["Settled decision history"]["type"]["name"] == "MinGRU"
    history = attributes["Settled decision history"]
    assert history["pooling"] == "One attention query per slot"
    assert history["pooling_heads"] == 3
    assert history["recurrence"] == "Independent state per slot, shared MinGRU weights"
    assert history["output_slots"] == 3
    assert history["output_width"] == 64
    assert history["output_projection"] == "RMSNorm + shared linear projection per slot"
    assert history["parameter_count"] == "16,576"
    encoder = attributes["Public scene encoding"]
    assert encoder["noncombat_map_depth"] == 3
    assert set(encoder["leaf_folds"]) == {"effect", "intent", "parameter", "previous_intent"}
    assert "owner tags" in encoder["relations"]
    assert "map_child" in encoder["map_propagation"]
    assert "run_memory" in encoder["visibility"]
    assert [port["name"] for port in nodes["Public scene encoding"]["outputs"]] == [
        "scene_tokens", "preview_keys", "scene_row_mapping",
    ]
    assert "scene_tokens" in {port["name"] for port in nodes["Public scene"]["inputs"]}
    assert "scene_row_mapping" in {port["name"] for port in nodes["Successor entity prediction"]["inputs"]}
    assert attributes["Public scene"]["weight_set"] == "scene"
    assert attributes["Action-conditioned successor"]["weight_set"] == "successor"
    assert attributes["Public scene"]["schedule"] == "ABA"
    assert attributes["Action-conditioned successor"]["schedule"] == "CD"
    assert attributes["Public scene"]["distinct_blocks"] == 2
    assert int(attributes["Action-conditioned successor"]["parameter_count"].replace(",", "")) > 4224
    assert attributes["Scene summary slot"]["slots"] == ["summary"]
    assert attributes["Public scene"]["feed_forward_width"] == 160
    assert attributes["Public scene"]["activation"] == "SwiGLU"
    assert attributes["Public scene"]["normalization"] == "Pre-RMSNorm"
    assert {port["value"][0] for port in nodes["Action-conditioned successor"]["inputs"]} == {
        "augmented_scene",
    }
    assert {port["value"][0] for port in nodes["Append committed action"]["inputs"]} == {
        "actor_residual", "committed_action",
    }
    assert {port["value"][0] for port in nodes["Action route scoring"]["inputs"]} == {
        "actor_residual", "preview_keys", "legal_action_routes",
    }
    assert nodes["Action route scoring"]["type"]["name"] == "SwiGLU MLP"
    assert nodes["Successor entity prediction"]["type"]["name"] == "Entity Rows"
    assert attributes["Privileged value estimation"]["weight_set"] == "critic"
    assert attributes["Privileged value estimation"]["readout"] == "Linear"
    for key in ("width", "heads", "feed_forward_width", "compute_precision"):
        assert attributes["Privileged value estimation"][key] == attributes["Public scene"][key]
    assert {port["value"][0] for port in nodes["Privileged value estimation"]["inputs"]} == {
        "actor_residual", "history_tokens", "privileged_columns",
    }
    critic_outputs = ["remaining_progress"]
    assert [port["name"] for port in nodes["Privileged value estimation"]["outputs"]] == critic_outputs
    assert [port["name"] for port in module["outputs"]][-1:] == critic_outputs
    assert attributes["Privileged value estimation"]["bins"] == 51
    assert attributes["Privileged value estimation"]["layers"] == 4
    assert attributes["Privileged value estimation"]["hl_gauss_sigma_ratio"] == 1.25


@pytest.mark.parametrize("move_count", [17, 0])
def test_preview_can_bind_vocabulary_sizes_from_safetensors_header(tmp_path: Path, move_count: int) -> None:
    model = tmp_path / "model.yaml"
    model.write_text("width: 16\nheads: 2\nhistorySlots: 1\nhistoryLayers: 1\nsceneLayers: A | B\ncritic: {}\n")
    checkpoint = tmp_path / "round-0"
    checkpoint.mkdir()
    tensors = {"entities.embedding.weight": {"shape": [128, 72]},
               "critic.enemy_move.weight": {"shape": [move_count, 72]}}
    header = json.dumps(tensors).encode()
    (checkpoint / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header)
    output = tmp_path / "model.netron"

    assert main(["preview", "--model", str(model), "--vocabulary-from", str(checkpoint), "--output", str(output)]) == 0

    graph = json.loads(output.read_text())
    metadata = {entry["name"]: entry["value"] for entry in graph["metadata"]}
    assert metadata["Parameter share basis"] == "Unique parameters in this view"
    assert metadata["Entity vocabulary rows"] == "128"
    assert metadata["Enemy move vocabulary rows"] == str(move_count)
    layers = {node["name"]: {item["name"]: item["value"] for item in node["attributes"]}
              for node in graph["modules"][0]["nodes"]}
    assert layers["Public entities"]["parameter_count"] == "2,064"
    assert layers["Settled decision history"]["output_projection"] == "RMSNorm + shared linear projection per slot"
    total = sum(int(node["parameter_count"].replace(",", "")) for node in layers.values() if "parameter_count" in node)
    assert metadata["Trainable parameters"] == f"{total:,}"
    assert layers["Public entities"]["parameter_share"] == f"{2064 / total:.2%}"
    assert int(layers["Action-conditioned successor"]["parameter_count"].replace(",", "")) > 0


@pytest.mark.parametrize(("view", "expected"), [
    ("sampling", ["action_scores"]),
    ("training", ["action_scores", "predicted_entity_rows", "remaining_progress"]),
])
def test_preview_opens_requested_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, view: str, expected: list[str],
) -> None:
    model = tmp_path / "model.json"
    config = {
        "width": 16, "heads": 2, "historySlots": 1, "historyLayers": 1,
        "sceneLayers": "A | B", "critic": {"layers": 1},
    }
    model.write_text(json.dumps(config))
    output = tmp_path / "graphs/network.netron"
    opened: list[str] = []

    monkeypatch.setattr(model_preview, "open_model_preview", opened.append)
    assert main(["preview", "--model", str(model), "--view", view, "--output", str(output), "--open"]) == 0
    document = output.read_text(encoding="utf-8")
    assert opened == [document]
    module, = json.loads(document)["modules"]
    assert [port["name"] for port in module["outputs"]] == expected
    assert ("privileged_columns" in {port["name"] for port in module["inputs"]}) == (view == "training")


def test_preview_does_not_overwrite_its_model_config(tmp_path: Path) -> None:
    model = tmp_path / "model.yaml"
    original = "width: 16\nheads: 2\nhistorySlots: 1\nhistoryLayers: 1\nsceneLayers: A | B\ncritic: {}\n"
    model.write_text(original)

    assert main(["preview", "--model", str(model), "--output", str(model)]) == 1
    assert model.read_text() == original


def test_preview_renders_character_expert_metadata_and_scene_attributes(tmp_path: Path) -> None:
    model = tmp_path / "model.yaml"
    model.write_text(
        "width: 32\nheads: 4\nhistorySlots: 2\nhistoryLayers: 1\nsceneLayers: '[A-D] | E'\n"
        "precision: bfloat16\ncritic: {layers: 1}\n"
        "characterExperts:\n  layers: '[C-D]'\n  sharedWidth: 48\n  expertWidth: 48\n"
        "  characters: [Ironclad, Silent, Defect]\n"
    )
    output = tmp_path / "experts.netron"
    assert main(["preview", "--model", str(model), "--output", str(output)]) == 0
    graph = json.loads(output.read_text(encoding="utf-8"))
    metadata = {entry["name"]: entry["value"] for entry in graph["metadata"]}
    assert "Known active parameters per character" in metadata
    total = int(metadata["Known trainable parameters"].replace(",", ""))
    active = int(metadata["Known active parameters per character"].replace(",", ""))
    assert total > active > 0
    nodes = {node["name"]: {item["name"]: item["value"] for item in node["attributes"]}
             for node in graph["modules"][0]["nodes"]}
    assert nodes["Privileged value estimation"]["query"] == "Character-conditioned value token"
    scene = nodes["Public scene"]
    assert scene["character_expert_layers"] == "CD"
    assert scene["character_expert_shared_width"] == 48
    assert scene["character_expert_width"] == 48
    assert scene["character_expert_active_width"] == 96
    assert scene["character_experts"] == ["Ironclad", "Silent", "Defect"]

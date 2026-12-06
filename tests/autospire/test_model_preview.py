import json
import sys
from pathlib import Path

import pytest

from autospire.cli import main
from autospire.mlx_model import preview as model_preview


def test_preview_resolves_the_network_without_importing_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "autospire.yaml").write_text("model: model<&>.yaml\ntraining: missing-training.yaml\n")
    model = config_dir / "model<&>.yaml"
    model.write_text(
        "width: 64\nheads: 4\nhistorySlots: 3\nhistoryLayers: 2\nsceneLayers: ABA | BA\n"
        "historyWidth: 24\nhistoryHeads: 3\nembeddingWidth: 32\nprecision: bfloat16\n"
        "compression: {width: 32, heads: 2, layers: 3, sharing: perGroup}\n"
        "critic: {readoutLayers: 0}\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "autospire.training.online", None)
    monkeypatch.setitem(sys.modules, "autospire.training.replay", None)
    monkeypatch.setitem(sys.modules, "mlx.core", None)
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
    assert history["output_projection"] == "Shared linear projection per slot"
    assert history["parameter_count"] == "16,552"
    encoder = attributes["Public scene encoding"]
    assert encoder["pile_tokens_per_section"] == 2
    assert encoder["combat_piles"] == ["draw", "discard", "exhaust"]
    assert "public deck" in encoder["permanent_deck"]
    assert (encoder["compression_width"], encoder["compression_heads"], encoder["compression_layers"],
            encoder["compression_sharing"]) == (32, 2, 3, "perGroup")
    assert [port["name"] for port in nodes["Public scene encoding"]["outputs"]] == [
        "scene_tokens", "entity_keys", "scene_row_mapping",
    ]
    assert "scene_tokens" in {port["name"] for port in nodes["Public scene"]["inputs"]}
    assert "scene_row_mapping" in {port["name"] for port in nodes["Successor entity prediction"]["inputs"]}
    assert attributes["Public scene"]["weight_set"] == attributes["Action-conditioned scene"]["weight_set"] == "scene"
    assert attributes["Public scene"]["schedule"] == "ABA"
    assert attributes["Action-conditioned scene"]["schedule"] == "BA"
    assert attributes["Public scene"]["distinct_blocks"] == 2
    assert attributes["Action-conditioned scene"]["parameter_count"] == "0"
    assert attributes["Action-conditioned scene"]["blocks_reused_from_actor"] == "BA"
    assert attributes["Action slots"]["slots"] == ["operation", "source", "target"]
    assert attributes["Public scene"]["feed_forward_width"] == 160
    assert attributes["Public scene"]["activation"] == "SwiGLU"
    assert attributes["Public scene"]["normalization"] == "Pre-RMSNorm"
    assert {port["value"][0] for port in nodes["Action-conditioned scene"]["inputs"]} == {
        "augmented_scene",
    }
    assert {port["value"][0] for port in nodes["Append committed action"]["inputs"]} == {
        "actor_residual", "entity_keys", "committed_action",
    }
    assert {port["value"][0] for port in nodes["Action route scoring"]["inputs"]} == {
        "actor_residual", "entity_keys", "legal_action_routes",
    }
    assert {port["value"][0] for port in nodes["Next choice scoring"]["inputs"]} == {
        "actor_residual", "entity_keys", "choice_prefix",
    }
    assert "selection_prefix" not in {port["name"] for port in module["inputs"]}
    assert nodes["Action route scoring"]["type"]["name"] == "Dot Product"
    assert nodes["Successor entity prediction"]["type"]["name"] == "Entity Rows"
    assert attributes["Privileged value estimation"]["weight_set"] == "critic"
    assert attributes["Privileged value estimation"]["readout"] == "Linear"
    for key in ("width", "heads", "feed_forward_width", "compute_precision"):
        assert attributes["Privileged value estimation"][key] == attributes["Public scene"][key]
    assert {port["value"][0] for port in nodes["Privileged value estimation"]["inputs"]} == {
        "entity_tokens", "history_tokens", "privileged_columns",
    }
    critic_outputs = ["remaining_progress", "combat_survival"]
    assert [port["name"] for port in nodes["Privileged value estimation"]["outputs"]] == critic_outputs
    assert [port["name"] for port in module["outputs"]][-2:] == critic_outputs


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
    assert layers["Public entities"]["parameter_count"] == "2,048"
    assert layers["Settled decision history"]["output_projection"] == "Identity"
    total = sum(int(node["parameter_count"].replace(",", "")) for node in layers.values() if "parameter_count" in node)
    assert metadata["Trainable parameters"] == f"{total:,}"
    assert layers["Public entities"]["parameter_share"] == f"{2048 / total:.2%}"
    assert int(layers["Action-conditioned scene"]["parameter_count"].replace(",", "")) > 0


@pytest.mark.parametrize(("view", "critic", "expected"), [
    ("sampling", {"layers": 0}, ["action_scores", "choice_scores"]),
    ("training", None, ["action_scores", "choice_scores", "predicted_entity_rows"]),
])
def test_preview_opens_requested_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, view: str, critic: dict[str, int] | None, expected: list[str],
) -> None:
    model = tmp_path / "model.json"
    config = {"width": 16, "heads": 2, "historySlots": 1, "historyLayers": 1, "sceneLayers": "A | A"}
    model.write_text(json.dumps(config if critic is None else {**config, "critic": critic}))
    output = tmp_path / "graphs/network.netron"
    opened: list[str] = []

    monkeypatch.setattr(model_preview, "open_model_preview", opened.append)
    assert main(["preview", "--model", str(model), "--view", view, "--output", str(output), "--open"]) == 0
    document = output.read_text(encoding="utf-8")
    assert opened == [document]
    module, = json.loads(document)["modules"]
    assert [port["name"] for port in module["outputs"]] == expected
    assert "privileged_columns" not in {port["name"] for port in module["inputs"]}


def test_preview_does_not_overwrite_its_model_config(tmp_path: Path) -> None:
    model = tmp_path / "model.yaml"
    original = "width: 16\nheads: 2\nhistorySlots: 1\nhistoryLayers: 1\nsceneLayers: A | A\n"
    model.write_text(original)

    assert main(["preview", "--model", str(model), "--output", str(model)]) == 1
    assert model.read_text() == original

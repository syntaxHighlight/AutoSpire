import json
import sys
from pathlib import Path

import pytest

from autospire.cli import model_main
from autospire.mlx_model import preview as model_preview


def test_preview_resolves_the_network_without_importing_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    model = tmp_path / "model<&>.yaml"
    model.write_text(
        "width: 64\nheads: 4\nhistorySlots: 3\nhistoryLayers: 2\nsceneLayers: 1\n"
        "historyWidth: 24\nhistoryHeads: 3\nembeddingWidth: 32\n"
        "policyHeadHiddenWidth: 48\nsuccessorHeadLayers: 2\n"
        "critic: {width: 24, heads: 3, transformerFeedForwardWidth: 48, readoutLayers: 0}\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "autospire.training.online", None)
    monkeypatch.setitem(sys.modules, "autospire.training.replay", None)
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    monkeypatch.setitem(sys.modules, "netron", None)

    assert model_main(["preview", str(model)]) == 0
    output = Path(capsys.readouterr().out.strip())
    assert output == tmp_path / ".local/previews/model<&>-training.netron"
    document = output.read_text(encoding="utf-8")
    assert document.startswith('{\n  "signature": "netron:')
    graph = json.loads(document)
    assert graph["description"] == "model<&>.yaml (training)"
    module, = graph["modules"]
    nodes = {node["name"]: node for node in module["nodes"]}
    attributes = {name: {item["name"]: item["value"] for item in node["attributes"]} for name, node in nodes.items()}
    assert attributes["Public entities"]["embedding_width"] == 32
    assert attributes["Public entities"]["output_width"] == 64
    assert nodes["Settled decision history"]["type"]["name"] == "MinGRU"
    assert attributes["Settled decision history"]["output_slots"] == 3
    assert attributes["Settled decision history"]["output_width"] == 64
    assert attributes["Public scene"] == attributes["Scene at each scored choice prefix"] == attributes["Action-conditioned scene"]
    assert attributes["Public scene"]["weight_set"] == "scene"
    assert attributes["Public scene"]["feed_forward_width"] == 160
    assert attributes["Public scene"]["activation"] == "SwiGLU"
    assert attributes["Public scene"]["normalization"] == "Pre-RMSNorm"
    assert {port["value"][0] for port in nodes["Action-conditioned scene"]["inputs"]} == {
        "action_entities", "history_tokens", "committed_action",
    }
    assert {port["value"][0] for port in nodes["Action route scoring"]["inputs"]} == {
        "public_scene", "legal_action_routes",
    }
    assert {port["value"][0] for port in nodes["Scene at each scored choice prefix"]["inputs"]} == {
        "prefix_entities", "history_tokens", "choice_prefix",
    }
    assert attributes["Mark picked entities"] == attributes["Mark final selections"]
    assert attributes["Action route scoring"] == attributes["Next choice scoring"]
    assert "selection_prefix" not in {port["name"] for port in module["inputs"]}
    assert attributes["Action route scoring"]["readout"] == "GELU MLP: 1 × 48"
    assert attributes["Successor entity prediction"]["readout"] == "GELU MLP: 2 × 64"
    assert attributes["Privileged value estimation"]["readout"] == "Linear"
    assert {port["value"][0] for port in nodes["Privileged value estimation"]["inputs"]} == {
        "public_scene", "privileged_columns",
    }


@pytest.mark.parametrize(("view", "critic", "expected"), [
    ("sampling", {"layers": 0}, ["action_scores", "choice_scores"]),
    ("training", None, ["action_scores", "choice_scores", "predicted_entity_rows"]),
])
def test_preview_opens_requested_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, view: str, critic: dict[str, int] | None, expected: list[str],
) -> None:
    model = tmp_path / "model.json"
    config = {"width": 16, "heads": 2, "historySlots": 1, "historyLayers": 1, "sceneLayers": 1}
    model.write_text(json.dumps(config if critic is None else {**config, "critic": critic}))
    output = tmp_path / "graphs/network.netron"
    opened: list[str] = []

    monkeypatch.setattr(model_preview, "open_model_preview", opened.append)
    assert model_main(["preview", str(model), "--view", view, "--output", str(output), "--open"]) == 0
    document = output.read_text(encoding="utf-8")
    assert opened == [document]
    module, = json.loads(document)["modules"]
    assert [port["name"] for port in module["outputs"]] == expected
    assert "privileged_columns" not in {port["name"] for port in module["inputs"]}


def test_preview_does_not_overwrite_its_model_config(tmp_path: Path) -> None:
    model = tmp_path / "model.yaml"
    original = "width: 16\nheads: 2\nhistorySlots: 1\nhistoryLayers: 1\nsceneLayers: 1\n"
    model.write_text(original)

    assert model_main(["preview", str(model), "--output", str(model)]) == 1
    assert model.read_text() == original

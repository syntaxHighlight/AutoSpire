import json
import sys
from pathlib import Path

import pytest

from autospire.cli import main


def test_preview_resolves_the_network_without_importing_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "autospire.yaml").write_text("model: model<&>.yaml\ntraining: missing-training.yaml\n")
    model = config_dir / "model<&>.yaml"
    model.write_text(
        "width: 64\nheads: 4\nsceneLayers: ABA\n"
        "precision: bfloat16\n"
        "noncombatMapDepth: 3\n"
        "critic: {readoutLayers: 0}\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "autospire.training.online", None)

    assert main(["preview"]) == 0
    output = Path(capsys.readouterr().out.strip())
    assert output == tmp_path / ".local/previews/model<&>-training.json"
    document = output.read_text(encoding="utf-8")
    graph = json.loads(document)
    assert graph["format"] == "autospire-architecture-v1"
    assert graph["description"] == "model<&>.yaml (training)"
    metadata = {entry["name"]: entry["value"] for entry in graph["metadata"]}
    assert "Known trainable parameters" in metadata and "Trainable parameters" not in metadata
    module, = graph["modules"]
    nodes = {node["name"]: node for node in module["nodes"]}
    attributes = {name: {item["name"]: item["value"] for item in node["attributes"]} for name, node in nodes.items()}
    assert attributes["Public entities"]["embedding_width"] == 64
    assert attributes["Public entities"]["output_width"] == 64
    assert attributes["Public entities"]["unbound_parameters"] == "64 × entity vocabulary rows"
    entity_subnodes = {
        sub["name"]: {item["name"]: item["value"] for item in sub["attributes"]}
        for sub in nodes["Public entities"]["subnodes"]
    }
    assert set(entity_subnodes) == {"Entity EmbeddingBag", "Entity normalization", "Entity FFN"}
    assert sum(int(sub["parameter_count"].replace(",", "")) for sub in entity_subnodes.values()) == int(
        attributes["Public entities"]["parameter_count"].replace(",", "")
    )
    assert "Settled decision history" not in nodes
    encoder = attributes["Public scene encoding"]
    assert encoder["noncombat_map_depth"] == 3
    assert set(encoder["leaf_folds"]) == {"effect", "intent", "parameter", "previous_intent", "target_damage"}
    assert "owner bindings" in encoder["relations"]
    assert "map_summary" in encoder["map_propagation"]
    assert "run_memory" in encoder["combat_hidden_sections"]
    assert [port["name"] for port in nodes["Public scene encoding"]["outputs"]] == [
        "scene_tokens", "preview_keys",
    ]
    assert "scene_tokens" in {port["name"] for port in nodes["Public scene"]["inputs"]}
    assert "Action-conditioned successor" not in nodes
    assert "Successor entity prediction" not in nodes
    assert attributes["Public scene"]["weight_set"] == "scene"
    assert attributes["Public scene"]["schedule"] == "ABA"
    assert attributes["Public scene"]["distinct_blocks"] == 2
    assert attributes["Scene summary slot"]["slots"] == ["summary"]
    assert attributes["Public scene"]["feed_forward_width"] == 192
    assert attributes["Public scene"]["activation"] == "SwiGLU"
    assert attributes["Public scene"]["normalization"] == "Pre-RMSNorm"
    assert {port["value"][0] for port in nodes["Action route scoring"]["inputs"]} == {
        "actor_residual", "preview_keys", "legal_action_routes",
    }
    assert nodes["Action route scoring"]["type"]["name"] == "Hierarchical Action Head"
    assert attributes["Privileged value estimation"]["weight_set"] == "critic"
    assert attributes["Privileged value estimation"]["readout"] == "Linear"
    for key in ("width", "heads", "feed_forward_width", "compute_precision"):
        assert attributes["Privileged value estimation"][key] == attributes["Public scene"][key]
    assert {port["value"][0] for port in nodes["Privileged value estimation"]["inputs"]} == {
        "actor_residual", "privileged_columns",
    }
    critic_outputs = ["win_logit"]
    assert [port["name"] for port in nodes["Privileged value estimation"]["outputs"]] == critic_outputs
    assert [port["name"] for port in module["outputs"]][-len(critic_outputs):] == critic_outputs
    assert attributes["Privileged value estimation"]["layers"] == 4
    assert "bins" not in attributes["Privileged value estimation"]
    assert "hl_gauss_sigma_ratio" not in attributes["Privileged value estimation"]


@pytest.mark.parametrize("move_count", [17, 0])
def test_preview_can_bind_vocabulary_sizes_from_checkpoint_manifest(tmp_path: Path, move_count: int) -> None:
    model = tmp_path / "model.yaml"
    model.write_text("width: 16\nheads: 2\nsceneLayers: A\ncritic: {}\n")
    checkpoint = tmp_path / "round-0"
    checkpoint.mkdir()
    manifest = {"vocabulary": {"tableSize": 128, "criticMoveCount": move_count}}
    (checkpoint / "checkpoint.json").write_text(json.dumps(manifest), encoding="utf-8")
    output = tmp_path / "model.json"

    assert main(["preview", "--model", str(model), "--vocabulary-from", str(checkpoint), "--output", str(output)]) == 0

    graph = json.loads(output.read_text())
    metadata = {entry["name"]: entry["value"] for entry in graph["metadata"]}
    assert metadata["Parameter share basis"] == "Unique parameters in this view"
    assert metadata["Entity vocabulary rows"] == "128"
    assert metadata["Enemy move vocabulary rows"] == str(move_count)
    raw_nodes = {node["name"]: node for node in graph["modules"][0]["nodes"]}
    layers = {name: {item["name"]: item["value"] for item in node["attributes"]}
              for name, node in raw_nodes.items()}
    assert layers["Public entities"]["parameter_count"] == "2,880"
    entity_subnodes = raw_nodes["Public entities"]["subnodes"]
    assert {sub["name"] for sub in entity_subnodes} == {"Entity EmbeddingBag", "Entity normalization", "Entity FFN"}
    entity_subnode_sum = sum(
        int({item["name"]: item["value"] for item in sub["attributes"]}["parameter_count"].replace(",", ""))
        for sub in entity_subnodes
    )
    assert entity_subnode_sum == int(layers["Public entities"]["parameter_count"].replace(",", ""))
    total = sum(int(node["parameter_count"].replace(",", "")) for node in layers.values() if "parameter_count" in node)
    assert metadata["Trainable parameters"] == f"{total:,}"
    assert layers["Public entities"]["parameter_share"] == f"{2880 / total:.2%}"


@pytest.mark.parametrize(("view", "expected"), [
    ("sampling", ["action_scores"]),
    ("training", ["action_scores", "win_logit"]),
])
def test_preview_exports_requested_view(
    tmp_path: Path, view: str, expected: list[str],
) -> None:
    model = tmp_path / "model.json"
    config = {
        "width": 16, "heads": 2,
        "sceneLayers": "A", "critic": {"layers": 1},
    }
    model.write_text(json.dumps(config))
    output = tmp_path / "graphs/network.json"

    assert main(["preview", "--model", str(model), "--view", view, "--output", str(output)]) == 0
    document = output.read_text(encoding="utf-8")
    module, = json.loads(document)["modules"]
    assert [port["name"] for port in module["outputs"]] == expected
    assert ("privileged_columns" in {port["name"] for port in module["inputs"]}) == (view == "training")


def test_preview_does_not_overwrite_its_model_config(tmp_path: Path) -> None:
    model = tmp_path / "model.yaml"
    original = "width: 16\nheads: 2\nsceneLayers: A\ncritic: {}\n"
    model.write_text(original)

    assert main(["preview", "--model", str(model), "--output", str(model)]) == 1
    assert model.read_text() == original


def test_preview_renders_character_expert_metadata_and_scene_attributes(tmp_path: Path) -> None:
    model = tmp_path / "model.yaml"
    model.write_text(
        "width: 32\nheads: 4\nsceneLayers: '[A-D]'\n"
        "precision: bfloat16\ncritic: {layers: 1}\n"
        "characterExperts:\n  layers: '[C-D]'\n  sharedWidth: 48\n  expertWidth: 48\n"
        "  characters: [Ironclad, Silent, Defect]\n"
    )
    output = tmp_path / "experts.json"
    assert main(["preview", "--model", str(model), "--output", str(output)]) == 0
    graph = json.loads(output.read_text(encoding="utf-8"))
    metadata = {entry["name"]: entry["value"] for entry in graph["metadata"]}
    assert "Known active parameters" in metadata
    total = int(metadata["Known trainable parameters"].replace(",", ""))
    active = int(metadata["Known active parameters"].replace(",", ""))
    assert total > active > 0
    nodes = {node["name"]: {item["name"]: item["value"] for item in node["attributes"]}
             for node in graph["modules"][0]["nodes"]}
    assert nodes["Privileged value estimation"]["query"] == "Value token + character, scene, ascension and act embeddings"
    scene = nodes["Public scene"]
    assert scene["character_expert_layers"] == "CD"
    assert scene["character_expert_shared_width"] == 48
    assert scene["character_expert_width"] == 48
    assert scene["character_expert_active_width"] == 96
    assert scene["character_experts"] == ["Ironclad", "Silent", "Defect"]


def test_reflect_model_graph_matches_real_recipe_policy_parameters() -> None:
    from autospire.config import ModelConfig
    from autospire.representation.preview import reflect_model_graph
    from autospire.torch_model.recipe_runtime import recipe_policy

    cfg = ModelConfig.from_json({
        "width": 32, "heads": 2, "sceneLayers": "AB", "precision": "float32",
        "critic": {"layers": 1, "readoutLayers": 1},
    })
    model = recipe_policy(64, cfg, critic_move_count=16)
    expected_total = sum(p.numel() for p in model.parameters())

    doc = json.loads(reflect_model_graph(model, "unit-test"))
    assert doc["format"] == "autospire-architecture-v1"
    meta = {m["name"]: m["value"] for m in doc["metadata"]}
    assert meta["Trainable parameters"] == f"{expected_total:,}"

    nodes = doc["modules"][0]["nodes"]
    reflected_sum = 0
    kinds = set()
    for n in nodes:
        kinds.add(n["type"]["name"])
        attrs = {a["name"]: a["value"] for a in n["attributes"]}
        reflected_sum += int(attrs["parameter_count"].replace(",", ""))
    assert reflected_sum == expected_total
    assert {"EntityRecipeEncoder", "TransformerStack", "ActionHead", "CriticHead"} <= kinds


def test_preview_renders_v5_with_separate_expert_layers_and_hierarchical_action_head(tmp_path: Path) -> None:
    from autospire.config import ModelConfig, read_config
    from autospire.representation.preview import reflect_model_graph
    from autospire.torch_model.recipe_runtime import recipe_policy

    v5_yaml = Path(__file__).resolve().parents[2] / "configs/models/scene-l12-d384-v5.yaml"
    out_train = tmp_path / "v5-train.json"
    out_sample = tmp_path / "v5-sample.json"
    assert main(["preview", "--model", str(v5_yaml), "--view", "training", "--output", str(out_train)]) == 0
    assert main(["preview", "--model", str(v5_yaml), "--view", "sampling", "--output", str(out_sample)]) == 0

    graph = json.loads(out_train.read_text(encoding="utf-8"))
    metadata = {entry["name"]: entry["value"] for entry in graph["metadata"]}
    assert "Known active parameters" in metadata
    total = int(metadata["Known trainable parameters"].replace(",", ""))
    active = int(metadata["Known active parameters"].replace(",", ""))
    assert total > active > 0
    module, = graph["modules"]
    assert [port["name"] for port in module["outputs"]] == [
        "action_scores", "win_logit",
    ]
    nodes = {node["name"]: {item["name"]: item["value"] for item in node["attributes"]} for node in module["nodes"]}
    assert "Action-conditioned successor" not in nodes
    assert "Successor entity prediction" not in nodes
    assert nodes["Public scene"]["scene_experts"] == ["combat", "card_select", "map", "meta"]
    assert nodes["Public scene"]["active_feed_forward_width"] == 1152
    assert nodes["Public scene"]["character_expert_layers"] == "ABCD"
    assert nodes["Public scene"]["character_expert_shared_width"] == 640
    assert nodes["Public scene"]["scene_expert_layers"] == "IJKL"
    assert nodes["Public scene"]["scene_expert_shared_width"] == 896
    assert nodes["Public scene"]["dense_layers"] == "EFGH"
    assert nodes["Action route scoring"]["joint_log_probability"] == "log P(group | state) + log P(action | group, state)"
    assert nodes["Action route scoring"]["scene_output_heads"] == ["combat", "card_select", "map", "meta"]
    assert nodes["Action route scoring"]["scene_conditioning"] == "Scene Embedding + FiLM (scale/shift)"
    assert nodes["Action route scoring"]["scalar_projection"] == "per-role"
    critic_node = nodes["Privileged value estimation"]
    assert "domain_readouts" not in critic_node
    assert critic_node["heads_output"] == "Final win logit"
    assert critic_node["feed_forward_width"] == 1152
    assert critic_node["readout_out_features"] == 1
    assert not any("expert" in key for key in critic_node)
    assert critic_node["draw_next_turn_embedding"] is True

    cfg = ModelConfig.from_json(read_config(v5_yaml))
    import torch

    with torch.device("meta"):
        model = recipe_policy(128, cfg, critic_move_count=16, device=torch.device("meta"))
    assert critic_node["feed_forward_width"] == model.critic.transformer.blocks[0].active_feed_forward_width
    doc = json.loads(reflect_model_graph(model, "v5-test"))
    reflected = doc["modules"][0]
    reflected_kinds = {n["type"]["name"] for n in reflected["nodes"]}
    live = {n["name"]: {a["name"]: a["value"] for a in n["attributes"]} for n in reflected["nodes"]}
    assert [p["name"] for p in reflected["outputs"]] == ["action_scores", "win_logit"]
    assert live["scene"]["dense_layers"] == "EFGH"
    assert live["scene"]["character_expert_layers"] == "ABCD"
    assert live["scene"]["scene_expert_layers"] == "IJKL"
    assert live["scene"]["scene_expert_shared_width"] == 896
    assert live["action_head"]["joint_log_probability"] == nodes["Action route scoring"]["joint_log_probability"]
    assert live["critic"]["readout_out_features"] == 1
    assert "SuccessorHead" not in reflected_kinds
    assert "ActionHead" in reflected_kinds
    assert "ModuleDict" not in reflected_kinds
    assert "CriticHead" in reflected_kinds


def test_preview_heterogeneous_character_and_scene_expert_layers_and_dense_critic(tmp_path: Path) -> None:
    import torch

    from autospire.config import ModelConfig
    from autospire.torch_model.recipe_runtime import recipe_policy

    cfg_dict = {
        "width": 256,
        "heads": 4,
        "sceneLayers": "[A-H]",
        "precision": "bfloat16",
        "characterExperts": {
            "layers": "[A-D]",
            "sharedWidth": 256,
            "expertWidth": 384,
            "characters": ["Ironclad", "Silent", "Defect"],
        },
        "sceneExperts": {
            "layers": "[E-H]",
            "expertWidth": 256,
            "scenes": ["combat", "card_select", "map", "meta"],
        },
        "critic": {
            "layers": 2,
            "readoutLayers": 1,
        },
    }
    model_path = tmp_path / "hetero.json"
    model_path.write_text(json.dumps(cfg_dict), encoding="utf-8")
    out_path = tmp_path / "hetero-preview.json"

    assert main(["preview", "--model", str(model_path), "--view", "training", "--output", str(out_path)]) == 0
    graph = json.loads(out_path.read_text(encoding="utf-8"))
    nodes = {
        node["name"]: {item["name"]: item["value"] for item in node["attributes"]}
        for node in graph["modules"][0]["nodes"]
    }

    cfg = ModelConfig.from_json(cfg_dict)
    with torch.device("meta"):
        meta_model = recipe_policy(0, cfg, critic_move_count=0, device=torch.device("meta"))

    expected_layer_widths = {
        sym: block.active_feed_forward_width
        for sym, block in zip("ABCDEFGH", meta_model.scene.blocks, strict=True)
    }
    assert expected_layer_widths == {
        "A": 640, "B": 640, "C": 640, "D": 640,
        "E": 1024, "F": 1024, "G": 1024, "H": 1024,
    }
    scene_node = nodes["Public scene"]
    assert scene_node["layer_active_feed_forward_widths"] == expected_layer_widths
    assert scene_node["active_feed_forward_width"] == expected_layer_widths

    critic_node = nodes["Privileged value estimation"]
    expected_critic_ffn = meta_model.critic.transformer.blocks[0].active_feed_forward_width
    assert expected_critic_ffn == 768
    assert critic_node["feed_forward_width"] == expected_critic_ffn
    assert critic_node["readout_out_features"] == 1
    assert critic_node["draw_next_turn_embedding"] is True
    assert not any("expert" in key for key in critic_node)


def test_reflect_model_graph_emits_expandable_subnodes_for_compound_modules() -> None:
    from autospire.config import ModelConfig
    from autospire.representation.preview import reflect_model_graph
    from autospire.torch_model.recipe_runtime import recipe_policy

    cfg = ModelConfig.from_json({
        "width": 32, "heads": 2, "sceneLayers": "AB", "precision": "float32",
        "critic": {"layers": 1, "readoutLayers": 1},
    })
    model = recipe_policy(64, cfg, critic_move_count=16)
    doc = json.loads(reflect_model_graph(model, "subnodes-test"))
    by_name = {n["name"]: n for n in doc["modules"][0]["nodes"]}
    for compound in ("entities", "scene_encoder", "scene", "action_head", "critic"):
        subnodes = by_name[compound].get("subnodes")
        assert isinstance(subnodes, list) and len(subnodes) >= 2, f"{compound} missing subnodes"
        assert subnodes[0]["inputs"] == by_name[compound]["inputs"]
        assert subnodes[-1]["outputs"] == by_name[compound]["outputs"]

"""Describe the configured architecture for Netron's native graph viewer."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from autospire.config import (
    ModelConfig,
    default_feed_forward_width,
    readout_hidden_widths,
    scene_feed_forward_width,
)
from autospire.json_types import JSONObject, JSONValue


def _port(name: str) -> JSONObject:
    return {"name": name, "value": [name]}


def _node(name: str, kind: str, inputs: tuple[str, ...], output: str, **attributes: JSONValue) -> JSONObject:
    return {
        "name": name, "type": {"name": kind},
        "inputs": [_port(value) for value in inputs], "outputs": [_port(output)],
        "attributes": [{"name": key, "value": value} for key, value in attributes.items()],
    }


def _readout(widths: tuple[int, ...]) -> str:
    return f"GELU MLP: {len(widths)} × {widths[0]}" if widths else "Linear"


def render_model_preview(config: ModelConfig, title: str, *, training: bool) -> str:
    width = config.width
    history_width = config.history_width or width
    scene_attributes: JSONObject = {
        "weight_set": "scene", "layers": config.scene_layers, "width": width,
        "heads": config.heads, "head_width": width // config.heads,
        "feed_forward_width": scene_feed_forward_width(width, config.feed_forward_width),
        "activation": "SwiGLU", "normalization": "Pre-RMSNorm", "compute_precision": config.precision,
    }
    scene_inputs = ("entity_tokens", "history_tokens")
    inputs = ["public_entity_recipes", "settled_history", "legal_action_routes"]
    outputs = ["action_scores", "choice_scores"]
    choice_source = "committed_action" if training else "action_scores"
    policy_attributes: JSONObject = {
        "weight_set": "policy",
        "readout": _readout(readout_hidden_widths(width, config.policy_head_hidden_width, config.policy_head_layers)),
        "score": "One scalar per legal candidate",
    }
    marker_attributes: JSONObject = {
        "weight_set": "selection_markers", "ordered": "Include pick positions",
        "repeated": "Accumulate one marker per pick", "retain_selected_rows": True,
    }
    nodes: list[JSONValue] = [
        _node("Public entities", "Entity Embedding", ("public_entity_recipes",), "entity_tokens",
              embedding_width=config.embedding_width or width, output_width=width,
              compute_precision=config.embedding_precision or config.precision,
              normalization=config.embedding_normalization),
        _node("Settled decision history", "MinGRU", ("settled_history",), "history_tokens",
              layers=config.history_layers, width=history_width,
              pooling_heads=config.history_heads or config.heads,
              pooling_feed_forward_width=config.history_feed_forward_width or default_feed_forward_width(history_width),
              output_slots=config.history_slots, output_width=width),
        _node("Public scene", "Scene Transformer", scene_inputs, "public_scene", **scene_attributes),
        _node("Action route scoring", "Policy Head", ("public_scene", "legal_action_routes"),
              "action_scores", **policy_attributes),
        _node("Choice prefix", "Choice Prompt", (choice_source, "legal_action_routes"), "choice_prefix",
              source="Replay the recorded action" if training else "Republish the scene after each selection",
              prompt_fields="Operation, picked count and choice bounds"),
        _node("Mark picked entities", "Selection Markers", ("entity_tokens", "choice_prefix"), "prefix_entities",
              **marker_attributes),
        _node("Scene at each scored choice prefix", "Scene Transformer",
              ("prefix_entities", "history_tokens", "choice_prefix"), "choice_scene", **scene_attributes),
        _node("Next choice scoring", "Policy Head", ("choice_scene", "choice_prefix"), "choice_scores",
              **policy_attributes),
    ]
    if training:
        inputs.append("committed_action")
        outputs.append("predicted_entity_rows")
        nodes.extend((
            _node("Mark final selections", "Selection Markers", ("entity_tokens", "committed_action"),
                  "action_entities", **marker_attributes),
            _node("Action-conditioned scene", "Scene Transformer", ("action_entities", "history_tokens", "committed_action"),
                  "conditioned_scene", **scene_attributes),
            _node("Successor entity prediction", "Successor Head", ("conditioned_scene",), "predicted_entity_rows",
                  readout=_readout(readout_hidden_widths(
                      width, config.successor_head_hidden_width, config.successor_head_layers,
                  )), output_width=width),
        ))
        if (critic := config.critic) is not None:
            inputs.append("privileged_columns")
            outputs.append("remaining_progress")
            critic_attributes: JSONObject = {
                "width": critic.width, "compute_precision": "float32",
                "readout": _readout((critic.readout_hidden_width or critic.hidden_width,) * critic.readout_layers),
            }
            if critic.layers:
                critic_attributes.update(
                    layers=critic.layers, heads=critic.heads,
                    feed_forward_width=critic.transformer_feed_forward_width or critic.hidden_width,
                    activation="SwiGLU", normalization="Pre-RMSNorm",
                )
            nodes.append(_node(
                "Privileged value estimation", "Critic Transformer" if critic.layers else "Critic Masked Pooling",
                ("public_scene", "privileged_columns"), "remaining_progress", **critic_attributes,
            ))

    # Netron detects native messages by the signature at the start of the file.
    document: JSONObject = {
        "signature": "netron:autospire", "format": "AutoSpire Architecture", "producer": "AutoSpire",
        "description": f"{title} ({'training' if training else 'sampling'})",
        "modules": [{"inputs": [_port(name) for name in inputs],
                     "outputs": [_port(name) for name in outputs], "nodes": nodes}],
    }
    return json.dumps(document, ensure_ascii=False, indent=2) + "\n"


def open_model_preview(document: str) -> None:
    try:
        import netron
    except ModuleNotFoundError as error:
        if error.name != "netron":
            raise
        raise RuntimeError("Install the preview extra to open Netron (uv run --extra preview … --open)") from error

    # Netron serves companion files from the model directory. Give it an isolated source.
    with TemporaryDirectory(prefix="autospire-netron-") as directory:
        netron.serve(str(Path(directory) / "model.netron"), data=bytearray(document, "utf-8"),
                     address=("127.0.0.1", 0), browse=True)
        netron.wait()

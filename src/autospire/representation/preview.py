"""Describe the configured architecture for Netron's native graph viewer."""

import json
from os import fstat
from pathlib import Path
from tempfile import TemporaryDirectory

from autospire.config import ModelConfig, scene_feed_forward_width
from autospire.json_types import JSONObject, JSONValue, json_object, load_json

from .preview_parameters import parameter_breakdown
from .scene_layout import LEAF_FOLD_KINDS


def preview_vocabulary_sizes(checkpoint: Path, *, include_critic: bool) -> tuple[int, int]:
    """Read the two vocabulary dimensions without loading tensors or PyTorch."""
    weights = checkpoint / "model.safetensors"
    with weights.open("rb") as stream:
        prefix = stream.read(8)
        size = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or not 2 <= size <= min(100_000_000, fstat(stream.fileno()).st_size - 8):
            raise ValueError(f"Invalid Safetensors header in {weights}")
        header = json_object(load_json(stream.read(size)), str(weights))

    def rows(name: str, *, minimum: int) -> int:
        tensor = json_object(header.get(name), name)
        shape = tensor.get("shape")
        if not isinstance(shape, list) or len(shape) != 2:
            raise ValueError(f"Invalid embedding shape for {name} in {weights}")
        count, width = shape
        if type(count) is not int or count < minimum or type(width) is not int or width < 1:
            raise ValueError(f"Invalid embedding shape for {name} in {weights}")
        return count

    return rows("entities.embedding.weight", minimum=1), rows("critic.enemy_move.weight", minimum=0) if include_critic else 0


def _port(name: str) -> JSONObject:
    return {"name": name, "value": [name]}


def _node(
    name: str, kind: str, inputs: tuple[str, ...], outputs: str | tuple[str, ...], **attributes: JSONValue,
) -> JSONObject:
    return {
        "name": name, "type": {"name": kind},
        "inputs": [_port(value) for value in inputs],
        "outputs": [_port(value) for value in ((outputs,) if isinstance(outputs, str) else outputs)],
        "attributes": [{"name": key, "value": value} for key, value in attributes.items()],
    }


def _readout(widths: tuple[int, ...]) -> str:
    return f"GELU MLP: {len(widths)} × {widths[0]}" if widths else "Linear"


def render_model_preview(
    config: ModelConfig, title: str, *, training: bool, vocabulary_sizes: tuple[int, int] | None = None,
) -> str:
    width = config.width
    history_width = config.history_width or width
    scene_hidden = scene_feed_forward_width(width, config.feed_forward_width)
    vocabulary_size, critic_move_count = vocabulary_sizes or (0, 0)
    counts = parameter_breakdown(config, training=training, vocabulary_size=vocabulary_size,
                                 critic_move_count=critic_move_count)
    total = sum(counts.values())
    sizes = {key: {"parameter_count": f"{count:,}", "parameter_share": f"{count / total:.2%}"}
             for key, count in counts.items()}
    if vocabulary_sizes is None:
        sizes["embedding"]["unbound_parameters"] = f"{config.embedding_width or width} × entity vocabulary rows"
        if training:
            sizes["critic"]["unbound_parameters"] = f"{width} × enemy move vocabulary rows"
    metadata: list[JSONValue] = [
        {"name": "Trainable parameters" if vocabulary_sizes is not None else "Known trainable parameters",
         "value": f"{total:,}"},
        {"name": "Parameter share basis", "value": "Unique parameters in this view" if vocabulary_sizes is not None
         else "Known unique parameters in this view. Bind vocabulary sizes for the full count."},
    ]
    if config.character_experts is not None:
        active_total = sum(parameter_breakdown(
            config, training=training, vocabulary_size=vocabulary_size,
            critic_move_count=critic_move_count, active_only=True,
        ).values())
        metadata.insert(1, {
            "name": "Active parameters per character" if vocabulary_sizes is not None else "Known active parameters per character",
            "value": f"{active_total:,}",
        })
    if vocabulary_sizes is not None:
        metadata.append({"name": "Entity vocabulary rows", "value": f"{vocabulary_size:,}"})
        if training:
            metadata.append({"name": "Enemy move vocabulary rows", "value": f"{critic_move_count:,}"})
    scene_attributes: JSONObject = {
        "weight_set": "scene", "width": width,
        "heads": config.heads, "head_width": width // config.heads,
        "feed_forward_width": scene_hidden,
        "activation": "SwiGLU", "normalization": "Pre-RMSNorm", "compute_precision": config.precision,
    }
    inputs = ["public_entity_recipes", "settled_history", "legal_action_routes"]
    outputs = ["action_scores", "choice_scores"]
    choice_source = "committed_action" if training else "action_scores"
    policy_attributes: JSONObject = {
        "readout": "2-layer SwiGLU MLP over post-backbone contextual entity representations H and scene summary",
        "operand_fusion": "Operation + role-typed contextual H[operand] + combat target_preview",
        "travel": "Score each legal native route using its floor, left-to-right rank on that floor and contextual map node",
        **({"logit_softcap": config.logit_softcap} if config.logit_softcap is not None else {}),
    }
    actor_scene_attributes: JSONObject = dict(scene_attributes)
    if (experts := config.character_experts) is not None:
        actor_scene_attributes.update(
            character_expert_layers=experts.layers,
            character_expert_shared_width=experts.shared_width,
            character_expert_width=experts.expert_width,
            character_expert_active_width=experts.shared_width + experts.expert_width,
            character_experts=list(experts.characters),
        )
    encoded_outputs = ("scene_tokens", "preview_keys", "scene_row_mapping") if training else ("scene_tokens", "preview_keys")
    nodes: list[JSONValue] = [
        _node("Public entities", "Entity Embedding", ("public_entity_recipes",), "entity_tokens",
              embedding_width=config.embedding_width or width, output_width=width,
              compute_precision=config.embedding_precision or config.precision,
              normalization=config.embedding_normalization, **sizes["embedding"]),
        _node("Public scene encoding", "Scene Encoder",
              ("entity_tokens", "public_entity_recipes", "legal_action_routes"), encoded_outputs,
              visibility="Scene-scoped visibility (combat hides map & deck; travel keeps reachable map; noncombat depth-limited map)",
              noncombat_map_depth=config.noncombat_map_depth,
              leaf_folds=list(LEAF_FOLD_KINDS),
              relations="Degree-normalized bidirectional relations with local owner tags and output RMSNorm",
              map_propagation="Multi-hop degree-normalized bidirectional propagation on visible map_child edges",
              **sizes["scene_encoding"]),
        _node("Settled decision history", "MinGRU", ("settled_history",), "history_tokens",
              layers=config.history_layers, width=history_width,
              pooling="One attention query per slot",
              pooling_heads=config.history_heads or config.heads,
              recurrence="Independent state per slot, shared MinGRU weights",
              output_slots=config.history_slots, output_width=width,
              output_projection="RMSNorm + shared linear projection per slot",
              **sizes["history"]),
        _node("Scene summary slot", "Learned Token", (), "scene_summary", slots=["summary"],
              **sizes["action_slots"]),
        _node("Public scene", "Scene Transformer", ("scene_tokens", "history_tokens", "scene_summary"),
              "actor_residual", schedule=config.actor_scene_layers, layers=config.scene_layers,
              distinct_blocks=len(set(config.actor_scene_layers)), **actor_scene_attributes, **sizes["actor_scene"]),
        _node("Action route scoring", "SwiGLU MLP", ("actor_residual", "preview_keys", "legal_action_routes"),
              "action_scores", **policy_attributes, **sizes["action_scoring"]),
        _node("Choice prefix", "Choice Controls", (choice_source, "legal_action_routes"), "choice_prefix",
              source="Replay the recorded action" if training else "Previously sampled choices",
              context="Contextual summary, parent action, dedicated choice bounds and picked contextual entities"),
        _node("Next choice scoring", "SwiGLU MLP", ("actor_residual", "choice_prefix"), "choice_scores",
              readout="Score legal next choices using post-backbone contextual entity representations H"),
    ]
    if training:
        inputs.extend(("committed_action", "privileged_columns"))
        critic = config.critic
        critic_outputs = ("remaining_progress",)
        outputs.extend(("predicted_entity_rows", *critic_outputs))
        nodes.extend((
            _node("Append committed action", "Action Tokens", ("actor_residual", "committed_action"),
                  "augmented_scene", tokens="Operation, typed contextual operands, choice completion and selected entities"),
            _node("Action-conditioned successor", "Thin Successor Transformer", ("augmented_scene",), "conditioned_scene",
                  schedule=config.successor_scene_layers, layers=len(config.successor_scene_layers),
                  gradient_balancing="Asymmetric PCGrad + relative gradient norm cap at trunk boundary H",
                  **scene_attributes, **sizes["successor_scene"]),
            _node("Successor entity prediction", "Entity Rows", ("conditioned_scene", "scene_row_mapping"),
                  "predicted_entity_rows", readout="Independent RMSNorm + Linear head against unit-RMS EMA visible targets",
                  output_width=width),
            _node("Privileged value estimation", "Critic Transformer",
                  ("scene_tokens", "history_tokens", "privileged_columns"), critic_outputs,
                  weight_set="critic", width=width, query="Learned value token",
                  distribution=f"HL-Gauss ({critic.bins} bins over [0, 1])", bins=critic.bins,
                  readout=_readout((critic.readout_hidden_width or scene_hidden,) * critic.readout_layers),
                  layers=critic.layers, heads=config.heads, feed_forward_width=scene_hidden,
                  compute_precision=config.precision, readout_layer_precision="float32",
                  activation="SwiGLU", normalization="Pre-RMSNorm", **sizes["critic"]),
        ))

    # Netron detects native messages by the signature at the start of the file.
    document: JSONObject = {
        "signature": "netron:autospire", "format": "AutoSpire Architecture", "producer": "AutoSpire",
        "description": f"{title} ({'training' if training else 'sampling'})",
        "metadata": metadata,
        "modules": [{"inputs": list[JSONValue](_port(name) for name in inputs),
                     "outputs": list[JSONValue](_port(name) for name in outputs), "nodes": nodes}],
    }
    return json.dumps(document, ensure_ascii=False, indent=2) + "\n"


def open_model_preview(document: str) -> None:
    try:
        import netron  # ty: ignore[import-not-found]  # Optional 'preview' extra.
    except ModuleNotFoundError as error:
        if error.name != "netron":
            raise
        raise RuntimeError("Install the preview extra to open Netron (uv run --extra preview … --open)") from error

    # Netron serves companion files from the model directory. Give it an isolated source.
    with TemporaryDirectory(prefix="autospire-netron-") as directory:
        netron.serve(str(Path(directory) / "model.netron"), data=bytearray(document, "utf-8"),
                     address=("127.0.0.1", 0), browse=True)
        netron.wait()

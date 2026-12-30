"""Describe the configured model architecture as a structured JSON graph."""

import json
from pathlib import Path
from typing import Any

from autospire.config import ModelConfig, scene_feed_forward_width
from autospire.json_types import JSONObject, JSONValue, json_object, load_json

from .preview_parameters import actor_layer_layout, inspect_preview_model
from .scene_schema import SCENE_KINDS, default_scene_schema


def preview_vocabulary_sizes(checkpoint: Path, *, include_critic: bool) -> tuple[int, int]:
    """Read the two vocabulary dimensions from checkpoint.json without loading tensors or PyTorch."""
    manifest_path = checkpoint / "checkpoint.json"
    manifest = json_object(load_json(manifest_path.read_bytes()), str(manifest_path))
    vocabulary = json_object(manifest.get("vocabulary"), f"{manifest_path}:vocabulary")

    def count(key: str, *, minimum: int) -> int:
        value = vocabulary.get(key)
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid {key!r} in {manifest_path}")
        return value

    return count("tableSize", minimum=1), count("criticMoveCount", minimum=0) if include_critic else 0


def _port(name: str) -> JSONObject:
    return {"name": name, "value": [name]}


def _node(
    name: str,
    kind: str,
    inputs: tuple[str, ...],
    outputs: str | tuple[str, ...],
    subnodes: list[JSONValue] | None = None,
    /,
    **attributes: JSONValue,
) -> JSONObject:
    payload: JSONObject = {
        "name": name, "type": {"name": kind},
        "inputs": [_port(value) for value in inputs],
        "outputs": [_port(value) for value in ((outputs,) if isinstance(outputs, str) else outputs)],
        "attributes": [{"name": key, "value": value} for key, value in attributes.items()],
    }
    if subnodes:
        payload["subnodes"] = subnodes
    return payload


def _readout(widths: tuple[int, ...]) -> str:
    return f"SwiGLU MLP: {len(widths)} × {widths[0]}" if widths else "Linear"


def _actor_attributes(config: ModelConfig, widths: dict[str, int], dense_layers: str) -> JSONObject:
    width = config.width
    attributes: JSONObject = {
        "width": width, "schedule": config.actor_scene_layers, "layers": config.scene_layers,
        "distinct_blocks": len(set(config.actor_scene_layers)),
        "heads": config.heads, "head_width": width // config.heads,
        "feed_forward_width": scene_feed_forward_width(width),
        "activation": "SwiGLU", "normalization": "Pre-RMSNorm", "compute_precision": config.precision,
    }
    if (experts := config.character_experts) is not None:
        attributes.update(
            character_expert_layers=experts.layers,
            character_expert_shared_width=experts.shared_width,
            character_expert_width=experts.expert_width,
            character_expert_active_width=experts.shared_width + experts.expert_width,
            character_experts=list(experts.characters),
        )
    if (scene_ex := config.scene_experts) is not None:
        attributes.update(
            scene_expert_layers=scene_ex.layers,
            scene_expert_width=scene_ex.expert_width,
            scene_experts=list(scene_ex.scenes),
        )
        if scene_ex.shared_width is not None:
            attributes["scene_expert_shared_width"] = scene_ex.shared_width
    if experts is not None or config.scene_experts is not None:
        attributes["dense_layers"] = dense_layers
        layer_widths: JSONObject = dict(widths)
        unique_widths = sorted(set(widths.values()))
        attributes["layer_active_feed_forward_widths"] = layer_widths
        attributes["active_feed_forward_width"] = (
            unique_widths[0] if len(unique_widths) == 1 else layer_widths
        )
    return attributes


def _policy_attributes(config: ModelConfig) -> JSONObject:
    return {
        "readout": "2-layer candidate cross-action attention, learned group attention pooling and group self-attention with independent linear scores",
        "joint_log_probability": "log P(group | state) + log P(action | group, state)",
        "operand_fusion": "Operation + role-typed contextual H[operand] + combat target_preview (also folded into hand tokens)",
        "scalar_projection": "per-role",
        "scene_conditioning": "Scene Embedding + FiLM (scale/shift)",
        "travel": "Score each legal native route using its floor, left-to-right rank on that floor and contextual map node",
        "scene_output_heads": list(SCENE_KINDS),
        **({"logit_softcap": config.logit_softcap} if config.logit_softcap is not None else {}),
    }


def _critic_attributes(config: ModelConfig, ffn_width: int, out_features: int) -> JSONObject:
    return {
        "width": config.width, "heads": config.heads, "layers": config.critic.layers,
        "query": "Value token + character, scene, ascension (embedding + scalar + char residual) and act embeddings",
        "readout_out_features": out_features, "draw_next_turn_embedding": True,
        "heads_output": f"HL-Gauss ({config.critic.hl_gauss_bins} bins [{config.critic.value_min}, {config.critic.value_max}]) + win/floors/hp aux",
        "stop_gradient": config.critic.stop_gradient,
        "readout": _readout((ffn_width,) * config.critic.readout_layers),
        "feed_forward_width": ffn_width, "compute_precision": config.precision, "readout_layer_precision": "float32",
        "activation": "SwiGLU", "normalization": "Pre-RMSNorm",
    }


def render_model_preview(
    config: ModelConfig, title: str, *, training: bool, vocabulary_sizes: tuple[int, int] | None = None,
) -> str:
    width = config.width
    vocabulary_size, critic_move_count = vocabulary_sizes or (0, 0)
    summary = inspect_preview_model(
        config, training=training, vocabulary_size=vocabulary_size, critic_move_count=critic_move_count,
    )
    counts, subcounts = summary.counts, summary.subcounts
    total = sum(counts.values())
    sizes = {key: {"parameter_count": f"{count:,}", "parameter_share": f"{count / total:.2%}"}
             for key, count in counts.items()}
    subsizes = {key: {"parameter_count": f"{count:,}", "parameter_share": f"{count / total:.2%}"}
                for key, count in subcounts.items()}
    if vocabulary_sizes is None:
        sizes["embedding"]["unbound_parameters"] = f"{width} × entity vocabulary rows"
        if training:
            sizes["critic"]["unbound_parameters"] = f"{width} × enemy move vocabulary rows"
    metadata: list[JSONValue] = [
        {"name": "Trainable parameters" if vocabulary_sizes is not None else "Known trainable parameters",
         "value": f"{total:,}"},
        {"name": "Parameter share basis", "value": "Unique parameters in this view" if vocabulary_sizes is not None
         else "Known unique parameters in this view. Bind vocabulary sizes for the full count."},
        {"name": "Architecture digest", "value": config.architecture_digest[:16]},
    ]
    active_total = sum(summary.active_counts.values())
    label = "Active parameters" if vocabulary_sizes is not None else "Known active parameters"
    metadata.insert(1, {"name": label, "value": f"{active_total:,}"})
    if vocabulary_sizes is not None:
        metadata.append({"name": "Entity vocabulary rows", "value": f"{vocabulary_size:,}"})
        if training:
            metadata.append({"name": "Enemy move vocabulary rows", "value": f"{critic_move_count:,}"})
    inputs = ["public_entity_recipes", "legal_action_routes"]
    outputs = ["action_scores"]
    actor_scene_attributes = _actor_attributes(config, summary.actor_block_ffn_widths, summary.actor_dense_layers)
    schema = default_scene_schema()
    encoded_outputs = ("scene_tokens", "preview_keys")
    emb_subnodes: list[JSONValue] = [
        _node(
            "Entity EmbeddingBag", "EmbeddingBag", ("public_entity_recipes",), "raw_entity_rows",
            embedding_width=width,
            compute_precision=config.precision,
            pooling="Dual-channel weighted CSR sum",
            **({"vocabulary_rows": vocabulary_size} if vocabulary_sizes is not None else {}),
            **subsizes["embedding.bag"],
        ),
        _node(
            "Entity normalization", "RMSNorm", ("raw_entity_rows",), "normalized_entity_rows",
            output_width=width, normalization="rmsnorm",
            **subsizes["embedding.norm"],
        ),
        _node(
            "Entity FFN", "SwiGLU FFN", ("normalized_entity_rows",), "entity_tokens",
            width=width, activation="SwiGLU", compute_precision=config.precision,
            **subsizes["embedding.entity_ffn"],
        ),
    ]
    scene_subnodes: list[JSONValue] = [
        _node(
            "Leaf folding", "FiLM Scatter", ("entity_tokens", "public_entity_recipes"), "folded_tokens",
            width=width,
            leaf_folds=list(schema.leaf_fold_kinds),
            weighting="1/√deg scatter + FiLM",
            **subsizes["scene_encoding.leaf_fold"],
        ),
        _node(
            "Owner bindings", "Directed Binding", ("folded_tokens",), "bound_tokens",
            width=width,
            owner_bind_kinds=list(schema.owner_bind_kinds),
            directed_relations=2 * len(schema.owner_bind_kinds),
            **subsizes["scene_encoding.owner_bind"],
        ),
        _node(
            "Scene output & map", "Scene Readout", ("bound_tokens", "legal_action_routes"), encoded_outputs,
            output_width=width,
            normalization="rmsnorm",
            noncombat_map_depth=config.noncombat_map_depth,
            combat_hidden_sections=list(schema.combat_hidden_sections),
            map_propagation="Deterministic full-Act reverse DP summary (map_summary)",
            **subsizes["scene_encoding.output_norm"],
        ),
    ]
    nodes: list[JSONValue] = [
        _node("Public entities", "Entity Embedding", ("public_entity_recipes",), "entity_tokens",
              emb_subnodes,
              embedding_width=width, output_width=width,
              compute_precision=config.precision,
              normalization="rmsnorm", **sizes["embedding"]),
        _node("Public scene encoding", "Scene Encoder",
              ("entity_tokens", "public_entity_recipes", "legal_action_routes"), encoded_outputs,
              scene_subnodes,
              schema_digest=schema.digest[:16],
              combat_hidden_sections=list(schema.combat_hidden_sections),
              noncombat_map_depth=config.noncombat_map_depth,
              leaf_folds=list(schema.leaf_fold_kinds),
              owner_bind_kinds=list(schema.owner_bind_kinds),
              count_fold_sections=list(schema.count_fold_sections),
              relations="Single-level leaf folds and typed/directed owner bindings",
              map_propagation="Deterministic full-Act reverse DP summary (map_summary)",
              **sizes["scene_encoding"]),
        _node("Scene summary slot", "Learned Token", (), "scene_summary", slots=["summary"],
              **sizes["action_slots"]),
        _node("Public scene", "Scene Transformer", ("scene_tokens", "scene_summary"),
              "actor_residual", weight_set="scene", **actor_scene_attributes, **sizes["actor_scene"]),
        _node("Action route scoring", "Hierarchical Action Head", ("actor_residual", "preview_keys", "legal_action_routes"),
              "action_scores", **_policy_attributes(config), **sizes["action_scoring"]),
    ]
    if training:
        inputs.append("privileged_columns")
        outputs.append("win_logit")
        nodes.append(
            _node("Privileged value estimation", "Critic Transformer",
                  ("actor_residual", "privileged_columns"), "win_logit",
                  weight_set="critic",
                  **_critic_attributes(config, summary.critic_ffn_width, summary.critic_readout_out_features),
                  **sizes["critic"]),
        )

    document: JSONObject = {
        "format": "autospire-architecture-v1",
        "producer": "AutoSpire",
        "description": f"{title} ({'training' if training else 'sampling'})",
        "metadata": metadata,
        "modules": [{"inputs": list[JSONValue](_port(name) for name in inputs),
                     "outputs": list[JSONValue](_port(name) for name in outputs), "nodes": nodes}],
    }
    return json.dumps(document, ensure_ascii=False, indent=2) + "\n"


_DEFAULT_REFLECT_EDGES: tuple[tuple[str, str, str], ...] = (
    ("entities", "scene_encoder", "entity_tokens"),
    ("scene_encoder", "scene", "scene_tokens"),
    ("root_parameters", "scene", "scene_summary"),
    ("scene", "action_head", "actor_residual"),
    ("operation_embeddings", "action_head", "op_emb"),
    ("role_embeddings", "action_head", "role_emb"),
    ("scene", "critic", "actor_residual"),
)


def _describe_submodule(mod: Any) -> str:
    cls = type(mod).__name__
    if hasattr(mod, "num_embeddings") and hasattr(mod, "embedding_dim"):
        return f"{cls}({mod.num_embeddings}×{mod.embedding_dim})"
    if hasattr(mod, "in_features") and hasattr(mod, "out_features"):
        return f"{cls}({mod.in_features}→{mod.out_features})"
    if hasattr(mod, "__len__"):
        try:
            return f"{cls}(len={len(mod)})"
        except TypeError:
            pass
    return cls


def reflect_model_graph(
    module: Any,
    title: str,
    *,
    extra_metadata: dict[str, str] | None = None,
) -> str:
    """Reflect a live PyTorch nn.Module into a structured architecture JSON graph."""
    seen_total: set[int] = set()
    total_params = 0
    for p in module.parameters():
        pid = id(p)
        if pid not in seen_total:
            seen_total.add(pid)
            total_params += int(p.numel())

    def _param_count(m: Any) -> int:
        seen: set[int] = set()
        acc = 0
        for p in m.parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                acc += int(p.numel())
        return acc

    raw_items: list[tuple[str, str, int, list[tuple[str, JSONValue]], list[tuple[str, str, str, int]]]] = []
    root_params = list(module.named_parameters(recurse=False))
    if root_params:
        r_count = sum(int(p.numel()) for _, p in root_params)
        r_attrs: list[tuple[str, JSONValue]] = [
            ("parameters", [f"{n}: {tuple(p.shape)}" for n, p in root_params]),
        ]
        raw_items.append(("root_parameters", "Root Parameters", r_count, r_attrs, []))

    for child_name, child_mod in module.named_children():
        c_count = _param_count(child_mod)
        sub_summaries: list[JSONValue] = []
        sub_specs: list[tuple[str, str, str, int]] = []
        for sn, sm in child_mod.named_children():
            sc = _param_count(sm)
            desc = _describe_submodule(sm)
            sub_summaries.append(f"{sn}: {desc} ({sc:,})")
            sub_specs.append((sn, type(sm).__name__, desc, sc))
        attrs: list[tuple[str, JSONValue]] = [("class", type(child_mod).__name__)]
        if sub_summaries:
            attrs.append(("submodules", sub_summaries))
        else:
            attrs.append(("shape", _describe_submodule(child_mod)))
        raw_items.append((child_name, type(child_mod).__name__, c_count, attrs, sub_specs))

    present = {name for name, _, _, _, _ in raw_items}
    in_map: dict[str, list[str]] = {name: [] for name in present}
    out_map: dict[str, list[str]] = {name: [] for name in present}
    for src, dst, tensor in _DEFAULT_REFLECT_EDGES:
        if src in present and dst in present:
            tname = f"{src}->{dst}:{tensor}"
            out_map[src].append(tname)
            in_map[dst].append(tname)

    outputs: list[JSONValue] = []
    descriptions: dict[str, JSONObject] = {}
    config = getattr(module, "configuration", None)
    if isinstance(config, ModelConfig):
        descriptions["scene"] = _actor_attributes(config, *actor_layer_layout(config, module))
        descriptions["action_head"] = _policy_attributes(config)
        out_map["action_head"].append("action_scores")
        outputs.append(_port("action_scores"))
        if "critic" in present:
            descriptions["critic"] = _critic_attributes(
                config, module.critic.transformer.blocks[0].active_feed_forward_width, module.critic.readout.out_features,
            )
            out_map["critic"].append("win_logit")
            outputs.append(_port("win_logit"))

    nodes: list[JSONValue] = []
    for name, kind, count, attrs, sub_specs in raw_items:
        share = f"{count / total_params:.2%}" if total_params > 0 else "0.00%"
        full_attrs = dict(attrs)
        full_attrs.update(descriptions.get(name, {}))
        full_attrs["parameter_count"] = f"{count:,}"
        full_attrs["parameter_share"] = share
        node_in = tuple(in_map.get(name, ()))
        node_out = tuple(out_map.get(name, ()))
        subnodes: list[JSONValue] | None = None
        if len(sub_specs) >= 2:
            subnodes = []
            for idx, (sn, s_kind, s_desc, s_count) in enumerate(sub_specs):
                s_in = node_in if idx == 0 else (f"{name}:{sub_specs[idx - 1][0]}->{sn}",)
                s_out = node_out if idx == len(sub_specs) - 1 else (f"{name}:{sn}->{sub_specs[idx + 1][0]}",)
                s_share = f"{s_count / total_params:.2%}" if total_params > 0 else "0.00%"
                subnodes.append(_node(
                    sn, s_kind, s_in, s_out,
                    shape=s_desc,
                    parameter_count=f"{s_count:,}",
                    parameter_share=s_share,
                ))
        nodes.append(_node(
            name, kind,
            node_in,
            node_out,
            subnodes,
            **full_attrs,
        ))

    metadata: list[JSONValue] = [
        {"name": "Trainable parameters", "value": f"{total_params:,}"},
        {"name": "Reflected modules", "value": str(len(raw_items))},
        {"name": "Source", "value": f"PyTorch {type(module).__name__} reflection"},
    ]
    if extra_metadata:
        for k, v in extra_metadata.items():
            metadata.append({"name": k, "value": v})

    document: JSONObject = {
        "format": "autospire-architecture-v1",
        "producer": "AutoSpire",
        "description": f"{title} (reflected)",
        "metadata": metadata,
        "modules": [{"inputs": [], "outputs": outputs, "nodes": nodes}],
    }
    return json.dumps(document, ensure_ascii=False, indent=2) + "\n"

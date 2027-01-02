"""Describe the configured model architecture as a structured JSON graph via PyTorch reflection."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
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
        "name": name,
        "type": {"name": kind},
        "inputs": [_port(value) for value in inputs],
        "outputs": [_port(value) for value in ((outputs,) if isinstance(outputs, str) else outputs)],
        "attributes": [{"name": key, "value": value} for key, value in attributes.items()],
    }
    if subnodes:
        payload["subnodes"] = subnodes
    return payload


def _readout(widths: tuple[int, ...]) -> str:
    return f"ReLU² MLP: {len(widths)} × {widths[0]}" if widths else "Linear"


def _entities_attributes(config: ModelConfig) -> JSONObject:
    schema = default_scene_schema()
    return {
        "embedding_width": config.width,
        "output_width": config.width,
        "schema_digest": schema.digest[:16],
        "compute_precision": config.precision,
        "normalization": "rmsnorm",
        "owner_bind_kinds": list(schema.owner_bind_kinds),
        "noncombat_map_depth": config.noncombat_map_depth,
        "combat_hidden_sections": list(schema.combat_hidden_sections),
    }


def _actor_attributes(config: ModelConfig, widths: dict[str, int], dense_layers: str) -> JSONObject:
    width = config.width
    attributes: JSONObject = {
        "weight_set": "scene",
        "width": width,
        "schedule": config.actor_scene_layers,
        "layers": config.scene_layers,
        "distinct_blocks": len(set(config.actor_scene_layers)),
        "heads": config.heads,
        "head_width": width // config.heads,
        "feed_forward_width": scene_feed_forward_width(width),
        "activation": "ReLU²",
        "normalization": "Pre-RMSNorm",
        "compute_precision": config.precision,
    }
    if (experts := config.character_experts) is not None:
        attributes.update(
            character_expert_layers=experts.layers,
            character_expert_shared_width=experts.shared_width,
            character_expert_width=experts.expert_width,
            character_expert_active_width=experts.shared_width + experts.expert_width,
            character_experts=list(experts.characters),
        )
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
        "readout": (
            "2-layer candidate cross-action attention, learned group attention pooling "
            "and group self-attention with independent linear scores"
        ),
        "joint_log_probability": "log P(group | state) + log P(action | group, state)",
        "operand_fusion": (
            "Operation + 3 role-typed contextual entity refs (source/target/map_node) "
            "+ 15 dense action scalars"
        ),
        "scene_conditioning": "Scene Embedding + FiLM (scale/shift)",
        "travel": (
            "Score each legal native route using its floor, left-to-right rank on that floor "
            "and contextual map node"
        ),
        "scene_output_heads": list(SCENE_KINDS),
        **({"logit_softcap": config.logit_softcap} if config.logit_softcap is not None else {}),
    }


def _critic_attributes(config: ModelConfig, ffn_width: int, out_features: int) -> JSONObject:
    return {
        "weight_set": "critic",
        "width": config.width,
        "heads": config.heads,
        "layers": config.critic.layers,
        "query": "Value token + character, scene, ascension (embedding + scalar + char residual) and act embeddings",
        "readout_out_features": out_features,
        "draw_next_turn_embedding": True,
        "heads_output": (
            f"Dual-timescale HL-Gauss ({config.critic.hl_gauss_bins} bins "
            f"[{config.critic.value_min}, {config.critic.value_max}]) + win/hp aux"
        ),
        "stop_gradient": config.critic.stop_gradient,
        "readout": _readout((ffn_width,) * config.critic.readout_layers),
        "feed_forward_width": ffn_width,
        "compute_precision": config.precision,
        "readout_layer_precision": "float32",
        "activation": "ReLU²",
        "normalization": "Pre-RMSNorm",
    }


_DEFAULT_REFLECT_EDGES: tuple[tuple[str, str, str], ...] = (
    ("entities", "scene", "scene_tokens"),
    ("scene", "action_head", "actor_residual"),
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
    exclude_children: Sequence[str] = (),
    description: str | None = None,
    metadata_override: list[JSONValue] | None = None,
    node_extra_attributes: Mapping[str, JSONObject] | None = None,
) -> str:
    """Reflect a PyTorch nn.Module (live or meta) into an `autospire-architecture-v1` JSON graph."""
    excluded = set(exclude_children)

    def _param_count(m: Any) -> int:
        seen: set[int] = set()
        acc = 0
        for p in m.parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                acc += int(p.numel())
        return acc

    seen_total: set[int] = set()
    total_params = 0
    for p in module.parameters(recurse=False):
        pid = id(p)
        if pid not in seen_total:
            seen_total.add(pid)
            total_params += int(p.numel())
    for child_name, child_mod in module.named_children():
        if child_name in excluded:
            continue
        for p in child_mod.parameters():
            pid = id(p)
            if pid not in seen_total:
                seen_total.add(pid)
                total_params += int(p.numel())

    raw_items: list[
        tuple[str, str, Any | None, int, list[tuple[str, JSONValue]], list[tuple[str, str, str, int]]]
    ] = []
    root_params = list(module.named_parameters(recurse=False))
    if root_params:
        r_count = sum(int(p.numel()) for _, p in root_params)
        r_attrs: list[tuple[str, JSONValue]] = [
            ("parameters", [f"{n}: {tuple(p.shape)}" for n, p in root_params]),
        ]
        raw_items.append(("root_parameters", "Root Parameters", None, r_count, r_attrs, []))

    for child_name, child_mod in module.named_children():
        if child_name in excluded:
            continue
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
        raw_items.append((child_name, type(child_mod).__name__, child_mod, c_count, attrs, sub_specs))

    present = {name for name, _, _, _, _, _ in raw_items}
    in_map: dict[str, list[str]] = {name: [] for name in present}
    out_map: dict[str, list[str]] = {name: [] for name in present}
    for src, dst, tensor in _DEFAULT_REFLECT_EDGES:
        if src in present and dst in present:
            tname = f"{src}->{dst}:{tensor}"
            out_map[src].append(tname)
            in_map[dst].append(tname)

    inputs: list[JSONValue] = []
    outputs: list[JSONValue] = []
    descriptions: dict[str, JSONObject] = {}
    config = getattr(module, "configuration", None)
    if isinstance(config, ModelConfig):
        if "entities" in present:
            descriptions["entities"] = _entities_attributes(config)
            in_map["entities"].insert(0, "public_entity_recipes")
            inputs.append(_port("public_entity_recipes"))
        if "scene" in present:
            descriptions["scene"] = _actor_attributes(config, *actor_layer_layout(config, module))
        if "action_head" in present:
            descriptions["action_head"] = _policy_attributes(config)
            in_map["action_head"].append("legal_action_routes")
            inputs.append(_port("legal_action_routes"))
            out_map["action_head"].append("action_scores")
            outputs.append(_port("action_scores"))
        if "critic" in present:
            descriptions["critic"] = _critic_attributes(
                config,
                module.critic.transformer.blocks[0].active_feed_forward_width,
                module.critic.readout.out_features,
            )
            in_map["critic"].append("privileged_columns")
            inputs.append(_port("privileged_columns"))
            out_map["critic"].append("win_logit")
            outputs.append(_port("win_logit"))

    nodes: list[JSONValue] = []
    for name, kind, child_mod, count, attrs, sub_specs in raw_items:
        share = f"{count / total_params:.2%}" if total_params > 0 else "0.00%"
        full_attrs = dict(attrs)
        full_attrs.update(descriptions.get(name, {}))
        if node_extra_attributes is not None and name in node_extra_attributes:
            full_attrs.update(node_extra_attributes[name])
        full_attrs["parameter_count"] = f"{count:,}"
        full_attrs["parameter_share"] = share
        node_in = tuple(in_map.get(name, ()))
        node_out = tuple(out_map.get(name, ()))
        subnodes: list[JSONValue] | None = None
        if len(sub_specs) >= 2:
            sub_names = [sn for sn, _, _, _ in sub_specs]
            wiring_fn = getattr(child_mod, "preview_subnode_wiring", None)
            wiring = wiring_fn() if callable(wiring_fn) else None
            subnodes = []
            if wiring is not None:
                entry_names, exit_names, internal_edges = wiring
                sub_in_map: dict[str, list[str]] = {sn: [] for sn in sub_names}
                sub_out_map: dict[str, list[str]] = {sn: [] for sn in sub_names}
                for sn in sub_names:
                    if sn in entry_names:
                        sub_in_map[sn].extend(node_in)
                    if sn in exit_names:
                        sub_out_map[sn].extend(node_out)
                for src_n, dst_n in internal_edges:
                    tname = f"{name}:{src_n}->{dst_n}"
                    sub_out_map[src_n].append(tname)
                    sub_in_map[dst_n].append(tname)
                for sn, s_kind, s_desc, s_count in sub_specs:
                    s_share = f"{s_count / total_params:.2%}" if total_params > 0 else "0.00%"
                    subnodes.append(_node(
                        sn, s_kind, tuple(sub_in_map[sn]), tuple(sub_out_map[sn]),
                        shape=s_desc,
                        parameter_count=f"{s_count:,}",
                        parameter_share=s_share,
                    ))
            else:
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

    metadata: list[JSONValue]
    if metadata_override is not None:
        metadata = list(metadata_override)
    else:
        metadata = [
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
        "description": description if description is not None else f"{title} (reflected)",
        "metadata": metadata,
        "modules": [{"inputs": inputs, "outputs": outputs, "nodes": nodes}],
    }
    return json.dumps(document, ensure_ascii=False, indent=2) + "\n"


def render_model_preview(
    config: ModelConfig, title: str, *, training: bool, vocabulary_sizes: tuple[int, int] | None = None,
) -> str:
    """Render a configured model architecture graph by reflecting the meta-device RecipePolicy."""
    width = config.width
    vocabulary_size, critic_move_count = vocabulary_sizes or (0, 0)
    summary = inspect_preview_model(
        config, training=training, vocabulary_size=vocabulary_size, critic_move_count=critic_move_count,
    )
    total = sum(summary.counts.values())
    active_total = sum(summary.active_counts.values())
    metadata: list[JSONValue] = [
        {
            "name": "Trainable parameters" if vocabulary_sizes is not None else "Known trainable parameters",
            "value": f"{total:,}",
        },
        {
            "name": "Active parameters" if vocabulary_sizes is not None else "Known active parameters",
            "value": f"{active_total:,}",
        },
        {
            "name": "Parameter share basis",
            "value": (
                "Unique parameters in this view"
                if vocabulary_sizes is not None
                else "Known unique parameters in this view. Bind vocabulary sizes for the full count."
            ),
        },
        {"name": "Architecture digest", "value": config.architecture_digest[:16]},
    ]
    if vocabulary_sizes is not None:
        metadata.append({"name": "Entity vocabulary rows", "value": f"{vocabulary_size:,}"})
        if training:
            metadata.append({"name": "Enemy move vocabulary rows", "value": f"{critic_move_count:,}"})

    node_extra: dict[str, JSONObject] = {}
    if vocabulary_sizes is None:
        node_extra["entities"] = {"unbound_parameters": f"{width} × entity vocabulary rows"}
        if training:
            node_extra["critic"] = {"unbound_parameters": f"{width} × enemy move vocabulary rows"}
    else:
        node_extra["entities"] = {"vocabulary_rows": vocabulary_size}

    return reflect_model_graph(
        summary.model,
        title,
        exclude_children=() if training else ("critic",),
        description=f"{title} ({'training' if training else 'sampling'})",
        metadata_override=metadata,
        node_extra_attributes=node_extra,
    )

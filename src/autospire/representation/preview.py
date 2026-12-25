"""Describe the configured model architecture as a structured JSON graph."""

import json
from pathlib import Path
from typing import Any

from autospire.config import ModelConfig, scene_feed_forward_width
from autospire.json_types import JSONObject, JSONValue, json_object, load_json

from .preview_parameters import detailed_parameter_breakdown, parameter_breakdown
from .scene_schema import default_scene_schema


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
    *,
    subnodes: list[JSONValue] | None = None,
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
    return f"GELU MLP: {len(widths)} × {widths[0]}" if widths else "Linear"


def render_model_preview(
    config: ModelConfig, title: str, *, training: bool, vocabulary_sizes: tuple[int, int] | None = None,
) -> str:
    width = config.width
    scene_hidden = scene_feed_forward_width(width, config.feed_forward_width)
    vocabulary_size, critic_move_count = vocabulary_sizes or (0, 0)
    counts, subcounts = detailed_parameter_breakdown(
        config, training=training, vocabulary_size=vocabulary_size, critic_move_count=critic_move_count,
    )
    total = sum(counts.values())
    sizes = {key: {"parameter_count": f"{count:,}", "parameter_share": f"{count / total:.2%}"}
             for key, count in counts.items()}
    subsizes = {key: {"parameter_count": f"{count:,}", "parameter_share": f"{count / total:.2%}"}
                for key, count in subcounts.items()}
    if vocabulary_sizes is None:
        sizes["embedding"]["unbound_parameters"] = f"{config.embedding_width or width} × entity vocabulary rows"
        if training:
            sizes["critic"]["unbound_parameters"] = f"{width} × enemy move vocabulary rows"
    metadata: list[JSONValue] = [
        {"name": "Trainable parameters" if vocabulary_sizes is not None else "Known trainable parameters",
         "value": f"{total:,}"},
        {"name": "Parameter share basis", "value": "Unique parameters in this view" if vocabulary_sizes is not None
         else "Known unique parameters in this view. Bind vocabulary sizes for the full count."},
        {"name": "Architecture digest", "value": config.architecture_digest[:16]},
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
        "width": width,
        "heads": config.heads, "head_width": width // config.heads,
        "feed_forward_width": scene_hidden,
        "activation": "SwiGLU", "normalization": "Pre-RMSNorm", "compute_precision": config.precision,
    }
    inputs = ["public_entity_recipes", "legal_action_routes"]
    outputs = ["action_scores"]
    policy_attributes: JSONObject = {
        "readout": "SwiGLU projection + 1-layer Cross-Action Self-Attention + Linear readout",
        "operand_fusion": "Operation + role-typed contextual H[operand] + combat target_preview (also folded into hand tokens)",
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
    schema = default_scene_schema()
    encoded_outputs = ("scene_tokens", "preview_keys", "scene_row_mapping") if training else ("scene_tokens", "preview_keys")
    emb_width = config.embedding_width or width
    emb_precision = config.embedding_precision or config.precision
    emb_subnodes: list[JSONValue] = [
        _node(
            "Entity EmbeddingBag", "EmbeddingBag", ("public_entity_recipes",), "raw_entity_rows",
            embedding_width=emb_width,
            compute_precision=emb_precision,
            pooling="Weighted CSR sum",
            **({"vocabulary_rows": vocabulary_size} if vocabulary_sizes is not None else {}),
            **subsizes["embedding.bag"],
        ),
    ]
    norm_input = "raw_entity_rows"
    if emb_width != width:
        emb_subnodes.append(
            _node(
                "Embedding projection", "Linear", ("raw_entity_rows",), "projected_entity_rows",
                input_width=emb_width, output_width=width, compute_precision=config.precision,
                **subsizes["embedding.projection"],
            )
        )
        norm_input = "projected_entity_rows"
    emb_subnodes.append(
        _node(
            "Entity normalization", "RMSNorm", (norm_input,), "entity_tokens",
            output_width=width, normalization="rmsnorm",
            **subsizes["embedding.norm"],
        )
    )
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
            "Cold-pile pooling", "Cross-Attention", ("bound_tokens",), "pooled_tokens",
            width=width,
            heads=config.heads,
            cold_pool_slots=schema.cold_pool_slots,
            combat_cold_sections=list(schema.combat_cold_sections),
            noncombat_cold_sections=list(schema.noncombat_cold_sections),
            count_fold_sections=list(schema.count_fold_sections),
            **subsizes["scene_encoding.cold_pool"],
        ),
        _node(
            "Scene output & map", "Scene Readout", ("pooled_tokens", "legal_action_routes"), encoded_outputs,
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
              subnodes=emb_subnodes,
              embedding_width=emb_width, output_width=width,
              compute_precision=emb_precision,
              normalization="rmsnorm", **sizes["embedding"]),
        _node("Public scene encoding", "Scene Encoder",
              ("entity_tokens", "public_entity_recipes", "legal_action_routes"), encoded_outputs,
              subnodes=scene_subnodes,
              schema_digest=schema.digest[:16],
              combat_hidden_sections=list(schema.combat_hidden_sections),
              noncombat_map_depth=config.noncombat_map_depth,
              leaf_folds=list(schema.leaf_fold_kinds),
              owner_bind_kinds=list(schema.owner_bind_kinds),
              cold_pool_slots=schema.cold_pool_slots,
              combat_cold_sections=list(schema.combat_cold_sections),
              noncombat_cold_sections=list(schema.noncombat_cold_sections),
              count_fold_sections=list(schema.count_fold_sections),
              relations="Single-level leaf folds, typed/directed owner bindings, and 1-layer Cross-Attention cold-pile pooling",
              map_propagation="Deterministic full-Act reverse DP summary (map_summary)",
              **sizes["scene_encoding"]),
        _node("Scene summary slot", "Learned Token", (), "scene_summary", slots=["summary"],
              **sizes["action_slots"]),
        _node("Public scene", "Scene Transformer", ("scene_tokens", "scene_summary"),
              "actor_residual", weight_set="scene", schedule=config.actor_scene_layers, layers=config.scene_layers,
              distinct_blocks=len(set(config.actor_scene_layers)), **actor_scene_attributes, **sizes["actor_scene"]),
        _node("Action route scoring", "SwiGLU MLP", ("actor_residual", "preview_keys", "legal_action_routes"),
              "action_scores", **policy_attributes, **sizes["action_scoring"]),
    ]
    if training:
        inputs.extend(("committed_action", "privileged_columns"))
        critic = config.critic
        critic_outputs = ("act1_boss_logit", "act2_boss_logit", "act3_boss_logit")
        outputs.extend(("predicted_entity_rows", *critic_outputs))
        nodes.extend((
            _node("Append committed action", "Action Tokens", ("actor_residual", "committed_action"),
                  "augmented_scene", tokens="Native operation and typed contextual operands"),
            _node("Action-conditioned successor", "Thin Successor Transformer", ("augmented_scene",), "conditioned_scene",
                  weight_set="successor", schedule=config.successor_scene_layers, layers=len(config.successor_scene_layers),
                  gradient_balancing="Asymmetric PCGrad + relative gradient norm cap at trunk boundary H",
                  **scene_attributes, **sizes["successor_scene"]),
            _node("Successor entity prediction", "Entity Rows", ("conditioned_scene", "scene_row_mapping"),
                  "predicted_entity_rows", readout="Independent RMSNorm + Linear head against unit-RMS EMA visible targets",
                  output_width=width),
            _node("Privileged value estimation", "Critic Transformer",
                  ("actor_residual", "privileged_columns"), critic_outputs,
                  weight_set="critic", width=width, query="Learned value token" if experts is None else "Character-conditioned value token",
                  heads_output="3 conditional act-boss survival logits",
                  readout=_readout((critic.readout_hidden_width or scene_hidden,) * critic.readout_layers),
                  layers=critic.layers, heads=config.heads, feed_forward_width=scene_hidden,
                  compute_precision=config.precision, readout_layer_precision="float32",
                  activation="SwiGLU", normalization="Pre-RMSNorm", **sizes["critic"]),
        ))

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
    ("scene", "successor_head", "actor_residual"),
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

    raw_items: list[tuple[str, str, int, list[tuple[str, JSONValue]]]] = []
    root_params = list(module.named_parameters(recurse=False))
    if root_params:
        r_count = sum(int(p.numel()) for _, p in root_params)
        r_attrs: list[tuple[str, JSONValue]] = [
            ("parameters", [f"{n}: {tuple(p.shape)}" for n, p in root_params]),
        ]
        raw_items.append(("root_parameters", "Root Parameters", r_count, r_attrs))

    for child_name, child_mod in module.named_children():
        c_count = _param_count(child_mod)
        sub_summaries: list[JSONValue] = []
        for sn, sm in child_mod.named_children():
            sc = _param_count(sm)
            sub_summaries.append(f"{sn}: {_describe_submodule(sm)} ({sc:,})")
        attrs: list[tuple[str, JSONValue]] = [("class", type(child_mod).__name__)]
        if sub_summaries:
            attrs.append(("submodules", sub_summaries))
        else:
            attrs.append(("shape", _describe_submodule(child_mod)))
        raw_items.append((child_name, type(child_mod).__name__, c_count, attrs))

    present = {name for name, _, _, _ in raw_items}
    in_map: dict[str, list[str]] = {name: [] for name in present}
    out_map: dict[str, list[str]] = {name: [] for name in present}
    for src, dst, tensor in _DEFAULT_REFLECT_EDGES:
        if src in present and dst in present:
            tname = f"{src}->{dst}:{tensor}"
            out_map[src].append(tname)
            in_map[dst].append(tname)

    nodes: list[JSONValue] = []
    for name, kind, count, attrs in raw_items:
        share = f"{count / total_params:.2%}" if total_params > 0 else "0.00%"
        full_attrs = dict(attrs)
        full_attrs["parameter_count"] = f"{count:,}"
        full_attrs["parameter_share"] = share
        nodes.append(_node(
            name, kind,
            tuple(in_map.get(name, ())),
            tuple(out_map.get(name, ())),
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
        "modules": [{"inputs": [], "outputs": [], "nodes": nodes}],
    }
    return json.dumps(document, ensure_ascii=False, indent=2) + "\n"

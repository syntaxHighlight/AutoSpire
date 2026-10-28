"""Construct the configured model and account for parameters without training."""

import argparse
from typing import Any

import torch

from encoding.tensors import Vocabulary
from policy.parameters import parameter_metadata
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy
from training.config import effective_compile_targets


def model_config(args: argparse.Namespace, vocabulary: Vocabulary) -> SceneTraceConfig:
    return SceneTraceConfig(
        action_mode=args.action_mode, flow_layers=args.flow_layers, flow_steps=args.flow_steps,
        flow_beam_width=args.flow_beam_width, flow_schedule=args.flow_schedule,
        vocabulary=vocabulary, dimension=args.dimension, heads=args.heads,
        trace_width=args.trace_width, field_dimension=args.field_dimension,
        identity_embedding_dim=args.identity_embedding_dim,
        category_embedding_dim=args.category_embedding_dim,
        number_embedding_dim=args.number_embedding_dim,
        attribute_dimension=args.attribute_dimension,
        crystal_channels=args.crystal_channels,
        scene_layers=args.scene_layers, trace_layers=args.trace_layers,
        summary_tokens=args.summary_tokens, max_entities=args.max_entities,
        max_action_tokens=args.max_action_tokens, max_trace_tokens=args.max_trace_tokens,
        scene_loops=args.scene_loops, trace_loops=args.trace_loops,
        trace_heads=args.trace_heads, scene_ffn_dimension=args.scene_ffn_dimension,
        trace_ffn_dimension=args.trace_ffn_dimension, trace_backend=args.trace_backend,
        action_head_dimension=args.action_head_dimension,
        action_heads=args.action_heads,
        value_head_dimension=args.value_head_dimension,
        gdn2_heads=args.gdn2_heads, gdn2_key_dimension=args.gdn2_key_dimension,
        gdn2_value_dimension=args.gdn2_value_dimension, gdn2_chunk_size=args.gdn2_chunk_size,
    )


def configure_model_runtime(model: SceneTracePolicy, args: argparse.Namespace) -> None:
    """Apply execution options that do not belong to the saved model weights."""
    model.set_activation_checkpointing(args.activation_checkpointing)
    model.inference_precision = args.precision
    model.set_inference_cache_directory(getattr(args, 'inference_cache_directory', None))
    model.set_scene_attention_backend(args.scene_attention)
    model.set_compilation_targets(effective_compile_targets(args))
    model.set_scene_batching(
        max_scenes=args.scene_batch_size,
        entity_slots=args.scene_entity_slots,
        attention_cells=args.scene_attention_cells,
    )


def parameter_report(model: SceneTracePolicy,
                     optimizers: list[torch.optim.Optimizer]) -> dict[str, Any]:
    """Count unique trainable parameters; byte figures exclude all activations."""
    parameters = dict(model.named_parameters())
    optimizer_groups = []
    owned: set[int] = set()
    for optimizer in optimizers:
        count = 0
        for optimizer_group in optimizer.param_groups:
            for parameter in optimizer_group['params']:
                if id(parameter) in owned:
                    raise ValueError('parameter belongs to more than one optimizer group')
                owned.add(id(parameter))
                count += parameter.numel()
        optimizer_groups.append(dict(name=type(optimizer).__name__, parameters=count,
                                     learning_rates=[g['lr'] for g in optimizer.param_groups]))
    if owned != {id(p) for p in parameters.values() if p.requires_grad}:
        raise ValueError('optimizer groups do not cover trainable parameters')
    return dict(parameter_metadata(model), optimizers=optimizer_groups)

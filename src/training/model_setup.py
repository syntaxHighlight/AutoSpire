"""Construct the configured model and account for parameters without training."""

import argparse
from collections import defaultdict
from typing import Any

import torch

from encoding.inference_cache import configure_inference_cache
from encoding.tensors import Vocabulary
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
    for owner in (model.scene, model.action_encoder, model.action_head):
        configure_inference_cache(owner, getattr(args, 'inference_cache_directory', None))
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
    groups: dict[str, int] = defaultdict(int)
    parameters = dict(model.named_parameters())
    for name, value in parameters.items():
        if name.startswith('scene.fields.'):
            group = 'scene_fields'
        elif name.startswith('scene.interaction.'):
            group = 'scene_transformer'
        elif name.startswith('scene.'):
            group = 'scene_structure_and_summaries'
        elif name == 'start_action' or name.startswith('decision_fusion.'):
            group = 'decision_input'
        elif name.startswith('trace.'):
            group = 'trace_transformer'
        elif name.startswith('action_encoder.'):
            group = 'complete_action_encoder'
        elif name.startswith('action_head.'):
            group = 'conditional_action_head'
        elif name.startswith('value_head.'):
            group = 'value_head'
        else:
            group = 'action_heads_and_input_adapters'
        groups[group] += value.numel()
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
    config = model.policy_config
    parameter_bytes = sum(p.numel() * p.element_size() for p in parameters.values())
    actual = sum(p.numel() for p in parameters.values())
    scene_stack = sum(p.numel() for p in model.scene.interaction.layers.parameters())
    trace_stack = sum(p.numel() for p in model.trace.layers.parameters())
    logical = (actual + (config.scene_loops - 1) * scene_stack
               + (config.trace_loops - 1) * trace_stack)
    return dict(total_parameters=actual,
                unfolded_logical_parameters=logical,
                trainable_parameters=sum(p.numel() for p in parameters.values() if p.requires_grad),
                modules=dict(groups), optimizers=optimizer_groups,
                parameter_bytes=parameter_bytes,
                gradient_bytes_if_dense=parameter_bytes,
                scene_dimension=config.dimension,
                field_dimension=model.scene.field_dimension,
                identity_embedding_dim=config.identity_embedding_dim,
                category_embedding_dim=config.category_embedding_dim,
                number_embedding_dim=config.number_embedding_dim,
                attribute_dimension=config.attribute_dimension,
                crystal_channels=config.crystal_channels,
                trace_dimension=config.trace_dimension,
                action_head_dimension=config.effective_action_head_dimension,
                value_head_dimension=config.effective_value_head_dimension,
                scene_ffn_dimension=model.scene.ffn_dimension,
                trace_ffn_dimension=model.trace.config.intermediate_size,
                scene_effective_layers=config.scene_layers * config.scene_loops,
                trace_effective_layers=config.trace_layers * config.trace_loops,
                notes=['Parameter and gradient bytes exclude optimizer state, activations, '
                       'attention masks, KV caches, input data and allocator overhead.',
                       'Unfolded logical parameters replace each shared Scene/Trace pass '
                       'with independent stack parameters; this is not a performance estimate.'])

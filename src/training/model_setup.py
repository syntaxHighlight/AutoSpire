"""Configure the single MLX model and share accounting with evaluation."""

import argparse

import mlx.core as mx
from mlx.nn.layers.base import Module
from mlx.optimizers.optimizers import Optimizer
from mlx.utils import tree_flatten

from policy.mlx_config import MLXPolicyConfig
from policy.mlx_execution import configure_execution
from policy.mlx_model import MLXPolicy
from policy.parameters import parameter_metadata
from training.optimizers import optimizer_groups


def model_config(args: argparse.Namespace) -> MLXPolicyConfig:
    return MLXPolicyConfig(
        dimension=args.dimension, scene_heads=args.heads,
        summary_queries=args.summary_queries, query_layers=args.query_layers,
        scene_repeats=args.scene_repeats,
        trace_dimension=args.trace_width, trace_layers=args.trace_layers,
        trace_loops=args.trace_loops, flow_dimension=args.flow_dimension,
        flow_heads=args.flow_heads, flow_layers=args.flow_layers,
        flow_steps=args.flow_steps, flow_beam_width=args.flow_beam_width,
        max_decisions=args.max_decisions)


def configure_model_runtime(model: Module, args: argparse.Namespace) -> None:
    """Keep FP32 masters and select online/target backbone compute precision.

    Invoke before creating optimizer state or restoring a checkpoint. This does
    not seed RNGs, capture a compiled graph, or change saved model dimensions.
    """
    policy = model if isinstance(model, MLXPolicy) else getattr(model, 'policy', None)
    if not isinstance(policy, MLXPolicy):
        raise TypeError('runtime setup requires the MLX policy or its shared Q/V model')
    if args.precision not in {'fp32', 'bf16'}:
        raise ValueError('MLX precision must be fp32 or bf16')
    for name in ('scene_batch_size', 'scene_entity_slots'):
        value: object = getattr(args, name)
        if type(value) is not int or not isinstance(value, int) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
        setattr(policy, name, value)
    model.set_dtype(mx.float32)
    policy.set_compute_dtype(mx.float32 if args.precision == 'fp32' else mx.bfloat16)
    policy.set_graph_options(getattr(args, 'gdn_chunk_size', 64), getattr(args, 'recompute', True))
    configure_execution(model, getattr(args, 'compile_mode', 'off'),
                        getattr(args, 'compile_modules', 'scene,trace,flow').split(','))


def parameter_report(model: Module, optimizers: list[Optimizer], *,
                     target: Module | None = None) -> dict[str, object]:
    """Count online/target separately and report only actual trainable ownership."""
    policy = model if isinstance(model, MLXPolicy) else getattr(model, 'policy', None)
    parameter_leaves: list[tuple[str, mx.array]] = []
    state_leaves: list[tuple[str, mx.array]] = []
    tree_flatten(model.parameters(), destination=parameter_leaves)  # type: ignore[no-untyped-call]
    for optimizer in optimizers:
        tree_flatten(optimizer.state, destination=state_leaves)
    precision = dict(
        parameter_dtypes=sorted({str(value.dtype) for _, value in parameter_leaves}),
        optimizer_float_dtypes=sorted({str(value.dtype) for _, value in state_leaves
                                      if mx.issubdtype(value.dtype, mx.floating)}),
        backbone_compute=str(policy.compute_dtype) if isinstance(policy, MLXPolicy) else 'unknown',
        value_readouts='float32', gradient_accumulation='float32',
        recurrent_memory='float32', ema_accumulation='float32',
        weight_casts='differentiable_graph_local_no_cache',
    )
    return dict(parameter_metadata(model, target=target),
                optimizers=optimizer_groups(model, optimizers), precision_policy=precision)

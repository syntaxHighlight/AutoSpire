"""One physical-parameter accounting contract for training and evaluation."""

from collections import defaultdict

import mlx.core as mx
from mlx.nn.layers.base import Module
from mlx.utils import tree_flatten

from policy.mlx_gdn import GDN_DIMENSION, GDN_HEADS
from policy.mlx_model import MLXPolicy


def _arrays(model: Module, *, trainable: bool = False) -> dict[str, mx.array]:
    # MLX 0.32.4 leaves these Module traversal methods unannotated.
    tree = model.trainable_parameters() if trainable else model.parameters()  # type: ignore[no-untyped-call]
    rows: list[tuple[str, mx.array]] = []
    tree_flatten(tree, destination=rows)
    # Recurrent passes refer to one registered layer. An inspection wrapper
    # may give an array several names; physical accounting still counts it once.
    seen: set[int] = set()
    result = {}
    for name, value in rows:
        if id(value) not in seen:
            result[name] = value
            seen.add(id(value))
    return result


def _group(name: str) -> str:
    name = name.removeprefix('policy.')
    if name.startswith('scene.fields.'):
        return 'scene_fields'
    if name.startswith('scene.'):
        return 'scene_queries_and_structure'
    if name.startswith('trace.'):
        return 'trace_gdn'
    if name.startswith('action_encoder.'):
        return 'complete_action_encoder'
    if name.startswith('flow.'):
        return 'flow_head'
    if name.startswith('value_head.'):
        return 'value_head'
    if name.startswith(('q_head.', 'q_action_encoder.')):
        return 'q_heads_and_action_projection'
    return 'history_input_adapters'


def parameter_metadata(model: Module, *, target: Module | None = None) -> dict[str, object]:
    """Report the full online model, active gradients and optional target separately."""
    policy = model if isinstance(model, MLXPolicy) else getattr(model, 'policy', None)
    if not isinstance(policy, MLXPolicy):
        raise TypeError('parameter accounting requires the MLX policy or its shared Q/V model')
    arrays = _arrays(model)
    groups: dict[str, int] = defaultdict(int)
    for name, value in arrays.items():
        groups[_group(name)] += value.size
    actual = sum(value.size for value in arrays.values())
    parameter_bytes = sum(value.nbytes for value in arrays.values())
    trace_stack = sum(value.size for name, value in _arrays(policy.trace).items()
                      if name.startswith('layers.'))
    scene_stack = sum(value.size for name, value in _arrays(policy.scene).items()
                      if name.startswith('layers.'))
    target_arrays = {} if target is None else _arrays(target)
    config = policy.policy_config
    return dict(
        total_parameters=actual,
        trainable_parameters=sum(value.size for value in _arrays(model, trainable=True).values()),
        target_parameters=sum(value.size for value in target_arrays.values()),
        target_parameter_bytes=sum(value.nbytes for value in target_arrays.values()),
        modules=dict(groups), parameter_bytes=parameter_bytes,
        gradient_bytes_if_dense=sum(value.nbytes for value in _arrays(model, trainable=True).values()),
        unfolded_logical_parameters=(actual + (config.trace_loops - 1) * trace_stack
                                     + (config.scene_repeats - 1) * scene_stack),
        scene_dimension=config.dimension, scene_queries=config.summary_queries,
        scene_query_layers=config.query_layers, scene_repeats=config.scene_repeats,
        scene_effective_layers=config.query_layers * config.scene_repeats,
        trace_dimension=config.trace_dimension,
        trace_independent_layers=config.trace_layers,
        trace_effective_layers=config.trace_layers * config.trace_loops,
        gdn_heads=GDN_HEADS, gdn_key_dimension=GDN_DIMENSION,
        gdn_value_dimension=GDN_DIMENSION, flow_dimension=config.flow_dimension,
        notes=['Online and EMA target parameters are separate; shared recurrent passes '
               'do not create additional physical parameters.',
               'Byte counts exclude optimizer state, activations, recurrent caches, '
               'input arrays and allocator overhead. Unfolded counts are not a speed estimate.'])

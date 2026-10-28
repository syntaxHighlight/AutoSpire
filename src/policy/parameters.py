"""Parameter roles and logical shared-stack accounting owned by the policy model."""

from collections import defaultdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from policy.scene_trace import SceneTracePolicy


def parameter_metadata(model: 'SceneTracePolicy') -> dict[str, Any]:
    """Count physical and unfolded parameters without optimizer or activation state."""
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
                modules=dict(groups),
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

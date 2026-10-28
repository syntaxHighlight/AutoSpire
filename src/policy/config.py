"""Saved model configuration and validation, independent of model execution."""

from dataclasses import asdict, dataclass
from typing import Any

from encoding.tensors import Vocabulary
from game.observation import ProtocolError
from policy.trace_backbone import trace_backbone_config


@dataclass(frozen=True)
class SceneTraceConfig:
    vocabulary: Vocabulary
    dimension: int = 128
    heads: int = 4
    scene_layers: int = 2
    trace_layers: int = 4
    summary_tokens: int = 2
    max_entities: int = 4096
    max_action_tokens: int = 512
    max_trace_tokens: int = 32768
    scene_loops: int = 1
    trace_loops: int = 2
    trace_heads: int | None = 8
    trace_width: int = 0
    field_dimension: int = 0
    identity_embedding_dim: int = 8
    category_embedding_dim: int = 8
    number_embedding_dim: int = 8
    attribute_dimension: int = 32
    crystal_channels: int = 4
    scene_ffn_dimension: int = 0
    trace_ffn_dimension: int = 0
    action_head_dimension: int = 0
    action_heads: int = 0
    value_head_dimension: int = 0
    trace_backend: str = 'sdpa'
    gdn2_heads: int = 8
    gdn2_key_dimension: int = 32
    gdn2_value_dimension: int = 32
    gdn2_chunk_size: int = 32
    action_mode: str = 'autoregressive'
    flow_layers: int = 2
    flow_steps: int = 16
    flow_beam_width: int = 8
    flow_schedule: str = 'linear'

    def __post_init__(self) -> None:
        positive = ('dimension', 'heads', 'scene_layers', 'trace_layers', 'summary_tokens',
                    'max_entities', 'max_action_tokens', 'max_trace_tokens', 'scene_loops',
                    'trace_loops', 'crystal_channels', 'gdn2_heads', 'gdn2_key_dimension',
                    'gdn2_value_dimension', 'gdn2_chunk_size', 'identity_embedding_dim',
                    'category_embedding_dim', 'number_embedding_dim', 'attribute_dimension')
        if any(type(getattr(self, k)) is not int or getattr(self, k) < 1 for k in positive):
            raise ProtocolError('positive integer Scene/Trace configuration required')
        if self.trace_heads is not None and (type(self.trace_heads) is not int or self.trace_heads < 1):
            raise ProtocolError('positive integer Trace heads required')
        if any(type(v) is not int or v < 0 for v in (
            self.scene_ffn_dimension, self.trace_ffn_dimension,
        )):
            raise ProtocolError('nonnegative integer FFN dimensions required')
        if type(self.trace_width) is not int or self.trace_width < 0:
            raise ProtocolError('trace_width must be a nonnegative integer')
        if type(self.field_dimension) is not int or self.field_dimension < 0:
            raise ProtocolError('field_dimension must be nonnegative')
        for name in ('action_head_dimension', 'value_head_dimension', 'action_heads'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ProtocolError(f'{name} must be a nonnegative integer')
        if self.dimension % self.heads:
            raise ProtocolError('dimension must be divisible by heads')
        if self.trace_backend == 'sdpa' and self.trace_dimension % self.effective_trace_heads:
            raise ProtocolError('Trace dimension must be divisible by Trace heads')
        if self.effective_action_head_dimension % self.effective_action_heads:
            raise ProtocolError('Action head dimension must be divisible by Action heads')
        if self.trace_backend not in ('sdpa', 'gdn2'):
            raise ProtocolError('Trace backend must be sdpa or gdn2')
        if self.trace_backend == 'sdpa' and (self.trace_dimension // self.effective_trace_heads) % 2:
            raise ProtocolError('Trace attention head dimension must be even for RoPE')
        if self.action_mode not in ('autoregressive', 'flow'):
            raise ProtocolError('action mode must be autoregressive or flow')
        if any(type(value) is not int or value < 1 for value in (
                self.flow_layers, self.flow_steps, self.flow_beam_width)):
            raise ProtocolError('Flow layers, steps and beam width must be positive integers')
        if self.flow_schedule != 'linear':
            raise ProtocolError('Flow schedule must be linear')

    @property
    def trace_dimension(self) -> int:
        return self.trace_width or self.dimension * self.summary_tokens

    @property
    def effective_trace_heads(self) -> int:
        return self.heads if self.trace_heads is None else self.trace_heads

    @property
    def effective_action_head_dimension(self) -> int:
        return self.action_head_dimension or self.trace_dimension

    @property
    def effective_action_heads(self) -> int:
        return self.action_heads or self.effective_trace_heads

    @property
    def effective_value_head_dimension(self) -> int:
        return self.value_head_dimension or self.trace_dimension

    def trace_metadata(self) -> dict[str, str | int | float | bool]:
        return trace_backbone_config(
            self.trace_backend, heads=self.gdn2_heads, key_dimension=self.gdn2_key_dimension,
            value_dimension=self.gdn2_value_dimension, chunk_size=self.gdn2_chunk_size)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        # Preserve the identity of models saved before query heads were independent.
        if self.effective_action_heads == self.effective_trace_heads:
            result.pop('action_heads')
        return result

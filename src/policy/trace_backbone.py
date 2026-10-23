"""Full-history Trace layers using Hugging Face's Llama implementation."""

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Protocol

import torch
from torch import Tensor, nn
from torch.nn.attention.flex_attention import BlockMask
from torch.utils.checkpoint import checkpoint
from transformers import LlamaConfig
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.masking_utils import create_causal_mask
from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)

from encoding.scene_encoder import swiglu_dimension
from game.observation import ProtocolError


class TraceState(Protocol):
    """Owned inference history supporting transactional prefix retention."""

    @property
    def length(self) -> int: ...

    def crop(self, length: int) -> None: ...

    def transaction(self, *, commit: bool = True) -> AbstractContextManager[None]: ...


@dataclass(frozen=True)
class TraceCache:
    """Ephemeral inference state, with a separate HF cache for each shared pass."""

    _owner: object
    _signature: tuple[object, ...]
    _loops: tuple[DynamicCache, ...]

    @property
    def length(self) -> int:
        return self._loops[0].get_seq_length()

    def crop(self, length: int) -> None:
        """Keep an absolute prefix length, including zero, without changing weights."""
        current = self.length
        if type(length) is not int or not 0 <= length <= current:
            raise ProtocolError('cache crop requires a retained prefix length')
        if length == current:
            return
        for cache in self._loops:
            # HF 5.18 crop uses a negative removal count; crop(0) is a no-op,
            # not an instruction to clear the cache. Do not use its legacy
            # deprecated positive absolute-length interpretation.
            cache.crop(-(current - length))

    @contextmanager
    def transaction(self, *, commit: bool = True) -> Iterator[None]:
        """Retain the starting prefix if a speculative append fails or is discarded."""
        length = self.length
        succeeded = False
        try:
            yield
            succeeded = True
        finally:
            if not succeeded or not commit:
                self.crop(length)


def trace_backbone_config(backend: str = 'sdpa', *, heads: int = 8,
                          key_dimension: int = 32, value_dimension: int = 32,
                          chunk_size: int = 32) -> dict[str, str | int | float | bool]:
    """Architecture semantics shared by model and training checkpoint metadata."""
    if backend == 'gdn2':
        return {
            'name': 'gdn2-pre-rmsnorm-swiglu-v1',
            'upstream_commit': 'e3580edec6b12d788572cbda3a7b326451df5ed1',
            'heads': heads, 'key_dimension': key_dimension, 'value_dimension': value_dimension,
            'chunk_size': chunk_size, 'qk_normalization': 'layer-l2-once-fp32-norm',
            'qk_norm_eps': 1e-6,
            'scale': 'actual-key-dimension-inverse-sqrt',
            'decay': 'negative-exp-head-rate-times-softplus-channel-step',
            'erase_write': 'independent-key-value-sigmoid',
            'position': 'causal-recurrence-no-rope', 'local_mixing': 'silu-no-short-convolution',
            'output': 'per-head-rmsnorm-silu-gate-linear',
            'linear_initialization': 'mixer-xavier-gain-2**-2.5-ffn-torch-default',
            'optimizer_grouping': 'existing-project-groups-including-decay-parameters',
            'state_dtype': 'float32', 'cache_crop': 'retained-input-replay',
            'metal_algorithm': 'chunk-affine-boundary-scan-recompute',
            'rms_norm_eps': 1e-6, 'output_rms_norm_eps': 1e-5,
        }
    if backend != 'sdpa':
        raise ValueError('Trace backend must be sdpa or gdn2')
    return {
        'name': 'hf-llama-rope-pre-rmsnorm-swiglu-v2',
        'attention_implementation': 'sdpa',
        'key_value_heads': 'same-as-attention-heads',
        'intermediate_dimension': 'config-or-ceil-eight-of-8d-over-3',
        'hidden_act': 'silu',
        'rope_type': 'default',
        'rope_theta': 10000.0,
        'rms_norm_eps': 1e-6,
        'attention_dropout': 0.0,
        'attention_bias': False,
        'mlp_bias': False,
        'linear_initialization': 'torch-default',
        'use_cache': False,
    }


class TraceBackbone(nn.Module):
    """Shared decoder stack with RoPE each pass and one final RMSNorm.

    No token/position embedding table or LM head is created. Full forward keeps
    no KV state; incremental inference uses an explicitly owned TraceCache.
    Padding is True for invalid positions, as in the policy's Scene encoder.
    """

    def __init__(self, *, dimension: int, heads: int, layers: int, loops: int,
                 max_tokens: int, ffn_dimension: int = 0) -> None:
        super().__init__()
        if any(type(value) is not int or value < 1
               for value in (dimension, heads, layers, loops, max_tokens)):
            raise ValueError('positive integer Trace dimensions required')
        if dimension % heads or (dimension // heads) % 2:
            raise ValueError('Trace dimension must divide into even-sized attention heads')
        if type(ffn_dimension) is not int or ffn_dimension < 0:
            raise ValueError('Trace FFN dimension must be a nonnegative integer')
        self.loops = loops
        self.activation_checkpointing = False
        self.config = LlamaConfig(
            hidden_size=dimension, intermediate_size=ffn_dimension or swiglu_dimension(dimension),
            num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=heads,
            head_dim=dimension // heads, max_position_embeddings=max_tokens,
            hidden_act='silu', rms_norm_eps=1e-6, attention_dropout=0.0,
            attention_bias=False, mlp_bias=False, use_cache=False,
            rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0},
        )
        self.config._attn_implementation = 'sdpa'
        self.layers = nn.ModuleList(LlamaDecoderLayer(self.config, i) for i in range(layers))
        self.rotary_emb = LlamaRotaryEmbedding(self.config)
        self.norm = LlamaRMSNorm(dimension, eps=1e-6)
        self._cache_owner = object()

    def _cache_signature(self) -> tuple[object, ...]:
        parameter = next(self.parameters())
        device_type = parameter.device.type
        rope = self.config.rope_parameters
        assert rope is not None
        return (
            self.loops, len(self.layers), self.config.hidden_size,
            self.config.max_position_embeddings, self.config._attn_implementation,
            tuple(sorted(rope.items())),
            torch.is_autocast_enabled(device_type), torch.get_autocast_dtype(device_type),
            tuple((id(value), value._version, value.device, value.dtype)
                  for value in (*self.parameters(), *self.buffers())),
        )

    def _require_incremental_mode(self) -> None:
        if any(module.training for module in self.modules()):
            raise ProtocolError('Trace cache requires eval mode')
        if torch.is_grad_enabled():
            raise ProtocolError('Trace cache requires gradients to be disabled')

    def new_cache(self) -> TraceCache:
        """Create empty per-loop state for this exact eval-mode weight version."""
        self._require_incremental_mode()
        return TraceCache(self._cache_owner, self._cache_signature(),
                          tuple(DynamicCache(config=self.config) for _ in range(self.loops)))

    def incremental(self, inputs: Tensor, cache: TraceState) -> Tensor:
        """Append unpadded [1, new_tokens, dimension] inputs to an owned prefix."""
        self._require_incremental_mode()
        if not isinstance(cache, TraceCache) or cache._owner is not self._cache_owner:
            raise ProtocolError('Trace cache belongs to another backbone')
        if cache._signature != self._cache_signature():
            raise ProtocolError('stale Trace cache; model weights or execution settings changed')
        if inputs.ndim != 3 or inputs.shape[0] != 1 or inputs.shape[1] < 1 or (
            inputs.shape[2] != self.config.hidden_size
        ):
            raise ProtocolError('Trace cache requires nonempty unpadded [1, tokens, dimension] input')
        parameter = next(self.parameters())
        # Autocast changes eligible operations, not every residual tensor.
        # In particular MPS Scene summaries can remain FP32 while projected
        # Action inputs are BF16. Let the layers perform the same casts as full
        # forward instead of rejecting or downcasting valid master-dtype inputs.
        dtypes = {parameter.dtype}
        if torch.is_autocast_enabled(parameter.device.type):
            dtypes.add(torch.get_autocast_dtype(parameter.device.type))
        if inputs.device != parameter.device or inputs.dtype not in dtypes:
            raise ProtocolError('Trace cache input must match the execution device and dtype')
        start = cache.length
        stop = start + inputs.shape[1]
        if stop > self.config.max_position_embeddings:
            raise ProtocolError('trace resource limit exceeded; cache history was not truncated')
        positions = torch.arange(start, stop, device=inputs.device)[None]
        causal = create_causal_mask(self.config, inputs, attention_mask=None,
                                    past_key_values=cache._loops[0], position_ids=positions)
        rotations = self.rotary_emb(inputs, position_ids=positions)
        hidden = inputs
        try:
            for loop_cache in cache._loops:
                for layer in self.layers:
                    hidden = layer(hidden, attention_mask=causal, position_ids=positions,
                                   position_embeddings=rotations, past_key_values=loop_cache,
                                   use_cache=True)
            normalized = self.norm(hidden)
            if not isinstance(normalized, Tensor):
                raise TypeError('Llama RMSNorm must return a tensor')
        except Exception:
            # Keep the last committed prefix usable after a failed append,
            # including failures partway through a loop's layer stack.
            for loop_cache in cache._loops:
                for layer_cache in loop_cache.layers:
                    if isinstance(layer_cache, DynamicLayer):
                        extra = layer_cache.get_seq_length() - start
                        if extra > 0:
                            layer_cache.crop(-extra)
            raise
        return normalized

    def _forward_layer(self, hidden: Tensor, *, layer: nn.Module,
                       causal: Tensor | BlockMask | None, positions: Tensor,
                       rotations: tuple[Tensor, Tensor]) -> Tensor:
        output: Tensor = layer(hidden, attention_mask=causal, position_ids=positions,
                               position_embeddings=rotations, past_key_values=None,
                               use_cache=False)
        return output

    def _forward_loop(self, hidden: Tensor, *, causal: Tensor | BlockMask | None,
                      positions: Tensor, rotations: tuple[Tensor, Tensor],
                      padding: Tensor) -> Tensor:
        for layer in self.layers:
            hidden = self._forward_layer(hidden, layer=layer, causal=causal,
                                         positions=positions, rotations=rotations)
        return hidden.masked_fill(padding[..., None], 0)

    def forward(self, inputs: Tensor, padding: Tensor) -> Tensor:
        positions = torch.arange(inputs.shape[1], device=inputs.device)[None]
        causal = create_causal_mask(self.config, inputs, ~padding,
                                    past_key_values=None, position_ids=positions)
        # Cos/sin depend only on positions, not the loop's hidden states. Every
        # layer still rotates its freshly projected Q/K on every shared pass.
        rotations = self.rotary_emb(inputs, position_ids=positions)
        hidden = inputs
        # Bind the shared positional tensors once. A recomputation region owns
        # an entire stack pass, including its padding mask, rather than every
        # individual layer's output activations.
        forward = partial(self._forward_loop, causal=causal, positions=positions,
                          rotations=rotations, padding=padding)
        for _ in range(self.loops):
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                hidden = checkpoint(forward, hidden, use_reentrant=False)
            else:
                hidden = forward(hidden)
        normalized = self.norm(hidden)
        # nn.Module.__call__ is untyped; keep HF's result at this typed seam.
        if not isinstance(normalized, Tensor):
            raise TypeError('Llama RMSNorm must return a tensor')
        return normalized.masked_fill(padding[..., None], 0)

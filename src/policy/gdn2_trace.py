"""GDN-2 token mixing in the shared Pre-RMSNorm/SwiGLU Trace shell.

Layer semantics follow the fixed NVIDIA source described in ADR 0009. This
variant omits short convolution and positional embeddings; q/k normalization
is explicit at this boundary rather than repeated inside the operator.
"""

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import astuple, dataclass, field
from functools import partial

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from transformers.activations import SiLUActivation
from transformers.models.llama.modeling_llama import LlamaMLP, LlamaRMSNorm

from encoding.scene_encoder import swiglu_dimension
from encoding.swiglu import swiglu
from game.observation import ProtocolError
from policy.gdn2 import gdn2, gdn2_packed
from policy.gdn2_norm import gdn2_output_norm_gate
from policy.gdn2_prepare import gdn2_prepare
from policy.packed_trace import PackedTraceLayout
from policy.trace_backbone import TraceRMSNorm, TraceState, trace_compute_input


@dataclass
class GDN2TraceConfig:
    """Trace dimensions without implying Llama attention or rotary positions."""

    hidden_size: int
    intermediate_size: int
    max_position_embeddings: int
    num_attention_heads: int
    num_hidden_layers: int
    key_dimension: int
    value_dimension: int
    chunk_size: int
    hidden_act: str = 'silu'
    mlp_bias: bool = False
    rms_norm_eps: float = 1e-6


class _GDN2Mixer(nn.Module):
    def __init__(self, config: GDN2TraceConfig) -> None:
        super().__init__()
        self.config = config
        d, h, dk, dv = (config.hidden_size, config.num_attention_heads,
                        config.key_dimension, config.value_dimension)
        self.q_proj = nn.Linear(d, h * dk, bias=False)
        self.k_proj = nn.Linear(d, h * dk, bias=False)
        self.v_proj = nn.Linear(d, h * dv, bias=False)
        self.f_proj = nn.Sequential(nn.Linear(d, dv, bias=False),
                                    nn.Linear(dv, h * dk, bias=False))
        self.b_proj = nn.Linear(d, h * dk, bias=False)
        self.w_proj = nn.Linear(d, h * dv, bias=False)
        self.A_log = nn.Parameter(torch.empty(h).uniform_(1, 16).log())
        dt = torch.exp(torch.rand(h * dk) * math.log(0.1 / 0.001) + math.log(0.001))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.g_proj = nn.Sequential(nn.Linear(d, dv, bias=False),
                                    nn.Linear(dv, h * dv, bias=True))
        self.o_norm = LlamaRMSNorm(dv, eps=1e-5)
        self.o_proj = nn.Linear(h * dv, d, bias=False)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=2 ** -2.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, inputs: Tensor, padding: Tensor | PackedTraceLayout,
                initial: Tensor | None = None) -> tuple[Tensor, Tensor]:
        b, t, _ = inputs.shape
        h, dk, dv = (self.config.num_attention_heads, self.config.key_dimension,
                     self.config.value_dimension)
        q, k, v, log_decay, erase, write = gdn2_prepare(
            self.q_proj(inputs).reshape(b, t, h, dk),
            self.k_proj(inputs).reshape(b, t, h, dk),
            self.v_proj(inputs).reshape(b, t, h, dv),
            self.f_proj(inputs).reshape(b, t, h, dk),
            self.b_proj(inputs).reshape(b, t, h, dk),
            self.w_proj(inputs).reshape(b, t, h, dv), self.A_log, self.dt_bias)
        if isinstance(padding, PackedTraceLayout):
            output, state = gdn2_packed(q, k, v, log_decay, erase, write, padding, initial)
        else:
            output, state = gdn2(q, k, v, log_decay, erase, write, initial, padding,
                                 chunk_size=self.config.chunk_size)
        gate = self.g_proj(inputs).reshape(b, t, h, dv)
        gated = gdn2_output_norm_gate(output, gate, self.o_norm, self.o_norm.variance_epsilon)
        projected: Tensor = self.o_proj(gated.flatten(-2))
        return projected, state


class _GDN2MLP(LlamaMLP):
    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.device.type != 'mps':
            native_forward: Callable[[Tensor], Tensor] = super().forward
            return native_forward(inputs)
        gate, up = self.gate_proj(inputs), self.up_proj(inputs)
        activation = self.act_fn
        supported = (
            gate.dtype == up.dtype and gate.dtype in (torch.float32, torch.bfloat16)
            and gate.numel() > 0 and type(activation) in (SiLUActivation, nn.SiLU)
            and not (activation._forward_hooks or activation._forward_pre_hooks
                     or activation._backward_hooks or activation._backward_pre_hooks)
            and not (isinstance(activation, nn.SiLU) and activation.inplace)
        )
        hidden = swiglu(gate, up) if supported else activation(gate) * up
        result: Tensor = self.down_proj(hidden)
        return result


class _GDN2Layer(nn.Module):
    def __init__(self, config: GDN2TraceConfig) -> None:
        super().__init__()
        self.input_layernorm = TraceRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer = _GDN2Mixer(config)
        self.post_attention_layernorm = TraceRMSNorm(config.hidden_size,
                                                   eps=config.rms_norm_eps)
        # HF leaves LlamaMLP's constructor unannotated; constrain that boundary
        # to the config fields its standard SwiGLU implementation consumes.
        mlp_constructor: Callable[[GDN2TraceConfig], nn.Module] = _GDN2MLP
        self.mlp = mlp_constructor(config)

    def forward(self, hidden: Tensor, padding: Tensor | PackedTraceLayout,
                initial: Tensor | None = None) -> tuple[Tensor, Tensor]:
        mixed, state = self.mixer(self.input_layernorm(hidden), padding, initial)
        hidden = hidden + mixed
        hidden = hidden + self.mlp(self.post_attention_layernorm(hidden))
        mask = ~padding.valid_tokens[None] if isinstance(padding, PackedTraceLayout) else padding
        return hidden.masked_fill(mask[..., None], 0), state


_States = tuple[tuple[Tensor, ...], ...]


@dataclass
class GDN2TraceCache:
    """Owned matrices plus raw append inputs retained only for prefix replay."""

    _backbone: 'GDN2TraceBackbone' = field(repr=False)
    _signature: tuple[object, ...] = field(repr=False)
    _states: _States | None = field(default=None, repr=False)
    _inputs: tuple[Tensor, ...] = field(default=(), repr=False)
    _length: int = 0

    @property
    def length(self) -> int:
        return self._length

    def crop(self, length: int) -> None:
        """Rebuild the retained prefix before atomically replacing committed state."""
        self._backbone._crop_cache(self, length)

    @contextmanager
    def transaction(self, *, commit: bool = True) -> Iterator[None]:
        """Retain a prefix by reference for speculative or multi-append inference.

        The operator never mutates old matrices or retained inputs, so rollback
        only restores references and remains safe even if a layer keeps failing.
        """
        self._backbone._require_cache(self)
        previous = self._states, self._inputs, self._length
        completed = False
        try:
            yield
            completed = commit
        finally:
            if not completed:
                self._states, self._inputs, self._length = previous


class GDN2TraceBackbone(nn.Module):
    """Shared recurrent decoder stack with independent matrices per loop/layer."""

    def __init__(self, *, dimension: int, heads: int, layers: int, loops: int,
                 max_tokens: int, key_dimension: int = 32, value_dimension: int = 32,
                 ffn_dimension: int = 0, chunk_size: int = 32) -> None:
        super().__init__()
        if any(type(value) is not int or value < 1 for value in (
            dimension, heads, layers, loops, max_tokens, key_dimension, value_dimension, chunk_size,
        )):
            raise ValueError('positive integer GDN-2 Trace dimensions required')
        if type(ffn_dimension) is not int or ffn_dimension < 0:
            raise ValueError('Trace FFN dimension must be a nonnegative integer')
        self.loops = loops
        self.activation_checkpointing = False
        self.config = GDN2TraceConfig(dimension, ffn_dimension or swiglu_dimension(dimension),
                                     max_tokens, heads, layers, key_dimension, value_dimension,
                                     chunk_size)
        self.layers = nn.ModuleList(_GDN2Layer(self.config) for _ in range(layers))
        self.norm = TraceRMSNorm(dimension, eps=self.config.rms_norm_eps)

    def _cache_signature(self) -> tuple[object, ...]:
        parameter = next(self.parameters())
        device = parameter.device.type
        return (self.loops, len(self.layers), astuple(self.config),
                torch.is_autocast_enabled(device), torch.get_autocast_dtype(device),
                tuple((id(value), value._version, value.device, value.dtype)
                      for value in (*self.parameters(), *self.buffers())))

    def _require_incremental_mode(self) -> None:
        if any(module.training for module in self.modules()):
            raise ProtocolError('Trace cache requires eval mode')
        if torch.is_grad_enabled():
            raise ProtocolError('Trace cache requires gradients to be disabled')

    def _require_cache(self, cache: TraceState) -> GDN2TraceCache:
        self._require_incremental_mode()
        if not isinstance(cache, GDN2TraceCache) or cache._backbone is not self:
            raise ProtocolError('Trace cache belongs to another backbone')
        if cache._signature != self._cache_signature():
            raise ProtocolError('stale Trace cache; model weights or execution settings changed')
        return cache

    def new_cache(self) -> GDN2TraceCache:
        """Create an empty history under the current eval weights and execution settings."""
        self._require_incremental_mode()
        return GDN2TraceCache(self, self._cache_signature())

    def _run(self, inputs: Tensor, padding: Tensor | PackedTraceLayout,
             initial: _States | None = None) -> tuple[Tensor, _States]:
        hidden = trace_compute_input(inputs)
        states = []
        for loop in range(self.loops):
            forward = partial(self._run_loop, padding=padding,
                              initial=None if initial is None else initial[loop])
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                hidden, final = checkpoint(forward, hidden, use_reentrant=False)
            else:
                hidden, final = forward(hidden)
            states.append(final)
        normalized = self.norm(hidden)
        if not isinstance(normalized, Tensor):
            raise TypeError('GDN-2 RMSNorm must return a tensor')
        mask = ~padding.valid_tokens[None] if isinstance(padding, PackedTraceLayout) else padding
        return normalized.masked_fill(mask[..., None], 0), tuple(states)

    def _run_loop(self, hidden: Tensor, padding: Tensor | PackedTraceLayout,
                  initial: tuple[Tensor, ...] | None) -> tuple[Tensor, tuple[Tensor, ...]]:
        """One shared loop is the activation checkpoint's recomputation unit."""
        states = []
        for index, layer in enumerate(self.layers):
            state = None if initial is None else initial[index]
            hidden, final = layer(hidden, padding, state)
            states.append(final)
        return hidden, tuple(states)

    def forward(self, inputs: Tensor, padding: Tensor) -> Tensor:
        output, _ = self._run(inputs, padding)
        return output

    def forward_packed(self, inputs: Tensor, layout: PackedTraceLayout) -> Tensor:
        """Keep contiguous capacity storage throughout every layer and shared pass."""
        if layout.chunk_size != self.config.chunk_size:
            raise ValueError('packed chunk size must match the GDN-2 Trace configuration')
        if inputs.shape != (1, layout.token_capacity, self.config.hidden_size):
            raise ValueError('packed Trace requires [1, token capacity, hidden size]')
        output, _ = self._run(inputs, layout)
        return output

    def incremental(self, inputs: Tensor, cache: TraceState) -> Tensor:
        """Append new unpadded tokens without revisiting the committed history."""
        owned = self._require_cache(cache)
        if inputs.ndim != 3 or inputs.shape[0] != 1 or inputs.shape[1] < 1 or (
            inputs.shape[2] != self.config.hidden_size
        ):
            raise ProtocolError('Trace cache requires nonempty unpadded [1, tokens, dimension] input')
        parameter = next(self.parameters())
        dtypes = {parameter.dtype}
        if torch.is_autocast_enabled(parameter.device.type):
            dtypes.add(torch.get_autocast_dtype(parameter.device.type))
        if inputs.device != parameter.device or inputs.dtype not in dtypes:
            raise ProtocolError('Trace cache input must match the execution device and dtype')
        stop = owned.length + inputs.shape[1]
        if stop > self.config.max_position_embeddings:
            raise ProtocolError('trace resource limit exceeded; cache history was not truncated')
        padding = torch.zeros(inputs.shape[:2], device=inputs.device, dtype=torch.bool)
        output, states = self._run(inputs, padding, owned._states)
        retained = (*owned._inputs, inputs.detach().clone())
        owned._states, owned._inputs, owned._length = states, retained, stop
        return output

    def incremental_batch(self, inputs: Sequence[Tensor],
                          caches: Sequence[TraceState]) -> list[Tensor]:
        """Batch new tokens and FP32 matrices without replaying old prefixes."""
        self._require_incremental_mode()
        if len(inputs) != len(caches):
            raise ProtocolError('Trace cache batch size mismatch')
        if not inputs:
            return []
        if len({id(cache) for cache in caches}) != len(caches):
            raise ProtocolError('Trace cache batch requires distinct caches')
        if len(inputs) == 1:
            return [self.incremental(inputs[0], caches[0])]
        owned = [self._require_cache(cache) for cache in caches]
        parameter = next(self.parameters())
        allowed_dtypes = {parameter.dtype}
        if torch.is_autocast_enabled(parameter.device.type):
            allowed_dtypes.add(torch.get_autocast_dtype(parameter.device.type))
        for values, cache in zip(inputs, owned, strict=True):
            if (values.ndim != 3 or values.shape[0] != 1 or values.shape[1] < 1
                    or values.shape[2] != self.config.hidden_size):
                raise ProtocolError('Trace cache requires nonempty unpadded [1, tokens, dimension] input')
            if values.device != parameter.device or values.dtype not in allowed_dtypes:
                raise ProtocolError('Trace cache input must match the execution device and dtype')
            if cache.length + values.shape[1] > self.config.max_position_embeddings:
                raise ProtocolError('trace resource limit exceeded; cache history was not truncated')
        counts = [values.shape[1] for values in inputs]
        batch = nn.utils.rnn.pad_sequence([values[0] for values in inputs], batch_first=True)
        padding = torch.arange(batch.shape[1], device=batch.device)[None] >= torch.tensor(
            counts, device=batch.device)[:, None]
        empty = parameter.new_zeros((1, self.config.num_attention_heads,
                                     self.config.key_dimension, self.config.value_dimension),
                                    dtype=torch.float32)
        initial = tuple(tuple(torch.cat([
            empty if cache._states is None else cache._states[loop][layer]
            for cache in owned]) for layer in range(len(self.layers)))
                        for loop in range(self.loops))
        output, final = self._run(batch, padding, initial)
        outputs = [output[index:index + 1, :count] for index, count in enumerate(counts)]
        states = [tuple(tuple(state[index:index + 1].clone() for state in loop)
                        for loop in final) for index in range(len(owned))]
        retained = [(*cache._inputs, values.detach().clone())
                    for cache, values in zip(owned, inputs, strict=True)]
        for cache, values, state, history in zip(owned, inputs, states, retained, strict=True):
            cache._states, cache._inputs = state, history
            cache._length += values.shape[1]
        return outputs

    def _crop_cache(self, cache: GDN2TraceCache, length: int) -> None:
        self._require_cache(cache)
        if type(length) is not int or not 0 <= length <= cache.length:
            raise ProtocolError('cache crop requires a retained prefix length')
        if length == cache.length:
            return
        retained = []
        states = None
        remaining = length
        for inputs in cache._inputs:
            if not remaining:
                break
            prefix = inputs[:, :remaining]
            padding = torch.zeros(prefix.shape[:2], device=prefix.device, dtype=torch.bool)
            _, states = self._run(prefix, padding, states)
            retained.append(prefix.clone())
            remaining -= prefix.shape[1]
        cache._states, cache._inputs, cache._length = states, tuple(retained), length

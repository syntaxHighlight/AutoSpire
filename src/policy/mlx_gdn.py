"""Native MLX gated-delta history with local causal convolution and explicit state."""

from dataclasses import dataclass

import mlx.core as mx
from mlx.nn.layers.activations import silu, softplus
from mlx.nn.layers.base import Module
from mlx.nn.layers.linear import Linear

from policy.mlx_attention import RMSNorm, SwiGLU

GDN_HEADS = 16
GDN_DIMENSION = 128


def gated_delta(q: mx.array, k: mx.array, v: mx.array, gamma: mx.array,
                beta: mx.array, initial_state: mx.array | None = None
                ) -> tuple[mx.array, mx.array]:
    """Use the supported M4 native kernel; never silently choose a generic fallback.

    gamma is linear decay. Inputs are [B,T,H,D], state is [B,H,Dv,Dk].
    Queries are scaled by the caller; the primitive applies no attention scale.
    """
    if q.shape[-2:] != (GDN_HEADS, GDN_DIMENSION) or k.shape != q.shape or v.shape != q.shape:
        raise ValueError('native MLX GDN requires 16 heads and 128 key/value dimensions')
    if mx.default_device().type != mx.gpu:
        raise RuntimeError('production MLX GDN requires the Metal GPU; CPU fallback is not enabled')
    output, state = mx.fast.gated_delta_update(q, k, v, gamma, beta, initial_state)
    return output, state


@dataclass(frozen=True)
class LayerState:
    memory: mx.array
    convolution: mx.array


class GDNBlock(Module):
    def __init__(self, dimension: int, hidden: int) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        width = GDN_HEADS * GDN_DIMENSION
        self.norm = RMSNorm(dimension)
        self.convolution = mx.random.normal((dimension, 4, 1)) * .5
        self.qkv = Linear(dimension, 3 * width, bias=False)
        self.decay = Linear(dimension, GDN_HEADS, bias=False)
        self.beta = Linear(dimension, GDN_HEADS, bias=False)
        self.log_decay = mx.zeros((GDN_HEADS,))
        self.decay_bias = mx.zeros((GDN_HEADS,))
        self.gate = Linear(dimension, width, bias=False)
        self.output_norm = RMSNorm(GDN_DIMENSION)
        self.output = Linear(width, dimension, bias=False)
        self.ffn_norm = RMSNorm(dimension)
        self.ffn = SwiGLU(dimension, hidden)

    def __call__(self, value: mx.array, state: LayerState | None = None
                 ) -> tuple[mx.array, LayerState]:
        batch, length, dimension = value.shape
        normalized = self.norm(value)
        previous = (mx.zeros((batch, 3, dimension), dtype=value.dtype)
                    if state is None else state.convolution)
        conv_input = mx.concatenate([previous, normalized], axis=1)
        local = silu(mx.conv1d(conv_input, self.convolution, groups=dimension))
        q, k, v = mx.split(self.qkv(local).reshape(batch, length, 3, GDN_HEADS, GDN_DIMENSION), 3, axis=2)
        q, k, v = (part.squeeze(2) for part in (q, k, v))
        q = q * mx.rsqrt(mx.maximum(mx.sum(q.square(), axis=-1, keepdims=True), 1e-6))
        k = k * mx.rsqrt(mx.maximum(mx.sum(k.square(), axis=-1, keepdims=True), 1e-6))
        gamma = mx.exp(-mx.exp(self.log_decay) * softplus(self.decay(local) + self.decay_bias))
        beta = mx.sigmoid(self.beta(local))
        recurrent, memory = gated_delta(q / GDN_DIMENSION ** .5, k, v, gamma, beta,
                                        None if state is None else state.memory)
        gated = self.output_norm(recurrent) * silu(self.gate(normalized)).reshape(recurrent.shape)
        value = value + self.output(gated.reshape(batch, length, -1))
        value = value + self.ffn(self.ffn_norm(value))
        return value, LayerState(memory, conv_input[:, -3:])


class GDNTrace(Module):
    def __init__(self, dimension: int = 768, layers: int = 1, loops: int = 4) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        self.layers = [GDNBlock(dimension, 8 * dimension // 3) for _ in range(layers)]
        self.loops = loops
        self.norm = RMSNorm(dimension)

    def __call__(self, events: mx.array, states: tuple[LayerState, ...] | None = None
                 ) -> tuple[mx.array, tuple[LayerState, ...]]:
        if states is not None and len(states) != self.loops * len(self.layers):
            raise ValueError('GDN state does not match layers and shared loops')
        next_states = []
        for loop in range(self.loops):
            for index, layer in enumerate(self.layers):
                offset = loop * len(self.layers) + index
                events, state = layer(events, None if states is None else states[offset])
                next_states.append(state)
        return self.norm(events), tuple(next_states)

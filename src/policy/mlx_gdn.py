"""Native MLX gated-delta history with local causal convolution and explicit state."""

from dataclasses import dataclass
from typing import cast

import mlx.core as mx
from mlx.nn.layers.activations import silu, softplus
from mlx.nn.layers.base import Module
from mlx.nn.layers.linear import Linear
from mlx.nn.utils import checkpoint

from policy.mlx_attention import RMSNorm, SwiGLU
from policy.mlx_execution import execute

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

    def __call__(self, value: mx.array, state: LayerState | None = None, *,
                 reset: mx.array | None = None, valid: mx.array | None = None
                 ) -> tuple[mx.array, LayerState]:
        batch, length, dimension = value.shape
        normalized = self.norm(value)
        previous = (mx.zeros((batch, 3, dimension), dtype=value.dtype)
                    if state is None else state.convolution)
        if valid is None:
            valid = mx.ones((batch, length), dtype=mx.bool_)
        if reset is None:
            reset = mx.zeros((batch, length), dtype=mx.bool_)
        # Checkpoint receives masks as array inputs; these describe layout, not
        # learnable quantities. In particular gather indices must have no VJP.
        valid, reset = mx.stop_gradient(valid), mx.stop_gradient(reset)
        normalized = mx.where(valid[..., None], normalized, 0)
        conv_input = mx.concatenate([previous, normalized], axis=1)
        # A packed trajectory starts a new segment for BOTH caches. Padding is
        # trailing and leaves the last real convolution window intact.
        segments = mx.cumsum((reset & valid).astype(mx.int32), axis=1)
        input_segments = mx.concatenate([mx.zeros((batch, 3), dtype=mx.int32), segments], axis=1)
        windows = [mx.where((input_segments[:, lag:lag + length] == segments)[..., None],
                            conv_input[:, lag:lag + length], 0)
                   for lag in range(4)]
        kernel = self.convolution.astype(normalized.dtype)
        local = silu(sum(window * kernel[:, lag, 0]
                         for lag, window in enumerate(windows)))
        q, k, v = mx.split(self.qkv(local).reshape(batch, length, 3, GDN_HEADS, GDN_DIMENSION), 3, axis=2)
        q, k, v = (part.squeeze(2) for part in (q, k, v))
        # Native RMSNorm performs the reduction in FP32. Convert back only at
        # the recurrent kernel boundary; its long-term memory remains FP32.
        q = (mx.fast.rms_norm(q.astype(mx.float32), None, 1e-6)
             / GDN_DIMENSION ** .5).astype(v.dtype)
        k = (mx.fast.rms_norm(k.astype(mx.float32), None, 1e-6)
             / GDN_DIMENSION ** .5).astype(v.dtype)
        gamma = mx.exp(-mx.exp(self.log_decay.astype(mx.float32))
                       * softplus(self.decay(local).astype(mx.float32) + self.decay_bias.astype(mx.float32)))
        beta = mx.sigmoid(self.beta(local).astype(mx.float32))
        gamma = mx.where(valid[..., None], mx.where(reset[..., None], 0, gamma), 1)
        beta = mx.where(valid[..., None], beta, 0)
        q = mx.where(valid[..., None, None], q, 0)
        recurrent, memory = gated_delta(q / GDN_DIMENSION ** .5, k, v, gamma, beta,
                                        None if state is None else state.memory)
        gated = (self.output_norm(recurrent).astype(mx.float32)
                 * silu(self.gate(normalized).astype(mx.float32)).reshape(recurrent.shape)).astype(value.dtype)
        value = value + self.output(gated.reshape(batch, length, -1))
        value = value + self.ffn(self.ffn_norm(value))
        count = mx.sum(valid.astype(mx.int32), axis=1)
        indices = count[:, None] + mx.arange(3)[None]
        convolution = mx.take_along_axis(conv_input, indices[..., None], axis=1)
        last_segments = mx.take_along_axis(input_segments, indices, axis=1)
        final_segment = input_segments[mx.arange(batch), count + 2]
        convolution = mx.where((last_segments == final_segment[:, None])[..., None], convolution, 0)
        return mx.where(valid[..., None], value, 0), LayerState(memory, convolution)


class GDNTrace(Module):
    def __init__(self, dimension: int = 768, layers: int = 1, loops: int = 4) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        self.layers = [GDNBlock(dimension, 8 * dimension // 3) for _ in range(layers)]
        self.loops = loops
        self.norm = RMSNorm(dimension)

    def _checkpointed(self, events: mx.array, states: tuple[tuple[mx.array, mx.array], ...],
                       reset: mx.array, valid: mx.array
                       ) -> tuple[mx.array, tuple[tuple[mx.array, mx.array], ...]]:
        return cast(tuple[mx.array, tuple[tuple[mx.array, mx.array], ...]],
                    execute(self, 'trace', 'forward_arrays', events, states, reset, valid))

    def forward_arrays(self, events: mx.array, states: tuple[tuple[mx.array, mx.array], ...],
                       reset: mx.array, valid: mx.array
                       ) -> tuple[mx.array, tuple[tuple[mx.array, mx.array], ...]]:
        """Array-only block boundary; masks and recurrent state are runtime inputs."""
        history = tuple(LayerState(memory, convolution) for memory, convolution in states) or None
        output, next_states = self._run(events, history, reset=reset, valid=valid)
        return output, tuple((layer.memory, layer.convolution) for layer in next_states)

    def __call__(self, events: mx.array, states: tuple[LayerState, ...] | None = None, *,
                 reset: mx.array | None = None, valid: mx.array | None = None,
                 chunk_size: int | None = None, recompute: bool = False
                 ) -> tuple[mx.array, tuple[LayerState, ...]]:
        if events.ndim != 3 or events.shape[1] < 1:
            raise ValueError('GDN requires a nonempty [batch, events, width] input')
        for mask in (reset, valid):
            if mask is not None and mask.shape != events.shape[:2]:
                raise ValueError('GDN reset/padding shape must match event positions')
        if valid is not None and bool(mx.any(~valid[:, :-1] & valid[:, 1:])):
            raise ValueError('GDN padding must follow the last real event in each batch row')
        if reset is None:
            reset = mx.zeros(events.shape[:2], dtype=mx.bool_)
        if valid is None:
            valid = mx.ones(events.shape[:2], dtype=mx.bool_)
        if recompute and chunk_size is None:
            chunk_size = events.shape[1]
        if chunk_size is not None:
            if type(chunk_size) is not int or chunk_size < 1:
                raise ValueError('GDN chunk size must be positive')
            rows = []
            for start in range(0, events.shape[1], chunk_size):
                stop = start + chunk_size
                chunk_reset = reset[:, start:stop]
                chunk_valid = valid[:, start:stop]
                flat = () if states is None else tuple((layer.memory, layer.convolution) for layer in states)
                if recompute:
                    # Explicit array arguments keep both cache VJPs connected.
                    row, next_flat = checkpoint(self, self._checkpointed)(
                        events[:, start:stop], flat, chunk_reset, chunk_valid)
                    states = tuple(LayerState(memory, convolution) for memory, convolution in next_flat)
                else:
                    row, next_flat = self._checkpointed(events[:, start:stop], flat,
                                                        chunk_reset, chunk_valid)
                    states = tuple(LayerState(memory, convolution) for memory, convolution in next_flat)
                rows.append(row)
            assert states is not None
            return mx.concatenate(rows, axis=1), states
        flat = () if states is None else tuple((layer.memory, layer.convolution) for layer in states)
        output, next_flat = self._checkpointed(events, flat, reset, valid)
        return output, tuple(LayerState(memory, convolution) for memory, convolution in next_flat)

    def _run(self, events: mx.array, states: tuple[LayerState, ...] | None = None, *,
             reset: mx.array | None = None, valid: mx.array | None = None
             ) -> tuple[mx.array, tuple[LayerState, ...]]:
        """Execute an already-validated segment; checkpoint replay never reads arrays on CPU."""
        if states is not None and len(states) != self.loops * len(self.layers):
            raise ValueError('GDN state does not match layers and shared loops')
        next_states = []
        for loop in range(self.loops):
            for index, layer in enumerate(self.layers):
                offset = loop * len(self.layers) + index
                events, state = layer(events, None if states is None else states[offset],
                                      reset=reset, valid=valid)
                next_states.append(state)
        return self.norm(events), tuple(next_states)

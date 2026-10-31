"""Noncausal attention for packed Scene entities, summary queries and Flow slots."""

import mlx.core as mx
from mlx.nn.layers.activations import silu
from mlx.nn.layers.base import Module
from mlx.nn.layers.linear import Linear

from policy.mlx_segmented_attention import segmented_attention


class RMSNorm(Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        self.weight = mx.ones((dimension,))

    def __call__(self, value: mx.array) -> mx.array:
        # The native kernel accumulates normalization in FP32 and returns the
        # activation dtype; the FP32 master scale must not promote that output.
        return mx.fast.rms_norm(value, self.weight.astype(value.dtype), 1e-5)


def attention(q: mx.array, k: mx.array, v: mx.array, *,
              key_valid: mx.array | None = None,
              query_valid: mx.array | None = None) -> mx.array:
    """Attend [B,H,Q,D] to [B,H,K,D], with zero output for empty/masked segments."""
    if q.shape[-2] == 0 or k.shape[-2] == 0:
        return q * 0
    if key_valid is None:
        key_valid = mx.ones((k.shape[0], k.shape[-2]), dtype=mx.bool_)
    # An explicit zero key prevents undefined all-masked softmax rows. It is
    # enabled only when the whole real segment is empty, so normal attention
    # probabilities retain their original denominator.
    missing = ~mx.any(key_valid, axis=-1, keepdims=True)
    k = mx.concatenate([k, mx.zeros_like(k[..., :1, :])], axis=-2)
    v = mx.concatenate([v, mx.zeros_like(v[..., :1, :])], axis=-2)
    valid = mx.concatenate([key_valid, missing], axis=-1)
    result = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -.5,
                                                 mask=valid[:, None, None, :])
    if query_valid is not None:
        result = mx.where(query_valid[:, None, :, None], result, 0)
    return result



class Attention(Module):
    def __init__(self, dimension: int, heads: int) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        if dimension % heads:
            raise ValueError('attention width must be divisible by heads')
        self.heads = heads
        self.query = Linear(dimension, dimension, bias=False)
        self.key = Linear(dimension, dimension, bias=False)
        self.value = Linear(dimension, dimension, bias=False)
        self.output = Linear(dimension, dimension, bias=False)

    def __call__(self, queries: mx.array, keys: mx.array, *,
                 key_valid: mx.array | None = None,
                 query_valid: mx.array | None = None) -> mx.array:
        return self.attend(queries, self.project_kv(keys), key_valid=key_valid,
                           query_valid=query_valid)

    def _split(self, value: mx.array) -> mx.array:
        return value.reshape(value.shape[0], value.shape[1], self.heads, -1).transpose(0, 2, 1, 3)

    def project_kv(self, keys: mx.array) -> tuple[mx.array, mx.array]:
        """Project static keys once, retaining their differentiable graph."""
        return self._split(self.key(keys)), self._split(self.value(keys))

    def attend(self, queries: mx.array, kv: tuple[mx.array, mx.array], *,
               key_valid: mx.array | None = None,
               query_valid: mx.array | None = None) -> mx.array:
        result = attention(self._split(self.query(queries)), *kv,
                           key_valid=key_valid, query_valid=query_valid)
        result = result.transpose(0, 2, 1, 3).reshape(queries.shape)
        return self.output(result)

    def segmented(self, queries: mx.array, keys: mx.array, offsets: mx.array) -> mx.array:
        """Read contiguous entities without restoring per-scene key padding."""
        q = self._split(self.query(queries))
        k = self.key(keys).reshape(keys.shape[0], self.heads, -1)
        v = self.value(keys).reshape(keys.shape[0], self.heads, -1)
        result = segmented_attention(q, k, v, offsets)
        return self.output(result.transpose(0, 2, 1, 3).reshape(queries.shape))

    def packed_queries(self, queries: mx.array, keys: mx.array, owners: mx.array) -> mx.array:
        """Read each scene's shared keys from its contiguous packed entity queries.

        Matrix-level gathers retain one K/V table per scene/head instead of
        copying it per entity. Only the small entity/head/key score table grows
        with the total packed entity capacity. Owners must be sorted.
        """
        q = self.query(queries).reshape(queries.shape[0], self.heads, 1, -1).swapaxes(0, 1)
        q = q.reshape(self.heads * queries.shape[0], 1, -1)
        k, v = self.project_kv(keys)
        k = k.swapaxes(0, 1).reshape(self.heads * keys.shape[0], keys.shape[1], -1)
        v = v.swapaxes(0, 1).reshape(self.heads * keys.shape[0], keys.shape[1], -1)
        # Head-major order makes the flattened scene/head indices monotonic,
        # including when consecutive entities have the same scene owner.
        indices = (mx.arange(self.heads)[:, None] * keys.shape[0] + owners[None, :]).reshape(-1)
        scores = mx.gather_mm(q, k.swapaxes(-1, -2), rhs_indices=indices,
                              sorted_indices=True)
        # Match SDPA's FP32 softmax accumulation while retaining body precision
        # for both matrix multiplications and the projected residual output.
        probabilities = mx.softmax(scores.astype(mx.float32) * q.shape[-1] ** -.5,
                                   axis=-1).astype(q.dtype)
        result = mx.gather_mm(probabilities, v, rhs_indices=indices, sorted_indices=True)
        result = result.reshape(self.heads, queries.shape[0], -1).swapaxes(0, 1)
        return self.output(result.reshape(queries.shape))


class SwiGLU(Module):
    def __init__(self, dimension: int, hidden: int) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        self.gate = Linear(dimension, hidden, bias=False)
        self.up = Linear(dimension, hidden, bias=False)
        self.down = Linear(hidden, dimension, bias=False)

    def __call__(self, value: mx.array) -> mx.array:
        return self.down(silu(self.gate(value)) * self.up(value))


class TransformerBlock(Module):
    def __init__(self, dimension: int, heads: int, hidden: int) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        self.norm = RMSNorm(dimension)
        self.attention = Attention(dimension, heads)
        self.ffn_norm = RMSNorm(dimension)
        self.ffn = SwiGLU(dimension, hidden)

    def __call__(self, value: mx.array, *, valid: mx.array | None = None) -> mx.array:
        normalized = self.norm(value)
        value = value + self.attention(normalized, normalized, key_valid=valid, query_valid=valid)
        value = value + self.ffn(self.ffn_norm(value))
        return mx.where(valid[:, :, None], value, 0) if valid is not None else value

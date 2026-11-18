"""Masked dense scaled dot-product attention with empty-segment support."""

import mlx.core as mx


def attention(q: mx.array, k: mx.array, v: mx.array, *,
              key_valid: mx.array | None = None,
              query_valid: mx.array | None = None,
              bias: mx.array | None = None) -> mx.array:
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
    mask = valid[:, None, None, :]
    if bias is not None:
        padded_bias = mx.pad(bias, [(0, 0), (0, 0), (0, 0), (0, 1)])
        mask = mx.where(mask, padded_bias.astype(q.dtype), -mx.inf)
    result = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -.5,
                                                 mask=mask)
    if query_valid is not None:
        result = mx.where(query_valid[:, None, :, None], result, 0)
    return result

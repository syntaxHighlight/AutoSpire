"""Scene self-attention with a PyTorch baseline and explicit Metal fused backend."""

from typing import Literal, Protocol

import torch
from torch import Tensor
from torch.nn import functional as F

AttentionBackend = Literal['auto', 'sdpa', 'tilelang']
ForwardResult = tuple[Tensor, Tensor]


class _Context(Protocol):
    saved_tensors: tuple[Tensor, ...]

    def save_for_backward(self, *tensors: Tensor) -> None: ...
    def mark_non_differentiable(self, *tensors: Tensor) -> None: ...
    def set_materialize_grads(self, value: bool) -> None: ...


@torch.library.custom_op('autospire::scene_attention_forward_v4', mutates_args=())
def _metal_forward(q: Tensor, k: Tensor, v: Tensor, valid: Tensor) -> ForwardResult:
    try:
        from encoding.scene_attention_tilelang import forward
    except ModuleNotFoundError as error:
        if error.name == 'tilelang':
            raise RuntimeError('Scene TileLang attention requires uv sync --extra gdn2') from error
        raise
    return forward(q, k, v, valid)


@_metal_forward.register_fake
def _forward_fake(q: Tensor, k: Tensor, v: Tensor, valid: Tensor) -> ForwardResult:
    return q.new_empty(q.shape, dtype=torch.float32), q.new_empty((*q.shape[:-1], 2), dtype=torch.float32)


@torch.library.custom_op('autospire::scene_attention_backward_v4', mutates_args=())
def _metal_backward(q: Tensor, k: Tensor, v: Tensor, valid: Tensor, output: Tensor,
                    statistics: Tensor, dy: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    from encoding.scene_attention_tilelang import backward
    return backward(q, k, v, valid, output, statistics, dy)


@_metal_backward.register_fake
def _backward_fake(q: Tensor, k: Tensor, v: Tensor, valid: Tensor, output: Tensor,
                   statistics: Tensor, dy: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    return q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape)


def _setup_context(ctx: _Context, inputs: tuple[Tensor, Tensor, Tensor, Tensor],
                   output: ForwardResult) -> None:
    ctx.save_for_backward(*inputs, *output)
    ctx.mark_non_differentiable(output[1])
    ctx.set_materialize_grads(False)


def _backward(ctx: _Context, dy: Tensor | None, dstatistics: Tensor | None
              ) -> tuple[Tensor | None, Tensor | None, Tensor | None, None]:
    if dy is None:
        return None, None, None, None
    return (*_metal_backward(*ctx.saved_tensors, dy), None)


_metal_forward.register_autograd(_backward, setup_context=_setup_context)


def scene_attention(q: Tensor, k: Tensor, v: Tensor, valid: Tensor | None = None, *,
                    backend: AttentionBackend = 'auto') -> Tensor:
    """Noncausal self-attention for [batch, heads, tokens, head_width].

    ``valid`` marks real tokens, with both invalid keys and invalid query outputs
    masked. The explicit TileLang backend never falls back after a kernel error.
    Auto deliberately uses SDPA until same-workload measurements choose a policy.
    """
    if backend not in ('auto', 'sdpa', 'tilelang'):
        raise ValueError(f'unsupported Scene attention backend: {backend}')
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError('Scene attention requires equal four-dimensional Q/K/V shapes')
    if q.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError('Scene attention requires FP32 or BF16 inputs')
    if k.dtype != q.dtype or v.dtype != q.dtype or k.device != q.device or v.device != q.device:
        raise ValueError('Scene attention Q/K/V must share dtype and device')
    batch, heads, tokens, width = q.shape
    if width < 1:
        raise ValueError('Scene attention head width must be positive')
    if valid is not None and (valid.shape != (batch, tokens) or valid.dtype != torch.bool
                              or valid.device != q.device):
        raise ValueError('Scene attention validity must be a bool [batch, tokens] tensor')
    if backend == 'tilelang' and q.device.type != 'mps':
        raise ValueError('TileLang Scene attention requires MPS')
    if backend == 'tilelang' and width > 64:
        raise ValueError('TileLang Scene attention supports head widths up to 64')
    if backend != 'tilelang' or tokens == 0 or batch == 0 or heads == 0:
        mask = None if valid is None else valid[:, None, None, :]
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        return output if valid is None else output.masked_fill(~valid[:, None, :, None], 0)
    shape = (batch * heads, tokens, width)
    inputs = tuple(x.contiguous().reshape(shape) for x in (q, k, v))
    validity = (torch.ones((batch, tokens), dtype=torch.bool, device=q.device)
                if valid is None else valid)
    expanded = validity[:, None, :].expand(batch, heads, tokens).reshape(batch * heads, tokens)
    result: ForwardResult = _metal_forward(*inputs, expanded.contiguous())
    output, _ = result
    return output.reshape(q.shape).to(q.dtype)

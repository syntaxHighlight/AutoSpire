"""Noncausal packed scene attention and thin readout for CUDA (Triton / varlen_attn) and CPU."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import torch
import torch.nn.functional as F

from kernels.actor import cuda_triton_enabled

type PackedAttention = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
type PackedSelfAttention = Callable[[torch.Tensor], torch.Tensor]


def can_use_varlen_attention(device: torch.device, dtype: torch.dtype, head_width: int) -> bool:
    return (
        device.type == "cuda"
        and dtype in (torch.bfloat16, torch.float16)
        and head_width % 8 == 0
        and head_width <= 256
        and cuda_triton_enabled()
    )


def _segmented_sdpa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    q_starts: Sequence[int], k_starts: Sequence[int],
) -> torch.Tensor:
    scale = q.shape[-1] ** -0.5
    outputs: list[torch.Tensor] = []
    for (qs, qe), (ks, ke) in zip(pairwise(q_starts), pairwise(k_starts), strict=True):
        if qs == qe:
            continue
        if ks == ke:
            outputs.append(torch.zeros_like(q[qs:qe]))
        else:
            qi = q[qs:qe].transpose(0, 1).unsqueeze(0)
            ki = k[ks:ke].transpose(0, 1).unsqueeze(0)
            vi = v[ks:ke].transpose(0, 1).unsqueeze(0)
            res = F.scaled_dot_product_attention(qi, ki, vi, scale=scale)
            outputs.append(res[0].transpose(0, 1))
    packed = torch.cat(outputs, dim=0) if outputs else q[:0]
    pad = q.shape[0] - q_starts[-1]
    return F.pad(packed, (0, 0, 0, 0, 0, pad)) if pad else packed


def varlen_cross_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    cu_q: torch.Tensor, cu_k: torch.Tensor, max_q: int, max_k: int,
) -> torch.Tensor:
    """Segmented cross-attention over packed [T, H, D] tensors using varlen_attn on CUDA BF16/FP16."""
    if q.shape[0] == 0 or cu_q.numel() < 2 or max_q <= 0 or max_k <= 0:
        zeros = torch.zeros_like(q)
        if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
            return zeros + (q[:0].sum() + k[:0].sum() + v[:0].sum())
        return zeros
    if can_use_varlen_attention(q.device, q.dtype, q.shape[-1]):
        from torch.nn.attention.varlen import varlen_attn

        q_in = q if q.stride(-1) == 1 else q.contiguous()
        k_in = k if k.stride(-1) == 1 else k.contiguous()
        v_in = v if v.stride(-1) == 1 else v.contiguous()
        cu_q_in = cu_q if cu_q.dtype == torch.int32 and cu_q.is_contiguous() else cu_q.to(torch.int32).contiguous()
        cu_k_in = cu_k if cu_k.dtype == torch.int32 and cu_k.is_contiguous() else cu_k.to(torch.int32).contiguous()
        out = varlen_attn(q_in, k_in, v_in, cu_q_in, cu_k_in, max_q, max_k)
        assert isinstance(out, torch.Tensor)
        return out
    return _segmented_sdpa(q, k, v, cu_q.tolist(), cu_k.tolist())


def varlen_self_attention(
    qkv: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int,
) -> torch.Tensor:
    """Segmented self-attention over packed [T, 3, H, D] QKV using varlen_attn on CUDA BF16/FP16."""
    q, k, v = qkv.unbind(1)
    return varlen_cross_attention(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen)


@dataclass(frozen=True, slots=True)
class PackedSceneAttention:
    """Attend independently within each scene of a [T, 3, H, D] projection."""

    _static_starts: tuple[int, ...]
    _device: torch.device
    _use_triton: bool = False
    _prepared: Callable[[], PackedSelfAttention] | None = None

    @staticmethod
    def uses_triton(*, head_width: int, dtype: torch.dtype, device: torch.device) -> bool:
        return (
            device.type == "cuda"
            and 1 <= head_width <= 128
            and dtype in (torch.float32, torch.bfloat16)
            and cuda_triton_enabled()
        )

    @classmethod
    def for_layout(
        cls, starts: tuple[int, ...], *, head_width: int, dtype: torch.dtype, device: torch.device,
    ) -> PackedSceneAttention:
        return cls(
            starts, device,
            _use_triton=cls.uses_triton(head_width=head_width, dtype=dtype, device=device),
        )

    def prepare(self) -> PackedSceneAttention:
        if not self._use_triton or self._prepared is not None:
            return self
        from kernels._triton_cuda import prepare_tiled_self_attention

        return PackedSceneAttention(
            self._static_starts, self._device, True,
            prepare_tiled_self_attention(self._static_starts, device=self._device),
        )

    def bind(self) -> PackedSelfAttention:
        if self._prepared is not None:
            return self._prepared()
        if self._use_triton:
            from kernels._triton_cuda import prepare_tiled_self_attention

            return prepare_tiled_self_attention(self._static_starts, device=self._device)()
        starts = self._static_starts
        return lambda qkv: _segmented_sdpa(*qkv.unbind(1), starts, starts)


def training_scene_spans(
    starts: tuple[int, ...], *, width: int, head_width: int, dtype: torch.dtype, device: torch.device,
) -> tuple[tuple[int, ...], ...]:
    """Rebase complete scenes for the L4 trunk without subdividing loss or optimizer batches."""
    # The L4 BF16 FFN epilogue covers this tile plus a short merged tail.
    tile = 28 * 1024
    if (
        starts[-1] <= tile + tile // 4 or width != 256 or head_width != 32 or dtype != torch.bfloat16
        or not PackedSceneAttention.uses_triton(head_width=head_width, dtype=dtype, device=device)
        or torch.cuda.get_device_capability(device) != (8, 9)
    ):
        return (starts,)
    spans = []
    first = 0
    while first < len(starts) - 1:
        last = len(starts) - 1
        if starts[-1] - starts[first] > tile + tile // 4:
            last = bisect_left(starts, starts[first] + tile)
        spans.append(tuple(s - starts[first] for s in starts[first:last + 1]))
        first = last
    return tuple(spans)


def packed_scene_readout_uses_padding(*, device: torch.device) -> bool:
    return not (device.type == "cuda" and cuda_triton_enabled())


def prepare_readout_attention(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...], *, device: torch.device,
) -> Callable[[], PackedAttention]:
    if not packed_scene_readout_uses_padding(device=device):
        from kernels._triton_cuda import prepare_tiled_attention

        return prepare_tiled_attention(query_starts, key_starts, device=device)
    return lambda: (lambda q, k, v: _segmented_sdpa(q, k, v, query_starts, key_starts))


def packed_scene_readout_attention(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...], *, device: torch.device,
) -> PackedAttention:
    """Attend from selected packed rows to each scene's full key/value span."""
    return prepare_readout_attention(key_starts, query_starts, device=device)()

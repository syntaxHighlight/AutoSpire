"""V4 operator primitives: Liger/Triton norms, ReLU², grouped MoE FFN, and fused residual norms."""

from __future__ import annotations

import importlib
import os
from collections.abc import Sequence
from functools import lru_cache
from itertools import pairwise
from typing import Any

import torch
import torch.nn.functional as F

from .actor import use_scene_kernels


@lru_cache(maxsize=1)
def _load_liger_rms_norm() -> type[torch.autograd.Function] | None:
    try:
        mod = importlib.import_module("liger_kernel.ops.rms_norm")
    except ImportError:
        return None
    fn = getattr(mod, "LigerRMSNormFunction", None)
    return fn if isinstance(fn, type) and issubclass(fn, torch.autograd.Function) else None


def _triton_rms_norm_weight(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    from ._triton_learner import _FusedRMSNorm

    shape = x.shape
    x_2d = x.contiguous().reshape(-1, shape[-1])
    w_c = weight.contiguous()
    if torch.is_grad_enabled() and (x_2d.requires_grad or w_c.requires_grad):
        out = _FusedRMSNorm.apply(x_2d, w_c, eps, out_dtype)
    else:
        out = _FusedRMSNorm.forward(None, x_2d, w_c, eps, out_dtype)
    return out.reshape(shape)


def liger_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float | None = 1e-5,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """RMSNorm using Liger on CUDA when output dtype matches input, else fused Triton/eager.

    On CUDA:
    - When ``liger_kernel`` is installed and ``out_dtype`` matches ``x.dtype`` (or is ``None``),
      calls ``LigerRMSNormFunction`` with ``offset=0.0``, ``casting_mode="gemma"`` (full FP32
      variance, normalization, and weight multiply matching AutoSpire's FP32 RMSNorm contract,
      including mixed BF16 activation / FP32 master weight), and ``in_place=False`` (autograd-safe).
    - When ``out_dtype`` differs from ``x.dtype`` (e.g. FP32 residual -> BF16 projection input),
      or when ``liger_kernel`` is unavailable, dispatches to ``_triton_learner._FusedRMSNorm``
      so the output cast is fused into the kernel store with zero extra DRAM pass.
    On CPU (or when CUDA Triton kernels are disabled), runs standard FP32 ``F.rms_norm``.
    """
    if x.ndim < 1:
        raise ValueError(f"liger_rms_norm expects at least 1D input, got {tuple(x.shape)}")
    width = x.shape[-1]
    if weight.ndim != 1 or weight.shape[0] != width:
        raise ValueError(f"liger_rms_norm weight shape {tuple(weight.shape)} must match width ({width},)")
    if weight.device != x.device:
        raise ValueError(f"liger_rms_norm weight device {weight.device} must match input device {x.device}")

    resolved_eps = torch.finfo(torch.float32).eps if eps is None else float(eps)
    target_dtype = x.dtype if out_dtype is None else out_dtype

    if x.numel() == 0:
        return F.rms_norm(x.float(), (width,), weight.float(), resolved_eps).to(target_dtype)

    if x.is_cuda and use_scene_kernels(x.device):
        if target_dtype == x.dtype:
            liger_fn = _load_liger_rms_norm()
            if liger_fn is not None:
                out = liger_fn.apply(x, weight, resolved_eps, 0.0, "gemma", False)
                assert isinstance(out, torch.Tensor)
                return out
        return _triton_rms_norm_weight(x, weight, resolved_eps, target_dtype)

    return F.rms_norm(x.float(), (width,), weight.float(), resolved_eps).to(target_dtype)


def relu_squared(projected: torch.Tensor) -> torch.Tensor:
    """Squared ReLU activation ``F.relu(x).square()`` computed in FP32 and cast back to ``x.dtype``.

    On CUDA BF16 outside ``torch.compile``, dispatches to the 1-pass Triton ``_relu_squared_kernel``
    (zero extra DRAM pass). Inside ``torch.compile`` or on CPU, uses native PyTorch ops so Inductor
    fuses the activation cleanly.
    """
    if projected.ndim < 1:
        raise ValueError(f"relu_squared expects at least 1D input, got {tuple(projected.shape)}")
    if projected.numel() == 0 or torch.compiler.is_compiling():
        pos = F.relu(projected.float())
        return (pos * pos).to(projected.dtype)
    if projected.is_cuda and projected.dtype == torch.bfloat16 and use_scene_kernels(projected.device):
        from ._triton_cuda import relu_squared as triton_relu_squared

        return triton_relu_squared(projected)
    pos = F.relu(projected.float())
    return (pos * pos).to(projected.dtype)


class _SavePreReLU2Linear(torch.autograd.Function):
    """Fused ReLU² + down-projection saving only `pre` (eliminates saving both `pre` and `act`)."""

    @staticmethod
    def forward(ctx: Any, pre: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
        act = relu_squared(pre)
        ctx.save_for_backward(pre, wo)
        return F.linear(act, wo)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        (dy,) = grad_outputs
        pre, wo = ctx.saved_tensors
        dy_c = dy.contiguous()
        d_pre: torch.Tensor | None = None
        d_wo: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            d_act = torch.mm(dy_c, wo)
            if pre.is_cuda and pre.dtype == torch.bfloat16 and use_scene_kernels(pre.device):
                from ._triton_cuda import _launch_relu_squared

                d_pre = torch.empty_like(pre)
                _launch_relu_squared(pre.contiguous(), d_act.contiguous(), d_pre)
            else:
                pos = F.relu(pre.float())
                d_pre = (2.0 * pos * d_act.float()).to(pre.dtype)
        if ctx.needs_input_grad[1]:
            act = relu_squared(pre)
            d_wo = torch.mm(dy_c.mT, act)
        return d_pre, d_wo


def shared_relu_squared_ffn(x: torch.Tensor, wi: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
    """Bias-free 2-matrix ReLU² shared FFN."""
    pre = F.linear(x, wi)
    if (
        os.environ.get("AUTOSPIRE_FFN_SAVE_PRE", "0") != "0"
        and pre.is_cuda
        and pre.ndim == 2
        and torch.is_grad_enabled()
        and (pre.requires_grad or wo.requires_grad)
    ):
        out = _SavePreReLU2Linear.apply(pre, wo)
        assert isinstance(out, torch.Tensor)
        return out
    return F.linear(relu_squared(pre), wo)


def _use_host_slices(device: torch.device) -> bool:
    override = os.environ.get("AUTOSPIRE_GROUPED_MM_HOST_SLICES")
    if override is not None:
        return override != "0"
    # PyTorch 2.15 native BF16 F.grouped_mm fast paths only accept SM90/SM100
    # (cuBLASLt grouped also requires CUDA >= 13.3 + major 9..11). On SM89, SM120 (G4),
    # etc., F.grouped_mm falls back to offs.value().cpu() D2H sync on every F/dX/dW call.
    major, _ = torch.cuda.get_device_capability(device)
    return major not in (9, 10)


def grouped_mm_offsets(starts: Sequence[int], device: torch.device) -> torch.Tensor | None:
    """Upload routing boundaries only for devices that consume them on the GPU."""
    if device.type != "cuda" or _use_host_slices(device):
        return None
    return torch.tensor(starts[1:], dtype=torch.int32, device=device)


class _SlicedMM(torch.autograd.Function):
    """Use host-known expert slices on SM89 without reading offsets back from CUDA."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weights: torch.Tensor, sizes: tuple[int, ...]) -> torch.Tensor:
        ctx.save_for_backward(x, weights)
        ctx.sizes = sizes
        out = x.new_empty((len(x), weights.size(2)))
        for rows, weight, target in zip(x.split(sizes), weights.unbind(), out.split(sizes), strict=True):
            if len(rows):
                torch.mm(rows, weight, out=target)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        (grad,) = grad_outputs
        x, weights = ctx.saved_tensors
        sizes = ctx.sizes
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(weights) if ctx.needs_input_grad[1] else None
        grads = grad.contiguous().split(sizes)
        if dx is not None:
            for dy, weight, target in zip(grads, weights.unbind(), dx.split(sizes), strict=True):
                if len(dy):
                    torch.mm(dy, weight.mT, out=target)
        if dw is not None:
            for rows, dy, target in zip(x.split(sizes), grads, dw.unbind(), strict=True):
                if len(rows):
                    torch.mm(rows.mT, dy, out=target)
                else:
                    target.zero_()
        return dx, dw, None


class _ContiguousGrad(torch.autograd.Function):
    """Force upstream grad_out contiguous before entering ``F.grouped_mm`` backward.

    PyTorch ``torch._grouped_mm`` backward validates 16-byte stride alignment and rejects
    non-contiguous or broadcast gradients (e.g. stride ``(0, 0)`` from ``out.sum().backward()``)
    with ``Invalid strides/sizes``.
    """

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> torch.Tensor:
        (grad_out,) = grad_outputs
        return grad_out.contiguous()


class _ZeroMoE(torch.autograd.Function):
    """Return exact zero output and zero gradients when all experts receive 0 active rows."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w_in_t: torch.Tensor,
        w_out_t: torch.Tensor,
    ) -> torch.Tensor:
        ctx.shapes = (x.shape, w_in_t.shape, w_out_t.shape)
        ctx.dtypes = (x.dtype, w_in_t.dtype, w_out_t.dtype)
        ctx.device = x.device
        return torch.zeros_like(x)

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Any,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        x_shape, wi_shape, wo_shape = ctx.shapes
        x_dtype, wi_dtype, wo_dtype = ctx.dtypes
        device = ctx.device
        gx = torch.zeros(x_shape, dtype=x_dtype, device=device) if ctx.needs_input_grad[0] else None
        gwi = torch.zeros(wi_shape, dtype=wi_dtype, device=device) if ctx.needs_input_grad[1] else None
        gwo = torch.zeros(wo_shape, dtype=wo_dtype, device=device) if ctx.needs_input_grad[2] else None
        return gx, gwi, gwo


def _zero_moe_output(
    x: torch.Tensor,
    w_in_t: torch.Tensor,
    w_out_t: torch.Tensor,
) -> torch.Tensor:
    if torch.is_grad_enabled() and (x.requires_grad or w_in_t.requires_grad or w_out_t.requires_grad):
        out = _ZeroMoE.apply(x, w_in_t, w_out_t)
        assert isinstance(out, torch.Tensor)
        return out
    return torch.zeros_like(x)


def _safe_grouped_mm(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    out = F.grouped_mm(a, b, offs=offs)
    if torch.is_grad_enabled() and out.requires_grad:
        guarded = _ContiguousGrad.apply(out)
        assert isinstance(guarded, torch.Tensor)
        return guarded
    return out


def _validate_grouped_mm_3d_layout(name: str, w: torch.Tensor, alignment: int) -> None:
    s0, s1, s2 = w.stride()
    rows, cols = w.shape[1], w.shape[2]
    row_major = s2 == 1 and s1 >= max(1, cols) and s1 % alignment == 0
    col_major = s1 == 1 and s2 >= max(1, rows) and s2 % alignment == 0
    if not (row_major or col_major) or (w.shape[0] > 1 and s0 < rows * cols):
        raise ValueError(
            f"grouped_moe_ffn requires {name} to have 16-byte aligned row-major or col-major "
            f"3D strides for F.grouped_mm, got shape={tuple(w.shape)}, stride={w.stride()}",
        )


def _validate_moe_inputs(
    x: torch.Tensor,
    w_in_t: torch.Tensor,
    w_out_t: torch.Tensor,
    starts: Sequence[int],
) -> tuple[int, int, int, int, int]:
    if x.ndim != 2:
        raise ValueError(f"grouped_moe_ffn expects 2D x [M, W], got {tuple(x.shape)}")
    if w_in_t.ndim != 3 or w_out_t.ndim != 3:
        raise ValueError(
            f"grouped_moe_ffn expects 3D weights w_in_t [E, W, H] and w_out_t [E, H, W], "
            f"got {tuple(w_in_t.shape)} and {tuple(w_out_t.shape)}",
        )
    m_dim, width = x.shape
    num_experts, w_in_k, hidden_in = w_in_t.shape
    e_out, hidden, w_out_n = w_out_t.shape
    if num_experts <= 0 or width <= 0 or hidden_in <= 0:
        raise ValueError(
            f"grouped_moe_ffn invalid dimensions: x={tuple(x.shape)}, w_in_t={tuple(w_in_t.shape)}",
        )
    if e_out != num_experts or w_in_k != width or hidden != hidden_in or w_out_n != width:
        raise ValueError(
            f"grouped_moe_ffn shape mismatch: x={tuple(x.shape)}, "
            f"w_in_t={tuple(w_in_t.shape)}, w_out_t={tuple(w_out_t.shape)}",
        )
    if w_in_t.device != x.device or w_out_t.device != x.device:
        raise ValueError(
            f"grouped_moe_ffn device mismatch: x={x.device}, w_in_t={w_in_t.device}, w_out_t={w_out_t.device}",
        )
    if w_in_t.dtype != x.dtype or w_out_t.dtype != x.dtype:
        raise ValueError(
            f"grouped_moe_ffn dtype mismatch: x={x.dtype}, w_in_t={w_in_t.dtype}, w_out_t={w_out_t.dtype}",
        )
    if len(starts) != num_experts + 1:
        raise ValueError(
            f"grouped_moe_ffn expects starts of length E + 1 ({num_experts + 1}), got {len(starts)}",
        )
    if starts[0] != 0:
        raise ValueError(f"grouped_moe_ffn requires starts[0] == 0, got {starts[0]}")
    prev = 0
    for idx in range(1, num_experts + 1):
        cur = starts[idx]
        if cur < prev:
            raise ValueError(f"grouped_moe_ffn requires monotonically non-decreasing starts, got {tuple(starts)}")
        prev = cur
    active = starts[-1]
    if active > m_dim:
        raise ValueError(f"grouped_moe_ffn starts[-1] ({active}) exceeds input rows ({m_dim})")
    return m_dim, width, num_experts, hidden, active


def grouped_moe_ffn(
    x: torch.Tensor,
    w_in_t: torch.Tensor,
    w_out_t: torch.Tensor,
    starts: Sequence[int],
    *,
    offs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unified static-routing MoE ReLU² FFN over contiguous expert slices.

    On SM89, route CUDA BF16 by host-known slices. Other CUDA devices use
    native grouped_mm with contiguous upstream gradients. CPU uses per-expert
    torch.mm. The Actor's static graph uses its separate Triton implementation.

    Args:
        x: Packed activations ``[M, W]`` sorted by expert; rows ``[starts[-1]:M]`` are treated
            as inactive padding and produce exact zeros (and zero input gradients).
        w_in_t: Stacked input projection weights ``[E, W, H]`` (row-major or transposed col-major).
        w_out_t: Stacked output projection weights ``[E, H, W]`` (row-major or transposed col-major).
        starts: Monotonically non-decreasing length ``E + 1`` boundary tuple with ``starts[0] == 0``
            and ``starts[-1] <= M``. Empty expert slices ``starts[e] == starts[e + 1]`` are supported.
        offs: Optional pre-uploaded 1D ``int32`` device tensor of length ``E`` equal to
            ``starts[1:]`` to avoid per-layer H2D copies across transformer layers.
    """
    m_dim, width, num_experts, hidden, active = _validate_moe_inputs(x, w_in_t, w_out_t, starts)
    if offs is not None and (
        offs.ndim != 1
        or offs.shape[0] != num_experts
        or offs.dtype != torch.int32
        or offs.device != x.device
        or offs.stride() != (1,)
    ):
        raise ValueError(
            f"grouped_moe_ffn expects contiguous 1D int32 offs of length {num_experts} on "
            f"{x.device}, got shape={tuple(offs.shape)}, dtype={offs.dtype}, "
            f"device={offs.device}, stride={offs.stride()}",
        )

    if x.is_cuda:
        if x.dtype != torch.bfloat16:
            raise ValueError(
                f"grouped_moe_ffn on CUDA requires bfloat16, got {x.dtype}",
            )
        alignment = 16 // x.element_size()
        if width % alignment != 0 or hidden % alignment != 0:
            raise ValueError(
                f"grouped_moe_ffn F.grouped_mm requires width ({width}) and hidden ({hidden}) "
                f"to be multiples of {alignment} (16-byte alignment for {x.dtype})",
            )
        _validate_grouped_mm_3d_layout("w_in_t", w_in_t, alignment)
        _validate_grouped_mm_3d_layout("w_out_t", w_out_t, alignment)
        if active == 0:
            return _zero_moe_output(x, w_in_t, w_out_t)

        # Native grouped_mm on SM89 synchronizes to copy the boundaries to the CPU
        # on every forward and backward. The same boundaries are already in starts.
        x_active = x[:active].contiguous()
        if _use_host_slices(x.device):
            sizes = tuple(b - a for a, b in pairwise(starts))
            pre = _SlicedMM.apply(x_active, w_in_t, sizes)
            y_active = _SlicedMM.apply(relu_squared(pre), w_out_t, sizes)
        else:
            offs_dev = offs if offs is not None else torch.tensor(starts[1:], dtype=torch.int32, device=x.device)
            pre = _safe_grouped_mm(x_active, w_in_t, offs_dev)
            y_active = _safe_grouped_mm(relu_squared(pre), w_out_t, offs_dev)
        return y_active if active == m_dim else F.pad(y_active, (0, 0, 0, m_dim - active))

    if active == 0:
        return _zero_moe_output(x, w_in_t, w_out_t)

    chunks: list[torch.Tensor] = []
    for idx in range(num_experts):
        start = starts[idx]
        stop = starts[idx + 1]
        if start == stop:
            continue
        pre = torch.mm(x[start:stop], w_in_t[idx])
        act = relu_squared(pre)
        chunks.append(torch.mm(act, w_out_t[idx]))
    y_active = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
    return y_active if active == m_dim else F.pad(y_active, (0, 0, 0, m_dim - active))


def _apply_norm_layer(
    x: torch.Tensor,
    layer: torch.nn.RMSNorm,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if layer.weight is not None:
        return liger_rms_norm(x, layer.weight, layer.eps, out_dtype=out_dtype)
    return F.rms_norm(x.float(), layer.normalized_shape, None, layer.eps).to(out_dtype)


def fused_residual_norm(
    x: torch.Tensor,
    branch: torch.Tensor,
    layer: torch.nn.RMSNorm,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Passthrough fused residual add + RMSNorm (Triton on CUDA, eager reference on CPU)."""
    if x.shape != branch.shape:
        raise ValueError(
            f"fused_residual_norm requires matching shapes, got {tuple(x.shape)} and {tuple(branch.shape)}",
        )
    if x.is_cuda and layer.weight is not None and use_scene_kernels(x.device):
        from ._triton_learner import residual_norm

        return residual_norm(x, branch, layer)
    residual = (x.float() + branch.float()).to(x.dtype)
    return residual, _apply_norm_layer(residual, layer, out_dtype=branch.dtype)


def fused_residual_norm_add2(
    x: torch.Tensor,
    branch1: torch.Tensor,
    branch2: torch.Tensor,
    layer: torch.nn.RMSNorm,
    *,
    branch2_inv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Passthrough fused 2-branch residual add (+ optional branch2 scatter map) + RMSNorm."""
    if x.is_cuda and layer.weight is not None and use_scene_kernels(x.device):
        from ._triton_learner import residual_norm_add2

        return residual_norm_add2(x, branch1, branch2, layer, branch2_inv=branch2_inv)

    if branch1.dtype != branch2.dtype:
        raise ValueError(
            f"fused_residual_norm_add2 requires matching branch dtypes, got {branch1.dtype} and {branch2.dtype}",
        )
    if branch2_inv is None:
        if x.ndim != 2 or branch1.shape != x.shape or branch2.shape != x.shape:
            raise ValueError(
                f"fused_residual_norm_add2 expects matching 2D shapes, got {tuple(x.shape)}, "
                f"{tuple(branch1.shape)}, {tuple(branch2.shape)}",
            )
        mapped_b2 = branch2
    else:
        if (
            x.ndim != 2
            or branch1.shape != x.shape
            or branch2.ndim != 2
            or branch2.shape[1] != x.shape[1]
            or branch2.shape[0] > x.shape[0]
        ):
            raise ValueError(
                f"fused_residual_norm_add2 with branch2_inv expects 2D shapes with matching width and "
                f"branch2.shape[0] <= x.shape[0], got {tuple(x.shape)}, "
                f"{tuple(branch1.shape)}, {tuple(branch2.shape)}",
            )
        if branch2_inv.ndim != 1 or branch2_inv.shape[0] != x.shape[0]:
            raise ValueError(
                f"fused_residual_norm_add2 expects 1D branch2_inv of length {x.shape[0]}, "
                f"got {tuple(branch2_inv.shape)}",
            )
        if branch2_inv.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"fused_residual_norm_add2 requires int32 or int64 branch2_inv, got {branch2_inv.dtype}",
            )
        if branch2_inv.device != x.device:
            raise ValueError(
                f"fused_residual_norm_add2 requires branch2_inv on {x.device}, got {branch2_inv.device}",
            )
        if branch2.shape[0] == 0:
            mapped_b2 = branch1.new_zeros(branch1.shape) + branch2.sum() * 0
        else:
            valid = branch2_inv >= 0
            safe_idx = branch2_inv.clamp_min(0).to(torch.int64)
            mapped_b2 = torch.where(valid[:, None], branch2.index_select(0, safe_idx), 0.0)

    branch = (branch1.float() + mapped_b2.float()).to(branch1.dtype)
    residual = (x.float() + branch.float()).to(x.dtype)
    return residual, _apply_norm_layer(residual, layer, out_dtype=branch1.dtype)

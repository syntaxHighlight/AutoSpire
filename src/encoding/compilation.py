"""Compile bound tensor functions without registering replacement modules."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor
from torch._functorch import config as aot_config
from torch.nn import functional as F

from encoding.inference_cache import cached_inference_function


def inference_input(value: Tensor, axes: tuple[int, ...], *, fill: float = 0.0) -> Tensor:
    """Normalize a compiled inference boundary without fixing its capacities.

    Dynamo specializes zero/one dimensions and may equate unrelated dimensions
    on first capture. Only declared variable axes receive minimal masked slots;
    callers retain the real sizes and remove those slots from returned values.
    """
    padding = [0] * (2 * value.ndim)
    for axis in axes:
        padding[2 * (value.ndim - axis) - 1] = max(0, 2 - value.shape[axis])
    if any(padding):
        value = F.pad(value, padding, value=fill)
    value = value.contiguous()
    # contiguous() preserves an already contiguous offset view (common at B=1).
    if value.storage_offset():
        value = value.clone()
    torch._dynamo.mark_dynamic(value, list(axes))
    return value


def compile_inference_function[**P, R](function: Callable[P, R], *,
                                      device: torch.device) -> Callable[P, R]:
    """Capture the eval/no-grad graph separately from training's AOT backward."""
    def compile_stage(target: Callable[P, R]) -> Callable[P, R]:
        compiled: Callable[P, R] = torch.compile(
            target, backend='inductor', fullgraph=True, dynamic=True,
            options={'comprehensive_padding': False} if device.type == 'mps' else None,
        )
        return compiled

    return cached_inference_function(function, compile_stage(function), device=device,
                                     compiler=compile_stage)


def compile_training_function[**P](function: Callable[P, Tensor], *,
                                  device: torch.device,
                                  retain_graph: bool = False) -> Callable[P, Tensor]:
    """Keep shared compiler settings independent of the encoding/policy modules."""
    compiled: Callable[P, Tensor] = torch.compile(
        function, backend='inductor', fullgraph=True, dynamic=True,
        # MPS GEMM outputs can have contiguous strides where generated backward
        # expects padded strides. Keep the existing query-head workaround.
        options={'comprehensive_padding': False} if device.type == 'mps' else None,
    )
    def reusable(*args: P.args, **kwargs: P.kwargs) -> Tensor:
        # Training autocasts the forward only. AOT otherwise assumes backward
        # also runs under AMP, including regions deliberately computed in FP32.
        # Scope the contract to lazy capture, leaving global compiler defaults.
        with aot_config.patch(backward_pass_autocast='off'):
            if retain_graph:
                # Streamed joint losses traverse Scene/Action twice. AOT's
                # donation workaround must share the lazy-capture scope too.
                with aot_config.patch(donated_buffer=False):
                    return compiled(*args, **kwargs)
            return compiled(*args, **kwargs)

    return reusable

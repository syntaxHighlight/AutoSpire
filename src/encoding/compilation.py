"""Compile bound tensor functions without registering replacement modules."""

from collections.abc import Callable

import torch
from torch import Tensor
from torch._functorch import config as aot_config


def compile_inference_function[**P, R](function: Callable[P, R], *,
                                      device: torch.device) -> Callable[P, R]:
    """Capture the eval/no-grad graph separately from training's AOT backward."""
    compiled: Callable[P, R] = torch.compile(
        function, backend='inductor', fullgraph=True, dynamic=True,
        options={'comprehensive_padding': False} if device.type == 'mps' else None,
    )
    return compiled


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

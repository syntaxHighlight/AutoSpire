"""Dispatch CUDA scene and inference kernels without importing Triton on CPU."""

import os

import torch


def root_cdf(logp: torch.Tensor, draws: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate small action masses and decode signed distances from 0 or 1."""
    cdf = torch.cumsum(logp.exp(), dim=-1, dtype=torch.float64)
    u = draws.double()
    # Keep the greedy sentinel negative. Scale by the actual sum so FP32
    # rounding in exp cannot move a near-one draw across several intervals.
    u = torch.where((u < 0) & (u >= -0.5), u + 1, u)
    return cdf, u * cdf[:, -1]


def cuda_triton_enabled() -> bool:
    return os.environ.get("AUTOSPIRE_CUDA_TRITON_KERNELS", "1") != "0"


def use_scene_kernels(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and not torch.is_autocast_enabled("cuda")
        and cuda_triton_enabled()
    )


def use_actor_kernels(device: torch.device) -> bool:
    return use_scene_kernels(device) and not torch.is_grad_enabled()

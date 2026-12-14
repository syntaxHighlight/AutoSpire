"""Dispatch CUDA scene and inference kernels without importing Triton on CPU or Metal."""

import os

import torch


def use_scene_kernels(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and not torch.is_autocast_enabled("cuda")
        and os.environ.get("AUTOSPIRE_CUDA_TRITON_KERNELS", "1") != "0"
    )


def use_actor_kernels(device: torch.device) -> bool:
    return use_scene_kernels(device) and not torch.is_grad_enabled()

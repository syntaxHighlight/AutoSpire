"""Centralized CUDA/Triton kernel dispatch gates and environment overrides."""

from __future__ import annotations

import os

import torch


def _env_flag(name: str, *, default: bool = True) -> bool:
    return os.environ.get(name, "1" if default else "0") != "0"


def cuda_triton_enabled() -> bool:
    return _env_flag("AUTOSPIRE_CUDA_TRITON_KERNELS", default=True)


def use_scene_kernels(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and not torch.is_autocast_enabled("cuda")
        and cuda_triton_enabled()
    )


def use_actor_kernels(device: torch.device) -> bool:
    return use_scene_kernels(device) and not torch.is_grad_enabled()


def grouped_mm_host_slices_override() -> bool | None:
    override = os.environ.get("AUTOSPIRE_GROUPED_MM_HOST_SLICES")
    return None if override is None else override != "0"


def cuda_grouped_mm_enabled() -> bool:
    return _env_flag("AUTOSPIRE_CUDA_GROUPED_MM", default=True)


def token_bag_prefix_break_enabled() -> bool:
    return _env_flag("AUTOSPIRE_TOKEN_BAG_PREFIX_BREAK", default=True)


def token_bag_bwd_stripes_override() -> int | None:
    raw = os.environ.get("AUTOSPIRE_TOKEN_BAG_BWD_STRIPES")
    return None if raw is None else max(1, int(raw))


def fused_owner_tag_tail_flag() -> bool:
    return _env_flag("AUTOSPIRE_FUSED_OWNER_TAG_TAIL", default=True)


def fused_owner_tag_tail_enabled(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and use_scene_kernels(device)
        and fused_owner_tag_tail_flag()
    )


def fused_action_refs_enabled(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and use_scene_kernels(device)
        and _env_flag("AUTOSPIRE_FUSED_ACTION_REFS", default=True)
    )

"""PyTorch device selection, active-backend detection, and non-blocking host-to-device helpers."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray

_INT_NP_DTYPE = {
    torch.int32: np.int32,
    torch.int64: np.int64,
}


def default_device() -> torch.device:
    """Select the active compute device, honoring AUTOSPIRE_DEVICE when set."""
    override = os.environ.get("AUTOSPIRE_DEVICE")
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def mps_active(device: torch.device | None = None) -> bool:
    """Return True when the target (or default) device executes on Apple Metal (MPS)."""
    target = default_device() if device is None else device
    return target.type == "mps" and torch.backends.mps.is_available()


def cuda_active(device: torch.device | None = None) -> bool:
    """Return True when the target (or default) device executes on NVIDIA CUDA."""
    target = default_device() if device is None else device
    return target.type == "cuda" and torch.cuda.is_available()


def to_device(
    data: NDArray[np.generic] | Sequence[int] | Sequence[float],
    device: torch.device,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Transfer a NumPy array or Python sequence to `device` without blocking MPS command buffers."""
    if isinstance(data, np.ndarray):
        arr = data
        if dtype is not None:
            target_np = _INT_NP_DTYPE.get(dtype)
            if target_np is None and dtype == torch.float32:
                target_np = np.float32
            if target_np is not None and arr.dtype != target_np:
                arr = arr.astype(target_np, copy=False)
        if not arr.flags.writeable:
            arr = np.array(arr, copy=True, order="C")
        elif not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        tensor = torch.from_numpy(arr)
        if dtype is not None and tensor.dtype != dtype:
            tensor = tensor.to(dtype=dtype)
        return tensor if device.type == "cpu" else tensor.to(device=device, non_blocking=True)
    tensor = torch.tensor(data, dtype=dtype)
    return tensor if device.type == "cpu" else tensor.to(device=device, non_blocking=True)


def pack_indices_to_device(
    arrays: Sequence[NDArray[np.integer] | Sequence[int]],
    device: torch.device,
    *,
    dtype: torch.dtype = torch.long,
) -> tuple[torch.Tensor, ...]:
    """Transfer multiple small 1-D index arrays in a single non-blocking host-to-device copy."""
    if not arrays:
        return ()
    np_dtype = _INT_NP_DTYPE[dtype]
    parts = [np.asarray(item, dtype=np_dtype).reshape(-1) for item in arrays]
    if len(parts) == 1:
        return (to_device(parts[0], device, dtype=dtype),)
    packed = to_device(np.concatenate(parts), device, dtype=dtype)
    out: list[torch.Tensor] = []
    cursor = 0
    for part in parts:
        stop = cursor + part.size
        out.append(packed[cursor:stop])
        cursor = stop
    return tuple(out)


def pack_floats_to_device(
    arrays: Sequence[NDArray[np.floating]],
    device: torch.device,
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, ...]:
    """Transfer multiple small 1-D float arrays in a single non-blocking host-to-device copy."""
    if not arrays:
        return ()
    parts = [np.asarray(item, dtype=np.float32).reshape(-1) for item in arrays]
    if len(parts) == 1:
        return (to_device(parts[0], device, dtype=dtype),)
    packed = to_device(np.concatenate(parts), device, dtype=dtype)
    out: list[torch.Tensor] = []
    cursor = 0
    for part in parts:
        stop = cursor + part.size
        out.append(packed[cursor:stop])
        cursor = stop
    return tuple(out)

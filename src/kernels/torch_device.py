"""PyTorch device selection, active-backend detection, and non-blocking host-to-device helpers."""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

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


class DeviceExecutor(ThreadPoolExecutor):
    """A single device owner. Join its stream back to the caller on shutdown."""

    def __init__(self, name: str, device: torch.device) -> None:
        self.stream: torch.cuda.Stream | None = None
        if device.type == "cuda":
            self.stream = torch.cuda.Stream(device=device)
            self.stream.wait_stream(torch.cuda.current_stream(device))
        super().__init__(max_workers=1, thread_name_prefix=name, initializer=self._bind, initargs=(self.stream,))

    @staticmethod
    def _bind(stream: torch.cuda.Stream | None) -> None:
        if stream is not None:
            torch.cuda.set_device(stream.device)
            torch.cuda.set_stream(stream)

    def ready(self) -> torch.cuda.Event | None:
        return self.stream.record_event() if self.stream is not None else None

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        super().shutdown(wait=wait, cancel_futures=cancel_futures)
        if wait and self.stream is not None:
            torch.cuda.current_stream(self.stream.device).wait_stream(self.stream)


class _PinnedPool(threading.local):
    def __init__(self) -> None:
        self.slots: dict[tuple[torch.device, int], list[tuple[torch.Tensor, torch.cuda.Event]]] = {}

    def acquire(self, target: torch.Tensor) -> tuple[torch.Tensor, torch.cuda.Event]:
        dtype = torch.float32 if target.dtype == torch.bfloat16 else target.dtype
        size = target.numel() * dtype.itemsize
        capacity = 1 << max(12, (size - 1).bit_length())
        ring = self.slots.setdefault((target.device, capacity), [])
        # A fused batch can enqueue eight mid-sized copies before the first completes.
        limit = 16 if capacity <= 64 << 10 else 8 if capacity <= 4 << 20 else 2
        ready = bool(ring) and ring[0][1].query()
        if ready or len(ring) >= limit:
            storage, event = ring.pop(0)
            if not ready:
                event.synchronize()
        else:
            storage = torch.empty(capacity, dtype=torch.uint8, pin_memory=True)
            event = torch.cuda.Event()
        ring.append((storage, event))
        return storage[:size].view(dtype).view(target.shape), event


_pinned = _PinnedPool()


def copy_from_host_(target: torch.Tensor, array: NDArray[np.generic]) -> None:
    """Stage directly into the pinned slot, including read-only and strided arrays."""
    if not target.numel():
        return
    host, done = _pinned.acquire(target)
    np.copyto(host.numpy(), array, casting="unsafe")
    target.copy_(host, non_blocking=True)
    done.record(torch.cuda.current_stream(target.device))


class DeviceColumns:
    """Views of one upload, indexed by the original columns in a prepared batch."""

    def __init__(self, columns: tuple[object, ...], views: tuple[torch.Tensor, ...]) -> None:
        self._columns = columns  # Keep identity keys live for the lifetime of the views.
        self._views = dict(zip(map(id, columns), views, strict=True))

    def __getitem__(self, column: object) -> torch.Tensor:
        return self._views[id(column)]


class ColumnTransfer:
    """Plan one aligned INT64/FP32 copy without an intermediate pageable buffer."""

    def __init__(
        self, integers: Sequence[NDArray[np.integer] | Sequence[int] | None],
        floats: Sequence[NDArray[np.float32] | None],
    ) -> None:
        indices = tuple(a for a in integers if a is not None)
        values = tuple(a for a in floats if a is not None)
        self.columns = indices + values
        self.indices = [np.asarray(a).reshape(-1) for a in indices]
        self.values = [a.reshape(-1) for a in values]
        self.lengths = [a.size for a in self.indices]
        self.sizes = [a.size for a in self.values]
        self.offset = 8 * sum(self.lengths)
        self.size = self.offset + 4 * sum(self.sizes)

    def bind(self, device: torch.device) -> DeviceColumns:
        target = torch.empty(self.size, dtype=torch.uint8, device=device)
        host, done = _pinned.acquire(target)
        buffer = host.numpy()
        np.concatenate(self.indices, out=buffer[:self.offset].view(np.int64), casting="unsafe")
        np.concatenate(self.values, out=buffer[self.offset:].view(np.float32))
        target.copy_(host, non_blocking=True)
        done.record(torch.cuda.current_stream(device))
        indices = target[:self.offset].view(torch.long).split(self.lengths)
        values = target[self.offset:].view(torch.float32).split(self.sizes)
        return DeviceColumns(self.columns, indices + values)


def _pack_cuda(parts: list[NDArray[np.generic]], device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    lengths = [part.size for part in parts]
    result = torch.empty(sum(lengths), device=device, dtype=dtype)
    if result.numel():
        host, done = _pinned.acquire(result)
        np.concatenate(parts, out=host.numpy(), casting="unsafe")
        result.copy_(host, non_blocking=True)
        done.record(torch.cuda.current_stream(device))
    return result.split(lengths)


def to_device(
    data: NDArray[np.generic] | Sequence[int] | Sequence[float],
    device: torch.device,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Transfer a NumPy array or Python sequence to `device` without blocking MPS command buffers."""
    if device.type == "cuda":
        if isinstance(data, np.ndarray):
            array = data
            if dtype is None:
                dtype = torch.from_numpy(np.empty(0, dtype=array.dtype)).dtype
        else:
            array = np.asarray(data)
            if dtype is None:
                dtype = {"b": torch.bool, "f": torch.get_default_dtype()}.get(array.dtype.kind, torch.long)
        result = torch.empty(array.shape, dtype=dtype, device=device)
        copy_from_host_(result, array)
        return result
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
    if device.type == "cuda":
        return _pack_cuda([np.asarray(item).reshape(-1) for item in arrays], device, dtype)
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
    if device.type == "cuda":
        return _pack_cuda([np.asarray(item).reshape(-1) for item in arrays], device, dtype)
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

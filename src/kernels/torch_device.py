"""PyTorch device selection, active-backend detection, and non-blocking host-to-device helpers."""

from __future__ import annotations

import os
import threading
from collections.abc import Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

# Global stream capture rejects cuMemHostAlloc even from another thread.
# Serialize just the allocator call with capture, never the Rust fill or replay.
cuda_capture_lock = threading.RLock()


def _allocate_pinned(capacity: int) -> torch.Tensor:
    with cuda_capture_lock:
        return torch.empty(capacity, dtype=torch.uint8, device="cpu", pin_memory=True)


def _pending_limit(capacity: int) -> int:
    # A fused batch can enqueue eight mid-sized copies before the first completes.
    return 16 if capacity <= 64 << 10 else 8 if capacity <= 4 << 20 else 2


@dataclass(slots=True)
class _Slot:
    storage: torch.Tensor
    event: torch.cuda.Event | None = None


class PinnedSlabPool:
    """Shared by packing workers and device owners. Only unleased slots are queued."""

    def __init__(self) -> None:
        # GC can return another lease on this thread during a pool operation.
        self._lock = threading.RLock()
        self._free: dict[tuple[torch.device, int], list[_Slot]] = {}
        self._acquisitions = self._allocations = self._bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(acquisitions=self._acquisitions, allocations=self._allocations, allocated_bytes=self._bytes)

    def acquire(self, size: int, device: torch.device) -> _PinnedSlab:
        capacity = 1 << max(12, (size - 1).bit_length())
        key = (device, capacity)
        with self._lock:
            self._acquisitions += 1
            free = self._free.setdefault(key, [])
            for i, slot in enumerate(free):
                if slot.event is None or slot.event.query():
                    available = free.pop(i)
                    break
            else:
                available = free.pop(0) if len(free) >= _pending_limit(capacity) else None
                if available is not None:
                    assert available.event is not None
                    available.event.synchronize()
        if available is not None:
            return _PinnedSlab(self, key, available, size)
        # Capture can take a long time. Keep other buckets and returns independent.
        storage = _allocate_pinned(capacity)
        with self._lock:
            self._allocations += 1
            self._bytes += capacity
        return _PinnedSlab(self, key, _Slot(storage), size)

    def _release(self, key: tuple[torch.device, int], slot: _Slot) -> None:
        with self._lock:
            self._free[key].append(slot)


class _PinnedSlab:
    """Lease held by the replayable transfer and any surviving host CSR views."""

    def __init__(self, pool: PinnedSlabPool, key: tuple[torch.device, int], slot: _Slot, size: int) -> None:
        self._pool, self._key, self._slot = pool, key, slot
        self._lock = threading.Lock()
        self._bound = False
        self._reusable = True
        self.tensor = slot.storage[:size]

    def __del__(self) -> None:
        if self._reusable:
            self._pool._release(self._key, self._slot)

    @property
    def __array_interface__(self) -> dict[str, object]:
        # np.asarray(self) keeps this lease as its base. Tensor.numpy() alone
        # would retain the storage but allow a new writer to overwrite it.
        return self.tensor.numpy().__array_interface__

    def data_ptr(self) -> int:
        return self.tensor.data_ptr()

    def copy_to(self, target: torch.Tensor) -> None:
        if target.device != self._key[0]:
            raise ValueError("Pinned slab bound to a different device")
        stream = torch.cuda.current_stream(target.device)
        with self._lock:
            if self._slot.event is None:
                self._slot.event = torch.cuda.Event()
            elif self._bound:
                # Replays may run on another stream. The final event must cover every read.
                stream.wait_event(self._slot.event)
            self._reusable = False
            target.copy_(self.tensor[:target.numel()], non_blocking=True)
            self._slot.event.record(stream)
            self._bound = self._reusable = True


pinned_slabs = PinnedSlabPool()


@contextmanager
def cuda_graph_capture() -> Generator[None]:
    # Global graph capture also forbids querying a recorded event from a
    # packing thread. Take the pool lock here so hits need only the pool lock.
    # A miss always releases that lock before entering the allocator.
    with cuda_capture_lock, pinned_slabs._lock:
        yield


def host_slab(size: int, device: torch.device) -> torch.Tensor | _PinnedSlab:
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        return pinned_slabs.acquire(size, device)
    return torch.empty(size, dtype=torch.uint8, device="cpu")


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

    def __init__(self, name: str, device: torch.device, *, priority: int = 0) -> None:
        self.stream: torch.cuda.Stream | None = None
        if device.type == "cuda":
            self.stream = torch.cuda.Stream(device=device, priority=priority)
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
        ready = bool(ring) and ring[0][1].query()
        if ready or len(ring) >= _pending_limit(capacity):
            storage, event = ring.pop(0)
            if not ready:
                event.synchronize()
        else:
            storage = _allocate_pinned(capacity)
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
    """Prepare aligned INT64/FP32 columns or adopt a populated, caller-owned host slab."""

    def __init__(
        self, integers: Sequence[NDArray[np.integer] | Sequence[int] | None],
        floats: Sequence[NDArray[np.float32] | None], *, slab: torch.Tensor | _PinnedSlab | None = None,
    ) -> None:
        indices = tuple(a for a in integers if a is not None)
        values = tuple(a for a in floats if a is not None)
        self.columns = indices + values
        self.lengths = [a.size if isinstance(a, np.ndarray) else len(a) for a in indices]
        self.sizes = [a.size for a in values]
        self.offset = 8 * sum(self.lengths)
        self.size = self.offset + 4 * sum(self.sizes)
        self._slab = slab
        if slab is not None:
            if isinstance(slab, _PinnedSlab):
                slab = slab.tensor
            if (slab.device.type != "cpu" or slab.dtype != torch.uint8 or slab.ndim != 1
                    or not slab.is_contiguous() or slab.numel() < self.size or slab.storage_offset() % 8):
                raise ValueError("Expected an aligned contiguous host byte slab large enough for all columns")
            return
        # Run conversion on the preparation worker. Only a single contiguous
        # copy into a stream-owned pinned slot remains at dispatch.
        self._buffer = np.empty(self.size, dtype=np.uint8)
        if indices:
            np.concatenate([np.asarray(a).reshape(-1) for a in indices],
                           out=self._buffer[:self.offset].view(np.int64), casting="unsafe")
        if values:
            np.concatenate([a.reshape(-1) for a in values], out=self._buffer[self.offset:].view(np.float32))

    def bind(self, device: torch.device) -> DeviceColumns:
        if self._slab is None:
            target = torch.empty(self.size, dtype=torch.uint8, device=device)
            copy_from_host_(target, self._buffer)
        elif isinstance(self._slab, _PinnedSlab):
            target = torch.empty(self.size, dtype=torch.uint8, device=device)
            self._slab.copy_to(target)
        else:
            target = self._slab[:self.size].to(device=device, non_blocking=True)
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

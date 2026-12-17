"""Bounded Rust workers shared by async openings and synchronous segment lanes."""

import asyncio
import ctypes as ct
import os
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

from autospire.engine.native_ext import load_native_extension
from autospire.engine.native_frame import NativeFrame, NativeTrajectory, View
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.engine.transport import EngineError
from autospire.host_workers import host_workers


class _Job(ct.Structure):
    _fields_ = [
        ("handle", ct.c_void_p), ("vocab", ct.c_void_p), ("before", ct.c_void_p),
        ("route", ct.c_size_t), ("character", ct.c_char_p), ("seed", ct.c_char_p),
        ("ascension", ct.c_uint8), ("privileged", ct.c_bool), ("settle", ct.c_bool),
        ("cancel", ct.POINTER(ct.c_bool)), ("timeout_ms", ct.c_uint64), ("out", ct.c_void_p),
        ("error", ct.POINTER(ct.c_char)), ("error_capacity", ct.c_size_t),
        ("trajectory", ct.c_void_p), ("logp", ct.c_double),
    ]


class _Done(ct.Structure):
    _fields_ = [("handle", ct.c_void_p), ("ok", ct.c_bool)]


def install(lib: ct.CDLL) -> None:
    lib.training_pool_new.argtypes = [ct.c_size_t, ct.c_size_t, ct.c_size_t]
    lib.training_pool_new.restype = ct.c_void_p
    lib.training_pool_run.argtypes = [ct.c_void_p, ct.POINTER(_Job)]
    lib.training_pool_run.restype = ct.c_bool
    lib.training_pool_submit.argtypes = [ct.c_void_p, ct.POINTER(_Job), ct.c_size_t]
    lib.training_pool_submit.restype = ct.c_bool
    lib.training_pool_take.argtypes = [ct.c_void_p, ct.POINTER(_Done), ct.c_size_t]
    lib.training_pool_take.restype = ct.c_size_t
    for op in (lib.training_pool_stop, lib.training_pool_close):
        op.argtypes = [ct.c_void_p]
        op.restype = None
    lib.training_cancel.argtypes = [ct.POINTER(ct.c_bool)]
    lib.training_cancel.restype = None
    for metric in (lib.training_pool_live_bytes, lib.training_pool_peak_bytes):
        metric.argtypes = [ct.c_void_p]
        metric.restype = ct.c_size_t
    lib.training_error.argtypes = []
    lib.training_error.restype = ct.c_char_p


@dataclass(slots=True)
class _Request:
    # Pin everything borrowed by a worker through the matching completion.
    job: _Job
    vocabulary: InstalledVocabulary
    before: NativeFrame | None
    trajectory: NativeTrajectory | None
    view: View
    error: ct.Array[ct.c_char]
    result: asyncio.Future[NativeFrame]
    start: float


class NativeLane:
    """One worker owns this handle, trajectory and reusable job for a whole segment."""

    def __init__(
        self, pool: NativePool, handle: int, vocabulary: InstalledVocabulary, trajectory: NativeTrajectory,
        *, steps: int, timeout_ms: int, timing: bool,
    ) -> None:
        self._pool = pool
        self._vocabulary = vocabulary
        self._trajectory = trajectory
        self._timing = timing
        self.error = ct.create_string_buffer(4096)
        self.job = _Job(
            handle=handle, vocab=vocabulary.ptr, privileged=True, trajectory=trajectory.ptr, timeout_ms=timeout_ms,
            cancel=ct.pointer(ct.c_bool()), error=self.error, error_capacity=len(self.error),
        )
        self.pointer = ct.pointer(self.job)
        # The learner retains every settled view. Only intermediate selections
        # may alternate buffers, and their input and output must never alias.
        self._views = (View * steps)()
        self._next = 0
        self._prefixes = (View(), View())
        self._prefix = 0
        self.steps = self.forced = self.prefixes = 0

    def cancel(self) -> None:
        # Sticky for the whole segment, including cancellation between jobs.
        self._pool.lib.training_cancel(self.job.cancel)

    def advance(self, before: NativeFrame, route: int, logp: float | None) -> NativeFrame:
        if logp is None:
            view = self._prefixes[self._prefix]
            self._prefix ^= 1
            self.prefixes += 1
        else:
            view = self._views[self._next]
            self._next += 1
            self.job.logp = logp
        self.job.settle = logp is not None
        self.job.route = route
        self.job.before = ct.addressof(before.view)
        self.job.out = ct.addressof(view)
        start = perf_counter() if self._timing else 0.
        if not self._pool.lib.training_pool_run(self._pool.ptr, self.pointer):
            raise EngineError(self._pool.lib.training_error().decode(errors="replace"))
        self.steps += view.native_steps
        self.forced += view.forced_steps
        elapsed = (perf_counter() - start) * 1000 if start else 0.
        return NativeFrame(self._pool.lib, view, self._pool._take_frame(view.owner), elapsed)


def default_rust_frame_mib() -> int:
    """Scale default native frame budget up to 8 GiB on high-RAM hosts for deep streaming runs."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return 2048
    if pages <= 0 or page_size <= 0:
        return 2048
    total_mib = (pages * page_size) >> 20
    return min(8192, max(2048, total_mib // 4))


def rust_frame_budget_bytes() -> int:
    raw = os.environ.get("AUTOSPIRE_RUST_FRAME_MIB")
    mib = int(raw) if raw is not None else default_rust_frame_mib()
    if mib < 1:
        raise ValueError("Native worker and frame budgets must be positive")
    return mib << 20


class NativePool:
    """One request per leased handle. No Python callback runs on a simulator thread."""

    def __init__(self, lib: ct.CDLL, capacity: int) -> None:
        self.lib = lib
        self._take_frame = load_native_extension(lib._name).take_frame
        self.capacity = capacity
        self.workers = min(capacity, host_workers().rust)
        self.budget = rust_frame_budget_bytes()
        if self.workers < 1 or self.budget < 1:
            raise ValueError("Native worker and frame budgets must be positive")
        self.ptr = lib.training_pool_new(self.workers, capacity, self.budget)
        if not self.ptr:
            raise EngineError(lib.training_error().decode())
        self._requests: dict[int, _Request] = {}
        self._lanes: dict[int, NativeLane] = {}
        self._queued: list[_Job] = []
        self._done = (_Done * capacity)()
        self._consumer: asyncio.Future[int] | None = None
        self._stopping = False
        self._final_stats: dict[str, int] | None = None
        self.boundaries = self.forced = self.steps = self.prefixes = 0
        self.peak_jobs = self.batches = self.jobs = 0

    def stats(self) -> dict[str, int]:
        if self._final_stats is not None:
            return self._final_stats.copy()
        return dict(boundaries=self.boundaries, prefixes=self.prefixes, forced=self.forced, steps=self.steps,
                    workers=self.workers, capacity=self.capacity, peak_jobs=self.peak_jobs,
                    jobs=self.jobs, submissions=self.batches, peak_frame_bytes=self.lib.training_pool_peak_bytes(self.ptr),
                    live_frame_bytes=self.lib.training_pool_live_bytes(self.ptr),
                    frame_budget_bytes=self.budget)

    @contextmanager
    def borrow(self, lane: NativeLane) -> Generator[None]:
        # Only the event loop registers owners and aggregates their final stats.
        handle = lane.job.handle
        self._reserve(handle)
        self._lanes[handle] = lane
        try:
            yield
        finally:
            del self._lanes[handle]
            self.steps += lane.steps
            self.forced += lane.forced
            self.prefixes += lane.prefixes
            self.boundaries += lane._next
            self.jobs += lane.prefixes + lane._next
            self.batches += lane.prefixes + lane._next

    def _reserve(self, handle: int) -> None:
        count = len(self._requests) + len(self._lanes)
        if self._stopping or handle in self._requests or handle in self._lanes or count >= self.capacity:
            raise EngineError("Native pool closed, saturated or handle already in flight")
        self.peak_jobs = max(self.peak_jobs, count + 1)

    def cancel(self, handle: int) -> None:
        if lane := self._lanes.get(handle):
            lane.cancel()
        if request := self._requests.get(handle):
            self.lib.training_cancel(request.job.cancel)

    def submit(
        self, handle: int, vocabulary: InstalledVocabulary, before: NativeFrame | None,
        command: int | tuple[str, str, int], trajectory: NativeTrajectory | None, logp: float | None,
        *, privileged: bool, settle: bool, timeout_ms: int, timing: bool,
    ) -> asyncio.Future[NativeFrame]:
        self._reserve(handle)
        view, error = View(), ct.create_string_buffer(4096)
        job = _Job(handle=handle, vocab=vocabulary.ptr, privileged=privileged, settle=settle,
                   timeout_ms=timeout_ms, cancel=ct.pointer(ct.c_bool()), out=ct.addressof(view),
                   error=error, error_capacity=len(error), trajectory=trajectory.ptr if trajectory else None,
                   logp=logp if logp is not None else 0.)
        if isinstance(command, int):
            assert before is not None
            job.before = ct.addressof(before.view)
            job.route = command
        else:
            character, seed, ascension = command
            if not 0 <= ascension <= 255 or "\0" in character or "\0" in seed:
                raise EngineError("Invalid native start parameters")
            job.character, job.seed, job.ascension = character.encode(), seed.encode(), ascension
        loop = asyncio.get_running_loop()
        result = loop.create_future()
        self._requests[handle] = _Request(job, vocabulary, before, trajectory, view, error, result, perf_counter() if timing else 0.)
        if not self._queued:
            loop.call_soon(self._flush)
        self._queued.append(job)
        return result

    def _flush(self) -> None:
        queued, self._queued = self._queued, []
        count = len(queued)
        if not self.lib.training_pool_submit(self.ptr, (_Job * count)(*queued), count):
            message = self.lib.training_error().decode()
            for job in queued:
                self._requests.pop(job.handle).result.set_exception(EngineError(message))
            return
        self.jobs += count
        self.batches += 1
        if self._consumer is None:
            self._listen()

    def _listen(self) -> None:
        # asyncio.run cancels Tasks together. An executor Future + callback continues
        # draining even while all request owners unwind cancellation concurrently.
        self._consumer = asyncio.get_running_loop().run_in_executor(
            None, self.lib.training_pool_take, self.ptr, self._done, self.capacity,
        )
        self._consumer.add_done_callback(self._receive)

    def _receive(self, future: asyncio.Future[int]) -> None:
        self._consumer = None
        for i in range(future.result()):
            done = self._done[i]
            request = self._requests.pop(done.handle)
            if not done.ok:
                request.result.set_exception(EngineError(request.error.value.decode(errors="replace")))
                continue
            self.steps += request.view.native_steps
            self.forced += request.view.forced_steps
            if request.job.settle:
                self.boundaries += 1
            else:
                self.prefixes += 1
            elapsed = (perf_counter() - request.start) * 1000 if request.start else 0.
            owner = self._take_frame(request.view.owner)
            request.result.set_result(NativeFrame(self.lib, request.view, owner, elapsed))
        if len(self._requests) > len(self._queued):
            self._listen()

    def stop(self) -> None:
        self._stopping = True
        for lane in self._lanes.values():
            lane.cancel()
        self.lib.training_pool_stop(self.ptr)

    async def close(self) -> None:
        # All owning sessions have drained their borrows, including cancelled calls.
        assert not self._requests and not self._lanes
        assert self._consumer is None
        self._final_stats = self.stats()
        await asyncio.to_thread(self.lib.training_pool_close, self.ptr)

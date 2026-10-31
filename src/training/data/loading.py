"""Bounded CPU preparation for predetermined trajectory microbatches."""

from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

from encoding.array_kernels import data_jit_mode, validate_data_jit


def _ordered[R](read: Callable[[Sequence[int]], R],
                microbatches: Sequence[Sequence[int]], *, executor: ThreadPoolExecutor,
                capacity: int, stopped: Event | None = None) -> Generator[R, None, None]:
    pending: deque[Future[R]] = deque()
    batches = iter(microbatches)

    def submit() -> bool:
        if stopped is not None and stopped.is_set():
            return False
        indices = next(batches, None)
        if indices is None:
            return False
        pending.append(executor.submit(read, indices))
        return True

    try:
        for _ in range(capacity):
            if not submit():
                break
        while pending:
            if stopped is not None and stopped.is_set():
                break
            result = pending.popleft().result()
            submit()
            yield result
    finally:
        for future in pending:
            future.cancel()


def _prefetched[R](read: Callable[[Sequence[int]], R],
                   microbatches: Sequence[Sequence[int]], *, workers: int,
                   prefetch_factor: int) -> Generator[R, None, None]:
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='trace-loader')
    try:
        yield from _ordered(read, microbatches, executor=executor,
                            capacity=workers * prefetch_factor)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def _prefetched_updates[R](read: Callable[[Sequence[int]], R],
                          updates: Iterable[Sequence[Sequence[int]]], *, workers: int,
                          prefetch_factor: int) -> Generator[list[R], None, None]:
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='trace-loader')
    coordinator = ThreadPoolExecutor(max_workers=1, thread_name_prefix='trace-loader-update')
    stopped = Event()
    planned = iter(updates)

    def prepare_update(selected: Sequence[Sequence[int]]) -> list[R]:
        return list(_ordered(read, selected, executor=executor,
                             capacity=workers * prefetch_factor, stopped=stopped))

    def submit() -> Future[list[R]] | None:
        selected = next(planned, None)
        return None if selected is None else coordinator.submit(prepare_update, selected)

    pending = None
    try:
        pending = submit()
        while pending is not None:
            prepared = pending.result()
            # Only the next complete update may own Host results. The coordinator
            # drives its microbatch window even while this generator is suspended.
            pending = submit()
            yield prepared
            del prepared
    finally:
        stopped.set()
        if pending is not None:
            pending.cancel()
        # Cancel queued reads before waiting for the coordinator, which may be
        # blocked on a running read and cannot yet cancel its own pending window.
        executor.shutdown(wait=True, cancel_futures=True)
        coordinator.shutdown(wait=True, cancel_futures=True)


def _validate_options(workers: int, prefetch_factor: int, data_jit: str) -> None:
    if type(workers) is not int or workers < 0:
        raise ValueError('workers must be a nonnegative integer')
    if type(prefetch_factor) is not int or prefetch_factor < 1:
        raise ValueError('prefetch_factor must be a positive integer')
    validate_data_jit(data_jit)


@contextmanager
def load_microbatches[T, R](
    trajectories: Sequence[T], microbatches: Sequence[Sequence[int]], *,
    prepare: Callable[[list[T]], R], workers: int = 0, prefetch_factor: int = 1,
    data_jit: str = 'off',
) -> Iterator[Iterator[R]]:
    """Read and prepare CPU batches in plan order without changing training RNGs.

    The context owns the epoch stream, including queued batches for later updates.
    At most workers*prefetch_factor results are pending in addition to the result
    held by the consumer. Early exit cancels queued reads and joins running work.
    The preparation callable must not create model arrays or draw training noise.
    """
    _validate_options(workers, prefetch_factor, data_jit)

    def read(indices: Sequence[int]) -> R:
        with data_jit_mode(data_jit):
            return prepare([trajectories[index] for index in indices])

    batches = (_prefetched(read, microbatches, workers=workers,
                          prefetch_factor=prefetch_factor) if workers else
               (read(indices) for indices in microbatches))
    try:
        yield batches
    finally:
        batches.close()


@contextmanager
def load_updates[T, R](
    trajectories: Sequence[T], updates: Iterable[Sequence[Sequence[int]]], *,
    prepare: Callable[[list[T]], R], workers: int = 0, prefetch_factor: int = 1,
    data_jit: str = 'off',
) -> Iterator[Iterator[list[R]]]:
    """Prepare one complete next update while the consumer computes this update.

    Host results belong only to the current and next update. Within the next
    update, at most workers*prefetch_factor microbatch reads are submitted but not
    collected; the coordinator replenishes that window independently of training.
    Workers=0 prepares each update synchronously. Preparation must only use Host
    data, without creating model arrays or drawing training noise. Closing joins
    running reads and cancels work that has not started.
    """
    _validate_options(workers, prefetch_factor, data_jit)

    def read(indices: Sequence[int]) -> R:
        with data_jit_mode(data_jit):
            return prepare([trajectories[index] for index in indices])

    batches = (_prefetched_updates(read, updates, workers=workers,
                                  prefetch_factor=prefetch_factor) if workers else
               ([read(indices) for indices in selected] for selected in updates))
    try:
        yield batches
    finally:
        batches.close()

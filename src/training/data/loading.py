"""Bounded CPU preparation for predetermined trajectory microbatches."""

from collections import deque
from collections.abc import Callable, Generator, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager

from encoding.array_kernels import data_jit_mode, validate_data_jit


def _prefetched[R](read: Callable[[Sequence[int]], R],
                   microbatches: Sequence[Sequence[int]], *, workers: int,
                   prefetch_factor: int) -> Generator[R, None, None]:
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='trace-loader')
    pending: deque[Future[R]] = deque()
    batches = iter(microbatches)

    def submit() -> bool:
        indices = next(batches, None)
        if indices is None:
            return False
        pending.append(executor.submit(read, indices))
        return True

    try:
        for _ in range(workers * prefetch_factor):
            if not submit():
                break
        while pending:
            result = pending.popleft().result()
            submit()
            yield result
    finally:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)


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
    if type(workers) is not int or workers < 0:
        raise ValueError('workers must be a nonnegative integer')
    if type(prefetch_factor) is not int or prefetch_factor < 1:
        raise ValueError('prefetch_factor must be a positive integer')
    validate_data_jit(data_jit)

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

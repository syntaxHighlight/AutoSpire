"""Bounded ordered prefetch for already planned trajectory microbatches."""

import multiprocessing
import random
import signal
from collections import deque
from collections.abc import Generator, Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from multiprocessing.reduction import ForkingPickler
from types import MappingProxyType
from typing import Any, Callable, TypeVar, cast

import numpy as np

from encoding.array_kernels import data_jit_mode, validate_data_jit

T = TypeVar('T')


class _TrajectorySequence[T]:
    def __init__(self, trajectories: Sequence[T], data_jit: str) -> None:
        self.trajectories = trajectories
        self.data_jit = data_jit

    def __len__(self) -> int:
        return len(self.trajectories)

    def __getitem__(self, index: int) -> T:
        with data_jit_mode(self.data_jit):
            return self.trajectories[index]


_process_dataset: _TrajectorySequence[object] | None = None


def _worker_init(trajectories: Sequence[object], data_jit: str) -> None:
    global _process_dataset
    _process_dataset = _TrajectorySequence(trajectories, data_jit)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _process_read(indices: Sequence[int], seed: int) -> list[object]:
    # A task-local seed makes a planned batch independent of which worker reads
    # it and of process scheduling. Main-process training RNGs remain untouched.
    random.seed(seed)
    np.random.seed(seed % (2**32))
    if _process_dataset is None:
        raise RuntimeError('trajectory loader worker is not initialized')
    return [_process_dataset[index] for index in indices]


def _restore_mapping_proxy(values: dict[object, object]) -> MappingProxyType[object, object]:
    return MappingProxyType(values)


def _reduce_mapping_proxy(
    value: MappingProxyType[object, object],
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    return _restore_mapping_proxy, (dict(value),)


# ActionStructure caches a read-only MappingProxyType during action alignment.
# ForkingPickler does not support that builtin, although it is a derived cache;
# roundtrip it as another read-only proxy without changing the policy objects.
ForkingPickler.register(type(MappingProxyType({})), _reduce_mapping_proxy)


def _prefetched_microbatches(
    dataset: _TrajectorySequence[T], microbatches: Sequence[Sequence[int]], *,
    workers: int, prefetch_factor: int, backend: str, seed: int,
) -> Generator[list[T], None, None]:
    """Bound queued/running batches and deliver them in the requested order."""
    executor: ThreadPoolExecutor | ProcessPoolExecutor
    if backend == 'thread':
        executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='trace-loader')
    else:
        executor = ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
            initializer=_worker_init, initargs=(dataset.trajectories, dataset.data_jit),
        )
    pending: deque[Future[list[T]]] = deque()
    batches = iter(enumerate(microbatches))

    def read(indices: Sequence[int]) -> list[T]:
        return [dataset[index] for index in indices]

    def submit() -> bool:
        planned = next(batches, None)
        if planned is None:
            return False
        index, indices = planned
        if isinstance(executor, ThreadPoolExecutor):
            pending.append(executor.submit(read, indices))
        else:
            # The initializer binds this exact Sequence[T]; serialization keeps
            # its element type although the process-global slot erases T.
            pending.append(cast(Future[list[T]], executor.submit(_process_read, indices, seed + index)))
        return True

    try:
        for _ in range(workers * prefetch_factor):
            if not submit():
                break
        while pending:
            # Result order follows the plan even if later reads finish first.
            result = pending.popleft().result()
            submit()
            yield result
    finally:
        for future in pending:
            future.cancel()
        # Do not leave running reads alive after context exit or a read failure.
        executor.shutdown(wait=True, cancel_futures=True)


@contextmanager
def load_microbatches(
    trajectories: Sequence[T], microbatches: Sequence[Sequence[int]], *,
    workers: int = 0, prefetch_factor: int = 1, seed: int = 0,
    data_jit: str = 'off', backend: str = 'process',
) -> Iterator[Iterator[list[T]]]:
    """Load predetermined batches with bounded worker prefetch and explicit cleanup.

    Spawned process workers isolate decoding; threads retain objects locally.
    No tensor framework is imported. Closing the stream cancels queued work and
    joins running reads on exit or a read failure.
    """
    if type(workers) is not int or workers < 0:
        raise ValueError('workers must be a nonnegative integer')
    if type(prefetch_factor) is not int or prefetch_factor < 1:
        raise ValueError('prefetch_factor must be a positive integer')
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    if backend not in ('process', 'thread'):
        raise ValueError('loader backend must be process or thread')
    validate_data_jit(data_jit)
    dataset = _TrajectorySequence(trajectories, data_jit)
    if workers:
        batches = _prefetched_microbatches(
            dataset, microbatches, workers=workers, prefetch_factor=prefetch_factor,
            backend=backend, seed=seed,
        )
    else:
        batches = ([dataset[index] for index in indices] for indices in microbatches)
    try:
        yield batches
    finally:
        batches.close()

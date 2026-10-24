"""Bounded PyTorch prefetch for already planned trajectory microbatches."""

import signal
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from multiprocessing.reduction import ForkingPickler
from types import MappingProxyType
from typing import Any, Callable, TypeVar

import torch
from torch.utils.data import DataLoader, Dataset

from encoding.array_kernels import data_jit_mode, validate_data_jit

T = TypeVar('T')


class _TrajectorySequence(Dataset[T]):
    def __init__(self, trajectories: Sequence[T], data_jit: str) -> None:
        self.trajectories = trajectories
        self.data_jit = data_jit

    def __len__(self) -> int:
        return len(self.trajectories)

    def __getitem__(self, index: int) -> T:
        with data_jit_mode(self.data_jit):
            return self.trajectories[index]


def _worker_init(_: int) -> None:
    torch.set_num_threads(1)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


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


def _keep_microbatch(items: list[T]) -> list[T]:
    return items


@contextmanager
def load_microbatches(
    trajectories: Sequence[T], microbatches: Sequence[Sequence[int]], *,
    workers: int = 0, prefetch_factor: int = 1, seed: int = 0,
    data_jit: str = 'off',
) -> Iterator[Iterator[list[T]]]:
    """Load predetermined batches with bounded worker prefetch and explicit cleanup.

    Closing the yielded stream explicitly shuts down PyTorch's worker iterator
    on normal exit, exceptions and early interruption.
    """
    if type(workers) is not int or workers < 0:
        raise ValueError('workers must be a nonnegative integer')
    if type(prefetch_factor) is not int or prefetch_factor < 1:
        raise ValueError('prefetch_factor must be a positive integer')
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    validate_data_jit(data_jit)
    generator = torch.Generator()
    generator.manual_seed(seed)
    dataset = _TrajectorySequence(trajectories, data_jit)
    batch_sampler = [list(indices) for indices in microbatches]
    if workers:
        loader: DataLoader[T] = DataLoader(
            dataset, batch_sampler=batch_sampler, collate_fn=_keep_microbatch,
            num_workers=workers, prefetch_factor=prefetch_factor,
            multiprocessing_context='spawn', worker_init_fn=_worker_init,
            pin_memory=False, persistent_workers=False, generator=generator,
        )
    else:
        loader = DataLoader(
            dataset, batch_sampler=batch_sampler, collate_fn=_keep_microbatch,
            num_workers=0, pin_memory=False, persistent_workers=False,
            generator=generator,
        )

    def stream() -> Generator[list[T], None, None]:
        iterator = iter(loader)
        try:
            yield from iterator
        finally:
            # PyTorch exposes no public close method. Explicitly invoke its
            # iterator shutdown hook so an exception traceback retaining this
            # frame cannot keep worker processes alive after context exit.
            shutdown = getattr(iterator, '_shutdown_workers', None)
            if callable(shutdown):
                shutdown()
            del iterator

    batches = stream()
    try:
        yield batches
    finally:
        batches.close()

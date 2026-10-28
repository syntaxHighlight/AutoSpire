"""Bounded ordered prefetch preserves planned trajectory batch order."""

import json
import multiprocessing
import os
import signal
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import overload

import numpy as np
import pytest

from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.trace_input import TraceStep
from training.data.cache import CachedTrajectories
from training.data.loading import load_microbatches
from training.data.sql_cache import (
    DATABASE_NAME,
    persist_staged_trajectory,
    register_vocabulary,
    stage_trajectory,
)


class _FailingTrajectories(Sequence[tuple[int, ...]]):
    def __len__(self) -> int:
        return 2

    @overload
    def __getitem__(self, index: int) -> tuple[int, ...]: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[tuple[int, ...]]: ...

    def __getitem__(self, index: int | slice) -> tuple[int, ...] | Sequence[tuple[int, ...]]:
        raise RuntimeError(f'read failed for {index}')


def _worker_pids() -> set[int]:
    return {child.pid for child in multiprocessing.active_children() if child.pid is not None}


def _assert_workers_stopped(pids: set[int]) -> None:
    deadline = time.monotonic() + 5
    live: set[int] = set()
    while time.monotonic() < deadline:
        live = {child.pid for child in multiprocessing.active_children() if child.pid is not None}
        if not (pids & live):
            return
        time.sleep(0.05)
    assert not (pids & live)


def test_workers_zero_and_one_preserve_exact_planned_batches() -> None:
    trajectories = [(index,) for index in range(5)]
    microbatches = [[3, 0], [4], [2, 1]]
    expected = [[trajectories[index] for index in batch] for batch in microbatches]

    for workers in (0, 1):
        with load_microbatches(trajectories, microbatches, workers=workers,
                               prefetch_factor=1, seed=11) as stream:
            assert list(stream) == expected


@pytest.mark.parametrize('workers', [0, 1])
def test_loader_seed_does_not_advance_training_numpy_rng(workers: int) -> None:
    np.random.seed(811)
    expected = np.random.random(4)
    np.random.seed(811)
    with load_microbatches([(1,), (2,)], [[0], [1]], workers=workers, seed=991) as stream:
        list(stream)
    np.testing.assert_array_equal(np.random.random(4), expected)


def test_early_context_exit_stops_spawned_worker() -> None:
    before = _worker_pids()
    with load_microbatches([(0,), (1,), (2,)], [[0], [1], [2]], workers=1) as stream:
        assert next(stream) == [(0,)]
        workers = _worker_pids() - before
        assert workers
    _assert_workers_stopped(workers)


def test_worker_read_error_stops_spawned_worker() -> None:
    before = _worker_pids()
    with pytest.raises(RuntimeError, match='read failed for 0'):
        with load_microbatches(_FailingTrajectories(), [[0], [1]], workers=1) as stream:
            next(stream)
    _assert_workers_stopped(_worker_pids() - before)


def test_cached_card_selection_array_step_roundtrips_through_spawn_worker(
    tmp_path: Path,
) -> None:
    fixture = Path(__file__).parents[1] / 'fixtures/protocol/card-selection.json'
    raw = json.loads(fixture.read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    step = TraceStep(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))
    staged = stage_trajectory('a' * 64, 'fixture', [step], [0])
    vocabulary = Vocabulary.from_observations([observation])
    with closing(sqlite3.connect(tmp_path / DATABASE_NAME)) as connection, connection:
        persist_staged_trajectory(connection, staged.entry, staged.content)
        register_vocabulary(connection, vocabulary)
    entry = replace(staged.entry, vocabulary_fingerprint=vocabulary.fingerprint())
    trajectories = CachedTrajectories(tmp_path, (entry,))

    # The binary reader's align_demonstration call materializes the cached
    # MappingProxyType on ActionStructure._candidate_indices before IPC.
    with load_microbatches(trajectories, [[0]], workers=1, seed=29) as batches:
        trajectory, = next(batches)
    restored, = trajectory

    assert restored.action == tuple(raw['action'])
    assert restored.demonstration is not None
    assert restored.space.structure is restored.structure
    assert restored.demonstration.structure is restored.structure
    assert restored.structure._candidate_indices


def test_spawn_worker_ignores_sigint_until_context_cleans_it_up() -> None:
    before = _worker_pids()
    with load_microbatches([(0,), (1,)], [[0], [1]], workers=1) as stream:
        assert next(stream) == [(0,)]
        workers = _worker_pids() - before
        assert workers
        for pid in workers:
            os.kill(pid, signal.SIGINT)
        time.sleep(0.1)
        assert workers <= _worker_pids()
    _assert_workers_stopped(workers)


@pytest.mark.parametrize(('workers', 'prefetch_factor', 'seed'), [
    (-1, 1, 0), (0, 0, 0), (True, 1, 0), (1, True, 0),
])
def test_loader_rejects_invalid_options(
    workers: int, prefetch_factor: int, seed: int,
) -> None:
    with pytest.raises(ValueError):
        with load_microbatches([], [], workers=workers,
                               prefetch_factor=prefetch_factor, seed=seed):
            pytest.fail('invalid options must fail before entering the context')


@pytest.mark.parametrize('workers', [0, 1, 2])
def test_thread_loader_preserves_order_rng_and_unpicklable_objects(workers: int) -> None:
    # Lambdas cannot cross the process queue; threads should preserve identity.
    trajectories = [lambda: 1, lambda: 2, lambda: 3]
    planned = [[2, 0], [1]]
    np.random.seed(811)
    expected_rng = np.random.random(4)
    np.random.seed(811)
    with load_microbatches(trajectories, planned, workers=workers, backend='thread',
                           prefetch_factor=2) as stream:
        batches = list(stream)
    assert batches == [[trajectories[2], trajectories[0]], [trajectories[1]]]
    np.testing.assert_array_equal(np.random.random(4), expected_rng)


class _ThreadReads(Sequence[int]):
    def __init__(self) -> None:
        self.next_started = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()

    def __len__(self) -> int:
        return 10

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[int]: ...

    def __getitem__(self, index: int | slice) -> int | Sequence[int]:
        if isinstance(index, slice):
            raise ValueError('test fixture does not support slicing')
        if index:
            self.next_started.set()
            assert self.release.wait(5), 'background read was never released'
            self.finished.set()
        return index


def test_thread_prefetch_overlaps_with_consumer_and_closes_running_read() -> None:
    trajectories = _ThreadReads()
    with load_microbatches(trajectories, [[0], [1]], workers=1, backend='thread',
                           prefetch_factor=1) as stream:
        assert next(stream) == [0]
        # Even a one-batch queue starts the next read before the consumer asks.
        assert trajectories.next_started.wait(5)
        trajectories.release.set()
    assert trajectories.finished.is_set()
    assert not any(thread.name.startswith('trace-loader') for thread in threading.enumerate())


def test_thread_loader_propagates_read_failure_and_stops_threads() -> None:
    with pytest.raises(RuntimeError, match='read failed for 0'):
        with load_microbatches(_FailingTrajectories(), [[0], [1]], workers=2,
                               backend='thread', prefetch_factor=1) as stream:
            next(stream)
    assert not any(thread.name.startswith('trace-loader') for thread in threading.enumerate())


def test_thread_loader_cancels_pending_batches_on_early_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import Future, ThreadPoolExecutor

    import training.data.loading as loading

    completions: list[Callable[[], bool]] = []

    class CountingExecutor(ThreadPoolExecutor):
        def submit[R, **P](self, fn: Callable[P, R], /,
                          *args: P.args, **kwargs: P.kwargs) -> Future[R]:
            future = super().submit(fn, *args, **kwargs)
            completions.append(future.done)
            return future

    monkeypatch.setattr(loading, 'ThreadPoolExecutor', CountingExecutor)
    with load_microbatches(list(range(20)), [[i] for i in range(20)], workers=1,
                           backend='thread', prefetch_factor=2) as stream:
        assert next(stream) == [0]
        # At most two pending batches plus the one delivered to this consumer.
        assert len(completions) == 3
    assert all(done() for done in completions)


def test_loader_rejects_unknown_backend_before_loading() -> None:
    with pytest.raises(ValueError, match='loader backend'):
        with load_microbatches([], [], backend='invalid'):
            pytest.fail('invalid backend must fail before entering the context')


def test_loader_import_does_not_load_a_model_framework() -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, '-c',
         'import training.data.loading, training.data.binary_cache, '
         'training.data.derived_cache, training.data.dataset, encoding.owner_layout; '
         'import sys; assert "torch" not in sys.modules; assert "mlx" not in sys.modules'],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


class _RandomTrajectories(Sequence[float]):
    def __len__(self) -> int:
        return 3

    @overload
    def __getitem__(self, index: int) -> float: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[float]: ...

    def __getitem__(self, index: int | slice) -> float | Sequence[float]:
        if isinstance(index, slice):
            raise ValueError('test fixture does not support slicing')
        return float(np.random.random())


def test_spawned_prefetch_seed_is_repeatable_across_worker_schedules() -> None:
    results = []
    for workers in (1, 2):
        with load_microbatches(_RandomTrajectories(), [[2, 0], [1]], workers=workers,
                               prefetch_factor=2, seed=17) as batches:
            results.append(list(batches))
    assert results[0] == results[1]

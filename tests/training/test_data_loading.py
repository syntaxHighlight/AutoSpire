"""Prepared CPU batches retain the planned order and bounded lifetime."""

import json
import threading
import weakref
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import overload

import numpy as np
import pytest

from training.data.loading import load_microbatches, load_updates


def test_prefetched_host_arrays_match_direct_cpu_preparation() -> None:
    from encoding.vocabulary import Vocabulary
    from game.actions import ActionSpace
    from game.observation import ObservationAdapter
    from policy.host_preparation import HostBatchPreparer, RawDecision
    from training.data.host_batch import prepare_host_batch
    from training.data.transitions import CertifiedTrajectory, CertifiedTransition

    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/characters.json').read_text())['characters']['Silent']
    observation = ObservationAdapter(game_build='24724944', ascension=10).encode(raw['before'])
    action = tuple(raw['action'])
    step = RawDecision(observation, ActionSpace.from_response(raw['before']), action)
    preparer = HostBatchPreparer(Vocabulary.from_observations([observation]))
    certificates = (CertifiedTrajectory('fixture', 'seed', (0,), (
        CertifiedTransition(0, 0, action, None, None, False, True, False, 0,
                            'unknown_successor', 'native-boundaries-v1', (0,)),
    ), None, None, {}),)
    expected = prepare_host_batch(preparer, [(step,)], certificates)
    with load_microbatches([(step,)], [[0], [0]],
                           prepare=lambda rows: prepare_host_batch(preparer, rows, certificates),
                           workers=2) as stream:
        actual = list(stream)

    def equal(left: object, right: object) -> None:
        if isinstance(left, tuple):
            assert isinstance(right, tuple)
            for a, b in zip(left, right, strict=True):
                equal(a, b)
        else:
            assert isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
            np.testing.assert_array_equal(left, right)

    for batch in actual:
        equal(expected.trajectory.inputs, batch.trajectory.inputs)
        equal(expected.trajectory.flow_inputs, batch.trajectory.flow_inputs)
        assert batch.trajectory.metadata.slices == ((0, 1),)
        assert batch.trajectory.metadata.steps[0].action == action
        assert batch.certificates == certificates


@pytest.mark.parametrize('workers', [0, 1, 2])
def test_loader_prepares_cpu_batches_before_delivering_them(workers: int) -> None:
    with load_microbatches([(2,), (5,)], [[1], [0]],
                           prepare=lambda rows: sum(row[0] for row in rows),
                           workers=workers) as stream:
        assert list(stream) == [5, 2]


@pytest.mark.parametrize('workers', [0, 1, 2])
def test_planned_batches_preserve_objects_and_training_numpy_rng(workers: int) -> None:
    trajectories = [lambda: 1, lambda: 2, lambda: 3]
    np.random.seed(811)
    expected_rng = np.random.random(4)
    np.random.seed(811)
    with load_microbatches(trajectories, [[2, 0], [1]], prepare=lambda rows: rows,
                           workers=workers, prefetch_factor=2) as stream:
        assert list(stream) == [[trajectories[2], trajectories[0]], [trajectories[1]]]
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


def test_cpu_preparation_overlaps_updates_and_joins_on_early_exit() -> None:
    trajectories = _ThreadReads()
    prepared_off_main = []

    def prepare(rows: list[int]) -> list[int]:
        prepared_off_main.append(threading.current_thread() is not threading.main_thread())
        return rows

    with load_microbatches(trajectories, [[0], [1]], prepare=prepare,
                           workers=1, prefetch_factor=1) as stream:
        assert next(stream) == [0]
        # The next update's CPU work starts while the consumer owns this one.
        assert trajectories.next_started.wait(5)
        trajectories.release.set()
    assert trajectories.finished.is_set()
    assert all(prepared_off_main)
    assert not any(thread.name.startswith('trace-loader') for thread in threading.enumerate())


def test_worker_failure_is_delivered_in_plan_order_and_releases_threads() -> None:
    def prepare(rows: list[int]) -> list[int]:
        if rows == [1]:
            raise RuntimeError('invalid CPU batch')
        return rows

    with pytest.raises(RuntimeError, match='invalid CPU batch'):
        with load_microbatches([0, 1, 2], [[0], [1], [2]], prepare=prepare,
                               workers=2, prefetch_factor=1) as stream:
            assert next(stream) == [0]
            next(stream)
    assert not any(thread.name.startswith('trace-loader') for thread in threading.enumerate())


@pytest.mark.parametrize('workers', [0, 1, 2])
def test_update_loader_preserves_grouping_and_synchronous_mode(workers: int) -> None:
    threads: list[threading.Thread] = []

    def prepare(rows: list[int]) -> list[int]:
        threads.append(threading.current_thread())
        return rows

    with load_updates([0, 1, 2], iter([[[2], [0]], [], [[1]]]),
                      prepare=prepare, workers=workers) as updates:
        assert not threads
        assert list(updates) == [[[2], [0]], [], [[1]]]
    assert all((thread is threading.main_thread()) == (workers == 0) for thread in threads)
    assert not any(thread.name.startswith('trace-loader') for thread in threading.enumerate())


def test_update_loader_replenishes_a_bounded_window_during_training() -> None:
    first_blocked = threading.Event()
    window_finished = threading.Event()
    release = threading.Event()
    next_finished = threading.Event()
    started: list[int] = []
    lock = threading.Lock()

    def prepare(rows: list[int]) -> list[int]:
        index = rows[0]
        with lock:
            started.append(index)
        if index == 1:
            first_blocked.set()
            assert release.wait(5), 'blocked microbatch was never released'
        elif index == 4:
            window_finished.set()
        elif index == 10:
            next_finished.set()
        return rows

    with load_updates(list(range(12)), [[[0]], [[i] for i in range(1, 11)], [[11]]],
                      prepare=prepare, workers=2, prefetch_factor=2) as updates:
        assert next(updates) == [[0]]
        try:
            assert first_blocked.wait(5)
            assert window_finished.wait(5)
            # Out-of-order completion cannot move the ordered submission window.
            with lock:
                assert sorted(started) == [0, 1, 2, 3, 4]
            release.set()
            # No next(updates) call: all ten microbatches of the next update must
            # finish during the consumer's computation, beyond the four-task window.
            assert next_finished.wait(5)
            with lock:
                assert sorted(started) == list(range(11))
            assert next(updates) == [[i] for i in range(1, 11)]
            assert next(updates) == [[11]]
            with pytest.raises(StopIteration):
                next(updates)
        finally:
            release.set()


def test_update_loader_early_exit_joins_running_reads_and_skips_later_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trajectories = _ThreadReads()
    prepared: list[int] = []
    closing = threading.Event()
    closed = threading.Event()
    original_shutdown = ThreadPoolExecutor.shutdown

    def shutdown(self: ThreadPoolExecutor, wait: bool = True, *,
                 cancel_futures: bool = False) -> None:
        original_shutdown(self, wait=False, cancel_futures=cancel_futures)
        closing.set()
        if wait:
            original_shutdown(self, wait=True, cancel_futures=cancel_futures)

    monkeypatch.setattr(ThreadPoolExecutor, 'shutdown', shutdown)

    def prepare(rows: list[int]) -> list[int]:
        prepared.extend(rows)
        return rows

    def consume() -> None:
        with load_updates(trajectories, [[[0]], [[1], [2], [3]], [[4]]],
                          prepare=prepare, workers=1, prefetch_factor=3) as updates:
            assert next(updates) == [[0]]
            assert trajectories.next_started.wait(5)
        closed.set()

    consumer = threading.Thread(target=consume)
    consumer.start()
    try:
        assert closing.wait(5)
        assert not closed.is_set(), 'close must join the blocked running read'
    finally:
        trajectories.release.set()
        consumer.join(timeout=5)
    assert closed.is_set()
    assert trajectories.finished.is_set()
    assert prepared == [0, 1]
    assert not any(thread.name.startswith('trace-loader') for thread in threading.enumerate())


def test_update_loader_failure_keeps_order_and_releases_threads() -> None:
    failure_ready = threading.Event()
    original = RuntimeError('invalid CPU update')

    def prepare(rows: list[int]) -> list[int]:
        if rows == [2]:
            failure_ready.set()
            raise original
        return rows

    with load_updates([0, 1, 2, 3], [[[0], [1]], [[2]], [[3]]],
                      prepare=prepare, workers=2) as updates:
        assert next(updates) == [[0], [1]]
        assert failure_ready.wait(5)
        with pytest.raises(RuntimeError, match='invalid CPU update') as raised:
            next(updates)
        assert raised.value is original
    assert not any(thread.name.startswith('trace-loader') for thread in threading.enumerate())


def test_update_loader_releases_previously_consumed_results() -> None:
    class Result:
        pass

    def prepare(rows: list[int]) -> Result:
        return Result()

    with load_updates([0, 1, 2], [[[0]], [[1]], [[2]]],
                      prepare=prepare, workers=1) as updates:
        current = next(updates)
        previous = weakref.ref(current[0])
        del current
        current = next(updates)
        assert previous() is None
        assert len(current) == 1


@pytest.mark.parametrize(('workers', 'prefetch_factor'), [
    (-1, 1), (0, 0), (True, 1), (1, True),
])
def test_loader_rejects_invalid_options(workers: int, prefetch_factor: int) -> None:
    with pytest.raises(ValueError):
        with load_microbatches([], [], prepare=lambda rows: rows, workers=workers,
                               prefetch_factor=prefetch_factor):
            pytest.fail('invalid options must fail before entering the context')


def test_loader_import_does_not_load_a_model_framework() -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, '-c',
         'import training.data.loading, training.data.derived_cache, training.data.host_batch; '
         'import sys; assert "torch" not in sys.modules; assert "mlx" not in sys.modules'],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr

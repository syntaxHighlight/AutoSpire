"""Bounded DataLoader prefetch preserves planned trajectory batch order."""

import json
import multiprocessing
import os
import signal
import sqlite3
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.scene_trace import TraceStep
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

    def __getitem__(self, index: int) -> tuple[int, ...]:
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
def test_loader_seed_does_not_advance_training_torch_rng(workers: int) -> None:
    torch.manual_seed(811)
    expected = torch.rand(4)
    torch.manual_seed(811)
    with load_microbatches([(1,), (2,)], [[0], [1]], workers=workers, seed=991) as stream:
        list(stream)
    torch.testing.assert_close(torch.rand(4), expected, rtol=0, atol=0)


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
    assert restored.structure._candidate_indices  # type: ignore[attr-defined]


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

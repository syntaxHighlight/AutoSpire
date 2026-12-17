"""Exercise the production lease, worker and borrowed-frame lifetimes together."""

import asyncio
import ctypes as ct
import gc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from autospire.engine.native_pool import NativeLane
from autospire.engine.native_routes import compact_history, select_rows
from autospire.engine.rust_session import _library_filename, _load_rust_library
from autospire.engine.session import EngineOptions, EnginePool, StartedRecipeRun
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.engine.transport import EngineError
from autospire.recipes import DecisionRecipes, RecipeVocabulary
from autospire.representation.recipe_steps import RecipeStep, RecipeTargets
from autospire.representation.scene_layout import scene_layout

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor" / "spire-sim"
OPTIONS = EngineOptions(repository=ROOT, fork=FORK)


@pytest.fixture(scope="module")
def vocabulary() -> RecipeVocabulary:
    library = FORK / "target" / "campaign" / "release" / _library_filename()
    if not library.is_file():
        pytest.skip("compiled libspire_native not present")
    installed = InstalledVocabulary.load(_load_rust_library(str(library)), ROOT, FORK)
    return RecipeVocabulary(installed, installed.plan.table_size)


def _root(start: StartedRecipeRun, vocabulary: RecipeVocabulary) -> DecisionRecipes:
    assert not isinstance(start.body, dict)
    (decision,) = start.body.bind(vocabulary)
    return decision


@pytest.mark.parametrize("workers", [1, 2])
def test_batched_leases_refill_before_peers_finish(
    vocabulary: RecipeVocabulary, monkeypatch: pytest.MonkeyPatch, workers: int,
) -> None:
    monkeypatch.setenv("AUTOSPIRE_RUST_WORKERS", str(workers))

    async def exercise() -> None:
        async with asyncio.timeout(20), EnginePool(OPTIONS, 4) as pool:
            leases = [await pool.acquire() for _ in range(4)]
            seeds = [f"pool-{workers}-{i}" for i in range(4)]
            starts = await asyncio.gather(*(lease.start_recipe_run(seed, vocabulary)
                                            for lease, seed in zip(leases, seeds, strict=True)))
            assert [start.effective.seed for start in starts] == seeds
            roots = [_root(start, vocabulary) for start in starts]
            first_stats = pool.native_stats()
            assert first_stats["workers"] == workers
            assert first_stats["peak_jobs"] == first_stats["capacity"] == 4
            assert first_stats["submissions"] == 1
            assert len({decision.revision for decision in roots}) == 4
            waiting = asyncio.create_task(pool.acquire())
            await asyncio.sleep(0)
            assert not waiting.done()
            await leases[0].release(reuse=True)
            async with await waiting as fresh:
                refill = await fresh.start_recipe_run(f"refill-{workers}", vocabulary)
                assert refill.reused
                for stale in roots[:2]:
                    with pytest.raises(EngineError, match="revision"):
                        await fresh.session.send_recipe_action(stale.revision, 0)
                replies = await asyncio.gather(
                    fresh.session.send_recipe_action(_root(refill, vocabulary).revision, 0),
                    *(lease.session.send_recipe_action(root.revision, 0)
                      for lease, root in zip(leases[1:], roots[1:], strict=True)),
                )
                for reply, previous in zip(replies, [_root(refill, vocabulary), *roots[1:]], strict=True):
                    assert not isinstance(reply.body, dict)
                    (after,) = reply.body.bind(vocabulary, previous)
                    assert after.revision != previous.revision
            stats = pool.native_stats()
            assert stats["jobs"] == 9
            assert stats["submissions"] == 3
            assert 0 < stats["peak_frame_bytes"] <= stats["frame_budget_bytes"]

    asyncio.run(exercise())


def test_cancellation_and_shutdown_drain_busy_sessions(vocabulary: RecipeVocabulary, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOSPIRE_RUST_WORKERS", "1")

    async def exercise() -> None:
        retained = []
        for cycle in range(3):
            async with asyncio.timeout(20), EnginePool(OPTIONS, 2) as pool:
                a, b = await pool.acquire(), await pool.acquire()
                cancelled = asyncio.create_task(a.start_recipe_run(f"cancel-{cycle}", vocabulary))
                peer = asyncio.create_task(b.start_recipe_run(f"peer-{cycle}", vocabulary))
                # Yield to both submissions before their completion callback can run.
                await asyncio.sleep(0)
                assert pool.native_stats()["peak_jobs"] == 2
                cancelled.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await cancelled
                assert not a.session.can_reuse
                indices = _root(await peer, vocabulary).entities.parts[0].indices[:]
                assert indices.size and not indices.flags.writeable
                retained.append((indices, indices.copy()))
                del indices, peer
                await b.release(reuse=True)
                replacement = await pool.acquire()
                restarted = await replacement.start_recipe_run(f"reset-{cycle}", vocabulary)
                assert restarted.reused
                waiting = asyncio.create_task(pool.acquire())
                advancing = asyncio.create_task(
                    replacement.session.send_recipe_action(_root(restarted, vocabulary).revision, 0)
                )
                await asyncio.sleep(0)
                assert not waiting.done()
                await pool.close()
                with pytest.raises(EngineError, match="closed"):
                    await waiting
                # Completion may win the race with shutdown.
                outcome, = await asyncio.gather(advancing, return_exceptions=True)
                if isinstance(outcome, BaseException):
                    assert isinstance(outcome, EngineError)
                    assert "cancel" in str(outcome).lower() or "stop" in str(outcome).lower()
            for view, snapshot in retained:
                assert (view == snapshot).all()

    asyncio.run(exercise())


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
@pytest.mark.parametrize("kind", ["scene", "selected", "history"])
def test_pool_reclaims_derived_columns_after_cross_thread_release(vocabulary: RecipeVocabulary, kind: str) -> None:
    def column(decision: DecisionRecipes) -> np.ndarray:
        if kind == "scene":
            edges = scene_layout(decision).actor_encoding()._compiled_edges
            assert edges is not None
            return next(c for c in (edges.rel_src, edges.map_src, edges.tag_rows) if c is not None)[:1]
        if kind == "selected":
            selected = select_rows(decision, np.array([0], dtype=np.int64))
            assert selected is not None
            return selected.offsets[:2]
        history = compact_history(decision, decision, (0,), (0,))
        assert history is not None
        return history[1].offsets[:2]

    async def exercise() -> None:
        async with EnginePool(OPTIONS, 1) as pool:
            async with await pool.acquire() as lease:
                decision = _root(await lease.start_recipe_run(f"frame-views-{kind}", vocabulary), vocabulary)
                initial = pool.native_stats()["live_frame_bytes"]
                # Keep just one slice. A sibling view must not hide a missing owner.
                retained = [column(decision)]
                expected = retained[0].copy()
                live = pool.native_stats()["live_frame_bytes"]
                assert live > initial
                del decision
                await lease.release(reuse=True)
            await asyncio.sleep(0)
            gc.collect()
            assert pool.native_stats()["live_frame_bytes"] == live
            assert not retained[0].flags.writeable
            np.testing.assert_array_equal(retained[0], expected)
            await asyncio.to_thread(retained.clear)
            gc.collect()
            assert pool.native_stats()["live_frame_bytes"] == 0

    asyncio.run(exercise())


def test_retained_frame_budget_releases_with_last_array(vocabulary: RecipeVocabulary, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOSPIRE_RUST_FRAME_MIB", "1")

    async def exercise() -> None:
        async with asyncio.timeout(30), EnginePool(OPTIONS, 1, max_reuses=None) as pool:
            retained = []
            with pytest.raises(EngineError, match="frame budget"):
                for i in range(1024):
                    async with await pool.acquire() as lease:
                        start = await lease.start_recipe_run(f"pressure-{i}", vocabulary)
                        retained.append(_root(start, vocabulary).entities.parts[0].indices[:1])
                        del start
                        await lease.release(reuse=True)
            stats = pool.native_stats()
            assert stats["frame_budget_bytes"] == 1 << 20
            assert len(retained) > 1
            assert 0 < stats["peak_frame_bytes"] <= stats["frame_budget_bytes"]
            retained.clear()
            async with await pool.acquire() as lease:
                recovered = await lease.start_recipe_run("pressure-released", vocabulary)
                assert _root(recovered, vocabulary).entities.row_count > 0

    asyncio.run(exercise())


def test_default_rust_frame_budget_scales_with_host_ram_and_respects_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from autospire.engine.native_pool import default_rust_frame_mib, rust_frame_budget_bytes

    monkeypatch.delenv("AUTOSPIRE_RUST_FRAME_MIB", raising=False)

    def fake_sysconf(total_gib: int):
        return lambda name: (total_gib << 18) if name == "SC_PHYS_PAGES" else 4096

    monkeypatch.setattr(os, "sysconf", fake_sysconf(8))
    assert default_rust_frame_mib() == 2048
    monkeypatch.setattr(os, "sysconf", fake_sysconf(16))
    assert default_rust_frame_mib() == 4096
    monkeypatch.setattr(os, "sysconf", fake_sysconf(52))
    assert default_rust_frame_mib() == 8192
    assert rust_frame_budget_bytes() == 8192 << 20

    monkeypatch.setenv("AUTOSPIRE_RUST_FRAME_MIB", "1536")
    assert rust_frame_budget_bytes() == 1536 << 20


def test_shutdown_drains_a_cancelled_borrow(vocabulary: RecipeVocabulary, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancel every task, including a submitter already awaiting a worker reply."""
    from autospire.engine.rust_session import RustEngineSession

    entered, unblock = Event(), Event()
    assert isinstance(vocabulary.message, InstalledVocabulary)
    lib = vocabulary.message.lib
    take = lib.training_pool_take

    def delayed_take(*args):
        entered.set()
        assert unblock.wait(5)
        return take(*args)

    monkeypatch.setattr(lib, "training_pool_take", delayed_take)

    async def exercise() -> None:
        async with asyncio.timeout(10), await RustEngineSession.launch(OPTIONS) as session:
            await session.install_recipe_vocabulary(vocabulary.message)
            baseline = asyncio.all_tasks()
            start = asyncio.create_task(session.start_recipe_run("cancel-drain"))
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                for task in asyncio.all_tasks() - baseline:
                    task.cancel()
            finally:
                unblock.set()
            with pytest.raises(asyncio.CancelledError):
                await start
            assert not session.can_reuse

    asyncio.run(exercise())


def test_segment_reuses_job_but_retains_each_settled_view(
    vocabulary: RecipeVocabulary, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(vocabulary.message, InstalledVocabulary)
    lib = vocabulary.message.lib
    submit = lib.training_pool_run
    addresses = []
    outputs = []

    def observe(pool, jobs):
        job = jobs.contents
        addresses.append((ct.addressof(job), ct.addressof(job.error.contents)))
        assert job.before != job.out
        if job.settle:
            outputs.append(job.out)
        return submit(pool, jobs)

    async def exercise() -> None:
        async with EnginePool(OPTIONS, 1) as pool, await pool.acquire() as lease:
            start = await lease.start_recipe_run("batch009-1212-fixed", vocabulary, critic_inputs=True)
            opening = _root(start, vocabulary)
            session = lease.session
            steps = []

            def play(lane: NativeLane) -> None:
                decision = opening
                for index in range(7):
                    selection = None
                    if index == 6:
                        root = session.segment_prefix(lane, decision, (), None)
                        assert 0 in root.legal
                        prefix = session.segment_prefix(lane, decision, (), 0)
                        assert prefix.legal == ("submit",)
                        selection = prefix.selection
                    body, sequence = session.segment_action(lane, decision.revision, 0, selection, -0.125)
                    assert sequence == index + 1
                    after, = body.bind(vocabulary, decision)
                    steps.append(RecipeStep(decision, 0, selection, RecipeTargets((), after.entities, ()), after=after))
                    decision = after

            monkeypatch.setattr(lib, "training_pool_run", observe)
            with ThreadPoolExecutor(max_workers=1) as executor:
                await session.run_segment(executor, 7, play)
            trajectory = session.take_trajectory()
            assert len(addresses) == 8 and len(set(addresses)) == 1
            assert len(set(outputs)) == 7 and pool.native_stats()["prefixes"] == 1
        assert trajectory.logps(steps) == (-0.125,) * 7
        for step, address in zip(steps, outputs, strict=True):
            assert step.after is not None and step.after.native_frame is not None
            frame = step.after.native_frame
            assert ct.addressof(frame.view) == address
            np.testing.assert_array_equal(frame.column(1), step.after.entities.parts[0].indices)

    asyncio.run(exercise())


def test_repeated_segment_cancellation_drains_before_retiring(
    vocabulary: RecipeVocabulary, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(vocabulary.message, InstalledVocabulary)
    lib = vocabulary.message.lib
    run = lib.training_pool_run
    entered, unblock = Event(), Event()

    def delayed_run(*args):
        entered.set()
        assert unblock.wait(5)
        return run(*args)

    async def exercise() -> None:
        async with asyncio.timeout(10), EnginePool(OPTIONS, 1) as pool, await pool.acquire() as lease:
            start = await lease.start_recipe_run("cancel-segment", vocabulary, critic_inputs=True)
            opening = _root(start, vocabulary)
            session = lease.session

            def play(lane: NativeLane) -> None:
                session.segment_action(lane, opening.revision, 0, None, -0.25)

            monkeypatch.setattr(lib, "training_pool_run", delayed_run)
            with ThreadPoolExecutor(max_workers=1) as executor:
                task = asyncio.create_task(session.run_segment(executor, 1, play))
                try:
                    assert await asyncio.to_thread(entered.wait, 3)
                    for _ in range(2):
                        task.cancel()
                        await asyncio.sleep(0)
                        assert not task.done() and not session.can_reuse
                    retiring = asyncio.create_task(session.retire())
                    await asyncio.sleep(0)
                    assert not retiring.done() and session.is_running
                finally:
                    unblock.set()
                with pytest.raises(asyncio.CancelledError):
                    await task
                await retiring
                assert not session.is_running

    asyncio.run(exercise())


def test_streaming_diagnostic_releases_native_frames(
    vocabulary: RecipeVocabulary, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from autospire.rollouts.recipe_collection import collect_recipe_diagnostic

    monkeypatch.setenv("AUTOSPIRE_RUST_FRAME_MIB", "1")

    async def exercise() -> None:
        result = await collect_recipe_diagnostic(
            OPTIONS, output=tmp_path / "diagnostic", seeds=["stream-diagnostic"], lanes=1, decision_budget=512,
        )
        assert result["failed_episodes"] == 0
        assert result["verified_training_eligible_runs"] == 1

    asyncio.run(exercise())


def test_pool_close_after_failed_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fail() -> None:
        raise AttributeError("missing native symbol")

    async def exercise() -> None:
        pool = EnginePool(OPTIONS, 1)
        monkeypatch.setattr(pool, "_launch", fail)
        with pytest.raises(AttributeError, match="missing native symbol"):
            await pool.acquire()
        await asyncio.wait_for(pool.close(), 0.5)

    asyncio.run(exercise())


def test_segment_submission_failure_cannot_leave_a_native_borrow(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.engine.rust_session import run_recipe_work

    with ThreadPoolExecutor(max_workers=1) as executor:
        def failed_start() -> None:
            raise RuntimeError("no thread")

        borrowed = Event()
        with monkeypatch.context() as patch:
            patch.setattr(executor, "_adjust_thread_count", failed_start)
            with pytest.raises(RuntimeError, match="no thread"):
                asyncio.run(run_recipe_work(executor, borrowed.set, cancel=lambda: None))
        # The orphaned queue entry runs before this sentinel.
        executor.submit(lambda: None).result(timeout=3)
        assert not borrowed.is_set()

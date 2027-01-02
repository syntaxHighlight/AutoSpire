"""Concurrent feedback can overtake a pending take, but close cannot."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from autospire.engine import EngineError
from autospire.engine.native import default_extension_path, load_native_extension
from autospire.engine.rollout import NativeRollout
from autospire.engine.training_vocabulary import InstalledVocabulary


def test_pending_take_allows_submit_and_protects_output(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = Path(__file__).resolve().parents[2]
    fork = repo / "vendor" / "spire-sim"
    if not default_extension_path(fork).is_file():
        pytest.skip("compiled _spire_native extension not present")
    ext = load_native_extension(fork)
    vocabulary = InstalledVocabulary.load(ext, repo, fork)
    run = NativeRollout.new_batched(
        vocabulary, [("SILENT", "test2", 0, "r0", 0, 101, True, False)], workers=1, capacity=1,
        privileged=False, max_steps=1, timeout_ms=5000, retries=0,
    )
    batch, ended, done = run.take_batch(1, 1, 65536, 5000)
    assert batch is not None and not ended and not done
    taking, submitted, returned, resume = Event(), Event(), Event(), Event()
    real_raw = run._raw

    class _WrappedRaw:
        def __getattr__(self, name: str) -> object:
            return getattr(real_raw, name)

        def take_batch(self, *args: object) -> object:
            taking.set()
            assert submitted.wait(3)
            out = real_raw.take_batch(*args)
            returned.set()
            assert resume.wait(3)
            return out

    monkeypatch.setattr(run, "_raw", _WrappedRaw())
    with ThreadPoolExecutor(max_workers=3) as executor:
        pending = executor.submit(run.take_batch, 1, 1, 65536, 5000)
        try:
            assert taking.wait(3)
            executor.submit(run.submit_batch, batch, [0], [0.0], ["failed"]).result(timeout=2)
            submitted.set()
            assert returned.wait(3)
            close = executor.submit(run.close)
            with run._lifetime:
                assert run._lifetime.wait_for(lambda: run._closed, timeout=1)
            assert not close.done()
            with pytest.raises(EngineError, match="closed"):
                run.submit_batch(batch, [0], [0.0], ["stale"])
        finally:
            resume.set()
        next_batch, next_ended, next_done = pending.result()
        assert next_batch is None and next_done
        assert len(next_ended) == 1 and next_ended[0].failure == "failed"
        close.result()


def test_capture_submits_ready_feedback_while_next_take_is_pending(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    from unittest.mock import Mock

    from autospire.rollouts import native_round

    submitted = Event()
    batch = Mock(slots=[0], action_counts=[3], policy_seeds=[42])
    ended_slots = [
        Mock(
            slot=i, run_id=rid, seed="s", character="SILENT", ascension=0, attempt=0,
            failure="budget", retry_reason=None, wall_ms=1.0,
        )
        for i, rid in enumerate(("a", "b"))
    ]
    calls = 0

    def take_batch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return batch, [], False
        assert submitted.is_set()
        return None, ended_slots, True

    engine = Mock()
    engine.take_batch.side_effect = take_batch
    engine.submit_batch.side_effect = lambda *_: submitted.set()
    engine.stats.return_value = {}
    native_cls = Mock()
    native_cls.new_batched.return_value = engine
    monkeypatch.setattr(native_round, "NativeRollout", native_cls)
    actor = native_round._UniformActor(1)
    vocabulary = Mock(message=Mock(spec=InstalledVocabulary))
    plan = Mock(
        start=Mock(character="SILENT", seed="s", ascension=0),
        policy_id="test",
        slots=[
            Mock(run_id="a", group_slot=0, policy_seed=1),
            Mock(run_id="b", group_slot=1, policy_seed=2),
        ],
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        results, _ = asyncio.run(native_round.capture(
            [plan], vocabulary, actor, capacity=2, timeout=3, budget=1, privileged=False, audit=False,
            executor=executor, on_finished=None,
        ))
    assert set(results) == {"a", "b"}
    assert engine.submit_batch.call_count == 1


def _load_native_vocab() -> InstalledVocabulary:
    repo = Path(__file__).resolve().parents[2]
    fork = repo / "vendor" / "spire-sim"
    if not default_extension_path(fork).is_file():
        pytest.skip("compiled _spire_native extension not present")
    ext = load_native_extension(fork)
    return InstalledVocabulary.load(ext, repo, fork)


def test_fork_batch_multiway_validation_and_immediate_only_capacity() -> None:
    from types import SimpleNamespace

    vocab = _load_native_vocab()
    run = NativeRollout.new_batched(
        vocab,
        [("IRONCLAD", "PY-FORK-MULTI-01", 0, "parent", 0, 404, True, False)],
        workers=2,
        capacity=3,
        privileged=True,
        max_steps=1500,
        timeout_ms=15_000,
        retries=0,
        scene_depth=5,
    )

    def _make_req(
        batch_index: int,
        child_id: str,
        alt: int,
        main: int | None = 0,
        rec: bool = False,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            batch_index=batch_index,
            child_run_id=child_id,
            child_group_slot=1,
            child_policy_seed=500 + alt,
            alt_ordinal=alt,
            alt_logp=-0.9,
            parent_probability=0.4,
            record_steps=rec,
            main_ordinal=main,
        )

    did_fork = False
    checked_nested = False
    completed = []
    try:
        while True:
            batch, ended, done = run.take_batch(3, 1, 1 << 20, 5000)
            completed.extend(ended)
            if done:
                break
            if batch is None:
                continue
            run_ids = batch.run_ids
            action_counts = batch.action_counts
            for idx, (rid, ac) in enumerate(zip(run_ids, action_counts, strict=True)):
                if not did_fork and rid == "parent" and ac >= 3:
                    did_fork = True
                    # main_ordinal collision rejected
                    with pytest.raises(EngineError, match="main_ordinal"):
                        run.fork_batch(batch, [_make_req(idx, "bad-main", 0, main=0)], immediate_only=True)
                    # same-batch duplicate (parent_slot, alt_ordinal) rejected
                    with pytest.raises(EngineError, match="Duplicate fork"):
                        run.fork_batch(
                            batch,
                            [_make_req(idx, "dup-a", 1), _make_req(idx, "dup-b", 1)],
                            immediate_only=True,
                        )
                    # immediate_only rejects atomically when live_slots(1) + 3 > capacity(3)
                    with pytest.raises(
                        EngineError,
                        match="Insufficient native rollout capacity for immediate fork",
                    ):
                        run.fork_batch(
                            batch,
                            [
                                _make_req(idx, "cap-1", 1),
                                _make_req(idx, "cap-2", 2),
                                _make_req(idx, "cap-3", 0, main=None),
                            ],
                            immediate_only=True,
                        )
                    # multi-way immediate fork with 2 distinct alt_ordinals succeeds
                    child_ids = run.fork_batch(
                        batch,
                        [
                            _make_req(idx, "child-a", 1, main=0, rec=False),
                            (idx, "child-b", 2, 502, 2, -0.9, 0.4, False, 0),
                        ],
                        immediate_only=True,
                    )
                    assert len(child_ids) == 2
                    # cross-call duplicate (parent_slot, visible_key, alt_ordinal) rejected by Rust
                    with pytest.raises(EngineError, match="Duplicate fork"):
                        run.fork_batch(batch, [_make_req(idx, "dup-cross", 1, main=0)], immediate_only=False)
                elif did_fork and not checked_nested and rid != "parent" and ac >= 2:
                    checked_nested = True
                    with pytest.raises(EngineError, match="ineligible"):
                        run.fork_batch(
                            batch,
                            [(idx, "grandchild", 3, 999, 1, -0.7, 0.5, False, 0)],
                            immediate_only=False,
                        )
            n = len(batch)
            run.submit_batch(batch, [0] * n, [-0.5] * n)
    finally:
        run.close()
    assert did_fork and checked_nested
    assert len(completed) == 3
    by_id = {c.run_id: c for c in completed}
    assert by_id["parent"].failure is None
    assert by_id["parent"].suffix_credit_deltas is None
    for cid in ("child-a", "child-b"):
        assert by_id[cid].failure is None
        assert by_id[cid].step_count == 0
        assert by_id[cid].trajectory is None
        assert by_id[cid].suffix_credit_deltas is not None


@pytest.mark.parametrize("ascension", [0, 10])
def test_return_only_fork_suffix_credit_deltas_match_materialized_credit_arrays(ascension: int) -> None:
    import numpy as np

    from autospire.config import RewardConfig
    from autospire.rollouts.native_steps import materialize_completed_slot
    from autospire.training.critic_credit import CreditStepArrays, step_milestone_rewards_numpy

    vocab = _load_native_vocab()

    def _run_child(record_steps: bool):
        run = NativeRollout.new_batched(
            vocab,
            [("IRONCLAD", f"FORK-EQUIV-A{ascension}", ascension, "parent", 0, 123, True, False)],
            workers=2,
            capacity=2,
            privileged=True,
            max_steps=1500,
            timeout_ms=15_000,
            retries=0,
            scene_depth=5,
        )
        completed = []
        forked = False
        try:
            while True:
                batch, ended, done = run.take_batch(2, 1, 1 << 20, 5000)
                completed.extend(ended)
                if done:
                    break
                if batch is None:
                    continue
                for idx, (rid, pos, ac) in enumerate(
                    zip(batch.run_ids, batch.positions, batch.action_counts, strict=True),
                ):
                    if not forked and rid == "parent" and pos >= 1 and ac >= 2:
                        forked = True
                        run.fork_batch(
                            batch,
                            [(idx, "child", 2, 999, 1, -0.7, 0.6, record_steps, 0)],
                            immediate_only=True,
                        )
                n = len(batch)
                run.submit_batch(batch, [0] * n, [-0.5] * n)
            child = next(c for c in completed if c.run_id == "child")
            if record_steps:
                attempt = materialize_completed_slot(
                    child,
                    engine=run,
                    policy_id="test",
                    privileged=True,
                    audit=False,
                    diagnostic=False,
                    scene_depth=5,
                )
                return child, attempt.run
            return child, None
        finally:
            run.close()

    rec_slot, rec_episode = _run_child(record_steps=True)
    ro_slot, _ = _run_child(record_steps=False)

    assert rec_slot.failure is None and ro_slot.failure is None
    assert rec_slot.suffix_credit_deltas is None
    assert rec_episode is not None and isinstance(rec_episode.critic_credit, CreditStepArrays)
    assert ro_slot.step_count == 0
    assert ro_slot.trajectory is None
    assert ro_slot.materialize_steps() == []

    deltas = ro_slot.suffix_credit_deltas
    assert deltas is not None and len(deltas) == 4
    ro_floor, ro_b1, ro_b2, ro_b3 = deltas
    for arr in (ro_floor, ro_b1, ro_b2, ro_b3):
        assert isinstance(arr, np.ndarray)
        assert arr.dtype == np.int32
        assert arr.ndim == 1
        assert arr.flags.c_contiguous

    rec_credit = rec_episode.critic_credit
    assert len(ro_floor) == len(rec_credit) > 0
    assert np.array_equal(ro_floor, rec_credit.floor_delta)
    assert np.array_equal(ro_b1, rec_credit.act1_boss_delta)
    assert np.array_equal(ro_b2, rec_credit.act2_boss_delta)
    assert np.array_equal(ro_b3, rec_credit.act3_first_boss_delta)
    assert ro_slot.victory == rec_slot.victory
    assert ro_slot.cleared_act3_first_boss == rec_slot.cleared_act3_first_boss
    assert ro_slot.floors == rec_slot.floors
    assert ro_slot.bosses == rec_slot.bosses

    n = len(ro_floor)
    ro_credit = CreditStepArrays(
        in_combat=np.zeros(n, dtype=np.bool_),
        battle=np.zeros(n, dtype=np.int32),
        floor_delta=ro_floor,
        act1_boss_delta=ro_b1,
        act2_boss_delta=ro_b2,
        act3_first_boss_delta=ro_b3,
        floors_so_far=np.zeros(n, dtype=np.int32),
        hp_fraction=np.ones(n, dtype=np.float32),
    )
    reward_cfg = RewardConfig(
        victory_reward=5.0,
        floor_reward=0.1,
        act1_boss_reward=0.5,
        act2_boss_reward=1.0,
        act3_first_boss_reward=1.5,
        progress_scale=1.0,
        pbrs_scale=0.0,
    )
    for gamma in (1.0, 0.99):
        rec_r = step_milestone_rewards_numpy(
            rec_credit,
            victory=bool(rec_slot.victory),
            ascension=ascension,
            config=reward_cfg,
            gamma=gamma,
        )
        ro_r = step_milestone_rewards_numpy(
            ro_credit,
            victory=bool(ro_slot.victory),
            ascension=ascension,
            config=reward_cfg,
            gamma=gamma,
        )
        assert np.array_equal(ro_r, rec_r)


def test_streaming_multiway_return_only_fork_recycling() -> None:
    vocab = _load_native_vocab()
    make_parent = lambda wave: ("IRONCLAD", "PY-STREAM-FORK", 0, f"p-{wave}", 0, 1000 + wave, True, False)  # noqa: E731
    run = NativeRollout.new_batched(
        vocab,
        [make_parent(0)],
        workers=2,
        capacity=3,
        privileged=True,
        max_steps=20,
        timeout_ms=15_000,
        retries=0,
        scene_depth=5,
        streaming=True,
    )
    total_waves = 4
    wave = 0
    wave_forked = False
    wave_done_ids: set[str] = set()
    try:
        while wave < total_waves:
            batch, ended, done = run.take_batch(3, 1, 1 << 20, 50)
            assert not done
            for item in ended:
                wave_done_ids.add(item.run_id)
                if item.run_id.startswith("c-"):
                    assert item.step_count == 0
                    assert item.trajectory is None
                    assert item.failure is not None or item.suffix_credit_deltas is not None
                else:
                    assert item.fork_metadata is None
                    assert item.suffix_credit_deltas is None
            if len(wave_done_ids) == 3:
                wave += 1
                if wave < total_waves:
                    wave_forked = False
                    wave_done_ids.clear()
                    reused = run.enqueue_starts([make_parent(wave)])
                    assert len(reused) == 1 and reused[0] < 3
                continue
            if batch is not None:
                for idx, (rid, ac) in enumerate(zip(batch.run_ids, batch.action_counts, strict=True)):
                    if not wave_forked and rid == f"p-{wave}" and ac >= 3:
                        wave_forked = True
                        child_ids = run.fork_batch(
                            batch,
                            [
                                (idx, f"c-{wave}-a", 1, 2000 + wave, 1, -0.8, 0.4, False, 0),
                                (idx, f"c-{wave}-b", 2, 3000 + wave, 2, -0.9, 0.4, False, 0),
                            ],
                            immediate_only=True,
                        )
                        assert len(child_ids) == 2 and all(cid < 3 for cid in child_ids)
                n = len(batch)
                run.submit_batch(batch, [0] * n, [-0.5] * n)
    finally:
        run.close()

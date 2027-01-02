"""Tests for continuous streaming rollout pool, per-step owner_tag_perm, and bounded arbitrary policy lag."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from autospire.config import ModelConfig, TrainingConfig
from autospire.engine import EngineOptions, RunTarget, load_catalog, probe_start
from autospire.engine.rollout import NativeRollout
from autospire.json_types import JSONObject, JSONValue
from autospire.rollouts import streaming_pool as streaming_pool_mod
from autospire.rollouts.native_steps import RecipeEpisode, _Attempt
from autospire.rollouts.qualification import GroupPlan
from autospire.rollouts.recipe_collection import RecipeCollector, recipe_vocabulary
from autospire.rollouts.streaming_pool import StreamingRolloutPool, WeightEpoch
from autospire.rollouts.trajectory import ArchiveOutcome
from autospire.torch_model.actor_graph import install_actor_weights
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.training.online import train_configured_online
from autospire.training.online_runtime import _OnlineBatch
from autospire.training.publication import TrainingState
from autospire.training.rloo_math import RLOOOptions


def _tiny_model_config() -> ModelConfig:
    return ModelConfig.from_json({
        "width": 64 if torch.cuda.is_available() else 16,
        "heads": 2,
        "sceneLayers": "A",
        "precision": "bfloat16" if torch.cuda.is_available() else "float32",
        "critic": {"layers": 1, "valueMax": 9.5},
    })


def test_per_step_owner_tag_perm_matches_global_encoder_perm_bit_for_bit() -> None:
    """Mixed microbatch with per-step owner_tag_perm + identity encoder matches separate global perms."""
    from test_rloo import _make_group, _tiny_model

    model = _tiny_model(seed=71)
    group = _make_group(model, (1.0, 0.0), actions=((0, 1), (1, 0)))
    step_a = group[0].steps[0]
    step_b = group[1].steps[0]

    n_tags = model.entities.owner_tag_perm.numel()
    gen = torch.Generator(device="cpu").manual_seed(999)
    perm_a = torch.randperm(n_tags, generator=gen, dtype=torch.long)
    perm_b = torch.randperm(n_tags, generator=gen, dtype=torch.long)
    identity = torch.arange(n_tags, dtype=torch.long)

    with torch.no_grad():
        model.entities.set_owner_tag_perm(perm_a)
        ref_a = model.training_batch_losses((((step_a,), (0,), (True,)),))
        model.entities.set_owner_tag_perm(perm_b)
        ref_b = model.training_batch_losses((((step_b,), (0,), (True,)),))

        # Now stamp per-step permutations and run BOTH in a single mixed microbatch under identity perm.
        object.__setattr__(step_a, "owner_tag_perm", perm_a.numpy().astype(np.int32))
        object.__setattr__(step_b, "owner_tag_perm", perm_b.numpy().astype(np.int32))
        model.entities.set_owner_tag_perm(identity)
        mixed = model.training_batch_losses((((step_a, step_b), (0, 1), (True, True)),))

    torch.testing.assert_close(mixed.log_probs[0], ref_a.log_probs[0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(mixed.log_probs[1], ref_b.log_probs[0], atol=1e-6, rtol=1e-6)
    assert mixed.all_log_probs is not None and ref_a.all_log_probs is not None and ref_b.all_log_probs is not None
    torch.testing.assert_close(mixed.all_log_probs[0], ref_a.all_log_probs[0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(mixed.all_log_probs[1], ref_b.all_log_probs[0], atol=1e-6, rtol=1e-6)


def test_native_rollout_streaming_recycles_slots_via_enqueue_starts() -> None:
    catalog = load_catalog(Path("vendor/spire-sim"))
    make_start = lambda i: ("Ironclad", f"PY-STREAM-{i}", 0, f"run-{i}", 0, 100 + i, True, False)  # noqa: E731
    engine = NativeRollout.new_batched(
        catalog,
        [make_start(0), make_start(1)],
        workers=2,
        privileged=False,
        timeout_ms=15_000,
        max_steps=12,
        retries=0,
        capacity=2,
        streaming=True,
    )
    completed: list[str] = []
    next_id = 2
    try:
        while len(completed) < 5:
            batch, ended, done = engine.take_batch(2, 1, 1 << 20, 50)
            assert not done
            if ended:
                refills = []
                for item in ended:
                    completed.append(str(item.run_id))
                    if next_id < 5:
                        refills.append(make_start(next_id))
                        next_id += 1
                if refills:
                    reused = engine.enqueue_starts(refills)
                    assert all(slot_id < 2 for slot_id in reused)
            if batch is not None:
                n = len(batch)
                engine.submit_batch(batch, [0] * n, [-0.5] * n)
    finally:
        engine.close()
    assert len(completed) == 5


def test_online_batch_prepare_commit_filters_stale_episodes_under_streaming_lag(tmp_path: Path) -> None:
    from autospire.training._support import PolicyVersion

    batch = _OnlineBatch(
        behavior=PolicyVersion(completed_rounds=0, optimizer_updates=0, policy_id="sess:0"),
        attempt=tmp_path,
        started=0.0,
        ready=1.0,
        summary={},
        batching={},
        scene_compile={},
        groups=cast(Any, [[SimpleNamespace()], [SimpleNamespace()], [SimpleNamespace()]]),
        sources=["ep-stale", "ep-mid", "ep-fresh"],
        precomputed="cached-work",
        run_min_updates={"ep-stale": 0, "ep-mid": 16, "ep-fresh": 24},
        mean_step_updates=20.0,
        per_step_owner_tag_perm=True,
    )
    state = TrainingState(
        version=PolicyVersion(completed_rounds=4, optimizer_updates=32, policy_id="sess:32"),
        ready=None,
        evaluated_round=0,
    )
    opts = RLOOOptions(ppo_epochs=1, update_minibatches=8)

    # max_round_lag=3 -> max_update_lag = 24. ep-stale has lag 32 > 24 and must be dropped.
    off_policy, _ = batch.prepare_commit(5, state, opts, max_round_lag=3)
    assert off_policy is True
    assert batch.sources == ["ep-mid", "ep-fresh"]
    assert len(batch.groups) == 2
    assert batch.precomputed is None
    assert batch.summary["stale_dropped_runs"] == 1
    assert batch.summary["max_policy_lag_updates"] == 16
    assert batch.summary["mean_policy_lag_updates"] == pytest.approx(12.0)


def test_streaming_pool_pause_resume_refresh_weights_and_extracts_critic_values(tmp_path: Path) -> None:
    async def _run() -> None:
        engine_opts = EngineOptions(fork=Path("vendor/spire-sim"), character="Ironclad", timeout=15.0)
        model_cfg = _tiny_model_config()
        async with RecipeCollector(engine_opts, concurrency=4, critic_inputs=True) as collector:
            catalog = await collector.load_catalog()
            vocabulary = recipe_vocabulary(catalog)
            _, critic_move_count = await collector.bind_critic_vocabulary(vocabulary)
            learner_model = recipe_policy(
                vocabulary.table_size, model_cfg, critic_move_count=critic_move_count, device="cpu",
            )

            def make_actor_model():
                return recipe_policy(
                    vocabulary.table_size, model_cfg, critic_move_count=critic_move_count, device="cpu",
                )

            counter = 0

            def plan_factory(count: int) -> list[GroupPlan]:
                nonlocal counter
                out: list[GroupPlan] = []
                for _ in range(count):
                    counter += 1
                    out.append(GroupPlan.create(
                        probe_start(engine_opts, f"SP-{counter}", target=RunTarget("Ironclad", 0)),
                        policy_id="p:0", group_size=1, policy_seed=42,
                    ))
                return out

            n_tags = learner_model.entities.owner_tag_perm.numel()
            perm0 = np.arange(n_tags, dtype=np.int32)
            perm1 = np.arange(n_tags, dtype=np.int32)[::-1].copy()

            async with RecipeActor(
                make_actor_model, width=4, concurrency=4, wait_seconds=0.005, work_limit=65536,
            ) as actor:
                await actor.run(lambda: install_actor_weights(actor.model, learner_model))
                async with StreamingRolloutPool(
                    collector=collector,
                    vocabulary=vocabulary,
                    actor=actor,
                    plan_factory=plan_factory,
                    capacity=4,
                    decision_budget=500,
                    privileged=True,
                    audit=False,
                    initial_epoch=WeightEpoch(0, "p:0", 0, perm0),
                    retries=0,
                ) as pool:
                    batch1 = await pool.take_round_batch(target_groups=4, output=tmp_path / "r1")
                    assert len(batch1.groups) == 4
                    assert batch1.sampled_critic_values

                    await pool.pause()
                    pool.resume()

                    # Mutate learner weights slightly and refresh streaming Actor with perm1.
                    with torch.no_grad():
                        for p in learner_model.parameters():
                            p.add_(0.01)
                            break
                    await pool.refresh_weights(
                        lambda: install_actor_weights(
                            actor.model, learner_model, owner_tag_perm=torch.from_numpy(perm1).long(),
                        ),
                        policy_id="p:8",
                        optimizer_updates=8,
                        owner_tag_perm=perm1,
                    )

                    batch2 = await pool.take_round_batch(target_groups=4, output=tmp_path / "r2")
                    assert len(batch2.groups) == 4
                    assert batch2.sampled_critic_values
                    # Every step in batch2 must have a non-None owner_tag_perm stamped.
                    stamped = [
                        step.owner_tag_perm
                        for group in batch2.groups
                        for ep in group.episodes
                        if ep is not None
                        for step in ep.steps
                    ]
                    assert stamped and all(p is not None for p in stamped)
                    assert batch2.max_step_updates == 8

    asyncio.run(_run())


def test_online_training_streaming_mode_end_to_end_with_periodic_eval(tmp_path: Path) -> None:
    model_cfg = _tiny_model_config()
    fields: JSONObject = {
        "rounds": 4,
        "groupsPerRound": 4,
        "groupSize": 1,
        "trainingSeed": 1234,
        "checkpointEveryRounds": 4,
        "asyncPipelineLag": 3,
        "rolloutConcurrency": 4,
        "rolloutBatchSize": 4,
        "rolloutCharacters": ["Ironclad"],
        "rolloutAscensions": {"Ironclad": 0},
        "learningRate": 0.001,
        "updateMinibatches": 2,
        "ppoEpochs": 1,
        "trainingMemoryBudgetMiB": 512,
        "engine": {
            "fork": "vendor/spire-sim",
            "character": "Ironclad",
            "decisionBudget": 500,
            "timeoutSeconds": 15.0,
        },
        "evaluation": {
            "everyRounds": 2,
            "greedy": True,
            "seeds": ["EV-1", "EV-2"],
        },
    }
    train_cfg = TrainingConfig.from_json(fields)
    exp = tmp_path / "streaming-e2e"
    events: list[JSONValue] = []
    asyncio.run(train_configured_online(model_cfg, train_cfg, exp, emit=events.append))

    started = [e for e in events if isinstance(e, dict) and e.get("type") == "rloo_started"]
    commits = [e for e in events if isinstance(e, dict) and e.get("type") == "rloo_round_committed"]
    evals = [e for e in events if isinstance(e, dict) and e.get("type") == "rloo_evaluation_summary"]
    completed = [e for e in events if isinstance(e, dict) and e.get("type") == "rloo_completed"]

    assert started and started[0]["async_pipeline_lag"] == 3
    assert [c["round"] for c in commits] == [1, 2, 3, 4]
    assert [e["round"] for e in evals] == [2, 4]
    assert len(completed) == 1
    for c in commits:
        summary = c["summary"]
        assert isinstance(summary, dict)
        assert "stale_dropped_runs" in summary
        assert "max_policy_lag_updates" in summary
        assert "mean_policy_lag_updates" in summary


# ---------------------------------------------------------------------------
# Deterministic streaming_pool & max_lag regression harness
# ---------------------------------------------------------------------------


class _FakeStep:
    def __init__(self, visible_key: int) -> None:
        self.visible_key = visible_key
        self.owner_tag_perm: np.ndarray | None = None


class _FakeNativeEngine:
    def __init__(self, initial_starts: list[tuple[Any, ...]]) -> None:
        self._lock = Lock()
        self.active_run_ids: list[str] = [str(s[3]) for s in initial_starts]
        self.stopped = Event()
        self.closed = False
        self.enqueued_batches: list[int] = []

    def pop_one_ended(self) -> SimpleNamespace | None:
        with self._lock:
            if not self.active_run_ids:
                return None
            run_id = self.active_run_ids.pop(0)
            return SimpleNamespace(run_id=run_id, retry_reason=None)

    def enqueue_starts(self, starts: list[tuple[Any, ...]], *, prefixes: Any = None) -> list[int]:
        with self._lock:
            self.enqueued_batches.append(len(starts))
            for s in starts:
                self.active_run_ids.append(str(s[3]))
            return list(range(len(starts)))

    def stats(self) -> dict[str, int]:
        return {"enqueued": sum(self.enqueued_batches)}

    def stop(self) -> None:
        self.stopped.set()

    def close(self) -> None:
        self.closed = True


class _FakeCollector:
    def __init__(self, executor: ThreadPoolExecutor) -> None:
        self._host_executor = executor
        self.options = SimpleNamespace(timeout=5.0)

    async def load_catalog(self) -> None:
        return None

    async def bind_critic_vocabulary(self, _vocab: Any) -> tuple[str, int]:
        return "fake-critic-vocab", 4


class _FakeActor:
    def __init__(
        self,
        *,
        drive_fn: Any,
        batch_width: int = 4,
    ) -> None:
        self._drive_fn = drive_fn
        self.batch_width = batch_width
        self.model = SimpleNamespace(
            noncombat_map_depth=2,
            scene_compile_metrics=lambda: {"compiled": 1},
        )
        self._lock = Lock()
        self.current_epoch = 0
        self.step_epochs: dict[int, int] = {}
        self.tracking_active = False
        self.critic_active = False
        self.drain_calls = 0
        self.sync_calls = 0

    def reset_metrics(self) -> None:
        return None

    def metrics(self) -> JSONObject:
        return {"batches": 1}

    def begin_streaming_tracking(self, epoch: int) -> None:
        with self._lock:
            self.current_epoch = epoch
            self.tracking_active = True

    def stop_streaming_tracking(self) -> None:
        with self._lock:
            self.tracking_active = False

    def set_weight_epoch(self, epoch: int) -> None:
        with self._lock:
            self.current_epoch = epoch

    def begin_critic_recording(self) -> None:
        self.critic_active = True

    def stop_critic_recording(self) -> None:
        self.critic_active = False

    def drain_critic_inflight(self) -> None:
        self.drain_calls += 1

    def sync_critic_after_weight_update(self) -> None:
        self.sync_calls += 1

    def extract_critic_values(self, visible_keys: list[int]) -> dict[int, tuple[float, float]]:
        return {k: (0.5, 0.5) for k in visible_keys}

    def extract_step_epochs(self, visible_keys: list[int]) -> dict[int, int]:
        with self._lock:
            return {k: self.step_epochs.pop(k) for k in visible_keys if k in self.step_epochs}

    async def run(self, fn: Any) -> Any:
        return fn()

    def drive_native_rollout(
        self,
        engine: _FakeNativeEngine,
        *,
        on_ended: Any,
        max_width: int,
        scene_depth: int,
        read_logps: bool,
        should_pause: Any,
    ) -> None:
        self._drive_fn(self, engine, on_ended, should_pause)


def _make_fake_plan_factory() -> Any:
    counter = 0
    lock = Lock()
    opts = EngineOptions(fork=Path("vendor/spire-sim"), character="Ironclad", timeout=5.0)

    def _factory(count: int) -> list[GroupPlan]:
        nonlocal counter
        plans: list[GroupPlan] = []
        with lock:
            for _ in range(count):
                counter += 1
                plans.append(GroupPlan.create(
                    probe_start(opts, f"MOCK-{counter}", target=RunTarget("Ironclad", 0)),
                    policy_id="p:0",
                    group_size=1,
                    policy_seed=counter,
                ))
        return plans

    return _factory


def _fake_vocab() -> Any:
    return SimpleNamespace(message=SimpleNamespace(vocabulary_id="fake-vocab"))


def test_streaming_pool_backpressure_throttles_and_releases_without_sawtooth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backpressure halts driving when completed queue hits cap and releases immediately on take/refresh."""
    key_counter = 0
    key_lock = Lock()
    drive_steps = 0
    backpressure_hits = Event()
    resumed_after_take = Event()
    post_take_watch = Event()
    engines: list[_FakeNativeEngine] = []

    def _new_batched(_vocab: Any, starts: list[tuple[Any, ...]], **_kwargs: Any) -> _FakeNativeEngine:
        eng = _FakeNativeEngine(starts)
        engines.append(eng)
        return eng

    monkeypatch.setattr(streaming_pool_mod.NativeRollout, "new_batched", staticmethod(_new_batched))

    def _materialize(item: Any, *, policy_id: str, **_kwargs: Any) -> _Attempt:
        nonlocal key_counter
        with key_lock:
            key_counter += 1
            k1 = key_counter
            key_counter += 1
            k2 = key_counter
        steps = (_FakeStep(k1), _FakeStep(k2))
        ep = RecipeEpisode(
            run_id=str(item.run_id),
            steps=cast(Any, steps),
            behavior_logps=(-0.4, -0.3),
            outcome=ArchiveOutcome(result="defeat", source="mock"),
            progress=None,
            ascension=0,
            policy_id=policy_id,
        )
        return _Attempt(row={"stop": "terminal", "failure": None}, run=ep)

    monkeypatch.setattr(streaming_pool_mod, "materialize_completed_slot", _materialize)

    def _drive(actor: _FakeActor, engine: _FakeNativeEngine, on_ended: Any, should_pause: Any) -> None:
        nonlocal drive_steps
        while not engine.stopped.is_set():
            if should_pause():
                backpressure_hits.set()
                return
            item = engine.pop_one_ended()
            if item is None:
                return
            drive_steps += 1
            if post_take_watch.is_set():
                resumed_after_take.set()
            # Stamp upcoming keys with current epoch before materializing.
            with actor._lock:
                epoch_now = actor.current_epoch
            with key_lock:
                base = key_counter
            with actor._lock:
                for offset in range(1, 5):
                    actor.step_epochs.setdefault(base + offset, epoch_now)
            on_ended([item])
            # Yield briefly so executor materialization can update _completed and trip backpressure.
            engine.stopped.wait(0.002)

    async def _run() -> None:
        with ThreadPoolExecutor(max_workers=2) as executor:
            actor = _FakeActor(drive_fn=_drive, batch_width=2)
            perm0 = np.array([0, 1, 2, 3], dtype=np.int32)
            async with StreamingRolloutPool(
                collector=cast(Any, _FakeCollector(executor)),
                vocabulary=_fake_vocab(),
                actor=cast(Any, actor),
                plan_factory=_make_fake_plan_factory(),
                capacity=2,
                decision_budget=50,
                privileged=True,
                audit=False,
                initial_epoch=WeightEpoch(0, "p:0", 0, perm0),
                retries=0,
                max_buffered_completed=2,
            ) as pool:
                # 1. Wait for completion queue to fill to capacity=2 and trigger backpressure.
                for _ in range(200):
                    if not pool._backpressure_event.is_set() and backpressure_hits.is_set():
                        break
                    await asyncio.sleep(0.005)
                assert not pool._backpressure_event.is_set(), "Backpressure must clear event once buffer is full"
                assert len(pool._completed) >= 2
                steps_at_throttle = drive_steps
                await asyncio.sleep(0.03)
                assert drive_steps == steps_at_throttle, "Drive loop must stay paused while backpressured"

                # 2. pause() while backpressured must NOT deadlock, and resume() while still full keeps backpressure.
                await asyncio.wait_for(pool.pause(), timeout=1.0)
                assert pool._paused is True
                pool.resume()
                assert pool._paused is False
                assert not pool._backpressure_event.is_set()

                # 3. Taking a round batch must immediately release backpressure and resume driving.
                post_take_watch.set()
                batch1 = await asyncio.wait_for(
                    pool.take_round_batch(target_groups=2, output=tmp_path / "r1"),
                    timeout=2.0,
                )
                assert len(batch1.groups) == 2
                assert pool._backpressure_event.is_set() or resumed_after_take.is_set()
                assert await asyncio.to_thread(resumed_after_take.wait, 1.0), "Drive loop must resume after take_round_batch"

                # 4. Run consecutive odd/even rounds interleaved with refresh_weights (no sawtooth stall).
                for round_idx in range(2, 5):
                    perm = np.roll(perm0, round_idx).astype(np.int32)
                    updates = round_idx * 8
                    await asyncio.wait_for(
                        pool.refresh_weights(
                            lambda: None,
                            policy_id=f"p:{updates}",
                            optimizer_updates=updates,
                            owner_tag_perm=perm,
                        ),
                        timeout=1.0,
                    )
                    batch = await asyncio.wait_for(
                        pool.take_round_batch(target_groups=2, output=tmp_path / f"r{round_idx}"),
                        timeout=2.0,
                    )
                    assert len(batch.groups) == 2
                    assert batch.sampled_critic_values
                    assert batch.min_step_updates <= batch.max_step_updates
                    assert batch.behavior_optimizer_updates == batch.min_step_updates
                    # Every materialized step receives an owner_tag_perm array from its weight epoch.
                    for grp in batch.groups:
                        for ep in grp.episodes:
                            assert ep is not None
                            for step in ep.steps:
                                assert step.owner_tag_perm is not None

            assert engines and engines[0].closed is True
            assert actor.tracking_active is False
            assert actor.critic_active is False

    asyncio.run(_run())


def test_online_batch_prepare_commit_max_lag_boundaries_and_eviction(tmp_path: Path) -> None:
    """Verify lag-1 strict bounds, exact max_lag boundary keep/drop, all-fresh, all-stale, and fallback."""
    from autospire.training._support import PolicyVersion

    opts = RLOOOptions(ppo_epochs=2, update_minibatches=4)  # steps_per_round = 8

    def _make_batch(
        *,
        behavior_updates: int,
        behavior_rounds: int,
        run_min_updates: dict[str, int] | None,
        mean_step_updates: float | None = None,
    ) -> _OnlineBatch:
        sources = list(run_min_updates.keys()) if run_min_updates is not None else ["ep-a", "ep-b"]
        return _OnlineBatch(
            behavior=PolicyVersion(
                completed_rounds=behavior_rounds,
                optimizer_updates=behavior_updates,
                policy_id=f"s:{behavior_updates}",
            ),
            attempt=tmp_path,
            started=0.0,
            ready=1.0,
            summary={},
            batching={},
            scene_compile={},
            groups=cast(Any, [[SimpleNamespace()] for _ in sources]),
            sources=sources,
            precomputed="cached",
            run_min_updates=run_min_updates,
            mean_step_updates=mean_step_updates,
            per_step_owner_tag_perm=True,
        )

    # 1. max_round_lag == 1: exact boundary passes, +1 or negative raises.
    state_lag1 = TrainingState(
        version=PolicyVersion(completed_rounds=1, optimizer_updates=8, policy_id="s:8"),
        ready=None,
        evaluated_round=0,
    )
    off, _ = _make_batch(behavior_updates=0, behavior_rounds=0, run_min_updates=None).prepare_commit(
        2, state_lag1, opts, max_round_lag=1,
    )
    assert off is True
    off0, _ = _make_batch(behavior_updates=8, behavior_rounds=1, run_min_updates=None).prepare_commit(
        2, state_lag1, opts, max_round_lag=1,
    )
    assert off0 is False
    with pytest.raises(ValueError, match="lag-1 pipeline bounds"):
        _make_batch(behavior_updates=0, behavior_rounds=0, run_min_updates=None).prepare_commit(
            2,
            TrainingState(
                version=PolicyVersion(completed_rounds=1, optimizer_updates=9, policy_id="s:9"),
                ready=None,
                evaluated_round=0,
            ),
            opts,
            max_round_lag=1,
        )
    with pytest.raises(ValueError, match="lag-1 pipeline bounds"):
        _make_batch(behavior_updates=0, behavior_rounds=0, run_min_updates=None).prepare_commit(
            2,
            TrainingState(
                version=PolicyVersion(completed_rounds=2, optimizer_updates=8, policy_id="s:8"),
                ready=None,
                evaluated_round=0,
            ),
            opts,
            max_round_lag=1,
        )

    # 2. max_round_lag == 3 -> max_update_lag = 24: lag==24 kept, lag==25 dropped, precomputed cleared.
    state_cur = TrainingState(
        version=PolicyVersion(completed_rounds=5, optimizer_updates=40, policy_id="s:40"),
        ready=None,
        evaluated_round=0,
    )
    boundary_batch = _make_batch(
        behavior_updates=15,
        behavior_rounds=2,
        run_min_updates={"ep-drop-25": 15, "ep-keep-24": 16, "ep-fresh-0": 40},
        mean_step_updates=28.0,
    )
    off_b, _ = boundary_batch.prepare_commit(6, state_cur, opts, max_round_lag=3)
    assert off_b is True
    assert boundary_batch.sources == ["ep-keep-24", "ep-fresh-0"]
    assert len(boundary_batch.groups) == 2
    assert boundary_batch.precomputed is None
    assert boundary_batch.summary["stale_dropped_runs"] == 1
    assert boundary_batch.summary["max_policy_lag_updates"] == 24
    assert boundary_batch.summary["mean_policy_lag_updates"] == pytest.approx(12.0)

    # 3. All-fresh batch keeps precomputed and reports off_policy=False.
    fresh_batch = _make_batch(
        behavior_updates=40,
        behavior_rounds=5,
        run_min_updates={"ep-1": 40, "ep-2": 40},
        mean_step_updates=40.0,
    )
    off_f, _ = fresh_batch.prepare_commit(6, state_cur, opts, max_round_lag=3)
    assert off_f is False
    assert fresh_batch.precomputed == "cached"
    assert fresh_batch.summary["stale_dropped_runs"] == 0
    assert fresh_batch.summary["max_policy_lag_updates"] == 0

    # 4. All-stale batch never drops the entire round (keeps all episodes and reports true lag).
    all_stale = _make_batch(
        behavior_updates=0,
        behavior_rounds=0,
        run_min_updates={"ep-old-1": 0, "ep-old-2": 8},
        mean_step_updates=4.0,
    )
    off_s, _ = all_stale.prepare_commit(6, state_cur, opts, max_round_lag=3)
    assert off_s is True
    assert all_stale.sources == ["ep-old-1", "ep-old-2"]
    assert all_stale.precomputed == "cached"
    assert all_stale.summary["stale_dropped_runs"] == 0
    assert all_stale.summary["max_policy_lag_updates"] == 40
    assert all_stale.summary["mean_policy_lag_updates"] == pytest.approx(36.0)

    # 5. Streaming fallback without run_min_updates checks exact max_update_lag boundary.
    ok_fallback = _make_batch(behavior_updates=16, behavior_rounds=2, run_min_updates=None)
    assert ok_fallback.prepare_commit(6, state_cur, opts, max_round_lag=3)[0] is True
    with pytest.raises(ValueError, match="streaming pipeline bounds"):
        _make_batch(behavior_updates=15, behavior_rounds=2, run_min_updates=None).prepare_commit(
            6, state_cur, opts, max_round_lag=3,
        )


def test_streaming_pool_drive_thread_exception_propagates_and_closes_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An uncaught exception in the background drive thread wakes take_round_batch and drains cleanly."""
    trigger = Event()
    engines: list[_FakeNativeEngine] = []

    def _new_batched(_vocab: Any, starts: list[tuple[Any, ...]], **_kwargs: Any) -> _FakeNativeEngine:
        eng = _FakeNativeEngine(starts)
        engines.append(eng)
        return eng

    monkeypatch.setattr(streaming_pool_mod.NativeRollout, "new_batched", staticmethod(_new_batched))

    def _failing_drive(_actor: _FakeActor, _engine: _FakeNativeEngine, _on_ended: Any, _should_pause: Any) -> None:
        trigger.wait(2.0)
        raise RuntimeError("simulated drive-thread gpu fault")

    async def _run() -> None:
        with ThreadPoolExecutor(max_workers=2) as executor:
            actor = _FakeActor(drive_fn=_failing_drive)
            pool = StreamingRolloutPool(
                collector=cast(Any, _FakeCollector(executor)),
                vocabulary=_fake_vocab(),
                actor=cast(Any, actor),
                plan_factory=_make_fake_plan_factory(),
                capacity=2,
                decision_budget=50,
                privileged=False,
                audit=False,
                initial_epoch=WeightEpoch(0, "p:0", 0, None),
                retries=0,
            )
            async with pool:
                wait_task = asyncio.create_task(pool.take_round_batch(target_groups=2, output=tmp_path / "r1"))
                await asyncio.sleep(0.01)
                trigger.set()
                with pytest.raises(RuntimeError, match="simulated drive-thread gpu fault"):
                    await asyncio.wait_for(wait_task, timeout=2.0)

                # Subsequent calls immediately re-raise and pause() is a safe no-op.
                with pytest.raises(RuntimeError, match="simulated drive-thread gpu fault"):
                    await pool.take_round_batch(target_groups=1, output=tmp_path / "r2")
                await asyncio.wait_for(pool.pause(), timeout=1.0)
                assert engines[0].stopped.is_set()

            assert pool._drive_thread is None
            assert pool._engine is None
            assert not pool._completed and not pool._active_plans
            assert engines[0].closed is True
            assert actor.tracking_active is False

    asyncio.run(_run())


def test_streaming_pool_materialize_worker_exception_propagates_and_drains_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exception inside a ThreadPoolExecutor materialization worker propagates with no hang or leak."""
    engines: list[_FakeNativeEngine] = []

    def _new_batched(_vocab: Any, starts: list[tuple[Any, ...]], **_kwargs: Any) -> _FakeNativeEngine:
        eng = _FakeNativeEngine(starts)
        engines.append(eng)
        return eng

    monkeypatch.setattr(streaming_pool_mod.NativeRollout, "new_batched", staticmethod(_new_batched))

    def _bad_materialize(*_args: Any, **_kwargs: Any) -> _Attempt:
        raise ValueError("corrupt native trajectory payload")

    monkeypatch.setattr(streaming_pool_mod, "materialize_completed_slot", _bad_materialize)

    def _drive(_actor: _FakeActor, engine: _FakeNativeEngine, on_ended: Any, should_pause: Any) -> None:
        if should_pause():
            return
        item = engine.pop_one_ended()
        if item is not None:
            on_ended([item])
        engine.stopped.wait(2.0)

    async def _run() -> None:
        with ThreadPoolExecutor(max_workers=2) as executor:
            actor = _FakeActor(drive_fn=_drive)
            pool = StreamingRolloutPool(
                collector=cast(Any, _FakeCollector(executor)),
                vocabulary=_fake_vocab(),
                actor=cast(Any, actor),
                plan_factory=_make_fake_plan_factory(),
                capacity=2,
                decision_budget=50,
                privileged=False,
                audit=False,
                initial_epoch=WeightEpoch(0, "p:0", 0, None),
                retries=0,
            )
            async with pool:
                with pytest.raises(ValueError, match="corrupt native trajectory payload"):
                    await asyncio.wait_for(
                        pool.take_round_batch(target_groups=2, output=tmp_path / "r1"),
                        timeout=2.0,
                    )

            assert pool._drive_thread is None
            assert pool._engine is None
            assert not pool._mat_futures
            assert not pool._completed and not pool._active_plans
            assert engines[0].closed is True
            assert actor.tracking_active is False

    asyncio.run(_run())


def test_streaming_pool_close_while_paused_drains_inflight_materialization_without_hang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing while paused and with an in-flight materialization future exits cleanly with zero leaks."""
    mat_started = Event()
    mat_release = Event()
    mat_finished = Event()
    engines: list[_FakeNativeEngine] = []

    def _new_batched(_vocab: Any, starts: list[tuple[Any, ...]], **_kwargs: Any) -> _FakeNativeEngine:
        eng = _FakeNativeEngine(starts)
        engines.append(eng)
        return eng

    monkeypatch.setattr(streaming_pool_mod.NativeRollout, "new_batched", staticmethod(_new_batched))

    def _slow_materialize(item: Any, *, policy_id: str, **_kwargs: Any) -> _Attempt:
        mat_started.set()
        mat_release.wait(2.0)
        mat_finished.set()
        ep = RecipeEpisode(
            run_id=str(item.run_id),
            steps=(),
            behavior_logps=(),
            outcome=ArchiveOutcome(result="defeat", source="mock"),
            progress=None,
            ascension=0,
            policy_id=policy_id,
        )
        return _Attempt(row={"stop": "terminal", "failure": None}, run=ep)

    monkeypatch.setattr(streaming_pool_mod, "materialize_completed_slot", _slow_materialize)

    emitted = Event()

    def _drive(_actor: _FakeActor, engine: _FakeNativeEngine, on_ended: Any, should_pause: Any) -> None:
        if not emitted.is_set() and not should_pause():
            item = engine.pop_one_ended()
            if item is not None:
                emitted.set()
                on_ended([item])
        engine.stopped.wait(0.01)

    async def _run() -> None:
        with ThreadPoolExecutor(max_workers=2) as executor:
            actor = _FakeActor(drive_fn=_drive)
            pool = StreamingRolloutPool(
                collector=cast(Any, _FakeCollector(executor)),
                vocabulary=_fake_vocab(),
                actor=cast(Any, actor),
                plan_factory=_make_fake_plan_factory(),
                capacity=2,
                decision_budget=50,
                privileged=True,
                audit=False,
                initial_epoch=WeightEpoch(0, "p:0", 0, None),
                retries=0,
            )
            await pool.__aenter__()
            assert await asyncio.to_thread(mat_started.wait, 2.0)
            await asyncio.wait_for(pool.pause(), timeout=1.0)
            assert pool._paused is True

            close_task = asyncio.create_task(pool.close())
            await asyncio.sleep(0.02)
            assert not close_task.done(), "close() should drain in-flight materialization future before returning"
            mat_release.set()
            await asyncio.wait_for(close_task, timeout=2.0)

            assert mat_finished.is_set()
            assert pool._drive_thread is None
            assert pool._engine is None
            assert not pool._completed and not pool._active_plans
            assert engines[0].closed is True
            assert actor.tracking_active is False
            assert actor.critic_active is False

    asyncio.run(_run())


@pytest.mark.parametrize("max_branches", [2, 3])
def test_online_training_streaming_ytree_kway_end_to_end(tmp_path: Path, max_branches: int) -> None:
    """Real native multi-round streaming Y-Tree K-way forking (K=2 and K=3) + train_rloo + diagnostics."""
    model_cfg = _tiny_model_config()
    fields: JSONObject = {
        "rounds": 3,
        "groupsPerRound": 4,
        "groupSize": 1,
        "trainingSeed": 2025 + max_branches,
        "checkpointEveryRounds": 3,
        "asyncPipelineLag": 3,
        "rolloutConcurrency": 4,
        "rolloutBatchSize": 4,
        "rolloutCharacters": ["Ironclad"],
        "rolloutAscensions": {"Ironclad": 0},
        "learningRate": 0.001,
        "updateMinibatches": 2,
        "ppoEpochs": 1,
        "trainingMemoryBudgetMiB": 512,
        "forking": {
            "enabled": True,
            "maxBranches": max_branches,
            "minActionProb": 0.01,
            "maxTop1Prob": 0.99,
            "minEntropy": 0.0,
            "minFloor": 0,
            "maxAct": 3,
            "sceneWeights": {
                "combat": 0.5,
                "card_select": 0.8,
                "map": 0.8,
                "meta": 0.5,
            },
            "maxForkBudgetFraction": 0.75,
            "maxFamilyLagRounds": 4,
        },
        "engine": {
            "fork": "vendor/spire-sim",
            "character": "Ironclad",
            "decisionBudget": 500,
            "timeoutSeconds": 15.0,
        },
    }
    train_cfg = TrainingConfig.from_json(fields)
    exp = tmp_path / f"streaming-ytree-k{max_branches}"
    events: list[JSONValue] = []
    asyncio.run(train_configured_online(model_cfg, train_cfg, exp, emit=events.append))

    commits = [e for e in events if isinstance(e, dict) and e.get("type") == "rloo_round_committed"]
    assert [c["round"] for c in commits] == [1, 2, 3]
    total_fork_steps = 0
    observed_mean_ks: list[float] = []
    for c in commits:
        summary = c["summary"]
        assert isinstance(summary, dict)
        # Main-line root counts must NEVER be inflated by fork_child slots.
        assert summary["planned_runs"] == 4
        assert summary["valid_runs"] == 4
        for diag_key in (
            "fork_steps",
            "fork_trigger_rate",
            "fork_mean_k",
            "fork_family_fallback_rate",
            "fork_intra_family_epoch_span",
            "fork_prefix_replay_cpu_ms",
            "fork_macro_critic_pair_accuracy",
            "fork_macro_critic_mae",
            "fork_fallback_breakdown",
        ):
            assert diag_key in summary
        fork_steps_val = summary["fork_steps"]
        assert isinstance(fork_steps_val, int)
        total_fork_steps += fork_steps_val
        mean_k = summary["fork_mean_k"]
        if isinstance(mean_k, (int, float)):
            observed_mean_ks.append(float(mean_k))
    assert total_fork_steps > 0, f"Expected paired Y-Tree fork steps for K={max_branches}"
    assert observed_mean_ks
    if max_branches == 3:
        assert max(observed_mean_ks) > 2.0, f"Expected K=3 branches to trigger, got mean_ks={observed_mean_ks}"


def test_streaming_pool_ytree_capacity_ledger_and_zero_critic_leak(tmp_path: Path) -> None:
    """Real native pool enforces in_flight <= capacity + fork_reserve and skips fork_child Critic values."""
    from autospire.config import ForkingConfig, RewardConfig

    async def _run() -> None:
        engine_opts = EngineOptions(fork=Path("vendor/spire-sim"), character="Ironclad", timeout=15.0)
        model_cfg = _tiny_model_config()
        fork_cfg = ForkingConfig(
            enabled=True,
            max_branches=3,
            min_action_prob=0.01,
            max_top1_prob=0.99,
            min_entropy=0.0,
            min_floor=0,
            max_act=3,
            scene_weights={"combat": 0.6, "card_select": 0.9, "map": 0.9, "meta": 0.6},
            max_fork_budget_fraction=0.5,
            max_family_lag_rounds=4,
        )
        async with RecipeCollector(engine_opts, concurrency=4, critic_inputs=True) as collector:
            catalog = await collector.load_catalog()
            vocabulary = recipe_vocabulary(catalog)
            _, critic_move_count = await collector.bind_critic_vocabulary(vocabulary)
            learner_model = recipe_policy(
                vocabulary.table_size, model_cfg, critic_move_count=critic_move_count, device="cpu",
            )

            def make_actor_model():
                return recipe_policy(
                    vocabulary.table_size, model_cfg, critic_move_count=critic_move_count, device="cpu",
                )

            counter = 0

            def plan_factory(count: int) -> list[GroupPlan]:
                nonlocal counter
                out: list[GroupPlan] = []
                for _ in range(count):
                    counter += 1
                    out.append(GroupPlan.create(
                        probe_start(engine_opts, f"YPOOL-{counter}", target=RunTarget("Ironclad", 0)),
                        policy_id="p:0", group_size=1, policy_seed=100 + counter,
                    ))
                return out

            n_tags = learner_model.entities.owner_tag_perm.numel()
            perm0 = np.arange(n_tags, dtype=np.int32)
            async with RecipeActor(
                make_actor_model, width=4, concurrency=4, wait_seconds=0.005, work_limit=65536,
            ) as actor:
                await actor.run(lambda: install_actor_weights(actor.model, learner_model))
                async with StreamingRolloutPool(
                    collector=collector,
                    vocabulary=vocabulary,
                    actor=actor,
                    plan_factory=plan_factory,
                    capacity=4,
                    decision_budget=500,
                    privileged=True,
                    audit=False,
                    initial_epoch=WeightEpoch(0, "p:0", 0, perm0),
                    retries=0,
                    forking=fork_cfg,
                    reward_config=RewardConfig(),
                    gamma=1.0,
                    training_seed=99,
                ) as pool:
                    assert pool.fork_reserve == 2
                    assert pool.native_capacity == 6
                    buf = pool.family_buffer
                    assert buf is not None

                    paired_specs = []
                    for r in range(1, 4):
                        batch = await pool.take_round_batch(target_groups=4, output=tmp_path / f"yr{r}")
                        assert len(batch.groups) == 4
                        assert batch.fork_diagnostics is not None
                        for grp in batch.groups:
                            for ep in grp.episodes:
                                assert ep is not None
                                assert ep.episode_kind == "root"
                                paired_specs.extend(ep.fork_steps)
                        assert buf.peak_total_in_flight <= 6
                        assert buf.peak_children_in_flight <= 2
                        assert buf.in_flight_roots <= 4

                    assert paired_specs, "Expected at least one paired ForkStepSpec across 3 streaming rounds"
                    for spec in paired_specs:
                        assert 2 <= spec.num_branches <= 3
                        assert abs(sum(spec.advantages)) < 1e-6

                # After close(), critic values map must be empty (zero residual fork_child leak).
                assert len(actor._critic._values) == 0

    asyncio.run(_run())


def test_streaming_pool_ytree_degradation_on_child_failure_timeout_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify conservative degradation on child failure, lag timeout (without round deadlock), and close()."""
    from autospire.config import ForkingConfig, RewardConfig
    from autospire.torch_model.actor_graph import KWaySampleResult

    class _MockForkBatch:
        def __init__(self, slots: list[int], run_ids: list[str], vkeys: list[int]) -> None:
            self.slots = slots
            self.run_ids = run_ids
            self.characters = ["Ironclad"] * len(slots)
            self.scene_kinds = [1] * len(slots)  # card_select
            self.acts = [1] * len(slots)
            self.floors = [3] * len(slots)
            self.positions = [0] * len(slots)
            self.policy_seeds = [11 + i for i in range(len(slots))]
            self.visible_keys = vkeys
            self.action_counts = [3] * len(slots)
            self.reset_flags = [True] * len(slots)

        def __len__(self) -> int:
            return len(self.slots)

    class _MockForkEngine:
        def __init__(self, starts: list[tuple[Any, ...]], *, capacity: int) -> None:
            self.capacity = capacity
            self._lock = Lock()
            self.stopped = Event()
            self.closed = False
            self.next_slot = len(starts)
            self.roots: list[tuple[int, str]] = [(i, str(s[3])) for i, s in enumerate(starts)]
            self.fork_calls: list[tuple[int, bool]] = []
            self.children: list[tuple[int, str]] = []
            self.enqueued_roots = 0

        def fork_batch(self, _batch: Any, reqs: list[Any], immediate_only: bool = False) -> list[int]:
            with self._lock:
                self.fork_calls.append((len(reqs), immediate_only))
                ids: list[int] = []
                for req in reqs:
                    sid = self.next_slot
                    self.next_slot += 1
                    ids.append(sid)
                    self.children.append((sid, str(req.child_run_id)))
                return ids

        def enqueue_starts(self, starts: list[tuple[Any, ...]], *, prefixes: Any = None) -> list[int]:
            del prefixes
            with self._lock:
                ids: list[int] = []
                for s in starts:
                    sid = self.next_slot
                    self.next_slot += 1
                    ids.append(sid)
                    self.roots.append((sid, str(s[3])))
                    self.enqueued_roots += 1
                return ids

        def stats(self) -> dict[str, int]:
            return {"enqueued_roots": self.enqueued_roots}

        def stop(self) -> None:
            self.stopped.set()

        def close(self) -> None:
            self.closed = True

    def _run_scenario(mode: str) -> None:
        engines: list[_MockForkEngine] = []
        vkey_by_run: dict[str, int] = {}
        next_vkey = 1000
        step_done = Event()
        root_ended = Event()

        def _new_batched(_vocab: Any, starts: list[tuple[Any, ...]], *, capacity: int, **_kwargs: Any) -> _MockForkEngine:
            eng = _MockForkEngine(starts, capacity=capacity)
            engines.append(eng)
            return eng

        monkeypatch.setattr(streaming_pool_mod.NativeRollout, "new_batched", staticmethod(_new_batched))

        def _materialize(item: Any, *, policy_id: str, **_kwargs: Any) -> _Attempt:
            rid = str(item.run_id)
            vk = vkey_by_run.get(rid, 9999)
            step = SimpleNamespace(visible_key=vk, has_choice=True, owner_tag_perm=None)
            ep = RecipeEpisode(
                run_id=rid,
                steps=cast(Any, (step,)),
                behavior_logps=(-0.7,),
                outcome=ArchiveOutcome(result="defeat", source="mock"),
                progress=None,
                ascension=0,
                policy_id=policy_id,
            )
            return _Attempt(row={"stop": "terminal", "failure": None}, run=ep)

        monkeypatch.setattr(streaming_pool_mod, "materialize_completed_slot", _materialize)

        def _drive(
            _actor: Any,
            engine: _MockForkEngine,
            on_ended: Any,
            should_pause: Any,
            on_sampled_batch: Any,
        ) -> None:
            nonlocal next_vkey
            if should_pause():
                return
            if not step_done.is_set():
                step_done.set()
                with engine._lock:
                    slot_id, rid = engine.roots.pop(0)
                vk = next_vkey
                next_vkey += 1
                vkey_by_run[rid] = vk
                batch = _MockForkBatch([slot_id], [rid], [vk])
                kway = KWaySampleResult(
                    ordinals=[[0, 1, 2]],
                    base_logps=[[-0.693147, -1.203973, -1.609438]],
                    top1_probs=[0.5],
                    entropies=[1.0],
                    eligible_counts=[2],
                )
                on_sampled_batch(batch, [0], [-0.693147], kway)
                # End parent immediately so it parks waiting for its child.
                on_ended([SimpleNamespace(run_id=rid, retry_reason=None, attempt=0)])
                root_ended.set()
                if mode == "child_failure":
                    with engine._lock:
                        _csid, crid = engine.children.pop(0)
                    # Child fails with budget -> parked parent must degrade immediately!
                    on_ended([SimpleNamespace(
                        run_id=crid, failure="budget", victory=None,
                        suffix_credit_deltas=None, wall_ms=2.0, ascension=0,
                    )])
            engine.stopped.wait(0.01)

        class _ForkFakeActor(_FakeActor):
            def drive_native_rollout(
                self,
                engine: Any,
                *,
                on_ended: Any,
                max_width: int,
                scene_depth: int,
                read_logps: bool,
                should_pause: Any,
                max_branches: int = 1,
                min_action_prob: float = 0.0,
                is_fork_child_slot: Any = None,
                get_fork_child_slots: Any = None,
                on_sampled_batch: Any = None,
            ) -> None:
                del max_width, scene_depth, read_logps, max_branches, min_action_prob, is_fork_child_slot, get_fork_child_slots
                _drive(self, engine, on_ended, should_pause, on_sampled_batch)

        fork_cfg = ForkingConfig(
            enabled=True,
            max_branches=2,
            min_action_prob=0.05,
            max_top1_prob=0.95,
            min_entropy=0.1,
            min_floor=1,
            max_act=3,
            scene_weights={"card_select": 1.0},
            max_fork_budget_fraction=0.5,
            max_family_lag_rounds=2,
        )

        async def _run() -> None:
            with ThreadPoolExecutor(max_workers=2) as executor:
                actor = _ForkFakeActor(drive_fn=None, batch_width=2)
                pool = StreamingRolloutPool(
                    collector=cast(Any, _FakeCollector(executor)),
                    vocabulary=_fake_vocab(),
                    actor=cast(Any, actor),
                    plan_factory=_make_fake_plan_factory(),
                    capacity=2,
                    decision_budget=50,
                    privileged=False,
                    audit=False,
                    initial_epoch=WeightEpoch(0, "p:0", 0, None),
                    retries=0,
                    forking=fork_cfg,
                    reward_config=RewardConfig(),
                    gamma=1.0,
                    training_seed=7,
                )
                async with pool:
                    assert engines[0].capacity == 3  # 2 roots + 1 fork_reserve
                    assert await asyncio.to_thread(root_ended.wait, 2.0)
                    # Wait briefly for parent materialization to run.
                    await asyncio.sleep(0.05)
                    assert engines[0].fork_calls == [(1, True)]  # immediate_only=True
                    # Ending the child must NEVER enqueue a replacement root (only the 1 ended root refilled).
                    assert engines[0].enqueued_roots == 1

                    if mode == "child_failure":
                        batch = await asyncio.wait_for(
                            pool.take_round_batch(target_groups=1, output=tmp_path / f"deg-{mode}"),
                            timeout=2.0,
                        )
                        ep = batch.groups[0].episodes[0]
                        assert ep is not None and ep.fork_steps == ()
                        assert batch.fork_diagnostics is not None
                        assert batch.fork_diagnostics["fork_family_fallback_rate"] == pytest.approx(1.0)
                        bd = batch.fork_diagnostics["fork_fallback_breakdown"]
                        assert isinstance(bd, dict) and bd["by_reason"] == {"child_budget": 1}
                    elif mode == "timeout":
                        assert pool.family_buffer is not None
                        assert pool.family_buffer.pending_family_count == 1
                        assert len(pool._completed) == 0
                        # Advance epochs past max_family_lag_rounds=2 -> timeout scan degrades parent!
                        for ep_idx in range(1, 4):
                            await pool.refresh_weights(
                                lambda: None, policy_id=f"p:{ep_idx}", optimizer_updates=ep_idx, owner_tag_perm=None,
                            )
                        batch = await asyncio.wait_for(
                            pool.take_round_batch(target_groups=1, output=tmp_path / f"deg-{mode}"),
                            timeout=2.0,
                        )
                        ep = batch.groups[0].episodes[0]
                        assert ep is not None and ep.fork_steps == ()
                        assert batch.fork_diagnostics is not None
                        assert batch.fork_diagnostics["fork_family_fallback_rate"] == pytest.approx(1.0)
                        bd = batch.fork_diagnostics["fork_fallback_breakdown"]
                        assert isinstance(bd, dict) and bd["by_reason"] == {"timeout": 1}
                    elif mode == "close":
                        assert pool.family_buffer is not None
                        assert pool.family_buffer.pending_family_count == 1
                        assert len(pool._completed) == 0

                if mode == "close":
                    assert len(pool.shutdown_degraded_episodes) == 1
                    assert pool.shutdown_degraded_episodes[0].fork_steps == ()
                    assert pool.shutdown_degraded_episodes[0].episode_kind == "root"

        asyncio.run(_run())

    for scenario in ("child_failure", "timeout", "close"):
        _run_scenario(scenario)

"""Tests for continuous streaming rollout pool, per-step owner_tag_perm, and bounded arbitrary policy lag."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autospire.config import ModelConfig, TrainingConfig
from autospire.engine import EngineOptions, RunTarget, load_catalog, probe_start
from autospire.engine.rollout import NativeRollout
from autospire.json_types import JSONObject, JSONValue
from autospire.rollouts.qualification import GroupPlan
from autospire.rollouts.recipe_collection import RecipeCollector, recipe_vocabulary
from autospire.rollouts.streaming_pool import StreamingRolloutPool, WeightEpoch
from autospire.torch_model.actor_graph import install_actor_weights
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.training.online import train_configured_online
from autospire.training.online_runtime import _OnlineBatch
from autospire.training.publication import TrainingState
from autospire.training.rloo_math import RLOOOptions


def _tiny_model_config() -> ModelConfig:
    return ModelConfig.from_json({
        "width": 16,
        "heads": 2,
        "sceneLayers": "A",
        "precision": "float32",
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
        behavior=PolicyVersion("sess:0", 0, 0),
        attempt=tmp_path,
        started=0.0,
        ready=1.0,
        summary={},
        batching={},
        scene_compile={},
        groups=[[SimpleNamespace()], [SimpleNamespace()], [SimpleNamespace()]],  # type: ignore[list-item]
        sources=["ep-stale", "ep-mid", "ep-fresh"],
        precomputed="cached-work",
        run_min_updates={"ep-stale": 0, "ep-mid": 16, "ep-fresh": 24},
        mean_step_updates=20.0,
        per_step_owner_tag_perm=True,
    )
    state = TrainingState(version=PolicyVersion("sess:32", 32, 4), ready=None, evaluated_round=None)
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

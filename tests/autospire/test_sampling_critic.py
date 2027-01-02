"""Sampling-time async batched Critic valuation, isolation, single-slab Phase B, clustering, and guards."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from autospire.config import (
    CharacterExpertsConfig,
    CriticConfig,
    ModelConfig,
    OptimizerConfig,
    TrainingConfig,
)
from autospire.engine.native import default_extension_path, load_native_extension
from autospire.engine.rollout import NativeRollout
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.recipes import RecipeAction, RecipeRoutes
from autospire.representation import packing as rep_packing
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.rollouts.native_steps import materialize_completed_slot
from autospire.torch_model.actor_graph import install_actor_weights
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy, sampling_policy
from autospire.training import rloo, rloo_credit, rloo_update
from autospire.training._support import PolicyVersion, memory_active
from autospire.training.checkpoint import CheckpointError
from autospire.training.optimizing import make_optimizer
from autospire.training.publication import CheckpointPublisher, TrainingState
from autospire.training.rloo_math import CriticEpisodeData, PreparedEpisode, RLOOOptions, Rollout
from autospire.training.rloo_plan import plan_recipe_update

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor/spire-sim"


def _require_native() -> InstalledVocabulary:
    if not default_extension_path(FORK).is_file():
        pytest.skip("compiled Rust simulator not present")
    return InstalledVocabulary.load(load_native_extension(FORK), ROOT, FORK)


def test_sampling_time_batched_critic_matches_offline_forward_and_never_blocks_rust() -> None:
    vocab = _require_native()
    torch.manual_seed(20261227)
    cfg = ModelConfig(
        width=16,
        heads=2,
        scene_schedule="AB",
        precision="float32",
        critic=CriticConfig(layers=2),
        character_experts=CharacterExpertsConfig("B", 8, 8, ("Ironclad", "Silent")),
    )
    model = recipe_policy(
        vocab.plan.table_size, cfg, critic_move_count=len(vocab.moves), device="cpu",
    )
    model.eval()

    events: list[str] = []

    async def exercise() -> tuple[dict[int, float], list[object], NativeRollout]:
        run = NativeRollout.new_batched(
            vocab,
            [
                ("Ironclad", "v5-critic-parity-1", 9, "r0", 0, 101, True, False),
                ("Silent", "v5-critic-parity-2", 10, "r1", 1, 102, True, False),
            ],
            workers=1,
            capacity=2,
            privileged=True,
            max_steps=500,
            timeout_ms=5000,
            scene_depth=model.noncombat_map_depth,
        )
        completed_slots: list[object] = []
        async with RecipeActor(
            model,
            width=2,
            wait_seconds=0.0,
            work_limit=65536,
            critic_flush_batches=2,
            critic_flush_steps=4,
        ) as actor:
            actor.begin_critic_recording()
            orig_submit = run.submit_batch
            orig_enqueue = actor._enqueue_critic_native

            def tracked_submit(*args, **kwargs):
                events.append("submit")
                return orig_submit(*args, **kwargs)

            def tracked_enqueue(*args, **kwargs):
                events.append("enqueue_critic")
                return orig_enqueue(*args, **kwargs)

            with (
                patch.object(run, "submit_batch", side_effect=tracked_submit),
                patch.object(actor, "_enqueue_critic_native", side_effect=tracked_enqueue),
            ):
                actor.drive_native_rollout(
                    run,
                    on_ended=completed_slots.extend,
                    max_width=2,
                    min_batch=1,
                    work_limit=65536,
                    wait_ms=20,
                    scene_depth=model.noncombat_map_depth,
                )
            sampled_values = actor.flush_critic_values()
            metrics = actor.metrics()
            assert metrics["sampling_critic_batches"] >= 2
            assert metrics["sampling_critic_steps"] == len(sampled_values) > 0
        return sampled_values, completed_slots, run

    sampled_values, completed_slots, run = asyncio.run(exercise())
    try:
        # Every critic enqueue happens strictly AFTER engine.submit_batch.
        assert events and events[0] == "submit"
        for i, ev in enumerate(events):
            if ev == "enqueue_critic":
                assert i > 0 and events[i - 1] == "submit"

        assert len(completed_slots) == 2
        for slot in completed_slots:
            attempt = materialize_completed_slot(
                slot,
                engine=run,
                policy_id="v5-test",
                privileged=True,
                audit=True,
                diagnostic=False,
                scene_depth=model.noncombat_map_depth,
                summary_only=False,
            )
            ep = attempt.run
            assert ep is not None and ep.critic_inputs is not None and len(ep.steps) > 0
            sampled_pairs = np.asarray([sampled_values[int(s.visible_key)] for s in ep.steps], dtype=np.float32)
            assert sampled_pairs.shape == (len(ep.steps), 2)
            assert np.all((sampled_pairs >= model.critic.value_min) & (sampled_pairs <= model.critic.value_max))

            # Compare against explicit offline training_critic_values at identical weights.
            positions = tuple(range(len(ep.steps)))
            choices = tuple(s.has_choice for s in ep.steps)
            with torch.no_grad():
                off_micro, off_macro = model.training_critic_values(
                    ((ep.steps, positions, choices),),
                    critic_inputs=ep.critic_inputs,
                )
            np.testing.assert_allclose(sampled_pairs[:, 0], off_micro.float().cpu().numpy(), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(sampled_pairs[:, 1], off_macro.float().cpu().numpy(), atol=1e-5, rtol=1e-5)
    finally:
        run.close()


def test_public_eval_and_play_isolation_never_touch_critic_or_privileged_columns() -> None:
    vocab = _require_native()
    torch.manual_seed(42)
    cfg = ModelConfig(width=16, heads=2, scene_schedule="A", precision="float32", critic=CriticConfig(layers=2))

    # 1) Pure SamplingPolicy (used by standalone eval / autospire play) has no critic and rejects recording.
    pure_model = sampling_policy(vocab.plan.table_size, cfg, device="cpu")
    assert not hasattr(pure_model, "critic")

    async def check_pure() -> None:
        async with RecipeActor(pure_model, width=2, wait_seconds=0.0, work_limit=65536) as actor:
            with pytest.raises(RuntimeError, match="requires a RecipePolicy"):
                actor.begin_critic_recording()

    asyncio.run(check_pure())

    # 2) Even when RecipeActor wraps a RecipePolicy (online eval path), record_critic_values=False
    # guarantees zero Critic packing, zero Critic forward, and zero privileged column reads.
    full_model = recipe_policy(vocab.plan.table_size, cfg, critic_move_count=len(vocab.moves), device="cpu")

    async def check_eval_disabled() -> None:
        run = NativeRollout.new_batched(
            vocab,
            [("Ironclad", "v5-isolation-1", 0, "r0", 0, 201, False, False)],
            workers=1,
            capacity=1,
            privileged=False,
            max_steps=20,
            timeout_ms=5000,
            scene_depth=full_model.noncombat_map_depth,
        )
        try:
            async with RecipeActor(full_model, width=1, wait_seconds=0.0, work_limit=65536) as actor:
                assert not actor.record_critic_values
                with (
                    patch.object(
                        rep_packing, "pack_actor_critic_batches",
                        side_effect=AssertionError("Eval must never pack critic batches"),
                    ),
                    patch.object(
                        full_model, "evaluate_actor_critic_batch",
                        side_effect=AssertionError("Eval must never run critic forward"),
                    ),
                    patch.object(
                        full_model.critic, "forward_prepared",
                        side_effect=AssertionError("Eval must never invoke CriticHead"),
                    ),
                ):
                    actor.drive_native_rollout(
                        run,
                        on_ended=lambda _: None,
                        max_width=1,
                        min_batch=1,
                        work_limit=65536,
                        wait_ms=20,
                        scene_depth=full_model.noncombat_map_depth,
                        read_logps=False,
                    )
                assert actor.flush_critic_values() == {}
                assert actor.metrics()["sampling_critic_steps"] == 0
        finally:
            run.close()

    asyncio.run(check_eval_disabled())


@torch.no_grad()
def test_install_actor_weights_refreshes_3_layer_critic_bf16_weights_in_place() -> None:
    torch.manual_seed(777)
    cfg = ModelConfig(
        width=16,
        heads=2,
        scene_schedule="AB",
        precision="bfloat16",
        critic=CriticConfig(layers=3),
        character_experts=CharacterExpertsConfig("B", 8, 8, ("Ironclad", "Silent")),
    )
    learner = recipe_policy(32, cfg, critic_move_count=4, device="cpu")
    actor = recipe_policy(32, cfg, critic_move_count=4, device="cpu").eval()
    actor.load_weights(learner.state_dict())
    actor.enable_frozen_cache()

    critic_ptrs = [
        b.self_attention.qkv_proj.frozen_weight.data_ptr()
        for b in actor.critic.transformer.blocks
        if b.self_attention.qkv_proj.frozen_weight is not None
    ]
    assert len(critic_ptrs) == 3

    for p in learner.parameters():
        p.add_(torch.randn_like(p) * 0.05)
    learner.refresh_training_weights()

    install_actor_weights(actor, learner)
    new_ptrs = [
        b.self_attention.qkv_proj.frozen_weight.data_ptr()
        for b in actor.critic.transformer.blocks
        if b.self_attention.qkv_proj.frozen_weight is not None
    ]
    assert new_ptrs == critic_ptrs
    for s_blk, d_blk in zip(learner.critic.transformer.blocks, actor.critic.transformer.blocks, strict=True):
        assert d_blk.self_attention.qkv_proj.frozen_weight is not None
        torch.testing.assert_close(
            d_blk.self_attention.qkv_proj.frozen_weight,
            s_blk.self_attention.qkv_proj.weight.bfloat16(),
            rtol=0, atol=0,
        )
    torch.testing.assert_close(actor.critic.readout.weight, learner.critic.readout.weight, rtol=0, atol=0)


def test_single_pass_rust_critic_packing_and_phase_b_single_slab() -> None:
    vocab = _require_native()
    torch.manual_seed(911)
    cfg = ModelConfig(width=16, heads=2, scene_schedule="A", precision="float32", critic=CriticConfig(layers=1))
    model = recipe_policy(vocab.plan.table_size, cfg, critic_move_count=len(vocab.moves), device="cpu")
    opt = make_optimizer(model, OptimizerConfig(learning_rate=1e-3, weight_decay=0.0))

    run = NativeRollout.new_batched(
        vocab,
        [("Ironclad", "v5-slab-1", 0, "r0", 0, 301, True, False)],
        workers=1,
        capacity=1,
        privileged=True,
        max_steps=500,
        timeout_ms=5000,
        scene_depth=model.noncombat_map_depth,
    )
    completed = []
    try:
        while True:
            batch_obj, ended, done = run.take_batch(1, 1, 65536, 50)
            completed.extend(ended)
            if batch_obj is not None:
                run.submit_batch(batch_obj, [0] * len(batch_obj), [-0.5] * len(batch_obj), None)
            if done and not batch_obj:
                break
        attempt = materialize_completed_slot(
            completed[0],
            engine=run,
            policy_id="slab-test",
            privileged=True,
            audit=True,
            diagnostic=False,
            scene_depth=model.noncombat_map_depth,
            summary_only=False,
        )
        ep = attempt.run
        assert ep is not None and ep.critic_inputs is not None and ep.critic_credit is not None
        assert len(ep.steps) > 0

        # Build sampled critic values for every step so Phase A is completely bypassed.
        positions = tuple(range(len(ep.steps)))
        choices = tuple(s.has_choice for s in ep.steps)
        with torch.no_grad():
            exp_micro, exp_macro = model.training_critic_values(
                ((ep.steps, positions, choices),), critic_inputs=ep.critic_inputs,
            )
            em_np = exp_micro.float().cpu().numpy()
            eM_np = exp_macro.float().cpu().numpy()
        sampled = {int(s.visible_key): (float(em_np[i]), float(eM_np[i])) for i, s in enumerate(ep.steps)}

        group = (
            Rollout(ep.steps, 1.0, ep.behavior_logps, ep.critic_inputs, ep.critic_credit, character="Ironclad"),
            Rollout(ep.steps, 0.0, ep.behavior_logps, ep.critic_inputs, ep.critic_credit, character="Ironclad"),
        )
        slab_calls = 0
        real_pack_slab = rep_packing.pack_slab

        def count_slab(*args, **kwargs):
            nonlocal slab_calls
            slab_calls += 1
            return real_pack_slab(*args, **kwargs)

        with (
            patch.object(rep_packing, "pack_critic_batch", side_effect=AssertionError("Must use Rust single-pass pack_critic_batch_native")),
            patch.object(rloo_update, "to_device", side_effect=AssertionError("Phase B must not call non-slab to_device")),
            patch.object(rloo_credit, "to_device", side_effect=AssertionError("Phase B must not call non-slab to_device")),
            patch.object(model, "training_critic_values", side_effect=AssertionError("Sampled critic values must skip Phase A")),
            patch.object(rep_packing, "pack_slab", side_effect=count_slab),
            patch("autospire.torch_model.recipe_policy.pack_slab", side_effect=count_slab),
        ):
            metrics = rloo.train_rloo(
                model, opt, (group,),
                options=RLOOOptions(update_minibatches=1),
                training_memory_budget_bytes=memory_active() + (256 << 20),
                sampled_critic_values=sampled,
            )
        assert metrics.did_update
        assert metrics.device_batch_count >= 1
        # Exactly ONE pack_slab call per Phase B device microbatch (Actor + Critic + PolicyReport + CriticReport).
        assert slab_calls == metrics.device_batch_count
    finally:
        run.close()


def test_actor_groups_clusters_by_character_and_scene_under_budget_cuts() -> None:
    from test_recipe_batching import _decode, _rows, _step

    model = RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, heads=2,
        character_experts=CharacterExpertsConfig("A", 8, 8, ("Ironclad", "Silent")),
    )
    combat_frame = _decode(_rows(0, 1, 2), RecipeRoutes((RecipeAction("end_turn", 0, ()),)), sections=(("combat", 1), ("hand", 2)))
    meta_frame = _decode(_rows(0, 1, 2), RecipeRoutes((RecipeAction("leave_room", 0, ()),)), sections=(("player", 1), ("hand", 2)))

    ic_combat = _step(combat_frame, combat_frame, 0, character="Ironclad")
    ic_meta = _step(meta_frame, meta_frame, 0, character="Ironclad")
    si_combat = _step(combat_frame, combat_frame, 0, character="Silent")
    si_meta = _step(meta_frame, meta_frame, 0, character="Silent")
    assert ic_combat.scene_kind == 0 and ic_meta.scene_kind == 3

    from autospire.representation.critic_inputs import CriticInputs

    # Interleaved scenes across characters in episode order: Silent first, Ironclad second.
    priv = CriticInputs("decision", None, None, None, None, None)
    ep0 = PreparedEpisode(
        0, (si_meta, si_combat, si_meta, si_combat), (True,) * 4, (0.0,) * 4, True,
        CriticEpisodeData((priv,) * 4, (), 1.0, np.zeros(4), np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32)),
        character="Silent",
    )
    ep1 = PreparedEpisode(
        1, (ic_meta, ic_combat, ic_meta, ic_combat), (True,) * 4, (0.0,) * 4, True,
        CriticEpisodeData((priv,) * 4, (), 0.0, np.zeros(4), np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32)),
        character="Ironclad",
    )

    memory = model.training_memory(0, 0)
    # Tight budget that fits exactly 2 steps per microbatch -> 4 microbatches.
    one_step_plan = plan_recipe_update(
        model, (PreparedEpisode(0, (ic_combat,), (True,), (0.0,), True,
                                CriticEpisodeData((priv,), (), 1.0, np.zeros(1), np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32)),
                                character="Ironclad"),),
        memory=memory, budget_bytes=1 << 30, optimizer_peak_bytes=0,
    )
    two_step_budget = one_step_plan.peak_bytes * 2
    plan = plan_recipe_update(
        model, (ep0, ep1), memory=memory, budget_bytes=two_step_budget, optimizer_peak_bytes=0,
    )
    assert len(plan.shared_batches) == 4
    # Every microbatch must be 100% pure in BOTH character AND scene_kind!
    cluster_keys = []
    for batch in plan.shared_batches:
        chars = {b.episode.character for b in batch.blocks}
        scenes = {b.episode.steps[p].scene_kind for b in batch.blocks for p in b.positions}
        assert len(chars) == 1 and len(scenes) == 1
        cluster_keys.append((next(iter(chars)), next(iter(scenes))))
    # Canonical order: Ironclad (combat=0, meta=3), then Silent (combat=0, meta=3).
    assert cluster_keys == [("Ironclad", 0), ("Ironclad", 3), ("Silent", 0), ("Silent", 3)]


def test_checkpoint_snapshot_rejects_nonfinite_model_or_optimizer_state(tmp_path: Path) -> None:
    cfg = ModelConfig(width=8, heads=2, scene_schedule="A", precision="float32", critic=CriticConfig(layers=1))
    model = recipe_policy(16, cfg, critic_move_count=2, device="cpu")
    optimizer = make_optimizer(model, OptimizerConfig(learning_rate=1e-3, weight_decay=0.0))
    from autospire.config import read_config

    train_cfg = TrainingConfig.from_json(read_config(ROOT / "configs/training/ppo-256x1-g4-v8.yaml"))
    with ThreadPoolExecutor(max_workers=1) as pool:
        publisher = CheckpointPublisher(
            directory=tmp_path / "checkpoints",
            mirror=None,
            learner=pool,
            emit=lambda _: None,
            model=model,
            optimizer=optimizer,
            model_configuration=cfg.to_json(),
            vocabulary={},
            optimizer_configuration=train_cfg.optimizer_configuration(),
            configuration=train_cfg,
            local=None,
            confirmed=None,
        )
        state = TrainingState(PolicyVersion(1, 1, "p:1"), None, 0)
        # Healthy snapshot succeeds.
        snap = publisher._snapshot_state(state)
        assert snap.completed_rounds == 1

        # Corrupt a model parameter with NaN -> rejected before checkpoint write!
        with torch.no_grad():
            model.entities.scene_summary_embed.weight.fill_(float("nan"))
        with pytest.raises(CheckpointError, match="Nonfinite tensor in model weights"):
            publisher._snapshot_state(state)


def test_fork_child_slots_skip_sampling_critic_with_zero_value_leak_across_rounds() -> None:
    """Running multiple rounds with live K-way fork_child slots leaves zero entries in `_critic._values`."""
    from autospire.torch_model.actor_graph import KWaySampleResult

    vocab = _require_native()
    torch.manual_seed(20270104)
    cfg = ModelConfig(
        width=16,
        heads=2,
        scene_schedule="AB",
        precision="float32",
        critic=CriticConfig(layers=1),
    )
    model = recipe_policy(
        vocab.plan.table_size, cfg, critic_move_count=len(vocab.moves), device="cpu",
    ).eval()

    async def exercise() -> None:
        async with RecipeActor(
            model,
            width=4,
            wait_seconds=0.0,
            work_limit=65536,
            critic_flush_batches=2,
            critic_flush_steps=4,
        ) as actor:
            actor.begin_critic_recording()
            actor.begin_streaming_tracking(initial_epoch=1)

            total_root_steps = 0
            total_fork_children_completed = 0
            saw_mixed_batch = False
            saw_pure_child_batch = False

            def run_one_round(round_idx: int) -> tuple[int, int]:
                nonlocal saw_mixed_batch, saw_pure_child_batch
                actor.set_weight_epoch(round_idx + 1)
                fork_child_slots: set[int] = set()
                completed_roots: list[object] = []
                completed_children: list[object] = []
                forked_this_round = False
                pure_child_enqueues = 0

                run = NativeRollout.new_batched(
                    vocab,
                    [
                        ("Ironclad", f"fork-critic-r{round_idx}-a", 0, f"root-{round_idx}-0", 0, 100 + round_idx, True, False),
                        ("Silent", f"fork-critic-r{round_idx}-b", 0, f"root-{round_idx}-1", 1, 200 + round_idx, True, False),
                    ],
                    workers=1,
                    capacity=4,
                    privileged=True,
                    max_steps=80,
                    timeout_ms=5000,
                    scene_depth=model.noncombat_map_depth,
                )

                orig_enqueue = actor._enqueue_critic_native

                def guarded_enqueue(batch_obj, ctx, ctx_ready=None, *, keep_mask=None):
                    nonlocal pure_child_enqueues
                    if all(int(s) in fork_child_slots for s in batch_obj.slots):
                        pure_child_enqueues += 1
                    return orig_enqueue(batch_obj, ctx, ctx_ready, keep_mask=keep_mask)

                def on_sampled(
                    batch: object,
                    ordinals: list[int],
                    logps: list[float] | None,
                    kway: KWaySampleResult | None,
                ) -> None:
                    nonlocal forked_this_round, saw_mixed_batch, saw_pure_child_batch
                    slots = [int(s) for s in batch.slots]  # type: ignore[attr-defined]
                    child_flags = [s in fork_child_slots for s in slots]
                    if any(child_flags) and not all(child_flags):
                        saw_mixed_batch = True
                    if child_flags and all(child_flags):
                        saw_pure_child_batch = True
                    if forked_this_round or kway is None or logps is None:
                        return
                    for i, slot in enumerate(slots):
                        if slot in fork_child_slots:
                            continue
                        alt_ords = [o for o in kway.ordinals[i][1:] if o >= 0]
                        if len(alt_ords) >= 2:
                            specs = [
                                (
                                    i,
                                    f"child-r{round_idx}-{m}",
                                    10 + m,
                                    500 + round_idx * 10 + m,
                                    int(alt_ords[m]),
                                    float(kway.base_logps[i][m + 1]),
                                    float(np.exp(logps[i])),
                                    False,
                                    int(ordinals[i]),
                                )
                                for m in range(2)
                            ]
                            spawned = run.fork_batch(batch, specs, immediate_only=True)  # type: ignore[arg-type]
                            fork_child_slots.update(int(s) for s in spawned)
                            forked_this_round = True
                            break

                def on_ended(ended: list[object]) -> None:
                    for item in ended:
                        slot_id = int(item.slot)  # type: ignore[attr-defined]
                        if slot_id in fork_child_slots:
                            fork_child_slots.discard(slot_id)
                            completed_children.append(item)
                        else:
                            completed_roots.append(item)

                try:
                    with patch.object(actor, "_enqueue_critic_native", side_effect=guarded_enqueue):
                        actor.drive_native_rollout(
                            run,
                            on_ended=on_ended,
                            max_width=4,
                            min_batch=1,
                            work_limit=65536,
                            wait_ms=20,
                            scene_depth=model.noncombat_map_depth,
                            max_branches=3,
                            min_action_prob=0.01,
                            is_fork_child_slot=lambda s: s in fork_child_slots,
                            on_sampled_batch=on_sampled,
                        )

                    assert forked_this_round
                    assert pure_child_enqueues == 0
                    assert len(completed_roots) == 2
                    assert len(completed_children) == 2

                    # Extract ONLY root episode keys; fork_child keys are never extracted.
                    root_keys: list[int] = []
                    for slot_item in completed_roots:
                        attempt = materialize_completed_slot(
                            slot_item,
                            engine=run,
                            policy_id=f"r-{round_idx}",
                            privileged=True,
                            audit=True,
                            diagnostic=False,
                            scene_depth=model.noncombat_map_depth,
                            summary_only=False,
                        )
                        ep = attempt.run
                        assert ep is not None and ep.critic_inputs is not None and len(ep.steps) > 0
                        ep_keys = [int(s.visible_key) for s in ep.steps]
                        root_keys.extend(ep_keys)

                        extracted_ep = actor.extract_critic_values(ep_keys)
                        assert len(extracted_ep) == len(ep_keys)
                        sampled_pairs = np.asarray([extracted_ep[k] for k in ep_keys], dtype=np.float32)
                        positions = tuple(range(len(ep.steps)))
                        choices = tuple(s.has_choice for s in ep.steps)
                        with torch.no_grad():
                            off_micro, off_macro = model.training_critic_values(
                                ((ep.steps, positions, choices),),
                                critic_inputs=ep.critic_inputs,
                            )
                        np.testing.assert_allclose(sampled_pairs[:, 0], off_micro.float().cpu().numpy(), atol=1e-5, rtol=1e-5)
                        np.testing.assert_allclose(sampled_pairs[:, 1], off_macro.float().cpu().numpy(), atol=1e-5, rtol=1e-5)

                        ep_epochs = actor.extract_step_epochs(ep_keys)
                        assert len(ep_epochs) == len(ep_keys)
                        assert set(ep_epochs.values()) == {round_idx + 1}

                    # After draining inflight, ZERO fork_child values or epochs may remain leaked!
                    actor.drain_critic_inflight()
                    assert actor._critic._values == {}
                    assert actor._step_epochs == {}
                    return len(root_keys), len(completed_children)
                finally:
                    run.close()

            for round_idx in range(3):
                r_steps, c_count = run_one_round(round_idx)
                total_root_steps += r_steps
                total_fork_children_completed += c_count

            assert total_fork_children_completed == 6
            assert saw_mixed_batch or saw_pure_child_batch
            metrics = actor.metrics()
            assert metrics["sampling_critic_steps"] == total_root_steps

    asyncio.run(exercise())

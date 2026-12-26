from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from random import Random

import numpy as np
import pytest

from autospire.recipes import DecisionRecipes, RecipeAction, RecipeOperand, RecipeRelation, RecipeRoutes, RecipeRows
from autospire.representation.packing import scene_capacity
from autospire.representation.planning import PlanningCounts, RecipeDecisionWork, decision_columns, work_columns
from autospire.representation.recipe_steps import RecipeStep, RecipeTargets
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.training.batching import BatchCandidate, MemoryCalibrator, OnlineStageModel, RecipeTrainingMemory
from autospire.training.critic_credit import adaptive_value_weights

_DEFAULT_WEIGHTS = adaptive_value_weights(0.0, 0.0, 0.0)


def test_online_stage_model_converges_and_clamps_under_collinearity() -> None:
    # Overestimation (0.65x of prior): converges down safely while preserving >= 1.12x margin.
    model = OnlineStageModel((100_000.0, 50_000.0))
    features = (2000.0, 2000.0)  # prior_total = 300 MiB (perfectly collinear across batches)
    true_bytes = int(300_000_000 * 0.65)
    initial = model.predict_bytes(features)
    for _ in range(15):
        model.observe(features, true_bytes)
    assert model.observations == 15
    assert model.predict_bytes(features) < initial
    assert model.predict_bytes(features) >= int(true_bytes * 1.10)
    assert all(0.25 <= v <= 3.0 for v in model._theta)

    # Underestimation (1.5x of prior): margin jumps immediately on first spike, then theta adapts.
    under = OnlineStageModel((100_000.0, 50_000.0))
    spike = int(300_000_000 * 1.50)
    under.observe(features, spike)
    assert under.predict_bytes(features) >= spike
    for _ in range(12):
        under.observe(features, spike)
    assert under.predict_bytes(features) >= int(spike * 1.10)
    assert all(0.25 <= v <= 3.0 for v in under._theta)


def test_memory_calibrator_brakes_on_alloc_retries_and_high_vram_water() -> None:
    cal = MemoryCalibrator((100_000.0, 50_000.0, 0.0), (80_000.0, 10_000.0, 0.0))
    base_margins = (cal.actor.margin, cal.critic.margin)
    cal.observe("actor", (1000.0, 1000.0, 0.0), base_bytes=100 << 20, peak_bytes=200 << 20, retries_delta=1)
    assert cal.alloc_retries == 1 and cal.pressure_events == 1
    assert cal.actor.margin > base_margins[0]
    assert cal.critic.margin > base_margins[1]

    # High VRAM watermark (> 90% total VRAM) also triggers global pressure brake even with 0 retries.
    before = cal.critic.margin
    cal.observe(
        "critic", (1000.0, 100.0, 0.0),
        base_bytes=100 << 20, peak_bytes=95 << 20, retries_delta=0, total_vram_bytes=100 << 20,
    )
    assert cal.alloc_retries == 1 and cal.pressure_events == 2
    assert cal.critic.margin > before

    # Active peak below 90% total VRAM does not trigger the pressure brake;
    # 8 clean observations recover the cooldown triggered by >90% VRAM watermark.
    before_clean = cal.actor.margin
    for _ in range(8):
        cal.observe(
            "actor", (1000.0, 1000.0, 0.0),
            base_bytes=40 << 20, peak_bytes=70 << 20, retries_delta=0,
            total_vram_bytes=100 << 20,
        )
    assert cal.alloc_retries == 1 and cal.pressure_events == 2
    assert cal.actor.margin <= before_clean
    assert cal._pressure_cooldown == 0


def test_memory_calibrator_cooldown_and_backoff_tighten_greedy_splits() -> None:
    memory = RecipeTrainingMemory(
        active_bytes=10 << 20, gradient_bytes=5 << 20, width=64, heads=4,
        scene_layers=2, scene_hidden=128, scene_compute_bytes=2,
        successor_layers=1, critic_layers=2, critic_feed_forward=128, triton_attention=True,
    )
    cal = memory.make_calibrator()
    calibrated = replace(memory, calibrator=cal)
    # Warm up past the 32-observation threshold so normal sampling drops to every 8th batch.
    # Features must exceed the 16 MiB minimum observation signal to register.
    actor_features = (5000.0, 1000.0, 0.0, 0.0, 5000.0, 100.0, 0.0)
    prior_bytes = cal.actor.predict_bytes(actor_features)
    for _ in range(32):
        cal.observe("actor", actor_features, base_bytes=0, peak_bytes=prior_bytes)
    assert cal.actor.observations == 32
    assert [cal.should_sample("actor") for _ in range(8)] == [False] * 7 + [True]

    seq = tuple(
        RecipeDecisionWork(
            64, 64 * 64, root_score_bytes=2048, critic_tokens=64,
            successor_rows=32, successor_pairs=32 * 32, critic_pool_records=8,
        )
        for _ in range(16)
    )
    whole = calibrated.plan_scenes(seq, resident_bytes=0, budget_bytes=1 << 60)
    assert whole is not None and len(whole) == 1
    tight_budget = whole[0].peak_bytes

    # Trigger an allocator-retry pressure event: margin backs off and cooldown lasts 8 clean batches.
    margin_before = cal.actor.margin
    cal.observe(
        "actor", actor_features, base_bytes=0, peak_bytes=prior_bytes,
        retries_delta=1, update_weights=False,
    )
    assert cal.alloc_retries == 1 and cal.pressure_events == 1
    assert cal.actor.margin > margin_before
    # Under the same budget, backed-off margins must split the batch more tightly.
    after_backoff = calibrated.plan_scenes(seq, resident_bytes=0, budget_bytes=tight_budget)
    assert after_backoff is not None and len(after_backoff) > 1
    assert all(batch.peak_bytes <= tight_budget for batch in after_backoff)
    assert after_backoff[-1].stop == len(seq)

    # Cooldown forces sampling on every batch for 8 clean observations, then returns to 1-in-8.
    for _ in range(8):
        assert cal.should_sample("actor") is True
        cal.observe(
            "actor", actor_features, base_bytes=0, peak_bytes=prior_bytes,
            retries_delta=0, update_weights=False,
        )
    assert cal._pressure_cooldown == 0
    assert [cal.should_sample("actor") for _ in range(8)] == [False] * 7 + [True]


def test_scene_planners_respect_monotonicity_and_triton_scaling() -> None:
    memory = RecipeTrainingMemory(
        active_bytes=80 << 20, gradient_bytes=64 << 20, width=256, heads=8,
        scene_layers=6, scene_hidden=640, scene_compute_bytes=2, successor_layers=1,
        critic_layers=3, critic_feed_forward=640, triton_attention=True,
    )

    # Triton O(L) ignores quadratic attention pairs; non-Triton charges pairs.
    low_pairs = RecipeDecisionWork(64, 64 * 64, critic_tokens=64, critic_pool_records=12)
    high_pairs = RecipeDecisionWork(64, 256 * 256, critic_tokens=64, critic_pool_records=12)
    triton_low = memory.plan_scenes((low_pairs,), resident_bytes=0, budget_bytes=1 << 60)
    triton_high = memory.plan_scenes((high_pairs,), resident_bytes=0, budget_bytes=1 << 60)
    assert triton_low is not None and triton_high is not None
    assert triton_low[0].peak_bytes == triton_high[0].peak_bytes

    fallback = replace(memory, triton_attention=False)
    assert fallback.actor_prior()[0] - memory.actor_prior()[0] == 4 * memory.width * memory.scene_layers
    assert fallback.critic_prior()[0] - memory.critic_prior()[0] == 4 * memory.width * memory.critic_layers
    fb_low = fallback.plan_scenes((low_pairs,), resident_bytes=0, budget_bytes=1 << 60)
    fb_high = fallback.plan_scenes((high_pairs,), resident_bytes=0, budget_bytes=1 << 60)
    assert fb_low is not None and fb_high is not None
    assert fb_high[0].peak_bytes > fb_low[0].peak_bytes

    # Resident bytes shift peak linearly and budget - 1 rejects a singleton.
    single = memory.plan_scenes((low_pairs,), resident_bytes=4096, budget_bytes=1 << 60)
    assert single is not None
    assert single[0].peak_bytes == triton_low[0].peak_bytes + 4096
    assert memory.plan_scenes((low_pairs,), resident_bytes=4096, budget_bytes=single[0].peak_bytes - 1) is None


@pytest.mark.parametrize("triton", [False, True])
def test_greedy_scene_and_critic_invariants_on_random_sequences(triton: bool) -> None:
    rng = Random(20261216)
    memory = RecipeTrainingMemory(
        active_bytes=2 << 20, gradient_bytes=1 << 20, width=64, heads=4, scene_layers=2, scene_hidden=128,
        scene_compute_bytes=2, successor_layers=1, critic_layers=2, critic_feed_forward=128, triton_attention=triton,
    )
    unlimited = 1 << 60
    assert memory.plan_scenes((), resident_bytes=0, budget_bytes=unlimited) == ()
    assert memory.plan_critic((), resident_bytes=0, budget_bytes=unlimited) == ()

    for _ in range(25):
        n = rng.randint(1, 20)
        seq = tuple(
            RecipeDecisionWork(
                rng.randint(8, 128), rng.randint(64, 4096), root_score_bytes=rng.randint(0, 16) * 32 * memory.width,
                critic_tokens=rng.randint(8, 128), successor_rows=rng.randint(0, 128),
                successor_pairs=rng.randint(0, 4096), critic_pool_records=rng.randint(0, 32),
            )
            for _ in range(n)
        )
        resident = rng.randint(0, 1 << 20)
        for planner in (memory.plan_scenes, memory.plan_critic):
            whole = planner(seq, resident_bytes=resident, budget_bytes=unlimited)
            assert whole is not None and len(whole) == 1 and whole[0].stop == n
            singletons = [planner((item,), resident_bytes=resident, budget_bytes=unlimited) for item in seq]
            max_single = max(s[0].peak_bytes for s in singletons if s is not None)
            assert planner(seq, resident_bytes=resident, budget_bytes=max_single - 1) is None
            for budget in (max_single, (max_single + whole[0].peak_bytes) // 2, whole[0].peak_bytes):
                plan = planner(seq, resident_bytes=resident, budget_bytes=budget)
                assert plan is not None
                start = 0
                for batch in plan:
                    assert start < batch.stop <= n
                    assert batch.peak_bytes <= budget
                    recomputed = planner(seq[start:batch.stop], resident_bytes=resident, budget_bytes=unlimited)
                    assert recomputed is not None and recomputed[0].peak_bytes == batch.peak_bytes
                    if batch.stop < n:
                        extended = planner(seq[start:batch.stop + 1], resident_bytes=resident, budget_bytes=unlimited)
                        assert extended is not None and extended[0].peak_bytes > budget
                    start = batch.stop
                assert start == n


def test_greedy_planner_preserves_order_handles_long_spans_and_rejects_over_budget_items() -> None:
    memory = RecipeTrainingMemory(
        active_bytes=1 << 20, gradient_bytes=1 << 20, width=64, heads=4,
        scene_layers=2, scene_hidden=128, scene_compute_bytes=2,
        successor_layers=1, critic_layers=2, critic_feed_forward=128, triton_attention=True,
    )
    unlimited = 1 << 60

    # 1) Long sequences exceeding initial span (128 for actor, 1024 for critic) cover [0, N) without omission.
    long_actor = tuple(
        RecipeDecisionWork(16 + (i % 7), 256, critic_tokens=16 + (i % 5), critic_pool_records=i % 4)
        for i in range(300)
    )
    long_critic = tuple(
        RecipeDecisionWork(8, 64, critic_tokens=12 + (i % 9), critic_pool_records=i % 3)
        for i in range(1300)
    )
    for planner, items in ((memory.plan_scenes, long_actor), (memory.plan_critic, long_critic)):
        whole = planner(items, resident_bytes=0, budget_bytes=unlimited)
        assert whole is not None and len(whole) == 1 and whole[0].stop == len(items)
        # Choose a budget that fits ~1/3 of the whole sequence so span-doubling and multi-cut paths both run.
        budget = memory.step_base + (whole[0].peak_bytes - memory.step_base) // 3
        plan = planner(items, resident_bytes=0, budget_bytes=budget)
        assert plan is not None and len(plan) >= 3
        prev = 0
        for batch in plan:
            assert isinstance(batch, BatchCandidate)
            assert prev < batch.stop <= len(items)
            assert batch.peak_bytes <= budget
            prev = batch.stop
        assert prev == len(items)

    # 2) Single over-budget item at start, middle, or end returns None.
    small = RecipeDecisionWork(8, 64, critic_tokens=8, critic_pool_records=1)
    huge = RecipeDecisionWork(2048, 2048 * 2048, critic_tokens=2048, critic_pool_records=64)
    small_peak = memory.plan_scenes((small,), resident_bytes=0, budget_bytes=unlimited)
    huge_peak = memory.plan_scenes((huge,), resident_bytes=0, budget_bytes=unlimited)
    assert small_peak is not None and huge_peak is not None
    between_budget = huge_peak[0].peak_bytes - 1
    assert between_budget >= small_peak[0].peak_bytes
    for seq in ((huge, small, small), (small, huge, small), (small, small, huge)):
        assert memory.plan_scenes(seq, resident_bytes=0, budget_bytes=between_budget) is None
    critic_huge = memory.plan_critic((huge,), resident_bytes=0, budget_bytes=unlimited)
    assert critic_huge is not None
    assert memory.plan_critic((small, huge, small), resident_bytes=0, budget_bytes=critic_huge[0].peak_bytes - 1) is None

    # 3) Strict input-order preservation: greedy cuts follow exact sequence order.
    light = RecipeDecisionWork(10, 100, critic_tokens=10)
    medium = RecipeDecisionWork(40, 1600, critic_tokens=40)
    heavy = RecipeDecisionWork(70, 4900, critic_tokens=70)
    pair_peak = memory.plan_scenes((light, heavy), resident_bytes=0, budget_bytes=unlimited)
    assert pair_peak is not None
    budget_lh = pair_peak[0].peak_bytes
    # Forward: (light, heavy) fits in 1 batch, then (medium,) -> cuts (2, 3).
    fwd = memory.plan_scenes((light, heavy, medium), resident_bytes=0, budget_bytes=budget_lh)
    # Reversed: (medium, heavy) exceeds budget -> (medium,) then (heavy, light) -> cuts (1, 3).
    rev = memory.plan_scenes((medium, heavy, light), resident_bytes=0, budget_bytes=budget_lh)
    assert fwd is not None and tuple(b.stop for b in fwd) == (2, 3)
    assert rev is not None and tuple(b.stop for b in rev) == (1, 3)


def _rows(*ids: int) -> RecipeRows:
    return RecipeRows(
        len(ids),
        np.arange(len(ids) + 1, dtype=np.uint32),
        np.array(ids, dtype=np.uint32),
        None,
    )


def _decode(
    entities: RecipeRows, routes: RecipeRoutes, *relations: RecipeRelation,
    sections: Sequence[tuple[str, int]] = (),
) -> DecisionRecipes:
    from autospire.engine.training_vocabulary import SECTIONS
    from tests.autospire._native_support import native_decision

    valid_sec = frozenset(SECTIONS)
    op_alias = {"end": "end_turn", "play": "play_card", "use": "play_card", "wait": "end_turn", "move": "play_card"}
    actions = tuple(
        RecipeAction(op_alias.get(a.operation, a.operation), a.command_ordinal, a.operands)
        for a in routes.actions
    )
    return native_decision(
        "decision",
        entities,
        sections=tuple((name if name in valid_sec else "other", count) for name, count in sections) or (("hand", entities.row_count),),
        relations=relations,
        actions=actions,
    )


def _step(
    before: DecisionRecipes,
    after: DecisionRecipes,
    ordinal: int = 0,
    *,
    pairs: Sequence[tuple[int, int]] = (),
    removed: Sequence[int] = (),
    prepared: object | None = None,
    character: str | None = None,
) -> RecipeStep:
    from tests.autospire._native_support import native_decision, native_step

    linked = native_decision(
        after.revision,
        after.entities,
        sections=after.sections,
        relations=tuple(after.relations),
        actions=after.routes.actions if after.routes is not None else (),
        previous=before,
        pairs=pairs,
        removed=removed,
    )
    return native_step(
        before, linked, ordinal, prepared=prepared, character=character,  # type: ignore[arg-type]
    )


def test_planning_record_matches_rust_sentinels_and_expands_all_work_columns() -> None:
    import numpy as np

    counts = PlanningCounts(
        public_rows=3, roots=4, successor_suffix_rows=5, successor_readout_rows=6,
    )
    work = decision_columns(
        (counts, counts, counts, counts._replace(successor_readout_rows=0)),
        np.array([True, True, False, False]), np.array([True, False, True, True]), width=16,
    )
    full = RecipeDecisionWork(
        scene_rows=3, scene_pairs=32**2,
        successor_rows=8, successor_pairs=32**2, public_rows=3, root_score_bytes=2048,
    )
    policy_only = replace(full, successor_rows=0, successor_pairs=0)
    successor_only = replace(full, root_score_bytes=0)
    inactive = replace(policy_only, scene_rows=0, scene_pairs=0, root_score_bytes=0)
    assert work.flags.c_contiguous and work.dtype == np.int64
    assert work.shape == (8, 4)
    np.testing.assert_array_equal(work, work_columns((full, policy_only, successor_only, inactive)))


def test_training_memory_matches_the_shared_capacity_tail_across_a_bucket_boundary() -> None:
    from autospire.torch_model.recipe_policy import RecipePolicy
    from kernels.torch_device import default_device

    device = default_device()
    model = RecipePolicy(8, 16, operations=OPERATIONS, roles=ROLES, heads=2).to(device)
    routes = RecipeRoutes((RecipeAction("end", 0, ()),))
    frames = [_decode(_rows(*(0,) * length), routes) for length in (255, 256)]
    prepared = [model.prepare_decision(frame) for frame in frames]
    steps = [_step(frame, frame, 0, prepared=item)
             for frame, item in zip(frames, prepared, strict=True)]
    work = model.training_memory_work(steps, include_policy=(True, True), include_difference=(False, False))
    pack_data, _, _ = model._scene_pack_encoded(prepared, model._encoded_entities(prepared))
    assert pack_data.starts == (0, 256, 513)
    assert tuple(item.scene_rows for item in work) == (256, 257)
    assert len(pack_data.tokens) == scene_capacity(sum(item.scene_rows for item in work)) == 576


def test_successor_scene_estimate_matches_root_operands() -> None:
    from itertools import pairwise

    from autospire.torch_model.recipe_policy import RecipePolicy
    from kernels.torch_device import default_device

    operands = (RecipeOperand("source", "row", 1),
                RecipeOperand("row", "scalar", 3),
                RecipeOperand("target", "row", 2))
    decision = _decode(_rows(*(0,) * 28), RecipeRoutes((
        RecipeAction("use", 0, ()),
        RecipeAction("use", 1, operands[:1]),
        RecipeAction("use", 2, operands),
    )))
    device = default_device()
    model = RecipePolicy(8, 16, operations=OPERATIONS, roles=ROLES, heads=2).to(device)
    prepared = model.prepare_decision(decision)
    steps = tuple(_step(decision, decision, i, pairs=((0, 0),), prepared=prepared) for i in range(3))
    policies = (False,) * len(steps)
    requests = ((steps, tuple(range(len(steps))), policies, True),)
    batch = model.prepare_training_batch(requests)
    assert batch.successor_batch is not None
    rows = tuple(stop - start for start, stop in pairwise(batch.successor_batch.plan.starts))
    estimated = model.training_memory_work(steps, include_policy=policies, include_difference=(True,) * len(steps))
    assert tuple(shape.scene_rows for shape in estimated) == (29,) * 3
    assert rows == tuple(shape.successor_rows for shape in estimated) == (30, 31, 33)
    assert tuple(shape.successor_pairs for shape in estimated) == (1024, 1024, 4096)


def test_joint_batch_prices_trunk_and_critic_activations_together() -> None:
    memory = RecipeTrainingMemory(0, 0, 16, 2, 2, 32, 4, critic_layers=4)
    shape = RecipeDecisionWork(6, 32**2, critic_tokens=7, critic_pool_records=3)
    trunk = memory.plan_scenes((replace(shape, critic_tokens=0, critic_pool_records=0),),
                               resident_bytes=0, budget_bytes=1 << 60)
    critic = memory.plan_critic((shape,), resident_bytes=0, budget_bytes=1 << 60)
    assert trunk and critic
    scored = replace(shape, root_score_bytes=64 * 32 * memory.width)
    assert memory.plan_critic((scored,), resident_bytes=0, budget_bytes=critic[0].peak_bytes) == critic
    budget = trunk[0].peak_bytes + critic[0].peak_bytes
    assert memory.plan_scenes((shape,), resident_bytes=0, budget_bytes=budget) is not None
    assert memory.plan_scenes((shape,), resident_bytes=0, budget_bytes=budget - 1) is None


def test_candidate_scoring_changes_joint_peak_and_cuts_without_charging_frozen_critic() -> None:
    from autospire.critic_inputs import CriticInputs
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import _Episode, _plan_recipe_update
    from autospire.training.rloo_math import CriticEpisodeData

    model = RecipePolicy(8, 16, operations=OPERATIONS, roles=ROLES, heads=2)
    memory = model.training_memory(0, 0)

    def plan(candidates: int, limit: int = 1 << 30, estimate: RecipeTrainingMemory = memory):
        routes = RecipeRoutes(tuple(RecipeAction("wait", i, ()) for i in range(candidates)))
        frame = _decode(_rows(0, 1, 2), routes)
        step = _step(frame, frame, 0, pairs=((0, 0),))
        private = CriticInputs(frame.revision, None, None, None, None, None)
        episode = _Episode(
            0, (step,) * 2, (True,) * 2, (True,) * 2, (0.,) * 2, 1., True,
            CriticEpisodeData((private,) * 2, (), (False, False, False), _DEFAULT_WEIGHTS, 0.0, 0.0),
        )
        return _plan_recipe_update(model, [episode], memory=estimate, budget_bytes=limit, optimizer_peak_bytes=0)

    few, many = plan(2), plan(64)
    assert many.peak_bytes - few.peak_bytes == 2 * (64 - 2) * 32 * memory.width
    assert few.critic_features == many.critic_features
    assert len(plan(2, few.peak_bytes).shared_batches) == 1
    split = plan(64, few.peak_bytes)
    assert [batch.blocks[0].positions for batch in split.shared_batches] == [(0,), (1,)]
    assert split.peak_bytes <= few.peak_bytes

    calibrator = memory.make_calibrator()
    calibrated = plan(64, estimate=replace(memory, calibrator=calibrator))
    joint, = calibrated.shared_batches
    assert joint.features[3] == 2 * 64 * 32 * memory.width
    assert joint.peak_bytes == calibrator.actor.predict_bytes(joint.features)


def test_single_pass_planner_packs_mixed_characters_and_scales_with_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from autospire.config import DEFAULT_CHARACTER_EXPERT_CHARACTERS
    from autospire.critic_inputs import CriticInputs
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import _Episode, _plan_recipe_update
    from autospire.training.rloo_math import CriticEpisodeData as _CriticEpisode
    from kernels.torch_scene_attention import PackedSceneAttention

    model = RecipePolicy(8, 16, operations=OPERATIONS, roles=ROLES, heads=2)
    monkeypatch.setattr(PackedSceneAttention, "uses_triton", staticmethod(lambda **kwargs: True))
    memory = replace(
        model.training_memory(512 << 20, 80 << 20), width=256, heads=8,
        scene_layers=12, scene_hidden=672, scene_compute_bytes=torch.bfloat16.itemsize,
        successor_layers=1, critic_layers=3, critic_feed_forward=672,
    )
    assert memory.triton_attention

    monkeypatch.setattr(RecipePolicy, "has_character_experts", property(lambda self: True))
    routes = RecipeRoutes(tuple(RecipeAction("wait", i, ()) for i in range(5)))
    frame = _decode(_rows(*(1,) * 52), routes)
    targets = RecipeTargets(tuple(range(52)), frame.entities, tuple(range(52)))
    private = CriticInputs(frame.revision, None, None, None, None, None)
    episodes = []
    characters = DEFAULT_CHARACTER_EXPERT_CHARACTERS
    for index in range(64):
        character = characters[index // 12 % len(characters)]
        step = _step(frame, frame, 0, pairs=((0, 0),) if len(targets) else (), character=character)
        length = 160 if index == 0 else 56
        episodes.append(_Episode(
            index, (step,) * length, (True,) * length, (True,) * length, (0.0,) * length, 1.0, True,
            _CriticEpisode((private,) * length, (), (False, False, False), _DEFAULT_WEIGHTS, 0.0, 0.0),
        ))

    def plan(m: RecipeTrainingMemory, budget: int):
        return _plan_recipe_update(model, episodes, memory=m, budget_bytes=budget, optimizer_peak_bytes=0)

    tight = plan(memory, 8192 << 20)
    wide = plan(memory, 19_000 << 20)
    assert tight.peak_bytes <= 8192 << 20
    assert wide.peak_bytes <= 19_000 << 20
    assert len(wide.shared_batches) <= len(tight.shared_batches)
    assert sum(len(b.positions) for batch in wide.shared_batches for b in batch.blocks) == sum(
        len(e.steps) for e in episodes
    )
    for batch in wide.shared_batches:
        assert all(b.request[3] for b in batch.blocks)


def test_visible_round_capacity_only_limits_frozen_batches() -> None:
    from autospire.critic_inputs import CriticInputs
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import RLOOError, _Episode, _plan_recipe_update
    from autospire.training.rloo_math import CriticEpisodeData

    model = RecipePolicy(8, 16, operations=OPERATIONS, roles=ROLES, heads=2)
    memory = model.training_memory(0, 0)
    frame = _decode(_rows(0, 1, 2), RecipeRoutes((RecipeAction("wait", 0, ()),)))
    step = _step(frame, frame, 0)
    private = CriticInputs(frame.revision, None, None, None, None, None)
    episode = _Episode(
        0, (step,) * 8, (False,) * 8, (False,) * 8, (0.,) * 8, 0., False,
        CriticEpisodeData((private,) * 8, (), (False, False, False), _DEFAULT_WEIGHTS, 0.0, 0.0),
    )

    def plan(capacity: int, budget: int):
        return _plan_recipe_update(
            model, (episode,), memory=memory, budget_bytes=budget, optimizer_peak_bytes=0, visible_bytes=capacity,
        )

    joint, = plan(0, 1 << 30).shared_batches
    # Give the joint batch exactly enough space, but leave the frozen pass
    # room for only part of the episode while its visible rows are live.
    capacity = joint.peak_bytes - int(memory.critic_prior()[0] * 6 * 4)
    limited = plan(capacity, joint.peak_bytes)
    assert len(limited.critic_batches) > 1
    assert limited.shared_batches == (joint,)
    with pytest.raises(RLOOError, match="cannot fit"):
        plan(joint.peak_bytes, joint.peak_bytes)


def test_forced_value_steps_keep_exact_joint_and_frozen_budget_cuts() -> None:
    import numpy as np

    from autospire.critic_inputs import CriticInputs
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import _Episode, _plan_recipe_update
    from autospire.training.rloo_math import CriticEpisodeData

    model = RecipePolicy(8, 16, operations=OPERATIONS, roles=ROLES, heads=2)
    memory = RecipeTrainingMemory(0, 0, 16, 2, 1, 32, 4, critic_layers=1)
    frame = _decode(_rows(*(1,) * 32), RecipeRoutes((RecipeAction("wait", 0, ()),)))
    step = _step(frame, frame, 0)
    private = CriticInputs(frame.revision, None, np.arange(2, dtype=np.uint32), None, None, None)
    episode = _Episode(
        0, (step,) * 5, (False,) * 5, (False,) * 5, (0.,) * 5, 0., False,
        CriticEpisodeData((private,) * 5, (), (False, False, False), _DEFAULT_WEIGHTS, 0.0, 0.0),
    )

    # 32 entities + summary = 33 rows cross the 32-row attention boundary.
    # One private group contributes 3 extra tokens and 2 pooled records.
    scene, _, pairs, _ = memory.actor_prior()
    token, record, attention = memory.critic_prior()
    critic = int(token * 37 + record * 2 + attention * 37**2)
    joint = int(scene * 33 + pairs * 64**2) + critic
    budget = 2 * joint

    def plan(limit: int):
        return _plan_recipe_update(
            model, (episode,), memory=memory, budget_bytes=limit, optimizer_peak_bytes=0,
            visible_bytes=2 * joint - 3 * critic,
        )

    exact = plan(budget)
    assert exact.peak_bytes <= budget
    assert [batch.blocks[0].positions for batch in exact.shared_batches] == [(0, 1), (2, 3), (4,)]
    assert [blocks[0].positions for blocks in exact.critic_batches] == [(0, 1, 2), (3, 4)]

    tight = plan(exact.peak_bytes - 1)
    assert [batch.blocks[0].positions for batch in tight.shared_batches] == [(i,) for i in range(5)]
    assert [blocks[0].positions for blocks in tight.critic_batches] == [(0, 1), (2, 3), (4,)]


def test_round_planner_maps_sparse_mixed_experts_and_private_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from autospire.critic_inputs import CriticInputs
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import _Episode, _plan_recipe_update
    from autospire.training.rloo_math import CriticEpisodeData as _CriticEpisode

    model = RecipePolicy(8, 16, operations=OPERATIONS, roles=ROLES, heads=2)
    monkeypatch.setattr(RecipePolicy, "has_character_experts", property(lambda self: True))
    routes = RecipeRoutes((RecipeAction("wait", 0, ()),))
    frame = _decode(_rows(0, 1, 2), routes)
    steps = tuple(
        _step(frame, frame, 0, character=name)
        for name in ("Silent", "Ironclad", "Defect", "CHARACTER.SILENT")
    )
    private = tuple(
        CriticInputs(frame.revision, None, np.arange(count, dtype=np.uint32), None, None, None)
        for count in (0, 3, 2, 0)
    )
    episodes = (
        _Episode(0, steps, (True, False, True, True), (False,) * 4, (0.,) * 4, 1., True,
                 _CriticEpisode(private, (), (False, False, False), _DEFAULT_WEIGHTS, 0.0, 0.0)),
        _Episode(1, steps, (False, False, True, False), (False,) * 4, (0.,) * 4, 1., True),
    )
    memory = replace(model.training_memory(0, 0), critic_layers=3, critic_feed_forward=256)
    plan = _plan_recipe_update(model, episodes, memory=memory, budget_bytes=1 << 30, optimizer_peak_bytes=0)
    # Route A1: episodes are grouped only by private flag, so all 4 mixed-character steps of episode 0 merge.
    assert [[(b.episode.index, b.positions) for b in batch.blocks] for batch in plan.shared_batches] == [
        [(0, (0, 1, 2, 3))], [(1, (2,))],
    ]
    assert [[(b.episode.index, b.positions) for b in batch] for batch in plan.critic_batches] == [
        [(0, (0, 1, 2, 3))],
    ]
    assert plan.critic_features == ((29.0, 5.0, 217.0),)


def test_joint_calibration_uses_measured_peak_with_safety_margin() -> None:
    cal = MemoryCalibrator((100_000., 50_000., 0.), (10.,))
    features = (2000., 2000., 0.)
    for _ in range(64):
        cal.observe("actor", features, base_bytes=0, peak_bytes=195_000_000)
    assert 1.10 <= cal.actor.predict_bytes(features) / 195_000_000 < 1.14


def test_plan_recipe_update_splits_large_critic_batches_four_ways() -> None:
    from autospire.critic_inputs import CriticInputs
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import _Episode, _plan_recipe_update
    from autospire.training.rloo_math import CriticEpisodeData as _CriticEpisode

    model = RecipePolicy(8, 16, operations=OPERATIONS, roles=ROLES, heads=2)
    routes = RecipeRoutes((RecipeAction("wait", 0, ()),))
    frame = _decode(_rows(0, 1, 2), routes)
    step = _step(frame, frame, 0)
    priv = CriticInputs(frame.revision, None, np.arange(2, dtype=np.uint32), None, None, None)
    memory = replace(model.training_memory(0, 0), critic_layers=3, critic_feed_forward=256)

    def _plan_for(count: int):
        steps = (step,) * count
        private = (priv,) * count
        ep = _Episode(
            0, steps, (True,) * count, (False,) * count, (0.,) * count, 1., True,
            _CriticEpisode(private, (), (False, False, False), _DEFAULT_WEIGHTS, 0.0, 0.0),
        )
        return _plan_recipe_update(model, (ep,), memory=memory, budget_bytes=1 << 30, optimizer_peak_bytes=0)

    small_plan = _plan_for(64)
    assert len(small_plan.critic_batches) == 1

    large_plan = _plan_for(520)
    assert len(large_plan.critic_batches) == 4
    counts = [sum(len(block.positions) for block in batch) for batch in large_plan.critic_batches]
    assert sum(counts) == 520
    assert max(counts) - min(counts) <= 1

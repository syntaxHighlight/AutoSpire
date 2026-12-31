from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import ceil
from random import Random

import numpy as np
import pytest

from autospire.recipes import DecisionRecipes, RecipeAction, RecipeRelation, RecipeRoutes, RecipeRows
from autospire.representation.packing import scene_capacity
from autospire.representation.planning import PlanningCounts, RecipeDecisionWork, decision_columns, work_columns
from autospire.representation.recipe_steps import RecipeStep
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.training.batching import BatchCandidate, MemoryCalibrator, OnlineStageModel, RecipeTrainingMemory


def _predict_bytes(model: OnlineStageModel, features: Sequence[float]) -> int:
    return int(ceil(sum(w * f for w, f in zip(model.weights(), features, strict=True))))


def test_online_stage_model_converges_and_clamps_under_collinearity() -> None:
    # Overestimation (0.65x of prior): converges down safely while preserving >= 1.12x margin.
    model = OnlineStageModel((100_000.0, 50_000.0))
    features = (2000.0, 2000.0)  # prior_total = 300 MiB (perfectly collinear across batches)
    true_bytes = int(300_000_000 * 0.65)
    initial = _predict_bytes(model, features)
    for _ in range(15):
        model.observe(features, true_bytes)
    assert model.observations == 15
    assert _predict_bytes(model, features) < initial
    assert _predict_bytes(model, features) >= int(true_bytes * 1.10)
    assert all(0.25 <= v <= 3.0 for v in model._theta)

    # Underestimation (1.5x of prior): margin jumps immediately on first spike, then theta adapts.
    under = OnlineStageModel((100_000.0, 50_000.0))
    spike = int(300_000_000 * 1.50)
    under.observe(features, spike)
    assert _predict_bytes(under, features) >= spike
    for _ in range(12):
        under.observe(features, spike)
    assert _predict_bytes(under, features) >= int(spike * 1.10)
    assert all(0.25 <= v <= 3.0 for v in under._theta)


def test_memory_calibrator_brakes_on_alloc_retries_and_high_vram_water() -> None:
    cal = MemoryCalibrator((100_000.0, 50_000.0, 0.0))
    base_margin = cal.model.margin
    cal.observe((1000.0, 1000.0, 0.0), base_bytes=100 << 20, peak_bytes=200 << 20, retries_delta=1)
    assert cal.alloc_retries == 1 and cal.pressure_events == 1
    assert cal.model.margin > base_margin

    # High VRAM watermark (> 90% total VRAM) also triggers global pressure brake even with 0 retries.
    before = cal.model.margin
    cal.observe(
        (1000.0, 100.0, 0.0),
        base_bytes=100 << 20, peak_bytes=95 << 20, retries_delta=0, total_vram_bytes=100 << 20,
    )
    assert cal.alloc_retries == 1 and cal.pressure_events == 2
    assert cal.model.margin > before

    # Active peak below 90% total VRAM does not trigger the pressure brake;
    # 8 clean observations recover the cooldown triggered by >90% VRAM watermark.
    before_clean = cal.model.margin
    for _ in range(8):
        cal.observe(
            (1000.0, 1000.0, 0.0),
            base_bytes=40 << 20, peak_bytes=70 << 20, retries_delta=0,
            total_vram_bytes=100 << 20,
        )
    assert cal.alloc_retries == 1 and cal.pressure_events == 2
    assert cal.model.margin <= before_clean
    assert cal._pressure_cooldown == 0


def test_memory_calibrator_cooldown_and_backoff_tighten_greedy_splits() -> None:
    memory = RecipeTrainingMemory(
        active_bytes=10 << 20, gradient_bytes=5 << 20, width=64, heads=4,
        scene_layers=2, scene_hidden=128, scene_compute_bytes=2,
        critic_layers=2, critic_feed_forward=128, triton_attention=True,
    )
    cal = memory.make_calibrator()
    calibrated = replace(memory, calibrator=cal)
    # Warm up past the 32-observation threshold so normal sampling drops to every 8th batch.
    # Features must exceed the 16 MiB minimum observation signal to register.
    joint_features = (5000.0, 0.0, 0.0, 5000.0, 100.0, 0.0)
    prior_bytes = _predict_bytes(cal.model, joint_features)
    for _ in range(32):
        cal.observe(joint_features, base_bytes=0, peak_bytes=prior_bytes)
    assert cal.model.observations == 32
    assert [cal.should_sample() for _ in range(8)] == [False] * 7 + [True]

    seq = tuple(
        RecipeDecisionWork(
            64, 64 * 64, root_score_bytes=2048, critic_tokens=64,
            critic_pool_records=8,
        )
        for _ in range(16)
    )
    whole = calibrated.plan_scenes(seq, resident_bytes=0, budget_bytes=1 << 60)
    assert whole is not None and len(whole) == 1
    tight_budget = whole[0].peak_bytes

    # Trigger an allocator-retry pressure event: margin backs off and cooldown lasts 8 clean batches.
    margin_before = cal.model.margin
    cal.observe(
        joint_features, base_bytes=0, peak_bytes=prior_bytes,
        retries_delta=1, update_weights=False,
    )
    assert cal.alloc_retries == 1 and cal.pressure_events == 1
    assert cal.model.margin > margin_before
    # Under the same budget, backed-off margins must split the batch more tightly.
    after_backoff = calibrated.plan_scenes(seq, resident_bytes=0, budget_bytes=tight_budget)
    assert after_backoff is not None and len(after_backoff) > 1
    assert all(batch.peak_bytes <= tight_budget for batch in after_backoff)
    assert after_backoff[-1].stop == len(seq)

    # Cooldown forces sampling on every batch for 8 clean observations, then returns to 1-in-8.
    for _ in range(8):
        assert cal.should_sample() is True
        cal.observe(
            joint_features, base_bytes=0, peak_bytes=prior_bytes,
            retries_delta=0, update_weights=False,
        )
    assert cal._pressure_cooldown == 0
    assert [cal.should_sample() for _ in range(8)] == [False] * 7 + [True]


def test_scene_planners_respect_monotonicity_and_triton_scaling() -> None:
    memory = RecipeTrainingMemory(
        active_bytes=80 << 20, gradient_bytes=64 << 20, width=256, heads=8,
        scene_layers=6, scene_hidden=640, scene_compute_bytes=2,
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
def test_greedy_scene_invariants_on_random_sequences(triton: bool) -> None:
    rng = Random(20261216)
    memory = RecipeTrainingMemory(
        active_bytes=2 << 20, gradient_bytes=1 << 20, width=64, heads=4, scene_layers=2, scene_hidden=128,
        scene_compute_bytes=2, critic_layers=2, critic_feed_forward=128, triton_attention=triton,
    )
    unlimited = 1 << 60
    assert memory.plan_scenes((), resident_bytes=0, budget_bytes=unlimited) == ()

    for _ in range(25):
        n = rng.randint(1, 20)
        seq = tuple(
            RecipeDecisionWork(
                rng.randint(8, 128), rng.randint(64, 4096), root_score_bytes=rng.randint(0, 16) * 32 * memory.width,
                critic_tokens=rng.randint(8, 128), critic_pool_records=rng.randint(0, 32),
            )
            for _ in range(n)
        )
        resident = rng.randint(0, 1 << 20)
        planner = memory.plan_scenes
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
        critic_layers=2, critic_feed_forward=128, triton_attention=True,
    )
    unlimited = 1 << 60

    # 1) Long sequence exceeding initial span (128) covers [0, N) without omission.
    long_actor = tuple(
        RecipeDecisionWork(16 + (i % 7), 256, critic_tokens=16 + (i % 5), critic_pool_records=i % 4)
        for i in range(300)
    )
    whole = memory.plan_scenes(long_actor, resident_bytes=0, budget_bytes=unlimited)
    assert whole is not None and len(whole) == 1 and whole[0].stop == len(long_actor)
    budget = memory.step_base + (whole[0].peak_bytes - memory.step_base) // 3
    plan = memory.plan_scenes(long_actor, resident_bytes=0, budget_bytes=budget)
    assert plan is not None and len(plan) >= 3
    prev = 0
    for batch in plan:
        assert isinstance(batch, BatchCandidate)
        assert prev < batch.stop <= len(long_actor)
        assert batch.peak_bytes <= budget
        prev = batch.stop
    assert prev == len(long_actor)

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

    # 3) Strict input-order preservation: greedy cuts follow exact sequence order.
    light = RecipeDecisionWork(10, 100, critic_tokens=10)
    medium = RecipeDecisionWork(40, 1600, critic_tokens=40)
    heavy = RecipeDecisionWork(70, 4900, critic_tokens=70)
    pair_peak = memory.plan_scenes((light, heavy), resident_bytes=0, budget_bytes=unlimited)
    assert pair_peak is not None
    budget_lh = pair_peak[0].peak_bytes
    fwd = memory.plan_scenes((light, heavy, medium), resident_bytes=0, budget_bytes=budget_lh)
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
    prepared: object | None = None,
    character: str | None = None,
) -> RecipeStep:
    from tests.autospire._native_support import native_step

    return native_step(
        before, after, ordinal, prepared=prepared, character=character,  # type: ignore[arg-type]
    )


def test_planning_record_matches_rust_sentinels_and_expands_all_work_columns() -> None:
    import numpy as np

    counts = PlanningCounts(public_rows=3, roots=4)
    work = decision_columns(
        (counts, counts),
        np.array([True, False]), width=16,
    )
    active = RecipeDecisionWork(
        scene_rows=3, scene_pairs=32**2,
        public_rows=3, root_score_bytes=2048,
    )
    inactive = replace(active, scene_rows=0, scene_pairs=0, root_score_bytes=0)
    assert work.flags.c_contiguous and work.dtype == np.int64
    assert work.shape == (6, 2)
    np.testing.assert_array_equal(work, work_columns((active, inactive)))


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
    work = model.training_memory_work(steps, include_policy=(True, True))
    batch = model.prepare_training_batch(((steps, (0, 1), (True, True)),))
    assert batch.packed is not None
    assert batch.packed.token_starts == (0, 256, 513)
    assert tuple(item.scene_rows for item in work) == (256, 257)
    assert scene_capacity(sum(item.scene_rows for item in work)) == 576


def test_joint_batch_prices_trunk_and_critic_activations_together() -> None:
    memory = RecipeTrainingMemory(0, 0, 16, 2, 2, 32, 4, critic_layers=4)
    shape = RecipeDecisionWork(6, 32**2, critic_tokens=7, critic_pool_records=3)
    trunk = memory.plan_scenes((replace(shape, critic_tokens=0, critic_pool_records=0),),
                               resident_bytes=0, budget_bytes=1 << 60)
    token_w, record_w, pair_w = memory.critic_prior()
    critic_bytes = int(token_w * 7 + record_w * 3 + pair_w * 49)
    assert trunk
    budget = trunk[0].peak_bytes + critic_bytes
    assert memory.plan_scenes((shape,), resident_bytes=0, budget_bytes=budget) is not None
    assert memory.plan_scenes((shape,), resident_bytes=0, budget_bytes=budget - 1) is None


def test_candidate_scoring_changes_joint_peak_and_cuts() -> None:
    from autospire.representation.critic_inputs import CriticInputs
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import _Episode, _plan_recipe_update
    from autospire.training.rloo_math import CriticEpisodeData

    model = RecipePolicy(8, 16, operations=OPERATIONS, roles=ROLES, heads=2)
    memory = model.training_memory(0, 0)

    def plan(candidates: int, limit: int = 1 << 30, estimate: RecipeTrainingMemory = memory):
        routes = RecipeRoutes(tuple(RecipeAction("wait", i, ()) for i in range(candidates)))
        frame = _decode(_rows(0, 1, 2), routes)
        step = _step(frame, frame, 0)
        private = CriticInputs(frame.revision, None, None, None, None, None)
        episode = _Episode(
            0, (step,) * 2, (True,) * 2, (0.,) * 2, True,
            CriticEpisodeData(
                (private,) * 2, (), 0.0,
                np.zeros(2), np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32),
            ),
        )
        return _plan_recipe_update(model, [episode], memory=estimate, budget_bytes=limit, optimizer_peak_bytes=0)

    few, many = plan(2), plan(64)
    assert many.peak_bytes - few.peak_bytes == 2 * (64 - 2) * 32 * memory.width
    assert len(plan(2, few.peak_bytes).shared_batches) == 1
    split = plan(64, few.peak_bytes)
    assert [batch.blocks[0].positions for batch in split.shared_batches] == [(0,), (1,)]
    assert split.peak_bytes <= few.peak_bytes

    calibrator = memory.make_calibrator()
    calibrated = plan(64, estimate=replace(memory, calibrator=calibrator))
    joint, = calibrated.shared_batches
    assert joint.features[2] == 2 * 64 * 32 * memory.width
    assert joint.peak_bytes == _predict_bytes(calibrator.model, joint.features)


def test_single_pass_planner_packs_mixed_characters_and_scales_with_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from autospire.config import DEFAULT_CHARACTER_EXPERT_CHARACTERS
    from autospire.representation.critic_inputs import CriticInputs
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import _Episode, _plan_recipe_update
    from autospire.training.rloo_math import CriticEpisodeData as _CriticEpisode
    from kernels.torch_scene_attention import PackedSceneAttention

    model = RecipePolicy(8, 16, operations=OPERATIONS, roles=ROLES, heads=2)
    monkeypatch.setattr(PackedSceneAttention, "uses_triton", staticmethod(lambda **kwargs: True))
    memory = replace(
        model.training_memory(512 << 20, 80 << 20), width=256, heads=8,
        scene_layers=12, scene_hidden=672, scene_compute_bytes=torch.bfloat16.itemsize,
        critic_layers=3, critic_feed_forward=672,
    )
    assert memory.triton_attention

    monkeypatch.setattr(RecipePolicy, "has_character_experts", property(lambda self: True))
    routes = RecipeRoutes(tuple(RecipeAction("wait", i, ()) for i in range(5)))
    frame = _decode(_rows(*(1,) * 52), routes)
    private = CriticInputs(frame.revision, None, None, None, None, None)
    episodes = []
    characters = DEFAULT_CHARACTER_EXPERT_CHARACTERS
    for index in range(64):
        character = characters[index // 12 % len(characters)]
        step = _step(frame, frame, 0, character=character)
        length = 160 if index == 0 else 56
        episodes.append(_Episode(
            index, (step,) * length, (True,) * length, (0.0,) * length, True,
            _CriticEpisode(
                (private,) * length, (), 0.0,
                np.zeros(length), np.zeros(length, dtype=np.float32), np.zeros(length, dtype=np.float32),
            ),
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


def test_forced_value_steps_keep_exact_joint_budget_cuts() -> None:
    import numpy as np

    from autospire.representation.critic_inputs import CriticInputs
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import _Episode, _plan_recipe_update
    from autospire.training.rloo_math import CriticEpisodeData

    model = RecipePolicy(8, 16, operations=OPERATIONS, roles=ROLES, heads=2)
    memory = RecipeTrainingMemory(0, 0, 16, 2, 1, 32, 4, critic_layers=1)
    frame = _decode(_rows(*(1,) * 32), RecipeRoutes((RecipeAction("wait", 0, ()),)))
    step = _step(frame, frame, 0)
    private = CriticInputs(frame.revision, None, np.arange(2, dtype=np.uint32), None, None, None)
    episode = _Episode(
        0, (step,) * 5, (False,) * 5, (0.,) * 5, False,
        CriticEpisodeData(
            (private,) * 5, (), 0.0,
            np.zeros(5), np.zeros(5, dtype=np.float32), np.zeros(5, dtype=np.float32),
        ),
    )

    scene, pairs, _ = memory.actor_prior()
    token, record, attention = memory.critic_prior()
    critic = int(token * 37 + record * 2 + attention * 37**2)
    joint = int(scene * 33 + pairs * 64**2) + critic
    budget = 2 * joint

    def plan(limit: int):
        return _plan_recipe_update(
            model, (episode,), memory=memory, budget_bytes=limit, optimizer_peak_bytes=0,
        )

    exact = plan(budget)
    assert exact.peak_bytes <= budget
    assert [batch.blocks[0].positions for batch in exact.shared_batches] == [(0, 1), (2, 3), (4,)]

    tight = plan(exact.peak_bytes - 1)
    assert [batch.blocks[0].positions for batch in tight.shared_batches] == [(i,) for i in range(5)]


def test_round_planner_maps_sparse_mixed_experts_and_private_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from autospire.representation.critic_inputs import CriticInputs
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
        _Episode(0, steps, (True, False, True, True), (0.,) * 4, True,
                 _CriticEpisode(
                     private, (), 0.0,
                     np.zeros(4), np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32),
                 )),
        _Episode(1, steps, (False, False, True, False), (0.,) * 4, True),
    )
    memory = replace(model.training_memory(0, 0), critic_layers=3, critic_feed_forward=256)
    plan = _plan_recipe_update(model, episodes, memory=memory, budget_bytes=1 << 30, optimizer_peak_bytes=0)
    assert [[(b.episode.index, b.positions) for b in batch.blocks] for batch in plan.shared_batches] == [
        [(0, (0, 1, 2, 3))], [(1, (2,))],
    ]


def test_joint_calibration_uses_measured_peak_with_safety_margin() -> None:
    cal = MemoryCalibrator((100_000., 50_000., 0.))
    features = (2000., 2000., 0.)
    for _ in range(64):
        cal.observe(features, base_bytes=0, peak_bytes=195_000_000)
    assert 1.10 <= _predict_bytes(cal.model, features) / 195_000_000 < 1.14


def test_plan_recipe_update_splits_single_huge_group_only_for_prefetch_overlap() -> None:
    from autospire.representation.critic_inputs import CriticInputs
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import _Episode, _plan_recipe_update
    from autospire.training.rloo_math import CriticEpisodeData as _CriticEpisode

    model = RecipePolicy(8, 16, operations=OPERATIONS, roles=ROLES, heads=2)
    routes = RecipeRoutes((RecipeAction("wait", 0, ()),))
    frame = _decode(_rows(0, 1, 2), routes)
    step = _step(frame, frame, 0)
    priv = CriticInputs(frame.revision, None, np.arange(2, dtype=np.uint32), None, None, None)
    memory = replace(model.training_memory(0, 0), critic_layers=3, critic_feed_forward=256)

    def _plan_for(count: int, budget: int = 1 << 30):
        steps = (step,) * count
        private = (priv,) * count
        ep = _Episode(
            0, steps, (True,) * count, (0.,) * count, True,
            _CriticEpisode(
                private, (), 0.0,
                np.zeros(count), np.zeros(count, dtype=np.float32), np.zeros(count, dtype=np.float32),
            ),
        )
        return _plan_recipe_update(model, (ep,), memory=memory, budget_bytes=budget, optimizer_peak_bytes=0)

    small_plan = _plan_for(64)
    assert len(small_plan.shared_batches) == 1

    # Single huge group (>=512 steps) that fits in 1 VRAM batch splits cleanly into 2 batches for prefetch overlap
    # (no blind 4-way fragmentation).
    large_plan = _plan_for(520)
    assert len(large_plan.shared_batches) == 2
    counts = [sum(len(block.positions) for block in batch.blocks) for batch in large_plan.shared_batches]
    assert sum(counts) == 520
    assert max(counts) - min(counts) <= 1


def test_memory_calibrator_adapts_weights_and_brakes_on_alloc_retries() -> None:
    m = RecipeTrainingMemory(1 << 20, 1 << 20, 256, 8, 8, 672, 2, triton_attention=True)
    cal = m.make_calibrator()
    s = RecipeDecisionWork(500, 10, root_score_bytes=10 * 32 * m.width)
    before = m.plan_scenes([s] * 100, resident_bytes=0, budget_bytes=1 << 60)
    assert before is not None and len(before) == 1
    prior_ws = before[0].peak_bytes - (m.active_bytes + 2 * m.gradient_bytes)

    # Simulate true CUDA allocations running at 65% of the analytical prior.
    features = (50_000.0, 0.0, 100 * s.root_score_bytes, 0.0, 0.0, 0.0)
    for _ in range(8):
        cal.observe(features, base_bytes=0, peak_bytes=int(prior_ws * 0.65))
    calibrated = replace(m, calibrator=cal)
    after = calibrated.plan_scenes([s] * 100, resident_bytes=0, budget_bytes=1 << 60)
    assert after is not None and after[0].peak_bytes < before[0].peak_bytes
    assert after[0].peak_bytes >= int(prior_ws * 0.65)

    # Allocator retry pressure immediately brakes safety margins.
    margin_before = cal.model.margin
    cal.observe(features, base_bytes=0, peak_bytes=int(prior_ws * 0.65), retries_delta=1)
    assert cal.alloc_retries == 1 and cal.pressure_events == 1
    assert cal.model.margin > margin_before

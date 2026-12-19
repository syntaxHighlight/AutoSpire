from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from random import Random
from struct import pack

import numpy as np
import pytest

from autospire.recipes import DecisionRecipes, RecipeAction, RecipeOperand, RecipeRelation, RecipeRoutes, RecipeRows
from autospire.representation.packing import scene_capacity
from autospire.representation.planning import PlanningCounts, RecipeDecisionWork, decision_columns, work_columns
from autospire.representation.recipe_steps import RecipeStep, RecipeTargets
from autospire.training.batch_planning import BatchCandidate, plan_batches
from autospire.training.batching import MemoryCalibrator, OnlineStageModel, RecipeTrainingMemory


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
    cal = MemoryCalibrator((100_000.0, 50_000.0, 0.0), (80_000.0, 10_000.0, 0.0), (50_000.0, 25_000.0))
    base_margins = (cal.actor.margin, cal.critic.margin, cal.history.margin)
    cal.observe("actor", (1000.0, 1000.0, 0.0), base_bytes=100 << 20, peak_bytes=200 << 20, retries_delta=1)
    assert cal.alloc_retries == 1 and cal.pressure_events == 1
    assert cal.actor.margin > base_margins[0]
    assert cal.critic.margin > base_margins[1]
    assert cal.history.margin > base_margins[2]

    # High VRAM watermark (> 90% total VRAM) also triggers global pressure brake even with 0 retries.
    before = cal.critic.margin
    cal.observe(
        "critic", (1000.0, 100.0, 0.0),
        base_bytes=100 << 20, peak_bytes=95 << 20, retries_delta=0, total_vram_bytes=100 << 20,
    )
    assert cal.alloc_retries == 1 and cal.pressure_events == 2
    assert cal.critic.margin > before


def test_history_and_scene_planners_respect_monotonicity_and_triton_scaling() -> None:
    memory = RecipeTrainingMemory(
        active_bytes=80 << 20, gradient_bytes=64 << 20, width=256, heads=8,
        scene_layers=6, scene_hidden=640, scene_compute_bytes=2, history_slots=4,
        history_layers=2, history_pool_pads_keys=False, successor_layers=1,
        critic_layers=3, critic_feed_forward=640, triton_attention=True,
    )
    fixed = memory.active_bytes + 2 * memory.gradient_bytes
    one, _ = memory.history_peak(1, 160, 160 * 34, 160, 33, pool_rows=160 * 16)
    two, _ = memory.history_peak(2, 160, 320 * 34, 320, 33, pool_rows=320 * 16)
    assert abs((two - fixed) - 2 * (one - fixed)) <= 1

    # Triton O(L) ignores quadratic attention pairs; non-Triton charges pairs.
    low_pairs = RecipeDecisionWork(0, 0, 64, 64 * 64, critic_tokens=64, critic_pool_records=12)
    high_pairs = RecipeDecisionWork(0, 0, 64, 256 * 256, critic_tokens=64, critic_pool_records=12)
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


def test_history_scan_padding_cost_scales_with_slots() -> None:
    memory = RecipeTrainingMemory(
        active_bytes=0, gradient_bytes=0, width=16, heads=2, scene_layers=1, scene_hidden=64,
        scene_compute_bytes=4, history_slots=1, history_layers=2, history_pool_pads_keys=True, history_width=32,
    )

    def padding_cost(estimate: RecipeTrainingMemory) -> tuple[int, int]:
        balanced_bytes, balanced_work = estimate.history_peak(2, 3, 24, 6, 4, pool_rows=21)
        ragged_bytes, ragged_work = estimate.history_peak(2, 5, 24, 6, 4, pool_rows=21)
        extra_resident = estimate.history_resident_bytes(2, 5) - estimate.history_resident_bytes(2, 3)
        return ragged_bytes - balanced_bytes - extra_resident, ragged_work - balanced_work

    one_slot_bytes, one_slot_work = padding_cost(memory)
    four_slot_bytes, four_slot_work = padding_cost(replace(memory, history_slots=4))
    assert one_slot_bytes > 0 and one_slot_work > 0
    assert four_slot_bytes == 4 * one_slot_bytes
    assert four_slot_work == 4 * one_slot_work


@pytest.mark.parametrize("triton", [False, True])
def test_greedy_scene_and_critic_invariants_on_random_sequences(triton: bool) -> None:
    rng = Random(20261216)
    memory = RecipeTrainingMemory(
        active_bytes=2 << 20, gradient_bytes=1 << 20, width=64, heads=4, scene_layers=2, scene_hidden=128,
        scene_compute_bytes=2, history_slots=2, history_layers=1, history_pool_pads_keys=not triton,
        successor_layers=1, critic_layers=2, critic_feed_forward=128, triton_attention=triton,
    )
    unlimited = 1 << 60
    assert memory.plan_scenes((), resident_bytes=0, budget_bytes=unlimited) == ()
    assert memory.plan_critic((), resident_bytes=0, budget_bytes=unlimited) == ()

    for _ in range(25):
        n = rng.randint(1, 20)
        seq = tuple(
            RecipeDecisionWork(
                10, 8, rng.randint(8, 128), rng.randint(64, 4096), root_score_bytes=rng.randint(0, 16) * 32 * memory.width,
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


def _solve_plan_bruteforce(
    candidates: Sequence[Sequence[BatchCandidate]], budget_bytes: int,
) -> tuple[BatchCandidate, ...] | None:
    size = len(candidates)
    best_key: tuple[int, int, tuple[int, ...]] | None = None
    best_plan: tuple[BatchCandidate, ...] | None = None

    def search(start: int, path: list[BatchCandidate], total_cost: int) -> None:
        nonlocal best_key, best_plan
        if start == size:
            key = (total_cost, len(path), tuple(-batch.stop for batch in path))
            if best_key is None or key < best_key:
                best_key = key
                best_plan = tuple(path)
            return
        for batch in candidates[start]:
            if batch.peak_bytes > budget_bytes:
                continue
            path.append(batch)
            search(batch.stop, path, total_cost + batch.cost)
            path.pop()

    search(0, [], 0)
    return best_plan


@pytest.mark.parametrize(
    ("candidates", "expected_cuts"),
    [
        pytest.param((), (), id="empty"),
        pytest.param(
            ((BatchCandidate(1, 13, 1), BatchCandidate(2, 10, 1)), ()),
            (2,),
            id="over-budget-prefix-and-feasible-extension",
        ),
        pytest.param(
            ((BatchCandidate(1, 10, 1),), (BatchCandidate(2, 11, 1),)),
            None,
            id="uncoverable-suffix",
        ),
        pytest.param(
            (
                (BatchCandidate(1, 4, 1), BatchCandidate(2, 6, 3)),
                (BatchCandidate(2, 4, 1),),
            ),
            (1, 2),
            id="cost-before-batch-count",
        ),
        pytest.param(
            (
                (BatchCandidate(1, 4, 1), BatchCandidate(2, 6, 1)),
                (BatchCandidate(4, 4, 2),),
                (BatchCandidate(3, 4, 1),),
                (BatchCandidate(4, 4, 1),),
            ),
            (1, 4),
            id="batch-count-before-longest-first-cut",
        ),
        pytest.param(
            (
                (BatchCandidate(1, 4, 1), BatchCandidate(2, 6, 1)),
                (BatchCandidate(3, 4, 1),),
                (BatchCandidate(3, 4, 1),),
            ),
            (2, 3),
            id="longest-first-cut-breaks-tie",
        ),
    ],
)
def test_plan_batches_boundaries(
    candidates: tuple[tuple[BatchCandidate, ...], ...],
    expected_cuts: tuple[int, ...] | None,
) -> None:
    expected = _solve_plan_bruteforce(candidates, budget_bytes=10)
    assert (
        None if expected is None else tuple(batch.stop for batch in expected)
    ) == expected_cuts
    assert plan_batches(candidates, budget_bytes=10) == expected


def test_plan_batches_matches_bruteforce_oracle_on_small_random_tables() -> None:
    random = Random(20261209)
    for case in range(160):
        size = random.randint(1, 10)
        budget_bytes = random.randint(1, 12)
        candidates: list[list[BatchCandidate]] = []
        for start in range(size):
            row = [
                BatchCandidate(
                    stop=stop,
                    peak_bytes=random.randint(1, 12),
                    cost=random.randint(1, 3),
                )
                for stop in range(start + 1, size + 1)
                if random.random() < 0.8
            ]
            random.shuffle(row)
            candidates.append(row)

        assert plan_batches(
            tuple(iter(row) for row in candidates), budget_bytes,
        ) == _solve_plan_bruteforce(candidates, budget_bytes), (case, budget_bytes, candidates)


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
    return DecisionRecipes("decision", entities, tuple(sections), tuple(relations), routes)


def test_planning_record_matches_rust_sentinels_and_expands_all_work_columns() -> None:
    import numpy as np

    # Same wire sample as settle.rs::planning_record_matches_python_sentinels.
    record = pack("=6I", *range(1, 7))
    counts = PlanningCounts(
        history_rows=1, history_pool_rows=2, public_rows=3, roots=4, successor_suffix_rows=5, successor_readout_rows=6,
    )
    assert counts.pack() == record
    work = decision_columns(
        record * 3 + counts._replace(successor_readout_rows=0).pack(),
        np.array([True, True, False, False]), np.array([True, False, True, True]), slots=26, width=16,
    )
    full = RecipeDecisionWork(
        history_rows=1, history_pool_rows=2, scene_rows=29, scene_pairs=32**2,
        successor_rows=34, successor_pairs=64**2, public_rows=3, root_score_bytes=2048,
    )
    policy_only = replace(full, successor_rows=0, successor_pairs=0)
    successor_only = replace(full, root_score_bytes=0)
    inactive = replace(policy_only, scene_rows=0, scene_pairs=0, root_score_bytes=0)
    assert work.flags.c_contiguous and work.dtype == np.int64
    assert work.shape == (10, 4)
    np.testing.assert_array_equal(work, work_columns((full, policy_only, successor_only, inactive)))


def test_training_memory_matches_the_shared_capacity_tail_across_a_bucket_boundary() -> None:
    import torch

    from autospire.torch_model.recipe_policy import RecipePolicy
    from kernels.torch_device import default_device

    device = default_device()
    model = RecipePolicy(8, 16, operations=("end",), roles=(), heads=2).to(device)
    routes = RecipeRoutes((RecipeAction("end", 0, ()),))
    frames = [_decode(_rows(*(0,) * length), routes) for length in (254, 255)]
    prepared = [model.prepare_decision(frame) for frame in frames]
    steps = [RecipeStep(frame, 0, RecipeTargets((), frame.entities, ()), item, after=frame)
             for frame, item in zip(frames, prepared, strict=True)]
    work = model.training_memory_work(steps, include_policy=(True, True), include_difference=(False, False))
    pack_data, _, _ = model._scene_pack_encoded(
        prepared, model._encoded_entities(prepared),
        torch.cat([model.history.empty_history(torch.float32)] * 2, dim=0),
    )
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
    model = RecipePolicy(8, 16, operations=("use",), roles=("source", "row", "target"), heads=2).to(device)
    targets = RecipeTargets((0,), decision.entities, (0,))
    prepared = model.prepare_decision(decision)
    steps = tuple(RecipeStep(decision, i, targets, prepared, after=decision) for i in range(3))
    policies = (False,) * len(steps)
    requests = ((steps, tuple(range(len(steps))), policies, True),)
    batch = model.prepare_training_batch(requests)
    assert batch.successor_batch is not None
    rows = tuple(stop - start for start, stop in pairwise(batch.successor_batch.plan.starts))
    estimated = model.training_memory_work(steps, include_policy=policies, include_difference=(True,) * len(steps))
    assert tuple(shape.scene_rows for shape in estimated) == (30,) * 3
    assert rows == tuple(shape.successor_rows for shape in estimated) == (31, 32, 34)
    assert tuple(shape.successor_pairs for shape in estimated) == (1024, 1024, 4096)


def test_joint_batch_prices_trunk_and_critic_activations_together() -> None:
    memory = RecipeTrainingMemory(0, 0, 16, 2, 2, 32, 4, 1, 1, True, critic_layers=4)
    shape = RecipeDecisionWork(1, 1, 6, 32**2, critic_tokens=7, critic_pool_records=3)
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

    model = RecipePolicy(8, 16, operations=("wait",), roles=(), heads=2)
    memory = model.training_memory(0, 0)

    def plan(candidates: int, limit: int = 1 << 30, estimate: RecipeTrainingMemory = memory):
        routes = RecipeRoutes(tuple(RecipeAction("wait", i, ()) for i in range(candidates)))
        frame = _decode(_rows(0, 1, 2), routes)
        step = RecipeStep(frame, 0, RecipeTargets((0,), frame.entities, (0,)), after=frame)
        private = CriticInputs(frame.revision, None, None, None, None, None)
        episode = _Episode(
            0, (step,) * 2, (True,) * 2, (True,) * 2, (0.,) * 2, 1., 1., True,
            CriticEpisodeData((private,) * 2, (), 0., (0.,) * 2),
        )
        return _plan_recipe_update(model, [episode], memory=estimate, budget_bytes=limit, optimizer_peak_bytes=0)

    few, many = plan(2), plan(64)
    assert many.peak_bytes - few.peak_bytes == 2 * (64 - 2) * 32 * memory.width
    assert few.cohorts[0].critic_features == many.cohorts[0].critic_features
    assert len(plan(2, few.peak_bytes).shared_batches) == 1
    split = plan(64, few.peak_bytes)
    assert [batch.blocks[0].positions for batch in split.shared_batches] == [(0,), (1,)]
    assert split.peak_bytes <= few.peak_bytes

    calibrator = memory.make_calibrator()
    calibrated = plan(64, estimate=replace(memory, calibrator=calibrator))
    joint, = calibrated.shared_batches
    assert joint.features[3] == 2 * 64 * 32 * memory.width
    resident = memory.history_resident_bytes(1, 1) + memory.history_layout_bytes(1, 1, 1)
    assert joint.peak_bytes == resident + calibrator.actor.predict_bytes(joint.features)


def test_history_pool_width_changes_round_peak_and_cuts_only_for_padded_attention() -> None:
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import _Episode, _plan_recipe_update

    model = RecipePolicy(8, 16, operations=("wait",), roles=(), history_slots=2, history_width=32)
    memory = model.training_memory(0, 0)
    assert memory.history_pool_pads_keys
    forced = RecipeRoutes((RecipeAction("wait", 0, ()),))
    choice = RecipeRoutes((*forced.actions, RecipeAction("wait", 1, ())))

    def plan(changes: tuple[int, int, int], limit: int = 1 << 30, estimate: RecipeTrainingMemory = memory):
        # Each changed row contributes a before and an after record, in addition to the action.
        values = [1] * 6
        frame = _decode(_rows(*values), forced)
        steps = []
        for i, count in enumerate(changes):
            values[:count] = [i + 2] * count
            after = _decode(_rows(*values), choice if i == 2 else forced)
            steps.append(RecipeStep(frame, 0, RecipeTargets((), after.entities, ()), after=after))
            frame = after
        steps.append(RecipeStep(frame, 0, RecipeTargets((), frame.entities, ()), after=frame))
        episodes = [
            _Episode(i, tuple(steps), (False, False, False, True), (False,) * 4, (0.,) * 4, 1., 1., True)
            for i in range(2)
        ]
        return _plan_recipe_update(model, episodes, memory=estimate, budget_bytes=limit, optimizer_peak_bytes=0)

    # All three rounds pool 30 records in 6 steps with an identical MinGRU scan.
    uniform, short, long = plan((2, 2, 2)), plan((1, 2, 3)), plan((0, 0, 6))
    assert uniform.cohorts[0].history_features == (60, 12, 0)
    assert short.cohorts[0].history_features == (60, 12, 6 * 7)
    assert long.cohorts[0].history_features == (60, 12, 6 * 13)
    assert short.peak_bytes - uniform.peak_bytes == 6 * 7 * 2 * 4 * 32
    assert long.peak_bytes - short.peak_bytes == 6 * (13 - 7) * 2 * 4 * 32
    assert len(plan((1, 2, 3), short.peak_bytes).cohorts) == 1
    split = plan((0, 0, 6), short.peak_bytes)
    assert len(split.cohorts) == 2 and split.peak_bytes <= short.peak_bytes
    packed = plan((0, 0, 6), short.peak_bytes, replace(memory, history_pool_pads_keys=False))
    assert len(packed.cohorts) == 1 and packed.peak_bytes == uniform.peak_bytes

    calibrator = memory.make_calibrator()
    calibrated = plan((0, 0, 6), estimate=replace(memory, calibrator=calibrator))
    cohort, = calibrated.cohorts
    resident = memory.history_resident_bytes(2, 3) + memory.history_layout_bytes(30, 6, 30)
    assert calibrated.peak_bytes == resident + calibrator.history.predict_bytes(cohort.history_features)


def test_mingru_history_budget_admits_heavy_prefix_and_rejects_larger_one() -> None:
    import torch

    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import RLOOError, _Episode, _plan_recipe_update
    from kernels.torch_device import default_device

    routes = RecipeRoutes((RecipeAction("wait", 0, ()),
                           RecipeAction("wait", 1, ())))
    before = _decode(_rows(*(1,) * 32), routes)
    after = _decode(_rows(*((2,) * 16 + (1,) * 16)), routes)
    step = RecipeStep(before, 0, RecipeTargets((), after.entities, ()), after=after)
    assert len(step.observed.before) == len(step.observed.after) == 16
    model = RecipePolicy(8, 352, operations=("wait",), roles=(), heads=11, schedule="ABCD | E", history_slots=4,
                         compute_dtype=torch.bfloat16).to(default_device())
    memory = model.training_memory(96 << 20, 64 << 20)
    budget = 768 << 20
    optimizer_peak = memory.optimizer_peak(muon=False)

    def episode(prefix_length: int) -> _Episode[RecipeStep]:
        return _Episode(index=0, steps=(step,) * (prefix_length + 1), choices=(False,) * prefix_length + (True,),
                        covered=(False,) * (prefix_length + 1), behavior_logs=(0.0,) * (prefix_length + 1),
                        advantage=1.0, policy_scale=1.0, policy_signal=True)

    plan = _plan_recipe_update(model, (episode(160),), memory=memory, budget_bytes=budget,
                               optimizer_peak_bytes=optimizer_peak)
    assert len(plan.cohorts) == 1 and plan.shared_batches[0].blocks[0].positions == (160,)
    assert plan.peak_bytes <= budget
    with pytest.raises(RLOOError, match="cannot fit episode 0 with its causal history"):
        _plan_recipe_update(model, (episode(640),), memory=memory, budget_bytes=budget,
                            optimizer_peak_bytes=optimizer_peak)


def test_single_pass_planner_packs_character_experts_and_scales_with_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from autospire.config import DEFAULT_CHARACTER_EXPERT_CHARACTERS
    from autospire.critic_inputs import CriticInputs
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import _Episode, _plan_recipe_update
    from autospire.training.rloo_math import CriticEpisodeData as _CriticEpisode
    from kernels.torch_scene_attention import PackedSceneAttention

    model = RecipePolicy(8, 16, operations=("wait",), roles=(), heads=2, history_slots=4)
    monkeypatch.setattr(PackedSceneAttention, "uses_triton", staticmethod(lambda **kwargs: True))
    memory = replace(
        model.training_memory(512 << 20, 80 << 20), width=256, heads=8,
        scene_layers=12, scene_hidden=672, scene_compute_bytes=torch.bfloat16.itemsize,
        successor_layers=1, critic_layers=3, critic_feed_forward=672,
        history_layers=2, history_width=256, history_pool_pads_keys=False,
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
        step = RecipeStep(frame, 0, targets, after=frame, character=character)
        length = 160 if index == 0 else 56
        episodes.append(_Episode(
            index, (step,) * length, (True,) * length, (True,) * length, (0.0,) * length, 1.0, 1.0, True,
            _CriticEpisode((private,) * length, (), 0.0, (0.0,) * length),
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
        assert len({b.episode.steps[0].character for b in batch.blocks}) == 1
        assert all(b.request[3] for b in batch.blocks)

    # The compact readouts and layouts survive across history cohorts.
    long_episodes = [
        _Episode(
            i, (episodes[0].steps[0],) * 400, (True,) * 400, (True,) * 400, (0.0,) * 400, 1.0, 1.0, True,
            _CriticEpisode((private,) * 400, (), 0.0, (0.0,) * 400),
        )
        for i in range(64)
    ]
    multi = _plan_recipe_update(model, long_episodes, memory=memory, budget_bytes=3072 << 20, optimizer_peak_bytes=0)
    assert len(multi.cohorts) >= 2
    assert multi.peak_bytes <= 3072 << 20


def test_history_layout_reuses_pooling_plan_and_device_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from autospire.torch_model.recipe_policy import RecipePolicy
    from kernels.torch_device import default_device

    model = RecipePolicy(8, 16, operations=("wait",), roles=(), heads=2).to(default_device())
    routes = RecipeRoutes((RecipeAction("wait", 0, ()),))
    before, after = (_decode(_rows(1, row), routes) for row in (2, 3))
    step = RecipeStep(before, 0, RecipeTargets((), after.entities, ()), after=after)
    prepared = model.prepare_history_batch((((step,), 1), ((), 0)))
    with torch.no_grad():
        expected = model.encode_prepared_history(prepared)
    history = prepared.history
    assert history is not None and history.attention is not None and history.gather is not None
    gather, attention, columns = history.gather, history.attention, history.columns

    def unexpected_prepare(*args: object, **kwargs: object) -> None:
        pytest.fail("History replay rebuilt pooling metadata")

    monkeypatch.setattr(model.history, "prepare_steps", unexpected_prepare)
    monkeypatch.setattr(history, "bind", unexpected_prepare)
    actual = model.encode_prepared_history(prepared)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert history.gather is gather and history.attention is attention and history.columns is columns
    actual[0].sum().backward()
    assert model.history.readout.weight.grad is not None


def test_visible_round_capacity_only_limits_frozen_batches() -> None:
    from autospire.critic_inputs import CriticInputs
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import RLOOError, _Episode, _plan_recipe_update
    from autospire.training.rloo_math import CriticEpisodeData

    model = RecipePolicy(8, 16, operations=("wait",), roles=(), heads=2, history_slots=2)
    memory = model.training_memory(0, 0)
    frame = _decode(_rows(0, 1, 2), RecipeRoutes((RecipeAction("wait", 0, ()),)))
    step = RecipeStep(frame, 0, RecipeTargets((), frame.entities, ()), after=frame)
    private = CriticInputs(frame.revision, None, None, None, None, None)
    episode = _Episode(
        0, (step,) * 8, (False,) * 8, (False,) * 8, (0.,) * 8, 0., 0., False,
        CriticEpisodeData((private,) * 8, (), 0., (0.,) * 8),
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
    assert len(limited.cohorts[0].critic_batches) > 1
    assert limited.shared_batches == (joint,)
    with pytest.raises(RLOOError, match="cannot fit"):
        plan(joint.peak_bytes, joint.peak_bytes)


def test_forced_value_steps_keep_exact_joint_and_frozen_budget_cuts() -> None:
    import numpy as np

    from autospire.critic_inputs import CriticInputs
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import _Episode, _plan_recipe_update
    from autospire.training.rloo_math import CriticEpisodeData

    model = RecipePolicy(8, 16, operations=("wait",), roles=(), heads=2, history_slots=2)
    memory = RecipeTrainingMemory(0, 0, 16, 2, 1, 32, 4, 2, 1, True, critic_layers=1)
    frame = _decode(_rows(*(1,) * 30), RecipeRoutes((RecipeAction("wait", 0, ()),)))
    step = RecipeStep(frame, 0, RecipeTargets((), frame.entities, ()), after=frame)
    private = CriticInputs(frame.revision, None, np.arange(2, dtype=np.uint32), None, None, None)
    episode = _Episode(
        0, (step,) * 5, (False,) * 5, (False,) * 5, (0.,) * 5, 0., 0., False,
        CriticEpisodeData((private,) * 5, (), 0., (0.,) * 5),
    )

    # 30 entities + summary + 2 history slots cross the 32-row attention boundary.
    # One private group contributes 3 extra tokens and 2 pooled records.
    scene, _, pairs, _ = memory.actor_prior()
    token, record, attention = memory.critic_prior()
    critic = int(token * 36 + record * 2 + attention * 36**2)
    joint = int(scene * 33 + pairs * 64**2) + critic
    resident = memory.history_resident_bytes(1, 4) + memory.history_layout_bytes(4, 4, 4)
    budget = resident + 2 * joint

    def plan(limit: int):
        return _plan_recipe_update(
            model, (episode,), memory=memory, budget_bytes=limit, optimizer_peak_bytes=0,
            visible_bytes=2 * joint - 3 * critic,
        )

    exact = plan(budget)
    assert exact.peak_bytes == budget
    assert [batch.blocks[0].positions for batch in exact.shared_batches] == [(0, 1), (2, 3), (4,)]
    assert exact.shared_batches[0].features == (66, 0, 2 * 64**2, 0, 72, 4, 2 * 36**2)
    frozen, = exact.cohorts
    assert [blocks[0].positions for blocks in frozen.critic_batches] == [(0, 1, 2), (3, 4)]
    assert frozen.critic_features == ((108, 6, 3 * 36**2), (72, 4, 2 * 36**2))

    tight = plan(budget - 1)
    assert [batch.blocks[0].positions for batch in tight.shared_batches] == [(i,) for i in range(5)]
    assert [blocks[0].positions for blocks in tight.cohorts[0].critic_batches] == [(0, 1), (2, 3), (4,)]


def test_round_planner_maps_sparse_mixed_experts_and_private_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from autospire.critic_inputs import CriticInputs
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import _Episode, _plan_recipe_update
    from autospire.training.rloo_math import CriticEpisodeData as _CriticEpisode

    model = RecipePolicy(8, 16, operations=("wait",), roles=(), heads=2, history_slots=2)
    monkeypatch.setattr(RecipePolicy, "has_character_experts", property(lambda self: True))
    routes = RecipeRoutes((RecipeAction("wait", 0, ()),))
    frame = _decode(_rows(0, 1, 2), routes)
    steps = tuple(
        RecipeStep(frame, 0, RecipeTargets((), frame.entities, ()), after=frame, character=name)
        for name in ("Silent", "Ironclad", "Defect", "CHARACTER.SILENT")
    )
    private = tuple(
        CriticInputs(frame.revision, None, np.arange(count, dtype=np.uint32), None, None, None)
        for count in (0, 3, 2, 0)
    )
    episodes = (
        _Episode(0, steps, (True, False, True, True), (False,) * 4, (0.,) * 4, 1., 1., True,
                 _CriticEpisode(private, (), 0., (0.,) * 4)),
        _Episode(1, steps, (False, False, True, False), (False,) * 4, (0.,) * 4, 1., 1., True),
    )
    memory = replace(model.training_memory(0, 0), critic_layers=3, critic_feed_forward=256)
    plan = _plan_recipe_update(model, episodes, memory=memory, budget_bytes=1 << 30, optimizer_peak_bytes=0)
    cohort, = plan.cohorts
    assert [[(b.episode.index, b.positions) for b in batch.blocks] for batch in plan.shared_batches] == [
        [(1, (2,))], [(0, (0, 3))], [(0, (1,))], [(0, (2,))],
    ]
    assert [[(b.episode.index, b.positions) for b in batch] for batch in cohort.critic_batches] == [
        [(0, (0, 1, 2, 3))],
    ]
    assert cohort.critic_features == ((34.0, 5.0, float(8**2 + 9**2 + 9**2 + 8**2)),)
    assert plan.peak_bytes > memory.history_resident_bytes(2, 3)


@pytest.mark.parametrize("padded", [True, False])
def test_history_cohorts_match_scalar_oracle_across_strips(padded: bool) -> None:
    from autospire.training.rloo import _Block, _Episode, _plan_history, _RecipeEpisodeWork

    rng = Random(123)
    memory = RecipeTrainingMemory(
        active_bytes=0, gradient_bytes=0, width=64, heads=4, scene_layers=1, scene_hidden=256,
        scene_compute_bytes=2, history_slots=4, history_layers=2, history_pool_pads_keys=padded,
    )
    work = []
    for i in range(71):
        length = rng.randrange(81)
        block = _Block(_Episode(i, (), (), (), (), 0., 0., False), (length,))
        work.append(_RecipeEpisodeWork(
            block, 0, 0, 10 * length, 6 * length, 9 if length else 0,
            rng.randrange(1 << 20, 20 << 20), bool(rng.randrange(2)), True,
        ))

    def candidates(start: int):
        length = steps = rows = pool_rows = pool_length = largest_scene = 0
        previous_short = False
        dispatch = 4096
        for stop in range(start + 1, len(work) + 1):
            item = work[stop - 1]
            steps += item.block.positions[-1]
            length = max(length, item.block.positions[-1])
            rows += item.history_rows
            pool_rows += item.history_pool_rows
            pool_length = max(pool_length, item.history_pool_length)
            largest_scene = max(largest_scene, item.largest_scene)
            if item.mostly_short_actor_scenes and not previous_short:
                dispatch += 1024
            previous_short = item.mostly_short_actor_scenes
            peak, cost = memory.history_peak(
                stop - start, length, rows, steps, pool_length, pool_rows=pool_rows,
            )
            resident = memory.history_resident_bytes(stop - start, length)
            yield BatchCandidate(stop, max(peak, resident + largest_scene), cost + dispatch)

    for budget in (24 << 20, 1 << 30):
        expected = plan_batches(tuple(candidates(i) for i in range(len(work))), budget)
        assert expected is not None and _plan_history(work, memory, budget) == expected


def test_settled_columns_relocate_mixed_operands_and_interleaved_observations() -> None:
    import numpy as np

    from autospire.recipes import RecipeAction, RecipeOperand, RecipeRoutes
    from autospire.representation.packing import build_action_routes, pack_settled_steps

    moves = (
        RecipeAction("move", 0, (
            RecipeOperand("source", "row", 1), RecipeOperand("target", "row", 0),
            RecipeOperand("row", "scalar", -2), RecipeOperand("col", "scalar", 7),
        )),
        RecipeAction("wait", 1, ()),
    )
    operations = {"move": 0, "wait": 1}
    roles = {"target": 2, "source": 1, "row": 3, "col": 4}
    first, last = (
        replace(_decode(_rows(*ids), RecipeRoutes(())), routes=RecipeRoutes(moves),
                sections=(("player", 1), ("hand", len(ids) - 1)))
        for ids in ((1, 2), (1, 3, 4))
    )
    action = build_action_routes((moves[0],), settled_rows=(0,), operation_ids=operations, role_ids=roles)
    changed = RecipeStep(first, 0, RecipeTargets((), last.entities, (), (1,)), after=last, history_action=action)
    quiet = RecipeStep(last, 1, RecipeTargets((), last.entities, ()), after=last)
    batch = pack_settled_steps((changed, quiet, changed), operation_ids=operations, role_ids=roles)
    assert batch.offsets == (0, 4, 6, 6, 6, 10, 12)
    assert batch.boundaries == (0, 4, 4, 8)
    np.testing.assert_array_equal(batch.routes.row.owners, [0, 0, 2, 2])
    np.testing.assert_array_equal(batch.routes.row.roles, [1, 2, 1, 2])
    np.testing.assert_array_equal(batch.routes.row.values, [0, 1, 6, 7])
    np.testing.assert_array_equal(batch.routes.scalar.owners, [0, 0, 2, 2])
    np.testing.assert_array_equal(batch.routes.scalar.roles, [3, 4, 3, 4])
    np.testing.assert_array_equal(batch.routes.scalar.values, [-2, 7, -2, 7])
    np.testing.assert_array_equal(batch.position_values, np.log1p(np.array([[1, 0], [1, 0], [1, 1]] * 2, np.float32)))

def test_calibrated_history_graph_reuses_forward_and_preserves_vjp() -> None:
    import torch

    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import _CohortAdjoint, _Episode, _plan_recipe_update

    model = RecipePolicy(8, 16, operations=("wait",), roles=(), heads=2)
    routes = RecipeRoutes((RecipeAction("wait", 0, ()),))
    before, after = (_decode(_rows(1, row), routes) for row in (2, 3))
    step = RecipeStep(before, 0, RecipeTargets((), after.entities, ()), after=after)
    episode = _Episode(0, (step, step), (False, True), (False, False), (0., 0.), 1., 1., True)
    memory = model.training_memory(0, 0)
    cal = memory.make_calibrator()
    budget = 512 << 20
    assert cal.history_headroom(budget, 0) == 0
    cal.history.observe((100_000., 1000., 0.), 100 << 20)
    assert cal.history_headroom(budget, 0) == budget // 5
    assert cal.history_headroom(budget, budget + 10) == 0
    assert cal.history_headroom(budget, budget - 10) == 10
    plan = _plan_recipe_update(model, [episode], memory=replace(memory, calibrator=cal),
                               budget_bytes=budget, optimizer_peak_bytes=0)
    cohort, = plan.cohorts
    assert cohort.retain_history and plan.peak_bytes <= budget
    grads = []
    for retain in (False, True):
        model.zero_grad(set_to_none=True)
        with model.frozen_weights():
            adjoint = _CohortAdjoint.prepare(model, replace(cohort, retain_history=retain),
                                             debug_validation=True, prepared_history=None)
        assert (adjoint.history_graph is not None) == retain
        readout, = adjoint.readouts
        assert not readout.requires_grad
        adjoint.cotangents[0] = torch.arange(readout.numel()).view_as(readout).float()
        assert adjoint.backward_history() is not None and adjoint.history_graph is None
        grads.append({name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None})
    assert "history.readout.weight" in grads[1]
    torch.testing.assert_close(grads[0], grads[1])
    cal.observe("history", (100_000., 1000., 0.), base_bytes=0, peak_bytes=100 << 20, retries_delta=1)
    assert cal.history_headroom(budget, 0) == 0


def test_joint_calibration_uses_measured_peak_with_safety_margin() -> None:
    cal = MemoryCalibrator((100_000., 50_000., 0.), (10.,), (10., 5.))
    features = (2000., 2000., 0.)
    for _ in range(64):
        cal.observe("actor", features, base_bytes=0, peak_bytes=195_000_000)
    assert 1.06 <= cal.actor.predict_bytes(features) / 195_000_000 < 1.10

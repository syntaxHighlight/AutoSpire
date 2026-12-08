from collections.abc import Sequence
from dataclasses import replace
from random import Random

import pytest

from autospire.mlx_model.recipe_batching import (
    _ACTOR_DISPATCH_COST,
    _SCENE_DISPATCH_COST,
    RecipeDecisionWork,
    RecipeTrainingMemory,
)
from autospire.training.batch_planning import BatchCandidate, plan_batches


def test_mingru_history_estimate_scales_with_packed_rows_and_fallback_padding() -> None:
    memory = RecipeTrainingMemory(active_bytes=80 << 20, gradient_bytes=64 << 20, width=352, heads=11,
                                  scene_layers=4, scene_hidden=960, scene_compute_bytes=2, history_slots=4,
                                  history_layers=1, history_pool_pads_keys=True)
    fixed_bytes = memory.active_bytes + 4 * memory.gradient_bytes
    one, _ = memory.history_peak(1, 160, 160 * 34, 160, 33, pool_rows=160 * 16)
    two, _ = memory.history_peak(2, 160, 320 * 34, 320, 33, pool_rows=320 * 16)
    wider, _ = memory.history_peak(1, 160, 160 * 34, 160, 65, pool_rows=160 * 16)
    denser, _ = memory.history_peak(1, 160, 160 * 34, 160, 33, pool_rows=160 * 32)
    assert two - fixed_bytes == 2 * (one - fixed_bytes)
    assert wider > one
    assert denser > one
    segmented = replace(memory, history_slots=2, history_pool_pads_keys=False)
    segmented_peak, segmented_work = segmented.history_peak(1, 160, 160 * 34, 160, 33, pool_rows=160 * 16)
    assert (segmented_peak, segmented_work) == segmented.history_peak(
        1, 160, 160 * 34, 160, 65, pool_rows=160 * 16,
    )
    fallback = replace(segmented, history_pool_pads_keys=True)
    fallback_peak, fallback_work = fallback.history_peak(1, 160, 160 * 34, 160, 33, pool_rows=160 * 16)
    assert fallback_peak > segmented_peak and fallback_work > segmented_work


def test_history_peak_covers_many_pooling_queries_over_short_records() -> None:
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=0, width=16, heads=2,
                                  scene_layers=1, scene_hidden=64, scene_compute_bytes=4, history_slots=64,
                                  history_layers=1, history_pool_pads_keys=True, history_width=256, history_heads=1)
    episodes, longest, pool_length = 32, 128, 2
    steps = episodes * longest
    peak, _ = memory.history_peak(episodes, longest, steps * pool_length, steps, pool_length,
                                  pool_rows=steps * pool_length)
    # The projected queries and the pooled result each occupy this shape in FP32.
    query_bytes = 4 * steps * 64 * 256
    assert peak >= memory.history_resident_bytes(episodes, longest) + 2 * query_bytes


def test_history_scan_padding_cost_scales_with_slots() -> None:
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=0, width=16, heads=2,
                                  scene_layers=1, scene_hidden=64, scene_compute_bytes=4, history_slots=1,
                                  history_layers=2, history_pool_pads_keys=True, history_width=32)

    def padding_cost(estimate: RecipeTrainingMemory) -> tuple[int, int]:
        balanced_bytes, balanced_work = estimate.history_peak(2, 3, 24, 6, 4, pool_rows=21)
        ragged_bytes, ragged_work = estimate.history_peak(2, 5, 24, 6, 4, pool_rows=21)
        extra_resident = estimate.history_resident_bytes(2, 5) - estimate.history_resident_bytes(2, 3)
        return ragged_bytes - balanced_bytes - extra_resident, ragged_work - balanced_work

    # Episodes of lengths (3, 3) and (5, 1) pool the same records but
    # scan a different number of padded positions in each slot.
    one_slot_bytes, one_slot_work = padding_cost(memory)
    four_slot_bytes, four_slot_work = padding_cost(replace(memory, history_slots=4))
    assert one_slot_bytes > 0 and one_slot_work > 0
    assert four_slot_bytes == 4 * one_slot_bytes
    assert four_slot_work == 4 * one_slot_work


def test_cuda_history_recipe_terms_use_embedding_width_and_leave_metal_estimate_unchanged() -> None:
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=0, width=32, heads=4,
                                  scene_layers=1, scene_hidden=64, scene_compute_bytes=2, history_slots=1,
                                  history_layers=1, history_pool_pads_keys=False, embedding_width=128)
    cuda = replace(memory, cuda_recipe_embedding=True)
    shape = (1, 4, 24, 4, 3)
    baseline = memory.history_peak(*shape, pool_rows=12)
    assert memory.history_peak(*shape, pool_rows=12, recipe_terms=250) == baseline
    peak, work = cuda.history_peak(*shape, pool_rows=12, recipe_terms=250)
    assert peak >= baseline[0] + 2 * 4 * 250 * 128
    assert work == baseline[1]


def test_cuda_recipe_terms_split_actor_and_separate_critic_batches_at_budget() -> None:
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=0, width=32, heads=4,
                                  scene_layers=1, scene_hidden=64, scene_compute_bytes=2, history_slots=1,
                                  history_layers=1, history_pool_pads_keys=False, cuda_recipe_embedding=True)
    shape = RecipeDecisionWork(0, 0, 4, 16, 0, critic_tokens=4)
    cases = (
        (memory.plan_scenes, replace(shape, scene_recipe_terms=4096, teacher_recipe_terms=6144)),
        (memory.plan_critic, replace(shape, public_recipe_terms=6144)),
    )
    for plan, dense in cases:
        baseline = plan((shape, shape), resident_bytes=0, budget_bytes=128 << 20)
        assert baseline is not None and len(baseline) == 1
        budget = baseline[0].peak_bytes + (10 << 20)
        planned = plan((dense, dense), resident_bytes=0, budget_bytes=budget)
        assert planned is not None
        assert [batch.stop for batch in planned] == [1, 2]


def test_successor_readout_budget_covers_ragged_fp32_attention() -> None:
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=0, width=1024, heads=16, scene_layers=1,
                                  scene_hidden=64, scene_compute_bytes=2, history_slots=1, history_layers=1,
                                  history_pool_pads_keys=True, successor_layers=1)
    shapes = tuple(RecipeDecisionWork(0, 0, rows, rows * rows, 0, successor_rows=rows,
                                      successor_pairs=rows * rows, successor_readout_rows=1)
                   for rows in (6,) * 79 + (1024,))
    batches = memory.plan_scenes(shapes, resident_bytes=0, budget_bytes=640 << 20)
    assert batches is not None and len(batches) > 1
    start = 0
    for batch in batches:
        longest = max(shape.successor_rows for shape in shapes[start:batch.stop])
        padded_kv_bytes = 2 * 4 * (batch.stop - start) * longest * memory.width
        assert batch.peak_bytes >= padded_kv_bytes
        start = batch.stop


def test_successor_readout_budget_reserves_space_to_restore_bucket_order() -> None:
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=0, width=256, heads=8, scene_layers=1,
                                  scene_hidden=64, scene_compute_bytes=4, history_slots=1, history_layers=1,
                                  history_pool_pads_keys=True, successor_layers=1)
    shapes = tuple(RecipeDecisionWork(0, 0, keys, keys**2, 0, successor_rows=keys,
                                      successor_pairs=keys**2, successor_readout_rows=queries)
                   for keys, queries in ((16, 2), (64, 5)))
    rows = sum(shape.scene_rows for shape in shapes)
    pairs = sum(shape.scene_pairs for shape in shapes)
    without_readout = memory.scene(2, rows, pairs, 0, 0, successor_rows=rows, successor_pairs=pairs)
    # This budget covers the original readout rectangle but leaves no room for its reordered output.
    budget = without_readout.peak_bytes + 2 * (32 * memory.width * (64 + 5) + 16 * memory.heads * 64 * 5)
    batches = memory.plan_scenes(shapes, resident_bytes=0, budget_bytes=budget)
    assert batches is not None
    assert [batch.stop for batch in batches] == [1, 2]


@pytest.mark.parametrize(("budget_mib", "feasible"), [(140, False), (420, True), (2048, True)])
def test_scene_planning_prunes_only_cuts_that_cannot_be_optimal(budget_mib: int, feasible: bool) -> None:
    random = Random(20261130)
    shapes = tuple(RecipeDecisionWork(0, 0, rows, rows * rows, random.randrange(200))
                   for rows in (1, 833, *(random.randrange(1, 1000) for _ in range(85)), 143, 3097))
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=1 << 20, width=32, heads=4, scene_layers=2,
                                  scene_hidden=64, scene_compute_bytes=2, history_slots=2, history_layers=1,
                                  history_pool_pads_keys=True)
    resident = 32 << 20
    budget = budget_mib << 20
    exhaustive = []
    for start in range(len(shapes)):
        edges = []
        for stop in range(start + 1, len(shapes) + 1):
            view = shapes[start:stop]
            edges.append(memory.scene(stop, sum(shape.scene_rows for shape in view),
                                      sum(shape.scene_pairs for shape in view),
                                      sum(shape.scene_auxiliary_rows for shape in view), resident))
        exhaustive.append(edges)
    expected = plan_batches(exhaustive, budget)
    assert (expected is not None) == feasible
    assert memory.plan_scenes(shapes, resident_bytes=resident, budget_bytes=budget) == expected


def test_critic_planning_matches_contiguous_optimum_under_its_own_memory_budget() -> None:
    random = Random(20261202)
    lengths = (92, 340, *(random.randrange(80, 250) for _ in range(180)))
    records = tuple(random.randrange(8, 40) for _ in lengths)
    shapes = tuple(RecipeDecisionWork(0, 0, 0, 0, 0, critic_tokens=length, critic_pool_records=count)
                   for length, count in zip(lengths, records, strict=True))
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=1 << 20, width=32, heads=4, scene_layers=2,
                                  scene_hidden=64, scene_compute_bytes=2, history_slots=2, history_layers=1,
                                  critic_width=32, critic_heads=4, critic_layers=2,
                                  critic_feed_forward=64, critic_readout=64, history_pool_pads_keys=True)
    resident = 32 << 20
    for budget in (96 << 20, 210 << 20, 4096 << 20):
        exhaustive = tuple(tuple(memory.critic(stop, stop - start, max(lengths[start:stop]), sum(lengths[start:stop]),
                                               resident, pool_records=sum(records[start:stop]))
                                 for stop in range(start + 1, len(lengths) + 1))
                           for start in range(len(lengths)))
        expected = plan_batches(exhaustive, budget)
        actual = memory.plan_critic(shapes, resident_bytes=resident, budget_bytes=budget)
        assert actual == expected


def test_critic_pooling_records_use_memory_before_attention_in_both_plans() -> None:
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=0, width=32, heads=4, scene_layers=1,
                                  scene_hidden=64, scene_compute_bytes=4, history_slots=2, history_layers=1,
                                  critic_width=32, critic_heads=4, critic_layers=1,
                                  critic_feed_forward=64, critic_readout=64, history_pool_pads_keys=True)
    sparse = RecipeDecisionWork(0, 0, 4, 16, 0, critic_tokens=12, critic_pool_records=4)
    dense = replace(sparse, critic_pool_records=20)
    for plan in (memory.plan_scenes, memory.plan_critic):
        batch, = plan((sparse, sparse), resident_bytes=0, budget_bytes=1 << 30)
        actual = plan((sparse, dense), resident_bytes=0, budget_bytes=batch.peak_bytes)
        assert actual is not None
        assert [batch.stop for batch in actual] == [1, 2]


def _exhaustive_plan_scenes(
    memory: RecipeTrainingMemory,
    shapes: Sequence[RecipeDecisionWork],
    *,
    resident_bytes: int,
    budget_bytes: int,
    separate_critic: bool = False,
) -> tuple[BatchCandidate, ...] | None:
    dispatch = _ACTOR_DISPATCH_COST if separate_critic else _SCENE_DISPATCH_COST
    exhaustive: list[list[BatchCandidate]] = []
    for start in range(len(shapes)):
        edges: list[BatchCandidate] = []
        rows = pairs = auxiliary = successor_rows = successor_pairs = 0
        successor_count = max_successor_keys = max_successor_queries = 0
        critic_count = critic_tokens = critic_pool_records = 0
        teacher_rows = teacher_auxiliary = root_score_bytes = 0
        recipe_terms = teacher_recipe_terms = 0
        for index in range(start, len(shapes)):
            shape = shapes[index]
            rows += shape.scene_rows
            pairs += shape.scene_pairs
            auxiliary += shape.scene_auxiliary_rows
            root_score_bytes += shape.root_score_bytes
            successor_rows += shape.successor_rows
            successor_pairs += shape.successor_pairs
            teacher_rows += shape.teacher_rows
            teacher_auxiliary += shape.teacher_auxiliary_rows
            recipe_terms += shape.scene_recipe_terms
            teacher_recipe_terms += shape.teacher_recipe_terms
            if shape.successor_readout_rows:
                successor_count += 1
                max_successor_keys = max(max_successor_keys, shape.successor_rows)
                max_successor_queries = max(max_successor_queries, shape.successor_readout_rows)
            if not separate_critic and shape.critic_tokens:
                critic_count += 1
                critic_tokens = max(critic_tokens, shape.critic_tokens)
                critic_pool_records += shape.critic_pool_records
            candidate = memory.scene(
                index + 1, rows, pairs, auxiliary, resident_bytes,
                critic_count=critic_count, critic_tokens=critic_tokens,
                successor_rows=successor_rows, successor_pairs=successor_pairs,
                successor_readout=(successor_count, max_successor_keys, max_successor_queries),
                dispatch_cost=dispatch, teacher_rows=teacher_rows, teacher_auxiliary=teacher_auxiliary,
                root_score_bytes=root_score_bytes, critic_pool_records=critic_pool_records,
                recipe_terms=recipe_terms, teacher_recipe_terms=teacher_recipe_terms,
            )
            if candidate.peak_bytes > budget_bytes:
                break
            edges.append(candidate)
        exhaustive.append(edges)
    return plan_batches(exhaustive, budget_bytes)


def _exhaustive_plan_critic(
    memory: RecipeTrainingMemory,
    shapes: Sequence[RecipeDecisionWork],
    *,
    resident_bytes: int,
    budget_bytes: int,
) -> tuple[BatchCandidate, ...] | None:
    exhaustive: list[list[BatchCandidate]] = []
    for start in range(len(shapes)):
        edges: list[BatchCandidate] = []
        rows = longest = pool_records = recipe_terms = 0
        for index in range(start, len(shapes)):
            shape = shapes[index]
            rows += shape.critic_tokens
            longest = max(longest, shape.critic_tokens)
            pool_records += shape.critic_pool_records
            recipe_terms += shape.public_recipe_terms
            candidate = memory.critic(
                index + 1, index - start + 1, longest, rows, resident_bytes,
                pool_records=pool_records, recipe_terms=recipe_terms,
            )
            if candidate.peak_bytes > budget_bytes:
                break
            edges.append(candidate)
        exhaustive.append(edges)
    return plan_batches(exhaustive, budget_bytes)


def test_scene_planning_fast_path_respects_capacity_and_quadratic_boundaries() -> None:
    memory = RecipeTrainingMemory(
        active_bytes=0, gradient_bytes=0, width=256, heads=8, scene_layers=2,
        scene_hidden=256, scene_compute_bytes=2, history_slots=2, history_layers=1,
        history_pool_pads_keys=False, successor_layers=1,
    )
    unlimited = 1 << 40

    # Boundary around empty, singleton, exact peak, and quadratic/capacity crossover.
    assert memory.plan_scenes((), resident_bytes=0, budget_bytes=unlimited) == ()
    singleton = (RecipeDecisionWork(0, 0, 64, 64 * 64, 8, successor_rows=64, successor_pairs=64 * 64,
                                    successor_readout_rows=4),)
    single_plan = memory.plan_scenes(singleton, resident_bytes=0, budget_bytes=unlimited)
    assert single_plan == _exhaustive_plan_scenes(memory, singleton, resident_bytes=0, budget_bytes=unlimited)
    assert single_plan is not None
    assert memory.plan_scenes(singleton, resident_bytes=0, budget_bytes=single_plan[0].peak_bytes) == single_plan
    assert memory.plan_scenes(singleton, resident_bytes=0, budget_bytes=single_plan[0].peak_bytes - 1) is None

    for row_pair in ((512, 1), (2896, 2896), (2896, 2897), (2950, 2950), (4096, 1)):
        pair = tuple(RecipeDecisionWork(0, 0, rows, rows * rows, 0) for rows in row_pair)
        assert memory.plan_scenes(pair, resident_bytes=0, budget_bytes=unlimited) == _exhaustive_plan_scenes(
            memory, pair, resident_bytes=0, budget_bytes=unlimited,
        )


def test_critic_planning_fast_path_boundaries() -> None:
    memory = RecipeTrainingMemory(
        active_bytes=0, gradient_bytes=0, width=64, heads=4, scene_layers=1,
        scene_hidden=128, scene_compute_bytes=2, history_slots=2, history_layers=1,
        history_pool_pads_keys=False, critic_width=64, critic_heads=4, critic_layers=2,
        critic_feed_forward=128, critic_readout=64,
    )
    unlimited = 1 << 45
    assert memory.plan_critic((), resident_bytes=0, budget_bytes=unlimited) == ()
    # Exact crossover at 2 * a * b == _CRITIC_DISPATCH_COST * _SCENE_COST_SCALE (536,870,912),
    # plus skewed pairs where (a + b)^2 > 2 * D yet 2 * a * b <= D.
    for token_seq in ((128,), (16384, 16384), (16384, 16385), (16385, 16385), (32768, 1), (12000, 12000, 12000)):
        shapes = tuple(RecipeDecisionWork(0, 0, 0, 0, 0, critic_tokens=tokens, critic_pool_records=10)
                       for tokens in token_seq)
        expected = _exhaustive_plan_critic(memory, shapes, resident_bytes=0, budget_bytes=unlimited)
        actual = memory.plan_critic(shapes, resident_bytes=0, budget_bytes=unlimited)
        assert actual == expected
        assert actual is not None
        if token_seq == (16384, 16384):
            assert len(actual) == 1
        elif token_seq == (16385, 16385):
            assert len(actual) == 2
        peak = max(batch.peak_bytes for batch in actual)
        assert memory.plan_critic(shapes, resident_bytes=0, budget_bytes=peak) == _exhaustive_plan_critic(
            memory, shapes, resident_bytes=0, budget_bytes=peak,
        )
        assert memory.plan_critic(shapes, resident_bytes=0, budget_bytes=peak - 1) == _exhaustive_plan_critic(
            memory, shapes, resident_bytes=0, budget_bytes=peak - 1,
        )


@pytest.mark.parametrize("padded", [False, True], ids=["packed", "padded"])
@pytest.mark.parametrize("separate_critic", [False, True], ids=["shared-critic", "separate-critic"])
def test_scene_and_critic_plans_match_exhaustive_dp_on_random_sequences(
    padded: bool, separate_critic: bool,
) -> None:
    rng = Random(20261206 + (1 if padded else 0) + (2 if separate_critic else 0))
    for trial in range(24):
        memory = RecipeTrainingMemory(
            active_bytes=rng.choice((0, 8 << 20)),
            gradient_bytes=rng.choice((0, 4 << 20)),
            width=rng.choice((64, 128)),
            heads=4,
            scene_layers=rng.choice((1, 2)),
            scene_hidden=128,
            scene_compute_bytes=rng.choice((2, 4)),
            history_slots=2,
            history_layers=1,
            history_pool_pads_keys=padded,
            successor_layers=rng.choice((0, 1, 2)),
            critic_width=64,
            critic_heads=4,
            critic_layers=rng.choice((0, 1, 2)),
            critic_feed_forward=128,
            critic_readout=64,
            embedding_width=rng.choice((None, 64, 192)),
            cuda_attention=bool(trial & 1),
            cuda_recipe_embedding=bool(trial & 2),
        )
        has_successor = bool(trial % 3)
        length = rng.randint(0, 26)
        shapes = []
        for _ in range(length):
            rows = rng.choice((0, 1, rng.randint(2, 700)))
            srows = rng.choice((0, rng.randint(1, 350))) if has_successor else 0
            shapes.append(RecipeDecisionWork(
                history_rows=0, history_pool_rows=0,
                scene_rows=rows, scene_pairs=rows * rows, scene_auxiliary_rows=rng.randint(0, 32),
                critic_tokens=rng.choice((0, rng.randint(1, 500))),
                successor_rows=srows, successor_pairs=srows * srows,
                successor_readout_rows=(rng.randint(0, 4) if srows else rng.choice((0, 1))) if has_successor else 0,
                teacher_rows=rng.randint(0, 32), teacher_auxiliary_rows=rng.randint(0, 16),
                root_score_bytes=rng.randint(0, 4096),
                critic_pool_records=rng.randint(0, 40),
                scene_recipe_terms=rng.randint(0, 400), teacher_recipe_terms=rng.randint(0, 400),
                public_recipe_terms=rng.randint(0, 400),
            ))
        seq = tuple(shapes)
        resident = rng.choice((0, 4 << 20))
        unlimited = 1 << 45
        expected_whole = _exhaustive_plan_scenes(
            memory, seq, resident_bytes=resident, budget_bytes=unlimited, separate_critic=separate_critic,
        )
        assert memory.plan_scenes(
            seq, resident_bytes=resident, budget_bytes=unlimited, separate_critic=separate_critic,
        ) == expected_whole
        if expected_whole:
            peak = max(batch.peak_bytes for batch in expected_whole)
            for budget in (peak, peak - 1, peak // 2):
                assert memory.plan_scenes(
                    seq, resident_bytes=resident, budget_bytes=budget, separate_critic=separate_critic,
                ) == _exhaustive_plan_scenes(
                    memory, seq, resident_bytes=resident, budget_bytes=budget, separate_critic=separate_critic,
                )
        expected_critic = _exhaustive_plan_critic(memory, seq, resident_bytes=resident, budget_bytes=unlimited)
        assert memory.plan_critic(seq, resident_bytes=resident, budget_bytes=unlimited) == expected_critic
        if expected_critic:
            peak = max(batch.peak_bytes for batch in expected_critic)
            for budget in (peak, peak - 1, peak // 2):
                assert memory.plan_critic(seq, resident_bytes=resident, budget_bytes=budget) == _exhaustive_plan_critic(
                    memory, seq, resident_bytes=resident, budget_bytes=budget,
                )

from dataclasses import replace
from random import Random

import pytest

from autospire.mlx_model.recipe_batching import RecipeDecisionWork, RecipeTrainingMemory
from autospire.training.batch_planning import plan_batches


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
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=1 << 20, width=32, heads=4, scene_layers=2,
                                  scene_hidden=64, scene_compute_bytes=2, history_slots=2, history_layers=1,
                                  critic_width=32, critic_heads=4, critic_layers=2,
                                  critic_feed_forward=64, critic_readout=64, history_pool_pads_keys=True)
    resident = 32 << 20
    for budget in (96 << 20, 210 << 20, 4096 << 20):
        exhaustive = tuple(tuple(memory.critic(stop, stop - start, max(lengths[start:stop]), sum(lengths[start:stop]),
                                               resident) for stop in range(start + 1, len(lengths) + 1))
                           for start in range(len(lengths)))
        expected = plan_batches(exhaustive, budget)
        actual = memory.plan_critic(lengths, resident_bytes=resident, budget_bytes=budget)
        assert actual == expected

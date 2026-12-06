from dataclasses import replace
from random import Random

import pytest

from autospire.mlx_model.recipe_batching import RecipeDecisionWork, RecipeTrainingMemory
from autospire.mlx_model.scene_layout import CompressionWork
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


@pytest.mark.parametrize("teacher", [False, True], ids=["actor", "ema"])
def test_compression_budget_uses_packed_groups_and_fallback_padding(teacher: bool) -> None:
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=0, width=256, heads=8, scene_layers=1,
                                  scene_hidden=64, scene_compute_bytes=2, history_slots=1, history_layers=1,
                                  history_pool_pads_keys=True, compression_width=256, compression_heads=8,
                                  compression_layers=2)
    shape = RecipeDecisionWork(0, 0, 8, 64, 0)
    fallback = replace(memory, compression_readout_pads_keys=True)

    def decision(groups: tuple[tuple[int, int], ...]) -> RecipeDecisionWork:
        work = CompressionWork.from_groups(groups)
        if teacher:
            return replace(shape, teacher_compression=work)
        return replace(shape, scene_compression=work)

    short = decision(((3, 1), (2, 2)))
    ragged = decision(((249, 1), (9, 1)))
    same_tiles = decision(((254, 1), (4, 1)))
    dense = decision(((249, 1), (129, 1)))
    packed_plan = memory.plan_scenes((short, ragged), resident_bytes=0, budget_bytes=1 << 30)
    dense_plan = memory.plan_scenes((short, dense), resident_bytes=0, budget_bytes=1 << 30)
    padded_plan = fallback.plan_scenes((short, ragged), resident_bytes=0, budget_bytes=1 << 30)
    assert packed_plan is not None and dense_plan is not None and padded_plan is not None
    packed, = packed_plan
    denser, = dense_plan
    padded, = padded_plan
    # The group lengths differ, but the total rows, tile counts and sparse query work agree.
    assert packed_plan == memory.plan_scenes((short, same_tiles), resident_bytes=0, budget_bytes=packed.peak_bytes)
    assert denser.peak_bytes > packed.peak_bytes
    assert denser.cost > packed.cost
    # The fallback materializes K and V at the longest key span for all four groups.
    assert padded.peak_bytes - packed.peak_bytes >= 2 * 4 * 4 * 250 * memory.compression_width
    assert padded.cost > packed.cost

    singleton_plan = fallback.plan_scenes((ragged,), resident_bytes=0, budget_bytes=1 << 30)
    assert singleton_plan is not None
    singleton, = singleton_plan
    assert memory.plan_scenes((short, ragged), resident_bytes=0, budget_bytes=singleton.peak_bytes) == packed_plan
    split = fallback.plan_scenes((short, ragged), resident_bytes=0, budget_bytes=singleton.peak_bytes)
    assert split is not None
    assert [batch.stop for batch in split] == [1, 2]


def test_compression_budget_charges_full_layers_tiles_and_actor_adjoints() -> None:
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=0, width=256, heads=8, scene_layers=1,
                                  scene_hidden=64, scene_compute_bytes=2, history_slots=1, history_layers=1,
                                  history_pool_pads_keys=False, compression_width=128, compression_heads=4,
                                  compression_layers=2)
    balanced = CompressionWork.from_groups(((31, 1), (31, 1)))
    ragged = CompressionWork.from_groups(((61, 1), (1, 1)))

    def actor(estimate: RecipeTrainingMemory, work: CompressionWork = ragged) -> tuple[int, int]:
        candidate = estimate.scene(1, 0, 0, 0, 0, scene_compression=work)
        return candidate.peak_bytes, candidate.cost

    sparse = replace(memory, compression_layers=1)
    assert actor(sparse, balanced) == actor(sparse, ragged)
    actor_bytes, actor_cost = actor(memory)
    sparse_bytes, sparse_cost = actor(sparse)
    balanced_bytes, balanced_cost = actor(memory, balanced)
    assert actor_bytes == balanced_bytes > sparse_bytes
    assert actor_cost > balanced_cost > sparse_cost
    teacher = memory.scene(1, 0, 0, 0, 0, teacher_compression=ragged)
    assert sparse.scene(1, 0, 0, 0, 0, teacher_compression=ragged).peak_bytes < teacher.peak_bytes < actor_bytes

    wider = replace(memory, compression_width=256)
    assert actor(wider)[0] > actor_bytes
    assert actor(wider)[1] > actor_cost
    assert actor(replace(memory, scene_hidden=512)) == actor(memory)
    wider_hidden_bytes, wider_hidden_cost = actor(replace(wider, scene_hidden=512))
    assert wider_hidden_bytes > actor(wider)[0]
    assert wider_hidden_cost > actor(wider)[1]
    assert actor(replace(memory, scene_compute_bytes=4))[0] > actor_bytes
    assert actor(replace(sparse, scene_compute_bytes=4)) == actor(sparse)
    cpu = replace(memory, compression_readout_pads_keys=True)
    assert actor(replace(cpu, scene_compute_bytes=4)) == actor(cpu)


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

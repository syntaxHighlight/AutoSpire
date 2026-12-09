from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from random import Random
from struct import pack

import pytest
from protobuf import Oneof

from autospire import public_decision_pb as wire
from autospire.mlx_model.recipe_batching import (
    _ACTOR_DISPATCH_COST,
    RecipeDecisionWork,
    RecipeTrainingMemory,
    scene_capacity,
)
from autospire.mlx_model.recipe_steps import (
    PreparedRecipeDecision,
    RecipeChoiceToken,
    RecipeSelection,
    RecipeStep,
    RecipeTargets,
    ScoredChoicePrefix,
    bind_choice_prefixes,
)
from autospire.recipes import DecisionRecipes, RecipeChoice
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


def test_cuda_safety_margin_covers_history_scene_and_critic_without_changing_metal() -> None:
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=0, width=32, heads=4,
                                  scene_layers=1, scene_hidden=64, scene_compute_bytes=2, history_slots=1,
                                  history_layers=1, history_pool_pads_keys=False, embedding_width=128,
                                  critic_width=32, critic_heads=4, critic_layers=2,
                                  critic_feed_forward=64, critic_readout=64)
    cuda = replace(memory, cuda=True)
    history_args = (1, 4, 24, 4, 3)
    metal_hist, metal_work = memory.history_peak(*history_args, pool_rows=12)
    cuda_hist, cuda_work = cuda.history_peak(*history_args, pool_rows=12)
    assert cuda_hist > metal_hist
    assert cuda_work == metal_work

    shape = RecipeDecisionWork(0, 0, 64, 64 * 64, 16, critic_tokens=64, critic_pool_records=12)
    for plan_name in ("plan_scenes", "plan_critic"):
        metal_batch, = getattr(memory, plan_name)((shape, shape), resident_bytes=0, budget_bytes=1 << 30)
        cuda_batch, = getattr(cuda, plan_name)((shape, shape), resident_bytes=0, budget_bytes=1 << 30)
        assert cuda_batch.peak_bytes > metal_batch.peak_bytes
        # A budget matching Metal's 2-item peak forces CUDA to split when the margin pushes peak over budget.
        cuda_single, = getattr(cuda, plan_name)((shape,), resident_bytes=0, budget_bytes=1 << 30)
        if cuda_single.peak_bytes <= metal_batch.peak_bytes < cuda_batch.peak_bytes:
            split = getattr(cuda, plan_name)((shape, shape), resident_bytes=0, budget_bytes=metal_batch.peak_bytes)
            assert split is not None and [batch.stop for batch in split] == [1, 2]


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


def test_critic_pooling_records_use_memory_before_attention_in_critic_plan() -> None:
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=0, width=32, heads=4, scene_layers=1,
                                  scene_hidden=64, scene_compute_bytes=4, history_slots=2, history_layers=1,
                                  critic_width=32, critic_heads=4, critic_layers=1,
                                  critic_feed_forward=64, critic_readout=64, history_pool_pads_keys=True)
    sparse = RecipeDecisionWork(0, 0, 4, 16, 0, critic_tokens=12, critic_pool_records=4)
    dense = replace(sparse, critic_pool_records=20)
    batch, = memory.plan_critic((sparse, sparse), resident_bytes=0, budget_bytes=1 << 30)
    actual = memory.plan_critic((sparse, dense), resident_bytes=0, budget_bytes=batch.peak_bytes)
    assert actual is not None
    assert [batch.stop for batch in actual] == [1, 2]


def _exhaustive_plan_scenes(
    memory: RecipeTrainingMemory,
    shapes: Sequence[RecipeDecisionWork],
    *,
    resident_bytes: int,
    budget_bytes: int,
) -> tuple[BatchCandidate, ...] | None:
    exhaustive: list[list[BatchCandidate]] = []
    for start in range(len(shapes)):
        edges: list[BatchCandidate] = []
        rows = pairs = auxiliary = successor_rows = successor_pairs = 0
        successor_count = max_successor_keys = max_successor_queries = 0
        teacher_rows = teacher_auxiliary = root_score_bytes = 0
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
            if shape.successor_readout_rows:
                successor_count += 1
                max_successor_keys = max(max_successor_keys, shape.successor_rows)
                max_successor_queries = max(max_successor_queries, shape.successor_readout_rows)
            candidate = memory.scene(
                index + 1, rows, pairs, auxiliary, resident_bytes,
                successor_rows=successor_rows, successor_pairs=successor_pairs,
                successor_readout=(successor_count, max_successor_keys, max_successor_queries),
                dispatch_cost=_ACTOR_DISPATCH_COST, teacher_rows=teacher_rows, teacher_auxiliary=teacher_auxiliary,
                root_score_bytes=root_score_bytes,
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
        rows = longest = pool_records = 0
        for index in range(start, len(shapes)):
            shape = shapes[index]
            rows += shape.critic_tokens
            longest = max(longest, shape.critic_tokens)
            pool_records += shape.critic_pool_records
            candidate = memory.critic(
                index + 1, index - start + 1, longest, rows, resident_bytes,
                pool_records=pool_records,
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

    for row_pair in ((512, 1), (11585, 11585), (11585, 11586), (11600, 11600), (16384, 1)):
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
@pytest.mark.parametrize("cuda", [False, True], ids=["metal", "cuda"])
def test_scene_and_critic_plans_match_exhaustive_dp_on_random_sequences(
    padded: bool, cuda: bool,
) -> None:
    rng = Random(20261206 + (1 if padded else 0) + (2 if cuda else 0))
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
            critic_layers=rng.choice((1, 2)),
            critic_feed_forward=128,
            critic_readout=64,
            embedding_width=rng.choice((None, 64, 192)),
            cuda=cuda,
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
            ))
        seq = tuple(shapes)
        resident = rng.choice((0, 4 << 20))
        unlimited = 1 << 45
        expected_whole = _exhaustive_plan_scenes(
            memory, seq, resident_bytes=resident, budget_bytes=unlimited,
        )
        assert memory.plan_scenes(
            seq, resident_bytes=resident, budget_bytes=unlimited,
        ) == expected_whole
        if expected_whole:
            peak = max(batch.peak_bytes for batch in expected_whole)
            for budget in (peak, peak - 1, peak // 2):
                assert memory.plan_scenes(
                    seq, resident_bytes=resident, budget_bytes=budget,
                ) == _exhaustive_plan_scenes(
                    memory, seq, resident_bytes=resident, budget_bytes=budget,
                )
        expected_critic = _exhaustive_plan_critic(memory, seq, resident_bytes=resident, budget_bytes=unlimited)
        assert memory.plan_critic(seq, resident_bytes=resident, budget_bytes=unlimited) == expected_critic
        if expected_critic:
            peak = max(batch.peak_bytes for batch in expected_critic)
            for budget in (peak, peak - 1, peak // 2):
                assert memory.plan_critic(seq, resident_bytes=resident, budget_bytes=budget) == _exhaustive_plan_critic(
                    memory, seq, resident_bytes=resident, budget_bytes=budget,
                )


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


def _rows(*ids: int) -> wire.RecipeRows:
    return wire.RecipeRows(
        row_count=len(ids),
        offsets_u32=pack(f"<{len(ids) + 1}I", *range(len(ids) + 1)),
        indices_u32=pack(f"<{len(ids)}I", *ids),
    )


def _decode(
    entities: wire.RecipeRows, routes: wire.RecipeRouteDomain, *relations: wire.RecipeRelation,
    sections: Sequence[tuple[str, int]] = (),
) -> DecisionRecipes:
    frame = wire.DecisionRecipes(revision="decision", vocabulary_id="test", entities=entities,
                                 relations=list(relations), routes=routes,
                                 sections=[wire.RecipeSection(collection=name, count=count) for name, count in sections])
    return DecisionRecipes.from_wire(wire.DecisionRecipes.from_binary(frame.to_binary()),
                                     revision="decision", table_size=8)


def _synthetic_domain(choice: RecipeChoice, picks: Sequence[int]) -> tuple[RecipeChoiceToken, ...]:
    count = len(picks)
    tokens: list[RecipeChoiceToken] = []
    if count == 0 and choice.cancelable:
        tokens.append("cancel")
    if count >= choice.minimum:
        tokens.append("submit")
    if count == choice.maximum:
        return tuple(tokens)

    needed = max(1, choice.minimum - count)
    size = len(choice.rows)
    if not choice.ordered:
        start = picks[-1] + int(not choice.allow_repeated) if picks else 0
        stop = size if choice.allow_repeated else size - needed + 1
        tokens.extend(range(start, stop))
        return tuple(tokens)

    used = set() if choice.allow_repeated else set(picks)
    available = [index for index in range(size) if index not in used]
    ranks = choice.order_groups
    if ranks:
        if picks:
            available = [index for index in available if ranks[index] >= ranks[picks[-1]]]
        if not choice.allow_repeated and needed > 1:
            cutoff = sorted((ranks[index] for index in available), reverse=True)[needed - 1]
            available = [index for index in available if ranks[index] <= cutoff]
    tokens.extend(available)
    return tuple(tokens)


def _synthetic_trace(choice: RecipeChoice | None, selection: RecipeSelection) -> tuple[ScoredChoicePrefix, ...]:
    if choice is None:
        return ()
    selected = selection or ()
    domains = tuple(_synthetic_domain(choice, selected[:count]) for count in range(len(selected) + 1))
    return bind_choice_prefixes(selection, domains)


def _synthetic_step(
    frame: DecisionRecipes, ordinal: int, selection: RecipeSelection, targets: RecipeTargets,
    prepared: PreparedRecipeDecision | None = None, *, after: DecisionRecipes | None = None,
) -> RecipeStep:
    assert frame.routes is not None
    choice = frame.routes.actions[ordinal].choice if ordinal < len(frame.routes.actions) else frame.routes.choice
    return RecipeStep(
        frame, ordinal, selection, targets, prepared,
        after=frame if after is None else after,
        choice_prefixes=_synthetic_trace(choice, selection),
    )


@pytest.mark.metal
def test_training_memory_matches_the_shared_capacity_tail_across_a_bucket_boundary() -> None:
    import mlx.core as mx

    from autospire.mlx_model.recipe_policy import RecipePolicy

    model = RecipePolicy(8, 16, operations=("end",), roles=(), heads=2)
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")])
    frames = [_decode(_rows(*(0,) * length), routes) for length in (254, 255)]
    prepared = [model.prepare_decision(frame) for frame in frames]
    steps = [RecipeStep(frame, 0, None, RecipeTargets((), frame.entities, ()), item, after=frame)
             for frame, item in zip(frames, prepared, strict=True)]
    work = model.training_memory_work(steps, include_policy=(True, True), include_difference=(False, False))
    pack_data, _, _ = model._scene_pack_encoded(
        prepared, model._encoded_entities(prepared), mx.concatenate([model.history.empty_history(mx.float32)] * 2),
    )
    assert pack_data.starts == (0, 256, 513)
    assert tuple(item.scene_rows for item in work) == (256, 257)
    assert len(pack_data.tokens) == scene_capacity(sum(item.scene_rows for item in work)) == 576


@pytest.mark.metal
def test_successor_scene_estimate_matches_finite_nested_and_top_level_routes() -> None:
    import mlx.core as mx

    from autospire.mlx_model.recipe_policy import RecipePolicy

    def choice(ordinal: int) -> wire.RecipeChoiceRoute:
        return wire.RecipeChoiceRoute(rows=[1, 2], minimum=0, maximum=2, cancelable=True, command_ordinal=ordinal)

    operands = [wire.RecipeActionOperand(role="arg", value=Oneof(field="row", value=1)),
                wire.RecipeActionOperand(role="arg", value=Oneof(field="scalar", value=3)),
                wire.RecipeActionOperand(role="arg", value=Oneof(field="category", value="preview"))]
    decision = _decode(_rows(*(0,) * 28), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="use"),
        wire.RecipeActionRoute(operation="use", command_ordinal=1, operands=operands[:1]),
        wire.RecipeActionRoute(operation="use", command_ordinal=2, operands=operands),
        wire.RecipeActionRoute(operation="use", command_ordinal=3, choice=choice(3)),
        wire.RecipeActionRoute(operation="use", command_ordinal=4, operands=operands, choice=choice(4)),
    ], choice=choice(5)))
    model = RecipePolicy(8, 16, operations=("use",), roles=("arg",), categories=("preview",), heads=2)
    targets = RecipeTargets((0,), decision.entities, (0,))
    prepared = model.prepare_decision(decision)
    steps = tuple(_synthetic_step(decision, i, selection, targets, prepared)
                  for i, selection in enumerate((None, None, None, (), (0, 1), None)))
    policies = (False,) * len(steps)
    base_pack, _, _ = model._scene_pack_encoded(
        (prepared,), model._encoded_entities((prepared,)), model.history.empty_history(mx.float32),
    )
    base = model._scene_forward_packed(base_pack, count=1, online=False)
    rows = tuple(
        model._successor_pack_packed(base, base_pack.output_spans, (0,), (0,), {0: prepared}, ((step, False, True),)).starts[-1]
        for step in steps
    )
    estimated = model.training_memory_work(steps, include_policy=policies, include_difference=(True,) * len(steps))
    assert tuple(shape.scene_rows for shape in estimated) == (30,) * 6
    assert rows == tuple(shape.successor_rows for shape in estimated) == (31, 32, 34, 32, 37, 32)
    assert tuple(shape.successor_pairs for shape in estimated) == (1024, 1024, 4096, 1024, 4096, 1024)


@pytest.mark.metal
def test_memory_plan_counts_choice_scoring_without_repeating_backbone() -> None:
    from autospire.mlx_model.recipe_policy import RecipePolicy

    frame = _decode(_rows(0, 1, 2, 3), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1, 2, 3], minimum=2, maximum=3, ordered=True, order_groups=[1, 0, 1, 0],
    )))
    model = RecipePolicy(8, 8, operations=(), roles=())
    targets = RecipeTargets((), frame.entities, ())
    ranked, flexible = (_synthetic_step(frame, 0, picks, targets) for picks in ((0, 2), (1, 0)))
    estimated = model.training_memory_work((ranked, flexible), include_policy=(True, True),
                                           include_difference=(False, False))
    first, second = estimated
    assert [(work.scene_rows, work.scene_pairs, work.scene_auxiliary_rows, work.successor_rows)
            for work in estimated] == [(6, 32**2, 11, 0), (6, 32**2, 27, 0)]
    memory = model.training_memory(0, 0)
    budget = memory.scene(1, first.scene_rows, first.scene_pairs, first.scene_auxiliary_rows, 0,
                          root_score_bytes=first.root_score_bytes).peak_bytes
    assert first.root_score_bytes == second.root_score_bytes >= 8 * (model.scene_summary.size + 1)
    assert memory.plan_scenes((first,), resident_bytes=0, budget_bytes=budget) is not None
    assert memory.plan_scenes((first,), resident_bytes=0, budget_bytes=budget - 1) is None
    assert memory.plan_scenes((second,), resident_bytes=0, budget_bytes=budget) is None


@pytest.mark.metal
def test_mingru_history_budget_admits_heavy_prefix_and_rejects_larger_one() -> None:
    import mlx.core as mx

    from autospire.mlx_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import RLOOError, _Episode, _plan_recipe_update

    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait"),
                                           wire.RecipeActionRoute(operation="wait", command_ordinal=1)])
    before = _decode(_rows(*(1,) * 32), routes)
    after = _decode(_rows(*((2,) * 16 + (1,) * 16)), routes)
    step = RecipeStep(before, 0, None, RecipeTargets((), after.entities, ()), after=after)
    assert len(step.observed.before) == len(step.observed.after) == 16
    model = RecipePolicy(8, 352, operations=("wait",), roles=(), heads=11, schedule="ABCD | E", history_slots=4,
                         compute_dtype=mx.bfloat16)
    memory = model.training_memory(96 << 20, 64 << 20)
    budget = 768 << 20
    optimizer_peak = memory.optimizer_peak(muon=False)

    def episode(prefix_length: int) -> _Episode[RecipeStep]:
        return _Episode(index=0, steps=(step,) * (prefix_length + 1), choices=(False,) * prefix_length + (True,),
                        covered=(False,) * (prefix_length + 1), behavior_logs=(0.0,) * (prefix_length + 1),
                        advantage=1.0, policy_scale=1.0, policy_signal=True)

    plan = _plan_recipe_update(model, (episode(160),), memory=memory, budget_bytes=budget,
                               optimizer_peak_bytes=optimizer_peak)
    assert len(plan.cohorts) == 1 and plan.cohorts[0].batches[0][0].positions == (160,)
    assert plan.peak_bytes <= budget
    with pytest.raises(RLOOError, match="cannot fit episode 0 with its causal history"):
        _plan_recipe_update(model, (episode(640),), memory=memory, budget_bytes=budget,
                            optimizer_peak_bytes=optimizer_peak)

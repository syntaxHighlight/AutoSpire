from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from random import Random
from struct import pack

import pytest
from protobuf import Oneof

from autospire import public_decision_pb as wire
from autospire.recipes import DecisionRecipes, RecipeChoice
from autospire.representation.packing import scene_capacity
from autospire.representation.recipe_steps import (
    PreparedRecipeDecision,
    RecipeChoiceToken,
    RecipeSelection,
    RecipeStep,
    RecipeTargets,
    ScoredChoicePrefix,
    bind_choice_prefixes,
)
from autospire.training.batch_planning import BatchCandidate, plan_batches
from autospire.training.batching import RecipeDecisionWork, RecipeTrainingMemory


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
def test_scene_greedy_planner_respects_budget_and_feasibility(budget_mib: int, feasible: bool) -> None:
    random = Random(20261130)
    shapes = tuple(RecipeDecisionWork(0, 0, rows, rows * rows, random.randrange(200))
                   for rows in (1, 833, *(random.randrange(1, 1000) for _ in range(85)), 143, 3097))
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=1 << 20, width=32, heads=4, scene_layers=2,
                                  scene_hidden=64, scene_compute_bytes=2, history_slots=2, history_layers=1,
                                  history_pool_pads_keys=True)
    resident = 32 << 20
    budget = budget_mib << 20
    actual = memory.plan_scenes(shapes, resident_bytes=resident, budget_bytes=budget)
    assert (actual is not None) == feasible
    if actual is not None:
        _assert_greedy_scene_invariants(memory, shapes, actual, resident_bytes=resident, budget_bytes=budget)


def test_critic_greedy_planner_respects_budget_and_actor_h_workspace() -> None:
    random = Random(20261202)
    lengths = (92, 340, *(random.randrange(80, 250) for _ in range(180)))
    records = tuple(random.randrange(8, 40) for _ in lengths)
    shapes = tuple(RecipeDecisionWork(0, 0, 0, 0, 0, critic_tokens=length, public_rows=length // 2,
                                      critic_pool_records=count)
                   for length, count in zip(lengths, records, strict=True))
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=1 << 20, width=32, heads=4, scene_layers=8,
                                  scene_hidden=64, scene_compute_bytes=2, history_slots=2, history_layers=1,
                                  critic_width=32, critic_heads=4, critic_layers=3,
                                  critic_feed_forward=64, critic_readout=64, history_pool_pads_keys=True)
    resident = 32 << 20
    for budget, feasible in ((96 << 20, False), (210 << 20, True), (4096 << 20, True)):
        actual = memory.plan_critic(shapes, resident_bytes=resident, budget_bytes=budget)
        assert (actual is not None) == feasible
        if actual is not None:
            _assert_greedy_critic_invariants(memory, shapes, actual, resident_bytes=resident, budget_bytes=budget)
    # Including public_rows accounts for Pass 1 Actor trunk forward + cached H bytes.
    without_public = memory.critic(1, 1, 128, 128, 0, pool_records=10, public_rows=0)
    with_public = memory.critic(1, 1, 128, 128, 0, pool_records=10, public_rows=96)
    assert with_public.peak_bytes > without_public.peak_bytes


def test_critic_pooling_records_use_memory_before_attention_in_critic_plan() -> None:
    memory = RecipeTrainingMemory(active_bytes=0, gradient_bytes=0, width=32, heads=4, scene_layers=1,
                                  scene_hidden=64, scene_compute_bytes=4, history_slots=2, history_layers=1,
                                  critic_width=32, critic_heads=4, critic_layers=1,
                                  critic_feed_forward=64, critic_readout=64, history_pool_pads_keys=True)
    sparse = RecipeDecisionWork(0, 0, 4, 16, 0, critic_tokens=12, critic_pool_records=4)
    dense = replace(sparse, critic_pool_records=20)
    baseline = memory.plan_critic((sparse, sparse), resident_bytes=0, budget_bytes=1 << 30)
    assert baseline is not None
    batch, = baseline
    actual = memory.plan_critic((sparse, dense), resident_bytes=0, budget_bytes=batch.peak_bytes)
    assert actual is not None
    assert [batch.stop for batch in actual] == [1, 2]


def _scene_span_candidate(
    memory: RecipeTrainingMemory, shapes: Sequence[RecipeDecisionWork], start: int, stop: int, resident_bytes: int,
) -> BatchCandidate:
    view = shapes[start:stop]
    succ = [shape for shape in view if shape.successor_readout_rows > 0]
    readout = (
        (len(succ), max(shape.successor_rows for shape in succ), max(shape.successor_readout_rows for shape in succ))
        if succ else (0, 0, 0)
    )
    return memory.scene(
        stop, sum(shape.scene_rows for shape in view), sum(shape.scene_pairs for shape in view),
        sum(shape.scene_auxiliary_rows for shape in view), resident_bytes,
        successor_rows=sum(shape.successor_rows for shape in view),
        successor_pairs=sum(shape.successor_pairs for shape in view),
        successor_readout=readout,
        teacher_rows=sum(shape.teacher_rows for shape in view),
        teacher_auxiliary=sum(shape.teacher_auxiliary_rows for shape in view),
        root_score_bytes=sum(shape.root_score_bytes for shape in view),
    )


def _assert_greedy_scene_invariants(
    memory: RecipeTrainingMemory, shapes: Sequence[RecipeDecisionWork], batches: tuple[BatchCandidate, ...],
    *, resident_bytes: int, budget_bytes: int,
) -> None:
    if not shapes:
        assert batches == ()
        return
    start = 0
    for batch in batches:
        assert start < batch.stop <= len(shapes)
        recomputed = _scene_span_candidate(memory, shapes, start, batch.stop, resident_bytes)
        assert batch == recomputed
        assert batch.peak_bytes <= budget_bytes
        if batch.stop < len(shapes):
            extended = _scene_span_candidate(memory, shapes, start, batch.stop + 1, resident_bytes)
            assert extended.peak_bytes > budget_bytes
        start = batch.stop
    assert start == len(shapes)


def _critic_span_candidate(
    memory: RecipeTrainingMemory, shapes: Sequence[RecipeDecisionWork], start: int, stop: int, resident_bytes: int,
) -> BatchCandidate:
    view = shapes[start:stop]
    return memory.critic(
        stop, stop - start, max(shape.critic_tokens for shape in view),
        sum(shape.critic_tokens for shape in view), resident_bytes,
        pool_records=sum(shape.critic_pool_records for shape in view),
        public_rows=sum(shape.public_rows for shape in view),
    )


def _assert_greedy_critic_invariants(
    memory: RecipeTrainingMemory, shapes: Sequence[RecipeDecisionWork], batches: tuple[BatchCandidate, ...],
    *, resident_bytes: int, budget_bytes: int,
) -> None:
    if not shapes:
        assert batches == ()
        return
    start = 0
    for batch in batches:
        assert start < batch.stop <= len(shapes)
        recomputed = _critic_span_candidate(memory, shapes, start, batch.stop, resident_bytes)
        assert batch == recomputed
        assert batch.peak_bytes <= budget_bytes
        if batch.stop < len(shapes):
            extended = _critic_span_candidate(memory, shapes, start, batch.stop + 1, resident_bytes)
            assert extended.peak_bytes > budget_bytes
        start = batch.stop
    assert start == len(shapes)


def test_greedy_scene_and_critic_boundary_conditions() -> None:
    memory = RecipeTrainingMemory(
        active_bytes=0, gradient_bytes=0, width=256, heads=8, scene_layers=2,
        scene_hidden=256, scene_compute_bytes=2, history_slots=2, history_layers=1,
        history_pool_pads_keys=False, successor_layers=1,
        critic_width=64, critic_heads=4, critic_layers=2, critic_feed_forward=128, critic_readout=64,
    )
    unlimited = 1 << 45
    assert memory.plan_scenes((), resident_bytes=0, budget_bytes=unlimited) == ()
    assert memory.plan_critic((), resident_bytes=0, budget_bytes=unlimited) == ()

    singleton = (RecipeDecisionWork(0, 0, 64, 64 * 64, 8, critic_tokens=128, public_rows=64,
                                    successor_rows=64, successor_pairs=64 * 64, successor_readout_rows=4,
                                    critic_pool_records=10),)
    scene_plan = memory.plan_scenes(singleton, resident_bytes=0, budget_bytes=unlimited)
    assert scene_plan is not None and len(scene_plan) == 1
    assert memory.plan_scenes(singleton, resident_bytes=0, budget_bytes=scene_plan[0].peak_bytes) == scene_plan
    assert memory.plan_scenes(singleton, resident_bytes=0, budget_bytes=scene_plan[0].peak_bytes - 1) is None

    critic_plan = memory.plan_critic(singleton, resident_bytes=0, budget_bytes=unlimited)
    assert critic_plan is not None and len(critic_plan) == 1
    assert memory.plan_critic(singleton, resident_bytes=0, budget_bytes=critic_plan[0].peak_bytes) == critic_plan
    assert memory.plan_critic(singleton, resident_bytes=0, budget_bytes=critic_plan[0].peak_bytes - 1) is None


@pytest.mark.parametrize("padded", [False, True], ids=["packed", "padded"])
@pytest.mark.parametrize("cuda", [False, True], ids=["metal", "cuda"])
def test_greedy_scene_and_critic_invariants_on_random_sequences(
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
                public_rows=rows,
                successor_readout_rows=(rng.randint(0, 4) if srows else rng.choice((0, 1))) if has_successor else 0,
                teacher_rows=rng.randint(0, 32), teacher_auxiliary_rows=rng.randint(0, 16),
                root_score_bytes=rng.randint(0, 4096),
                critic_pool_records=rng.randint(0, 40),
            ))
        seq = tuple(shapes)
        resident = rng.choice((0, 4 << 20))
        unlimited = 1 << 45
        whole_scene = memory.plan_scenes(seq, resident_bytes=resident, budget_bytes=unlimited)
        assert whole_scene is not None
        _assert_greedy_scene_invariants(memory, seq, whole_scene, resident_bytes=resident, budget_bytes=unlimited)
        if whole_scene:
            max_singleton = max(_scene_span_candidate(memory, seq, i, i + 1, resident).peak_bytes for i in range(len(seq)))
            peak = whole_scene[0].peak_bytes
            for budget in (peak, max(max_singleton, peak - 1), max_singleton):
                plan = memory.plan_scenes(seq, resident_bytes=resident, budget_bytes=budget)
                assert plan is not None
                _assert_greedy_scene_invariants(memory, seq, plan, resident_bytes=resident, budget_bytes=budget)
            assert memory.plan_scenes(seq, resident_bytes=resident, budget_bytes=max_singleton - 1) is None

        whole_critic = memory.plan_critic(seq, resident_bytes=resident, budget_bytes=unlimited)
        assert whole_critic is not None
        _assert_greedy_critic_invariants(memory, seq, whole_critic, resident_bytes=resident, budget_bytes=unlimited)
        if whole_critic:
            max_singleton = max(_critic_span_candidate(memory, seq, i, i + 1, resident).peak_bytes for i in range(len(seq)))
            peak = whole_critic[0].peak_bytes
            for budget in (peak, max(max_singleton, peak - 1), max_singleton):
                plan = memory.plan_critic(seq, resident_bytes=resident, budget_bytes=budget)
                assert plan is not None
                _assert_greedy_critic_invariants(memory, seq, plan, resident_bytes=resident, budget_bytes=budget)
            assert memory.plan_critic(seq, resident_bytes=resident, budget_bytes=max_singleton - 1) is None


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


def test_training_memory_matches_the_shared_capacity_tail_across_a_bucket_boundary() -> None:
    import torch

    from autospire.torch_model.recipe_policy import RecipePolicy
    from kernels.torch_device import default_device

    device = default_device()
    model = RecipePolicy(8, 16, operations=("end",), roles=(), heads=2).to(device)
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")])
    frames = [_decode(_rows(*(0,) * length), routes) for length in (254, 255)]
    prepared = [model.prepare_decision(frame) for frame in frames]
    steps = [RecipeStep(frame, 0, None, RecipeTargets((), frame.entities, ()), item, after=frame)
             for frame, item in zip(frames, prepared, strict=True)]
    work = model.training_memory_work(steps, include_policy=(True, True), include_difference=(False, False))
    pack_data, _, _ = model._scene_pack_encoded(
        prepared, model._encoded_entities(prepared),
        torch.cat([model.history.empty_history(torch.float32)] * 2, dim=0),
    )
    assert pack_data.starts == (0, 256, 513)
    assert tuple(item.scene_rows for item in work) == (256, 257)
    assert len(pack_data.tokens) == scene_capacity(sum(item.scene_rows for item in work)) == 576


def test_successor_scene_estimate_matches_finite_nested_and_top_level_routes() -> None:
    import torch

    from autospire.torch_model.recipe_policy import RecipePolicy
    from kernels.torch_device import default_device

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
    device = default_device()
    model = RecipePolicy(8, 16, operations=("use",), roles=("arg",), categories=("preview",), heads=2).to(device)
    targets = RecipeTargets((0,), decision.entities, (0,))
    prepared = model.prepare_decision(decision)
    steps = tuple(_synthetic_step(decision, i, selection, targets, prepared)
                  for i, selection in enumerate((None, None, None, (), (0, 1), None)))
    policies = (False,) * len(steps)
    base_pack, _, _ = model._scene_pack_encoded(
        (prepared,), model._encoded_entities((prepared,)), model.history.empty_history(torch.float32),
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


def test_memory_plan_counts_choice_scoring_without_repeating_backbone() -> None:
    from autospire.torch_model.recipe_policy import RecipePolicy
    from kernels.torch_device import default_device

    frame = _decode(_rows(0, 1, 2, 3), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1, 2, 3], minimum=2, maximum=3, ordered=True, order_groups=[1, 0, 1, 0],
    )))
    model = RecipePolicy(8, 8, operations=(), roles=()).to(default_device())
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
    assert first.root_score_bytes == second.root_score_bytes >= 8 * (model.scene_summary.numel() + 1)
    assert memory.plan_scenes((first,), resident_bytes=0, budget_bytes=budget) is not None
    assert memory.plan_scenes((first,), resident_bytes=0, budget_bytes=budget - 1) is None
    assert memory.plan_scenes((second,), resident_bytes=0, budget_bytes=budget) is None


def test_mingru_history_budget_admits_heavy_prefix_and_rejects_larger_one() -> None:
    import torch

    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import RLOOError, _Episode, _plan_recipe_update
    from kernels.torch_device import default_device

    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait"),
                                           wire.RecipeActionRoute(operation="wait", command_ordinal=1)])
    before = _decode(_rows(*(1,) * 32), routes)
    after = _decode(_rows(*((2,) * 16 + (1,) * 16)), routes)
    step = RecipeStep(before, 0, None, RecipeTargets((), after.entities, ()), after=after)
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
    assert len(plan.cohorts) == 1 and plan.cohorts[0].batches[0].blocks[0].positions == (160,)
    assert plan.peak_bytes <= budget
    with pytest.raises(RLOOError, match="cannot fit episode 0 with its causal history"):
        _plan_recipe_update(model, (episode(640),), memory=memory, budget_bytes=budget,
                            optimizer_peak_bytes=optimizer_peak)


def test_triton_plans_packed_tokens_without_padding_or_changing_pcgrad(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from autospire.critic_inputs import CriticInputs
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import _CriticEpisode, _Episode, _plan_recipe_update
    from kernels.torch_scene_attention import PackedSceneAttention

    # Exercise the planner without allocating a 20M model or requiring a CUDA device.
    model = RecipePolicy(8, 16, operations=("wait",), roles=(), heads=2, history_slots=4)
    monkeypatch.setattr(PackedSceneAttention, "uses_triton", staticmethod(lambda **kwargs: True))
    monkeypatch.delenv("AUTOSPIRE_CUDA_SCENE_FUSION", raising=False)
    memory = replace(
        model.training_memory(512 << 20, 80 << 20), cuda=True, width=256, heads=8,
        scene_layers=8, scene_hidden=672, scene_compute_bytes=torch.bfloat16.itemsize,
        successor_layers=1, critic_width=256, critic_heads=8, critic_layers=3,
        critic_feed_forward=672, critic_readout=1344, embedding_width=256,
        history_layers=2, history_width=256, history_heads=8, history_pool_pads_keys=False,
    )
    monkeypatch.setenv("AUTOSPIRE_CUDA_SCENE_FUSION", "2")
    assert model.training_memory(0, 0).scene_fusion == 2
    assert memory.triton_attention and memory.scene_fusion == 32
    monkeypatch.setenv("AUTOSPIRE_CUDA_SCENE_FUSION", "16")
    assert model.training_memory(0, 0).scene_fusion == 16
    monkeypatch.setenv("AUTOSPIRE_CUDA_SCENE_FUSION", "3")
    with pytest.raises(ValueError, match="AUTOSPIRE_CUDA_SCENE_FUSION"):
        model.training_memory(0, 0)
    # Same packed workload, different longest span.
    assert memory.critic(2, 2, 96, 192, 0) == memory.critic(2, 2, 160, 192, 0)
    baseline = replace(memory, triton_attention=False, scene_fusion=1)
    assert baseline.critic(2, 2, 96, 192, 0).peak_bytes < baseline.critic(2, 2, 160, 192, 0).peak_bytes

    monkeypatch.setattr(RecipePolicy, "has_character_experts", property(lambda self: True))
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait", command_ordinal=i) for i in range(5)])
    frame = _decode(_rows(*(1,) * 52), routes)
    targets = RecipeTargets(tuple(range(52)), frame.entities, tuple(range(52)))
    private = CriticInputs(frame.revision, None, None, None, None, None)
    episodes = []
    for index in range(64):
        character = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder")[index // 12 % 5]
        step = RecipeStep(frame, 0, None, targets, after=frame, character=character)
        length = 160 if index == 0 else 56
        episodes.append(_Episode(
            index, (step,) * length, (True,) * length, (True,) * length, (0.0,) * length, 1.0, 1.0, True,
            _CriticEpisode((private,) * length, (), 0.0, (0.0,) * length),
        ))

    budget = 8192 << 20

    def plan(m: RecipeTrainingMemory):
        return _plan_recipe_update(model, episodes, memory=m, budget_bytes=budget, optimizer_peak_bytes=0)

    old, new = plan(baseline), plan(memory)
    with monkeypatch.context() as disabled:
        disabled.setattr(model, "history_requires_grad", lambda: False)
        detached = plan(memory)
    assert all(c.retain_history for c in new.cohorts)
    assert not any(c.retain_history for c in detached.cohorts)
    assert [len(c.batches) for c in new.cohorts] == [len(c.batches) for c in detached.cohorts]
    assert new.peak_bytes <= budget
    assert sum(len(c.critic_batches) for c in new.cohorts) <= 4
    assert sum(len(c.batches) for c in new.cohorts) <= 8
    assert len(old.cohorts) == len(new.cohorts)
    for before, after in zip(old.cohorts, new.cohorts, strict=True):
        assert [b for batch in before.batches for b in batch.blocks] == [b for batch in after.batches for b in batch.blocks]
        logical = iter(before.batches)
        for physical in after.batches:
            start = 0
            for stop in (*physical.pcgrad_stops, sum(len(b.positions) for b in physical.blocks)):
                assert sum(len(b.positions) for b in next(logical).blocks) == stop - start
                start = stop
        assert next(logical, None) is None

    # A larger physical budget should not move the PCGrad cuts of the 8 GiB plan,
    # including cuts created by the original multi-cohort History scan.
    assert len(old.cohorts) > 1
    budget = 16_123 << 20
    expanded = plan(memory)
    cohort, = expanded.cohorts
    assert expanded.peak_bytes <= budget
    assert cohort.retain_history and len(cohort.critic_batches) == 1
    assert 2 <= len(cohort.batches) <= 4
    assert any(len({b.episode.steps[0].character for b in batch.blocks}) > 1 for batch in cohort.batches)
    logical = iter(batch for c in old.cohorts for batch in c.batches)
    for physical in cohort.batches:
        first = start = 0
        for stop in (*physical.pcgrad_stops, sum(len(b.positions) for b in physical.blocks)):
            expected = next(logical).blocks
            assert physical.blocks[first:first + len(expected)] == expected
            assert sum(len(b.positions) for b in expected) == stop - start
            first += len(expected)
            start = stop
        assert first == len(physical.blocks)
    assert next(logical, None) is None


@pytest.mark.parametrize("kind", ["parameter", "linked"])
def test_triton_critic_only_budget_covers_unfolded_rows_and_dense_edges(kind: str) -> None:
    from autospire.torch_model.recipe_policy import RecipePolicy

    model = RecipePolicy(8, 16, operations=("wait",), roles=(), relation_kinds=(kind,), heads=2)
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait")])
    if kind == "parameter":
        # Leaves collapse to a single owner only after encoding.
        rows = 513
        edges = [(0, i) for i in range(1, rows)]
    else:
        # Dense relations increase temporary memory without increasing token count.
        rows = 24
        edges = [(i, j) for i in range(rows) for j in range(i + 1, rows)]
    frame = _decode(_rows(*(1,) * rows), routes, *(wire.RecipeRelation(source=i, target=j, kind=kind) for i, j in edges))
    step = RecipeStep(frame, 0, None, RecipeTargets((), frame.entities, ()), after=frame)
    work, = model.training_memory_work((step,), include_policy=(False,), include_difference=(False,))
    assert work.scene_rows == work.scene_auxiliary_rows == 0
    assert work.critic_entity_rows == rows
    assert work.critic_stage_messages == len(edges) * (1 if kind == "parameter" else 2)
    assert work.public_rows == (2 if kind == "parameter" else rows + 1)

    memory = replace(model.training_memory(0, 0), cuda=True, triton_attention=True)
    shape = replace(work, critic_tokens=work.public_rows + memory.history_slots + 2)
    small = replace(shape, critic_entity_rows=work.public_rows - 1, critic_stage_messages=0, critic_message_count=0)
    single = memory.plan_critic((shape,), resident_bytes=0, budget_bytes=1 << 30)
    assert single is not None
    budget = single[0].peak_bytes
    assert memory.plan_critic((shape,), resident_bytes=0, budget_bytes=budget - 1) is None
    split = memory.plan_critic((shape, shape), resident_bytes=0, budget_bytes=budget)
    assert split is not None and [b.stop for b in split] == [1, 2]
    ordinary = memory.plan_critic((small, small), resident_bytes=0, budget_bytes=budget)
    assert ordinary is not None and [b.stop for b in ordinary] == [2]


def test_history_layout_reuses_pooling_plan_and_device_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from autospire.torch_model.recipe_policy import RecipePolicy
    from kernels.torch_device import default_device

    model = RecipePolicy(8, 16, operations=("wait",), roles=(), heads=2).to(default_device())
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait")])
    before, after = (_decode(_rows(1, row), routes) for row in (2, 3))
    step = RecipeStep(before, 0, None, RecipeTargets((), after.entities, ()), after=after)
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


def test_round_planner_maps_sparse_mixed_experts_and_private_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from autospire.critic_inputs import CriticInputs
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo import _CriticEpisode, _Episode, _plan_recipe_update

    model = RecipePolicy(8, 16, operations=("wait",), roles=(), heads=2, history_slots=2)
    monkeypatch.setattr(RecipePolicy, "has_character_experts", property(lambda self: True))
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait")])
    frame = _decode(_rows(0, 1, 2), routes)
    steps = tuple(
        RecipeStep(frame, 0, None, RecipeTargets((), frame.entities, ()), after=frame, character=name)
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
    memory = replace(model.training_memory(0, 0), critic_width=128, critic_layers=3, critic_feed_forward=256)
    plan = _plan_recipe_update(model, episodes, memory=memory, budget_bytes=1 << 30, optimizer_peak_bytes=0)
    cohort, = plan.cohorts
    assert [[(b.episode.index, b.positions) for b in batch.blocks] for batch in cohort.batches] == [
        [(0, (0, 3))], [(0, (2,)), (1, (2,))],
    ]
    assert [[(b.episode.index, b.positions) for b in batch] for batch in cohort.critic_batches] == [
        [(0, (0, 1, 2, 3))],
    ]
    # Four public rows, two history slots, two fixed private tokens, plus
    # one token for each populated private type (three and two records).
    expected = memory.critic(4, 4, 9, 34, memory.history_resident_bytes(2, 3), pool_records=5, public_rows=16)
    assert plan.peak_bytes == expected.peak_bytes


@pytest.mark.parametrize("padded", [True, False])
def test_history_cohorts_match_scalar_oracle_across_strips(padded: bool) -> None:
    from autospire.training.rloo import _Block, _Episode, _plan_history, _RecipeEpisodeWork

    rng = Random(123)
    memory = RecipeTrainingMemory(
        active_bytes=0, gradient_bytes=0, width=64, heads=4, scene_layers=1, scene_hidden=256,
        scene_compute_bytes=2, history_slots=4, history_layers=2, history_pool_pads_keys=padded, cuda=True,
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
                stop - start, length, rows, steps, pool_length, pool_rows=pool_rows, logical=True,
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
            RecipeOperand("rank", "scalar", -2), RecipeOperand("kind", "category", "card"),
        ), None),
        RecipeAction("wait", 1, (), None),
    )
    symbols = dict(operation_ids={"move": 0, "wait": 1}, role_ids={"target": 2, "source": 1, "rank": 3, "kind": 4},
                   category_ids={"card": 7})
    first, last = (
        replace(_decode(_rows(*ids), wire.RecipeRouteDomain()), routes=RecipeRoutes(moves, None),
                sections=(("player", 1), ("hand", len(ids) - 1)))
        for ids in ((1, 2), (1, 3, 4))
    )
    changed = RecipeStep(first, 0, None, RecipeTargets((), last.entities, (), (1,)), after=last,
                         history_action=build_action_routes((moves[0],), settled_rows=(0,), **symbols))
    quiet = RecipeStep(last, 1, None, RecipeTargets((), last.entities, ()), after=last)
    batch = pack_settled_steps((changed, quiet, changed), **symbols)
    assert batch.offsets == (0, 4, 6, 6, 6, 10, 12)
    assert batch.boundaries == (0, 4, 4, 8)
    np.testing.assert_array_equal(batch.routes.row.owners, [0, 0, 2, 2])
    np.testing.assert_array_equal(batch.routes.row.roles, [1, 2, 1, 2])
    np.testing.assert_array_equal(batch.routes.row.values, [0, 1, 6, 7])
    np.testing.assert_array_equal(batch.routes.scalar.values, [-2, -2])
    np.testing.assert_array_equal(batch.routes.category.values, [7, 7])
    np.testing.assert_array_equal(batch.position_values, np.log1p(np.array([[1, 0], [1, 0], [1, 1]] * 2, np.float32)))

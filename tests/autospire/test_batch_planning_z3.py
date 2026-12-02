"""CPU reference for ordered batching. Run with uv run --group planning-oracle."""

from collections.abc import Sequence
from random import Random

import pytest

from autospire.training.batch_planning import BatchCandidate, plan_batches

z3 = pytest.importorskip("z3")


def _solve_with_z3(
    candidates: Sequence[Sequence[BatchCandidate]], budget_bytes: int
) -> tuple[BatchCandidate, ...] | None:
    optimizer = z3.Optimize()
    edges = [
        (start, candidate, z3.Bool(f"batch_{start}_{candidate.stop}"))
        for start, row in enumerate(candidates)
        for candidate in row
    ]
    for _, candidate, selected in edges:
        if candidate.peak_bytes > budget_bytes:
            optimizer.add(z3.Not(selected))

    # An exact cover by contiguous intervals is a partition of the input.
    for position in range(len(candidates)):
        optimizer.add(
            z3.Sum(
                [
                    z3.If(selected, 1, 0)
                    for start, candidate, selected in edges
                    if start <= position < candidate.stop
                ]
            )
            == 1
        )

    optimizer.minimize(
        sum(
            (z3.If(selected, candidate.cost, 0) for _, candidate, selected in edges),
            z3.IntVal(0),
        )
    )
    optimizer.minimize(
        sum((z3.If(selected, 1, 0) for _, _, selected in edges), z3.IntVal(0))
    )
    # At the first position where plans disagree, skipping that cut gives the longer batch.
    for cut in range(1, len(candidates)):
        optimizer.minimize(
            z3.If(
                z3.Or(
                    [
                        selected
                        for _, candidate, selected in edges
                        if candidate.stop == cut
                    ]
                ),
                1,
                0,
            )
        )

    status = optimizer.check()
    if status == z3.unsat:
        return None
    assert status == z3.sat, optimizer.reason_unknown()
    model = optimizer.model()
    return tuple(
        candidate
        for _, candidate, selected in edges
        if z3.is_true(model.eval(selected))
    )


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
def test_plans_match_z3_on_boundaries(
    candidates: tuple[tuple[BatchCandidate, ...], ...],
    expected_cuts: tuple[int, ...] | None,
) -> None:
    expected = _solve_with_z3(candidates, budget_bytes=10)
    assert (
        None if expected is None else tuple(batch.stop for batch in expected)
    ) == expected_cuts
    assert plan_batches(candidates, budget_bytes=10) == expected


def test_plans_match_z3_on_random_interval_tables() -> None:
    random = Random(20261130)
    for case in range(120):
        size = random.randint(1, 8)
        budget_bytes = random.randint(1, 12)
        candidates = []
        for start in range(size):
            row = [
                BatchCandidate(
                    stop=stop,
                    peak_bytes=random.randint(1, 12),
                    cost=random.randint(1, 4),
                )
                for stop in range(start + 1, size + 1)
                if random.random() < 0.8
            ]
            random.shuffle(row)
            candidates.append(row)

        assert plan_batches(
            tuple(iter(row) for row in candidates), budget_bytes
        ) == _solve_with_z3(candidates, budget_bytes), (case, budget_bytes, candidates)

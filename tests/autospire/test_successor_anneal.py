"""Tests for linear successor-loss weight annealing."""

from __future__ import annotations

import math

import pytest

from autospire.torch_model.successor import SuccessorHead, effective_difference_weight


def test_anneal_cold_start_plateau() -> None:
    assert effective_difference_weight(0, 1.0, 512, 1536) == pytest.approx(1.0)
    assert effective_difference_weight(256, 1.0, 512, 1536) == pytest.approx(1.0)
    assert effective_difference_weight(512, 1.0, 512, 1536) == pytest.approx(1.0)


def test_anneal_midpoint_and_linear_decay() -> None:
    assert effective_difference_weight(1024, 1.0, 512, 1536) == pytest.approx(0.5)
    assert effective_difference_weight(768, 2.0, 512, 1536) == pytest.approx(1.5)
    assert effective_difference_weight(1280, 2.0, 512, 1536) == pytest.approx(0.5)


def test_anneal_post_end_is_zero() -> None:
    assert effective_difference_weight(1536, 1.0, 512, 1536) == 0.0
    assert effective_difference_weight(2048, 1.0, 512, 1536) == 0.0


def test_anneal_disabled_base_weight_zero() -> None:
    assert effective_difference_weight(0, 0.0, 512, 1536) == 0.0
    assert effective_difference_weight(1024, 0.0, 512, 1536) == 0.0
    assert effective_difference_weight(0, 0.0, None, None) == 0.0


def test_anneal_none_bounds_constant_weight() -> None:
    assert effective_difference_weight(0, 0.75, None, None) == pytest.approx(0.75)
    assert effective_difference_weight(10_000, 0.75, None, None) == pytest.approx(0.75)


@pytest.mark.parametrize(
    ("round_index", "base_weight", "anneal_start", "anneal_end"),
    [
        (0, 1.0, 512, None),
        (0, 1.0, None, 1536),
        (0, 1.0, -1, 1536),
        (0, 1.0, 512, 512),
        (0, 1.0, 1536, 512),
        (-1, 1.0, 512, 1536),
        (0, -0.1, 512, 1536),
        (0, math.nan, 512, 1536),
        (0, math.inf, 512, 1536),
        (0, -math.inf, 512, 1536),
    ],
)
def test_anneal_invalid_inputs_raise_value_error(
    round_index: int,
    base_weight: float,
    anneal_start: int | None,
    anneal_end: int | None,
) -> None:
    with pytest.raises(ValueError):
        effective_difference_weight(round_index, base_weight, anneal_start, anneal_end)


def test_successor_head_teacher_is_lazy() -> None:
    head = SuccessorHead(width=16, heads=2, layers=1, hidden=32, order=(0,))
    assert head._teacher is None

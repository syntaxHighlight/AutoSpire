"""A completed census bounds newest-first refreshes, including resumed ones."""

import json
from datetime import UTC, datetime, timedelta
from typing import Any, TypedDict
from urllib.parse import parse_qs, urlparse

import pytest

from replay.ingestion.acquisition import Client, enumerate_index


class ReplayRow(TypedDict):
    run_hash: str
    build_id: str
    floors_reached: int
    was_abandoned: bool
    submitted_at: str


def replay_row(number: int) -> ReplayRow:
    return {
        "run_hash": f"{number:016x}",
        "build_id": "v0.111.0",
        "floors_reached": number,
        "was_abandoned": False,
        "submitted_at": (datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=number)).isoformat(),
    }


def index_state(known: list[ReplayRow] | None = None) -> dict[str, Any]:
    index: dict[str, Any] = {
        "filters": {"build_id": "v0.111.0", "players": 1},
        "runs": {row["run_hash"]: row for row in known or []},
        "pass": 0,
        "page": 1,
        "complete": False,
    }
    if known is not None:
        index["refresh_known"] = [row["run_hash"] for row in known]
    return index


class PageClient(Client):
    def __init__(
        self,
        pages: dict[int, list[ReplayRow]],
        *,
        total: int,
        lower_bound: bool = False,
    ) -> None:
        self.responses = pages
        self.total = total
        self.lower_bound = lower_bound
        self.pages: list[int] = []

    def request(
        self, route: str, journal: bool = False, listed_build: str | None = None
    ) -> tuple[bytes, None, dict[str, str], bool]:
        page = int(parse_qs(urlparse(route).query)["page"][0])
        self.pages.append(page)
        return (
            json.dumps(
                {
                    "runs": self.responses[page],
                    "total": self.total,
                    "total_is_lower_bound": self.lower_bound,
                    "per_page": 2,
                }
            ).encode(),
            None,
            {},
            False,
        )


@pytest.mark.parametrize("lower_bound", [False, True])
def test_refresh_skips_thousands_of_old_pages_and_keeps_entire_boundary_page(
    lower_bound: bool,
) -> None:
    known = [replay_row(i) for i in range(1, 10_001)]
    new = [replay_row(i) for i in range(10_001, 10_004)]
    boundary = known[-1].copy()
    boundary["floors_reached"] = 42
    new[2]["submitted_at"] = boundary["submitted_at"]
    client = PageClient(
        {1: new[:2], 2: [boundary, new[2]], 3: [known[-2]]},
        total=2 if lower_bound else 10_003,
        lower_bound=lower_bound,
    )
    index = index_state(known)
    checkpoints: list[dict[str, Any]] = []
    enumerate_index(client, index, 20_000, lambda: checkpoints.append(json.loads(json.dumps(index))))

    assert client.pages == [1, 2, 3]
    assert len(index["runs"]) == 10_003
    assert index["runs"][boundary["run_hash"]]["floors_reached"] == 42
    assert index["complete"] is True
    assert "refresh_known" not in index
    assert index["total_is_lower_bound"] is lower_bound
    assert index["latest_reported_total"] == client.total
    assert [saved["_updated_keys"] for saved in checkpoints] == [
        [row["run_hash"] for row in new[:2]],
        [boundary["run_hash"], new[2]["run_hash"]],
        [known[-2]["run_hash"]],
    ]
    assert checkpoints[0]["refresh_known"] == [row["run_hash"] for row in known]
    assert checkpoints[-1]["complete"] is True
    assert "refresh_known" not in checkpoints[-1]


def test_new_duplicates_are_not_a_completed_baseline_boundary() -> None:
    old, first, second, third, fourth = [replay_row(i) for i in range(1, 6)]
    client = PageClient(
        {1: [first, second], 2: [second, third], 3: [fourth, old]}, total=6
    )
    index = index_state([old])
    enumerate_index(client, index, 10, lambda: None)

    assert client.pages == [1, 2, 3]
    assert len(index["runs"]) == 5
    assert index["complete"] is True
    assert "refresh_known" not in index


def test_refresh_resumes_with_original_baseline_after_request_interruption() -> None:
    old, first, second, third = [replay_row(i) for i in range(1, 5)]
    index = index_state([old])
    snapshots: list[dict[str, Any]] = []

    class InterruptedClient(PageClient):
        def request(
            self, route: str, journal: bool = False, listed_build: str | None = None
        ) -> tuple[bytes, None, dict[str, str], bool]:
            if parse_qs(urlparse(route).query)["page"] == ["2"]:
                raise OSError("interrupted")
            return super().request(route, journal, listed_build)

    client = InterruptedClient({1: [first, second]}, total=6)
    with pytest.raises(OSError, match="interrupted"):
        enumerate_index(
            client, index, 10, lambda: snapshots.append(json.loads(json.dumps(index)))
        )

    assert index["refresh_known"] == [old["run_hash"]]
    assert index["complete"] is False
    assert index["page"] == 2
    resumed = snapshots[-1]
    resumed_client = PageClient({2: [second, third], 3: [old]}, total=6)
    enumerate_index(resumed_client, resumed, 10, lambda: None)

    assert resumed_client.pages == [2, 3]
    assert len(resumed["runs"]) == 4
    assert resumed["complete"] is True
    assert "refresh_known" not in resumed


@pytest.mark.parametrize("known", [[], [replay_row(99)]])
@pytest.mark.parametrize("lower_bound", [False, True])
def test_refresh_without_overlap_finishes_once_at_actual_end(
    known: list[ReplayRow], lower_bound: bool
) -> None:
    rows = [replay_row(i) for i in range(1, 5)]
    client = PageClient(
        {1: rows[:2], 2: rows[2:], 3: []},
        total=2 if lower_bound else 4,
        lower_bound=lower_bound,
    )
    index = index_state(known)
    enumerate_index(client, index, 10, lambda: None)

    assert client.pages == ([1, 2, 3] if lower_bound else [1, 2])
    assert len(index["runs"]) == len(known) + 4
    assert index["complete"] is True
    assert index["pass"] == 1
    assert "refresh_known" not in index


def test_partial_census_without_baseline_still_reconciles_twice() -> None:
    old, new = replay_row(1), replay_row(2)
    index = index_state()
    index["runs"][old["run_hash"]] = old
    client = PageClient({1: [old, new]}, total=2)
    checkpoints: list[list[str]] = []
    enumerate_index(client, index, 10, lambda: checkpoints.append(index["_updated_keys"][:]))

    assert client.pages == [1, 1]
    assert index["pass"] == 2
    assert index["complete"] is True
    assert checkpoints == [[old["run_hash"], new["run_hash"]]] * 2


@pytest.mark.parametrize("lower_bound", [False, True])
def test_refresh_enforces_budget_before_accepting_boundary(lower_bound: bool) -> None:
    known = [replay_row(i) for i in range(1, 5)]
    client = PageClient(
        {1: [known[-1], replay_row(5)]}, total=2 if lower_bound else 5, lower_bound=lower_bound
    )
    index = index_state(known)
    checkpoints: list[bool] = []
    with pytest.raises(ValueError, match="candidate_budget_exceeded"):
        enumerate_index(client, index, 4, lambda: checkpoints.append(True))

    assert client.pages == [1]
    assert index["complete"] is False
    assert index["refresh_known"] == [row["run_hash"] for row in known]
    assert checkpoints == []


@pytest.mark.parametrize("interrupted", [False, True])
def test_tied_new_source_on_next_page_is_found_after_known_page(interrupted: bool) -> None:
    first, second, new, older = [replay_row(i) for i in (10, 11, 12, 9)]
    second["submitted_at"] = new["submitted_at"] = first["submitted_at"]
    index = index_state([first, second, older])
    client = PageClient({1: [first, second], 2: [new, older]}, total=100)
    snapshots: list[dict[str, Any]] = []

    def checkpoint() -> None:
        snapshots.append(json.loads(json.dumps(index)))
        if interrupted and index["page"] == 2:
            raise OSError("interrupted_after_boundary_page")

    if interrupted:
        with pytest.raises(OSError, match="interrupted_after_boundary_page"):
            enumerate_index(client, index, 200, checkpoint)
        index = snapshots[-1]
        assert index["refresh_boundary"] == first["submitted_at"]
        enumerate_index(client, index, 200, lambda: None)
    else:
        enumerate_index(client, index, 200, checkpoint)
    assert client.pages == [1, 2]
    assert new["run_hash"] in index["runs"]
    assert index["complete"] is True
    assert "refresh_boundary" not in index


def test_invalid_timestamp_disables_early_stop_for_whole_refresh() -> None:
    known, unknown_time, older, new = [replay_row(i) for i in (10, 9, 8, 7)]
    unknown_time["submitted_at"] = ""
    index = index_state([known, older])
    client = PageClient(
        {1: [known, unknown_time], 2: [older, new], 3: []},
        total=2,
        lower_bound=True,
    )
    enumerate_index(client, index, 10, lambda: None)
    assert client.pages == [1, 2, 3]
    assert new["run_hash"] in index["runs"]
    assert index["complete"] is True
    assert "refresh_full_scan" not in index

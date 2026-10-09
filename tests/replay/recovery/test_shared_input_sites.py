"""Common inputs in abandoned and canonical segments share one search choice."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from autospire.replay.execution import reconstruction, restart_planning, segment
from autospire.replay.execution.input_choices import choose_input
from autospire.replay.recovery.input_search import (
    InputAmbiguity,
    SearchAttempt,
    SearchBudget,
    activate,
    run_search,
)

PREFIX = [{"t": "header", "s": 0}, {"t": "pick", "s": 1}, {"t": "replay_pause", "s": 2}]
CANONICAL = [*PREFIX[:2], {"t": "end", "s": 3}]


def choose(run, candidates=(0, 1), *, operation="select_cards", slot=None):
    return choose_input(
        run, operation, candidates, key=lambda value: value, message="ambiguous", slot=slot
    )


@pytest.mark.parametrize(
    "same_choice, drift, status",
    [
        (False, False, "no_solution"),
        (True, False, "feasible"),
        (True, True, "replay_mismatch"),
    ],
)
def test_reconstruction_shared_prefix_cannot_select_different_choices(
    monkeypatch, same_choice, drift, status
):
    identity = SimpleNamespace(schedule=[])
    selected = []

    def convert(rows, engine, **kwargs):
        run = SimpleNamespace(logs=rows, index=1)
        branch = rows[-1]["t"] == "replay_pause"
        try:
            value = choose(run, (0, 1) if branch or not drift else (0, 2))
        except InputAmbiguity as error:
            return {
                "error": str(error),
                "input_ambiguity": error.as_dict(),
                "last_sequence": 1,
                "actions": [],
            }, []
        except ValueError as error:
            return {"error": str(error), "last_sequence": 1, "actions": []}, []
        selected.append((branch, value))
        valid = value == (0 if branch or same_choice else 1)
        return {
            "success": valid and not branch,
            "error": "not terminal"
            if valid and branch
            else None
            if valid
            else "source contradicted",
            "last_sequence": 2 if branch else 3,
            "actions": [],
        }, []

    sources = deepcopy((PREFIX, CANONICAL))
    monkeypatch.setattr(
        restart_planning,
        "_replay_restart_plan",
        lambda logs: (
            [(PREFIX, {"exit_sequence": 2, "discard_from_sequence": 2, "resume_sequence": 3})],
            CANONICAL,
            [identity],
            identity,
        ),
    )
    monkeypatch.setattr(segment, "_convert_segment", convert)
    result, samples = run_search(
        lambda: reconstruction.reconstruct(CANONICAL, None), SearchBudget(10), "reconstruction"
    )
    assert result["input_search"]["status"] == status, result
    assert result["input_search"]["solutions"] == int(status == "feasible")
    assert samples == [] and (PREFIX, CANONICAL) == sources
    if not drift:
        assert selected[:2] == [(True, 0), (False, 0)]


def test_helper_repeated_resolver_in_one_run_is_rejected():
    run = SimpleNamespace(logs=PREFIX, index=1)
    attempt = SearchAttempt()
    with activate(attempt):
        assert choose(run, (0,)) == 0
        with pytest.raises(ValueError, match="repeated site"):
            choose(run, (0,))
    assert attempt.mismatch == "input search: replay mismatch: repeated site"


def test_resolver_drift_stops_search_before_other_candidates():
    def factory():
        run = SimpleNamespace(logs=PREFIX, index=1)
        try:
            value = choose(run)
            if value == 0:
                choose(run)
            return {"success": True}, []
        except InputAmbiguity as error:
            return {"error": str(error), "input_ambiguity": error.as_dict()}, []
        except ValueError as error:
            return {"error": str(error)}, []

    result, samples = run_search(factory, SearchBudget(10), "reconstruction")
    assert result["input_search"]["status"] == "replay_mismatch"
    assert not result.get("success") and samples == []


def test_cached_prefix_hashes_support_source_index_rollback_and_fresh_objects():
    run = SimpleNamespace(logs=PREFIX, index=2)
    first = {"key": 0, "ref": object()}
    fresh = {"key": 0, "ref": object()}
    with activate(SearchAttempt()):
        assert choose(run, (0,)) == 0
        assert len(run.choice_prefixes) == 3
        run.index = 1
        assert (
            choose_input(
                run, "select_cards", [first], key=lambda item: item["key"], message="ambiguous"
            )
            is first
        )
        canonical_run = SimpleNamespace(logs=CANONICAL, index=1)
        assert (
            choose_input(
                canonical_run,
                "select_cards",
                [fresh],
                key=lambda item: item["key"],
                message="ambiguous",
            )
            is fresh
        )
        assert run.choice_prefixes[1] == canonical_run.choice_prefixes[1]
        assert len(run.choice_prefixes) == 3


def test_changed_source_prefix_and_different_operations_are_independent_sites():
    run = SimpleNamespace(logs=deepcopy(PREFIX), index=1)
    changed = SimpleNamespace(logs=[{"t": "header", "s": 0, "seed": "other"}, *PREFIX[1:]], index=1)
    with activate(SearchAttempt()):
        assert choose(run, (0,)) == 0
        assert choose(run, (1,), operation="select_bundle") == 1
        assert choose(changed, (2,)) == 2

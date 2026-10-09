"""Accept whole executions using shared prefix and completeness evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .projection import sample_prefix_difference

Execution = tuple[dict[str, Any], list[dict[str, Any]]]


def execution_complete(result: dict[str, Any]) -> bool:
    """A search leaf needs a checked exit or drained EOF without an aborted strategy.

    EOF is sufficient to finish searching a captured source. It does not prove
    recording completion and is never promoted to recording_complete.
    """
    return bool(
        not _aborted(result)
        and any(result.get(key) for key in (
            'success', 'recording_complete', 'recording_end', 'source_complete',
        ))
    )


def _aborted(result: dict[str, Any]) -> bool:
    return any(result.get(key) for key in (
        'restart_error', 'input_search_incomplete', 'input_search_budget_exhausted',
    ))


def bind_recording_completion(execution: Execution, logs: list[dict[str, Any]]) -> Execution:
    """Bind a checked exit to the whole admitted recording, separately from EOF."""
    previous, samples = execution
    result = dict(previous)
    proof = result.get('recording_end') or {}
    end = logs[-1] if logs else {}
    result['recording_complete'] = bool(
        execution_complete(result) and (
            result.get('success')
            or (
                samples and proof.get('origin') == 'checked_recording_exit_v1'
                and result.get('error') == 'not terminal'
                and proof.get('sequence') == result.get('last_sequence') == end.get('s')
                and end.get('t') == 'end' and end.get('terminal_reason') == 'left_run'
                and end.get('capture_status') == 'complete' and end.get('is_game_over') is False
            )
        )
    )
    return result, samples


@dataclass(frozen=True)
class CandidateAssessment:
    preservation_error: str | None
    complete: bool
    improves: bool
    prefix_difference: dict[str, Any] | None = None


def assess_candidate(previous: Execution, following: Execution, *, ascension: int
                     ) -> CandidateAssessment:
    """Protect committed labels even when a retry ends in a source contradiction.

    Search uses complete to count possible leaves. Strategy selection uses
    improves to prefer a longer validated prefix or stronger recording proof;
    merely reaching EOF does not replace an existing recording completion.
    """
    old, old_samples = previous
    new, new_samples = following
    complete = execution_complete(new)
    unproved_completion = not complete and (new.get('success') or new.get('recording_complete'))
    improves = not unproved_completion and bool(
        len(new_samples) > len(old_samples)
        or new.get('completed_combats', 0) > old.get('completed_combats', 0)
        or complete and new.get('success') and not old.get('success')
        or complete and new.get('recording_complete') and not old.get('recording_complete')
    )
    regressed = (
        len(new_samples) < len(old_samples)
        or new.get('completed_combats', 0) < old.get('completed_combats', 0)
        or old.get('recording_complete')
        and not (complete and (new.get('recording_complete') or new.get('success')))
        or old.get('success')
        and not (complete and new.get('success') and new.get('victory') == old.get('victory'))
    )
    if regressed:
        return CandidateAssessment('validated result regressed', complete, improves)
    try:
        difference = sample_prefix_difference(old_samples, new_samples, ascension=ascension)
    except (ValueError, TypeError, KeyError, IndexError) as error:
        return CandidateAssessment('validated prefix not comparable: ' + str(error),
                                   complete, improves)
    return CandidateAssessment('validated prefix differs' if difference else None,
                               complete, improves, difference)

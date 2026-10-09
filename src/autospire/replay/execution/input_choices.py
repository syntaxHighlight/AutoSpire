"""Bind a source-constrained choice to fresh native candidates in this replay."""

import hashlib
import json
from itertools import islice

from autospire.replay.recovery.input_search import (
    SearchBudgetExceeded,
    input_replay_mismatch,
    resolve_input,
)

MAX_INPUT_CANDIDATES = 256
MAX_INPUT_SEARCH_NODES = 4096


class CandidateEnumerationBudget:
    """Bound partial enumeration too, including branches with no complete action."""

    def __init__(self):
        self.visited = 0

    def visit(self):
        self.visited += 1
        if self.visited > MAX_INPUT_SEARCH_NODES:
            raise SearchBudgetExceeded("input search: candidate enumeration node budget exhausted")


def choose_input(run, operation, candidates, *, key, message, slot=None):
    # Bound memory even for combinatorial selections. Report enumeration
    # exhaustion explicitly rather than silently dropping legal instances.
    candidates = tuple(islice(iter(candidates), MAX_INPUT_CANDIDATES + 1))
    if len(candidates) > MAX_INPUT_CANDIDATES:
        raise SearchBudgetExceeded("input search: candidate enumeration budget exhausted")
    if not hasattr(run, "choice_prefixes"):
        run.choice_prefixes = []
        run.choice_prefix_hasher = hashlib.sha256()
        run.resolved_choice_sites = set()
    # Incremental hashes also support a return to an earlier source index.
    # Only the common source prefix identifies an input: a later discarded or
    # canonical suffix must not give that same input another search choice.
    while len(run.choice_prefixes) <= run.index:
        encoded = json.dumps(
            run.logs[len(run.choice_prefixes)],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        run.choice_prefix_hasher.update(encoded + b"\n")
        run.choice_prefixes.append(run.choice_prefix_hasher.hexdigest())
    site = (run.choice_prefixes[run.index], operation, slot)
    if site in run.resolved_choice_sites:
        input_replay_mismatch("repeated site")
    selected = resolve_input(
        site,
        candidates,
        key=key,
        message=message,
    )
    run.resolved_choice_sites.add(site)
    return selected

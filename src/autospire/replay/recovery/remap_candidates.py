"""Bounded permanent-card bijections consistent with recorded metadata and pairs.

Enumeration proves only the size of the correspondence space. Candidate order
does not rank physical identity or replay validity; callers must validate any
candidate they use. This module neither applies state nor searches RNG.
"""

import json
import math
from dataclasses import dataclass
from itertools import permutations, product
from typing import Any, cast

MAX_REMAP_CANDIDATES = 64


class RemapCandidateBudgetExceeded(ValueError):
    """Enumeration was refused before materializing any candidate mappings."""

    def __init__(self, candidate_count_lower_bound: int, max_candidates: int) -> None:
        self.candidate_count_lower_bound = candidate_count_lower_bound
        self.max_candidates = max_candidates
        super().__init__(
            "remap candidates: candidate_count >= "
            f"{candidate_count_lower_bound} exceeds budget {max_candidates}"
        )


@dataclass(frozen=True, slots=True)
class RemapAmbiguity:
    """One metadata group with multiple unbound correspondences."""

    signature_json: str
    old_cids: tuple[int, ...]
    saved_cids: tuple[int, ...]
    candidate_count: int


@dataclass(frozen=True, slots=True)
class RemapCandidates:
    candidate_count: int
    ambiguous_groups: tuple[RemapAmbiguity, ...]
    mappings: tuple[tuple[tuple[int, int], ...], ...]


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError("remap candidates: " + message)


def _positive_int(value: object, label: str) -> int:
    _require(type(value) is int and value > 0, label + " must be a positive integer")
    return cast(int, value)


def _signature(card: dict[str, Any]) -> str:
    def valid(value: object) -> bool:
        if value is None or type(value) in (str, bool, int):
            return True
        if type(value) is float:
            return math.isfinite(value)
        if type(value) is list:
            return all(valid(item) for item in value)
        if type(value) is dict:
            return all(type(key) is str and valid(item) for key, item in value.items())
        return False

    metadata = {key: value for key, value in card.items() if key != "c"}
    try:
        _require(valid(metadata), "metadata must contain only finite JSON values")
        return json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except RecursionError as exc:
        raise ValueError("remap candidates: cyclic or excessively nested metadata") from exc


def _deck(value: object, label: str) -> dict[int, str]:
    _require(type(value) is list, label + " must be a list")
    result: dict[int, str] = {}
    for item in cast(list[Any], value):
        _require(
            type(item) is dict and all(type(key) is str for key in item),
            label + " cards must be JSON objects with string keys",
        )
        card = cast(dict[str, Any], item)
        cid = _positive_int(card.get("c"), label + " CID")
        _require(cid not in result, label + " contains duplicate CID")
        result[cid] = _signature(card)
    return result


def enumerate_remap_candidates(
    old_deck: object,
    saved_deck: object,
    explicit_pairs: object,
    *,
    max_candidates: int = MAX_REMAP_CANDIDATES,
) -> RemapCandidates:
    """Enumerate complete mappings without privileging source deck positions.

    Decks are JSON lists of cards; pairs are JSON objects with exactly ``from``
    and ``to``. Every serialized card field except ``c`` contributes to its
    signature, including unknown fields and distinctions such as bool/int.
    The hard budget is 64. Invalid input or a larger space raises ValueError;
    a budget error reports a lower bound, avoiding huge factorial integers.
    Output order is deterministic by signatures and CIDs, not an identity claim.
    """
    budget = _positive_int(max_candidates, "max_candidates")
    _require(budget <= MAX_REMAP_CANDIDATES, "max_candidates exceeds hard limit 64")
    old, saved = _deck(old_deck, "old deck"), _deck(saved_deck, "saved deck")
    _require(len(old) == len(saved), "deck length mismatch")

    groups_old: dict[str, list[int]] = {}
    groups_saved: dict[str, list[int]] = {}
    for cid, signature in old.items():
        groups_old.setdefault(signature, []).append(cid)
    for cid, signature in saved.items():
        groups_saved.setdefault(signature, []).append(cid)
    _require(
        {key: len(cids) for key, cids in groups_old.items()}
        == {key: len(cids) for key, cids in groups_saved.items()},
        "metadata signature counts differ",
    )

    _require(type(explicit_pairs) is list, "explicit pairs must be a list")
    fixed: dict[int, int] = {}
    fixed_targets: set[int] = set()
    for item in cast(list[Any], explicit_pairs):
        _require(type(item) is dict and set(item) == {"from", "to"}, "invalid explicit pair")
        origin = _positive_int(item["from"], "pair from CID")
        target = _positive_int(item["to"], "pair to CID")
        _require(origin in old and target in saved, "explicit pair outside decks")
        _require(origin not in fixed and target not in fixed_targets, "explicit pairs not bijective")
        _require(old[origin] == saved[target], "explicit pair metadata signature mismatch")
        fixed[origin] = target
        fixed_targets.add(target)

    # Finish validation before counting. Refuse before calling permutations or
    # product, and stop counting as the known lower bound exceeds budget.
    groups: list[tuple[str, tuple[int, ...], tuple[int, ...], int]] = []
    count = 1
    for signature in sorted(groups_old):
        origins = tuple(sorted(cid for cid in groups_old[signature] if cid not in fixed))
        targets = tuple(sorted(cid for cid in groups_saved[signature] if cid not in fixed_targets))
        factor = 1
        for multiplier in range(2, len(origins) + 1):
            factor *= multiplier
            if count * factor > budget:
                raise RemapCandidateBudgetExceeded(count * factor, budget)
        count *= factor
        groups.append((signature, origins, targets, factor))

    ambiguities = tuple(
        RemapAmbiguity(signature, origins, targets, factor)
        for signature, origins, targets, factor in groups
        if len(origins) > 1
    )
    choices = [tuple(permutations(targets)) for _, _, targets, _ in groups]
    mappings = []
    for assignment in product(*choices):
        mapping = dict(fixed)
        for (_, origins, _, _), targets in zip(groups, assignment):
            mapping.update(zip(origins, targets))
        mappings.append(tuple(sorted(mapping.items())))
    return RemapCandidates(count, ambiguities, tuple(mappings))

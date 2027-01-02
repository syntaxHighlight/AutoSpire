"""Failure-Driven Restarts (FDR) consume-once Act-3 bookmark buffer."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from random import Random
from typing import Literal

import numpy as np

from autospire.config import normalize_character_name
from autospire.engine import RunTarget
from autospire.representation.recipe_steps import RecipeStep
from autospire.rollouts.qualification import GroupPlan
from autospire.rollouts.recipe_collection import RecipeGroupResult
from autospire.training.critic_credit import CreditStepInput, ensure_credit_step_arrays

type BookmarkKind = Literal["combat", "act"]

_KIND_WEIGHTS: dict[BookmarkKind, float] = {
    "combat": 5.0,
    "act": 4.0,
}


@dataclass(frozen=True, slots=True)
class FailureBookmark:
    """Compact deterministic prefix bookmark pointing to a losing Act-3 battle or Act-3 entry."""

    character: str
    seed: str
    ascension: int
    prefix: tuple[int, ...]
    act: int
    kind: BookmarkKind

    @property
    def weight(self) -> float:
        return _KIND_WEIGHTS[self.kind]


def _step_act(step: RecipeStep) -> int:
    frame = getattr(step.decision, "native_frame", None)
    act = getattr(frame, "act", None)
    return int(act) if isinstance(act, int) and act >= 1 else 1


def extract_failure_bookmarks(
    character: str,
    seed: str,
    ascension: int,
    steps: Sequence[RecipeStep],
    critic_credit: CreditStepInput,
) -> tuple[FailureBookmark, ...]:
    """Extract up to two Act-3 restart bookmarks (losing Act-3 combat start + Act-3 entry) from a losing run."""
    n = len(steps)
    if n < 2 or len(critic_credit) != n:
        return ()

    last = n - 1
    final_act = _step_act(steps[last])
    if final_act < 3:
        return ()

    arrays = ensure_credit_step_arrays(critic_credit)
    in_combat = arrays.in_combat
    battle = arrays.battle

    bookmarks: list[FailureBookmark] = []
    k_combat: int | None = None

    # 1. Start of the losing Act-3 combat (first decision of the final battle).
    losing_battle = int(battle[last])
    if losing_battle > 0 and bool(in_combat[last]):
        matches = np.flatnonzero((battle == losing_battle) & in_combat)
        if matches.size:
            idx = int(matches[0])
            if idx > 0 and _step_act(steps[idx]) >= 3:
                k_combat = idx
        if k_combat is not None:
            bookmarks.append(FailureBookmark(
                character=character,
                seed=seed,
                ascension=ascension,
                prefix=tuple(int(steps[i].command_ordinal) for i in range(k_combat)),
                act=_step_act(steps[k_combat]),
                kind="combat",
            ))

    # 2. Entry to Act 3 so Act-3 routing/deck-building can also be replayed once.
    k_act: int | None = None
    for idx in range(n):
        if _step_act(steps[idx]) >= final_act:
            if idx > 0:
                k_act = idx
            break
    if k_act is not None and k_act != k_combat:
        bookmarks.append(FailureBookmark(
            character=character,
            seed=seed,
            ascension=ascension,
            prefix=tuple(int(steps[i].command_ordinal) for i in range(k_act)),
            act=final_act,
            kind="act",
        ))

    return tuple(bookmarks)


class FailureBank:
    """Per-(character, ascension) consume-once Act-3 failure bookmark bank for FDR."""

    def __init__(self, *, max_per_bucket: int = 96, seed: int = 0) -> None:
        if type(max_per_bucket) is not int or max_per_bucket < 1:
            raise ValueError("max_per_bucket must be a positive integer")
        self._max_per_bucket = max_per_bucket
        self._buckets: dict[tuple[str, int], deque[FailureBookmark]] = {}
        self._rng = Random(seed)

    @staticmethod
    def _key(character: str, ascension: int) -> tuple[str, int]:
        return (normalize_character_name(character), int(ascension))

    def bucket_size(self, character: str, ascension: int) -> int:
        bucket = self._buckets.get(self._key(character, ascension))
        return 0 if bucket is None else len(bucket)

    def total_bookmarks(self) -> int:
        return sum(len(bucket) for bucket in self._buckets.values())

    def add(self, bookmark: FailureBookmark) -> None:
        key = self._key(bookmark.character, bookmark.ascension)
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = deque(maxlen=self._max_per_bucket)
            self._buckets[key] = bucket
        bucket.append(bookmark)

    def record_round(
        self,
        plans: Sequence[GroupPlan],
        groups: Sequence[RecipeGroupResult],
    ) -> int:
        """Ingest Act-3 losing full runs into the consume-once bookmark bank."""
        added = 0
        for plan, result in zip(plans, groups, strict=True):
            if plan.is_restart:
                continue
            for report, episode in zip(result.reports, result.episodes, strict=True):
                if not report.qualified or episode is None:
                    continue
                if episode.outcome.victory_score > 0 or episode.critic_credit is None:
                    continue
                for bm in extract_failure_bookmarks(
                    plan.start.character,
                    plan.start.seed,
                    plan.start.ascension,
                    episode.steps,
                    episode.critic_credit,
                ):
                    self.add(bm)
                    added += 1
        return added

    def sample_bucket(self, character: str, ascension: int, count: int) -> list[FailureBookmark]:
        """Consume up to `count` bookmarks without replacement (each bookmark is replayed at most once)."""
        if count <= 0:
            return []
        bucket = self._buckets.get(self._key(character, ascension))
        if not bucket:
            return []
        k = min(count, len(bucket))
        if k == len(bucket):
            picked = list(bucket)
            bucket.clear()
            return picked
        pool = list(bucket)
        total = len(pool)
        available = list(range(total))
        chosen: list[int] = []
        for _ in range(k):
            weights = [pool[i].weight * (1.0 + i / total) for i in available]
            pick = self._rng.choices(available, weights=weights, k=1)[0]
            chosen.append(pick)
            available.remove(pick)
        chosen_set = set(chosen)
        picked = [pool[i] for i in chosen]
        bucket.clear()
        bucket.extend(pool[i] for i in range(total) if i not in chosen_set)
        return picked

    def maybe_sample_restart(
        self, character: str, ascension: int, *, restart_fraction: float,
    ) -> FailureBookmark | None:
        """Probabilistically consume one Act-3 bookmark for an individual streaming refill slot."""
        if restart_fraction <= 0.0 or self._rng.random() >= restart_fraction:
            return None
        picked = self.sample_bucket(character, ascension, 1)
        return picked[0] if picked else None

    def apply_to_openings(
        self,
        openings: Sequence[tuple[str, RunTarget | None]],
        *,
        restart_fraction: float,
    ) -> tuple[list[tuple[str, RunTarget | None]], dict[int, FailureBookmark]]:
        """Replace up to `restart_fraction` of each `(character, ascension)` bucket with consume-once Act-3 bookmarks."""
        if restart_fraction <= 0.0 or not openings:
            return list(openings), {}
        by_bucket: dict[tuple[str, int], list[int]] = {}
        for idx, (_, target) in enumerate(openings):
            if target is None or target.character is None or target.ascension is None:
                continue
            key = self._key(target.character, target.ascension)
            by_bucket.setdefault(key, []).append(idx)

        updated = list(openings)
        assigned: dict[int, FailureBookmark] = {}
        for (norm_char, asc), indices in by_bucket.items():
            want = int(round(len(indices) * restart_fraction))
            if want <= 0:
                continue
            # Always keep at least 1 full run in every bucket so curriculum & new seeds stay live.
            want = min(want, max(0, len(indices) - 1))
            if want <= 0:
                continue
            sampled = self.sample_bucket(norm_char, asc, want)
            if not sampled:
                continue
            chosen_slots = self._rng.sample(indices, k=len(sampled)) if len(sampled) < len(indices) else indices[:len(sampled)]
            for slot_idx, bm in zip(chosen_slots, sampled, strict=True):
                orig_target = openings[slot_idx][1]
                assert orig_target is not None
                updated[slot_idx] = (bm.seed, RunTarget(orig_target.character, bm.ascension))
                assigned[slot_idx] = bm
        return updated, assigned

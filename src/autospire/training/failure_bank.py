"""Failure-Driven Restarts (FDR) bookmark ring buffer for late-game & Boss failure recovery."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from random import Random
from typing import Literal

from autospire.config import normalize_character_name
from autospire.engine import RunTarget
from autospire.representation.recipe_steps import RecipeStep
from autospire.rollouts.qualification import GroupPlan
from autospire.rollouts.recipe_collection import RecipeGroupResult
from autospire.training.critic_credit import CriticCreditStep

type BookmarkKind = Literal["combat", "act"]

# Priority weights heavily favor Act 2 / Act 3 combat & act-entry restarts where sparse data causes plateaus.
_PRIORITY_WEIGHTS: dict[tuple[int, BookmarkKind], float] = {
    (3, "combat"): 5.0,
    (3, "act"): 4.0,
    (2, "combat"): 2.5,
    (2, "act"): 2.0,
    (1, "combat"): 1.0,
}


@dataclass(frozen=True, slots=True)
class FailureBookmark:
    """Compact deterministic prefix bookmark pointing to a losing battle or Act 2/3 entry."""

    bookmark_id: int
    character: str
    seed: str
    ascension: int
    prefix: tuple[int, ...]
    act: int
    kind: BookmarkKind

    @property
    def weight(self) -> float:
        return _PRIORITY_WEIGHTS.get((self.act, self.kind), 1.0)


def _step_act(step: RecipeStep) -> int:
    frame = getattr(step.decision, "native_frame", None)
    act = getattr(frame, "act", None)
    return int(act) if isinstance(act, int) and act >= 1 else 1


def extract_failure_bookmarks(
    character: str,
    seed: str,
    ascension: int,
    steps: Sequence[RecipeStep],
    critic_credit: Sequence[CriticCreditStep],
    *,
    next_id: list[int],
) -> tuple[FailureBookmark, ...]:
    """Extract up to two restart bookmarks (losing combat start + Act 2/3 entry) from a full losing run."""
    n = len(steps)
    if n < 2 or len(critic_credit) != n:
        return ()

    bookmarks: list[FailureBookmark] = []
    last = n - 1
    k_combat: int | None = None

    # 1. Start of the losing combat (first decision of the final battle).
    losing_battle = critic_credit[last].battle
    if losing_battle > 0 and critic_credit[last].in_combat:
        for idx in range(n):
            if critic_credit[idx].battle == losing_battle and critic_credit[idx].in_combat:
                if idx > 0:
                    k_combat = idx
                break
        if k_combat is not None:
            bid = next_id[0]
            next_id[0] += 1
            bookmarks.append(FailureBookmark(
                bookmark_id=bid,
                character=character,
                seed=seed,
                ascension=ascension,
                prefix=tuple(int(steps[i].command_ordinal) for i in range(k_combat)),
                act=_step_act(steps[k_combat]),
                kind="combat",
            ))

    # 2. Entry to the losing Act (Act 2 or Act 3) so deck-building/routing in that act can also be replayed.
    final_act = _step_act(steps[last])
    if final_act >= 2:
        k_act: int | None = None
        for idx in range(n):
            if _step_act(steps[idx]) >= final_act:
                if idx > 0:
                    k_act = idx
                break
        if k_act is not None and k_act != k_combat:
            bid = next_id[0]
            next_id[0] += 1
            bookmarks.append(FailureBookmark(
                bookmark_id=bid,
                character=character,
                seed=seed,
                ascension=ascension,
                prefix=tuple(int(steps[i].command_ordinal) for i in range(k_act)),
                act=final_act,
                kind="act",
            ))

    return tuple(bookmarks)


class FailureBank:
    """Per-(character, ascension) rolling failure bookmark bank for Failure-Driven Restarts."""

    def __init__(self, *, max_per_bucket: int = 96, seed: int = 0) -> None:
        if type(max_per_bucket) is not int or max_per_bucket < 1:
            raise ValueError("max_per_bucket must be a positive integer")
        self._max_per_bucket = max_per_bucket
        self._buckets: dict[tuple[str, int], deque[FailureBookmark]] = {}
        self._next_id = [1]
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

    def mark_resolved(self, character: str, ascension: int, bookmark_id: int) -> bool:
        """Remove a bookmark once the policy beats it on a restart."""
        bucket = self._buckets.get(self._key(character, ascension))
        if not bucket:
            return False
        kept = [item for item in bucket if item.bookmark_id != bookmark_id]
        if len(kept) == len(bucket):
            return False
        bucket.clear()
        bucket.extend(kept)
        return True

    def record_round(
        self,
        plans: Sequence[GroupPlan],
        groups: Sequence[RecipeGroupResult],
        *,
        min_ascension: int = 0,
    ) -> tuple[int, int]:
        """Ingest losing full runs (at ascension >= min_ascension) and resolve beaten restart bookmarks."""
        added = 0
        resolved = 0
        for plan, result in zip(plans, groups, strict=True):
            if plan.is_restart:
                if (
                    plan.restart_bookmark_id is not None
                    and any(ep is not None and ep.outcome.victory_score > 0 for ep in result.episodes)
                    and self.mark_resolved(plan.start.character, plan.start.ascension, plan.restart_bookmark_id)
                ):
                    resolved += 1
                continue
            if plan.start.ascension < min_ascension:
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
                    next_id=self._next_id,
                ):
                    self.add(bm)
                    added += 1
        return added, resolved

    def sample_bucket(self, character: str, ascension: int, count: int) -> list[FailureBookmark]:
        """Sample up to `count` bookmarks for `(character, ascension)` weighted by late-act priority."""
        if count <= 0:
            return []
        bucket = self._buckets.get(self._key(character, ascension))
        if not bucket:
            return []
        pool = list(bucket)
        weights = [item.weight for item in pool]
        return self._rng.choices(pool, weights=weights, k=count)

    def apply_to_openings(
        self,
        openings: Sequence[tuple[str, RunTarget | None]],
        *,
        restart_fraction: float,
        min_ascension: int = 0,
    ) -> tuple[list[tuple[str, RunTarget | None]], dict[int, FailureBookmark]]:
        """Replace up to `restart_fraction` of each eligible `(character, ascension)` bucket with FDR bookmarks."""
        if restart_fraction <= 0.0 or not openings:
            return list(openings), {}
        by_bucket: dict[tuple[str, int], list[int]] = {}
        for idx, (_, target) in enumerate(openings):
            if target is None or target.character is None or target.ascension is None:
                continue
            if target.ascension < min_ascension:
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

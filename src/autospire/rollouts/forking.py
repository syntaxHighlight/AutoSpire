"""Ex-ante (F_{t*}-measurable) shared-prefix counterfactual fork controller."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from autospire.config import ForkingConfig
from autospire.rollouts.qualification import GroupPlan, online_policy_seed

_SCENE_KIND_TO_KEY: tuple[str, ...] = ("combat_entry", "card_select", "map", "meta")
_MIN_WIN_RATE_OBSERVATIONS = 8


def _fork_uniform(training_seed: int, policy_seed: int, position: int) -> float:
    """Deterministic uniform in [0, 1) keyed by training seed, deterministic slot policy_seed, and step."""
    digest = hashlib.sha256(f"fork:{training_seed}:{policy_seed}:{position}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


@dataclass(frozen=True, slots=True)
class ForkMetadata:
    """Linkage metadata carried by a forked suffix trajectory."""

    parent_run_id: str
    fork_step: int
    fork_p0: float


@dataclass(frozen=True, slots=True)
class ForkRequest:
    """Typed fork launch specification passed from controller to native engine."""

    batch_index: int
    child_run_id: str
    child_group_slot: int
    child_policy_seed: int
    alt_ordinal: int
    alt_logp: float
    parent_probability: float


class ExAnteForkController:
    """Select at most one F_{t*}-measurable fork point per eligible trunk slot."""

    def __init__(
        self,
        config: ForkingConfig,
        plans: Sequence[GroupPlan],
        *,
        training_seed: int,
        round_index: int | None = None,
        win_rate_lookup: Callable[[str, int], tuple[float, int] | None] | None = None,
    ) -> None:
        self.config = config
        self._training_seed = training_seed
        self._eligible: dict[str, tuple[GroupPlan, int, int]] = {}
        self._forked: set[str] = set()
        self._child_policy_id: dict[str, str] = {}
        self._child_to_parent: dict[str, str] = {}
        if not config.enabled:
            return
        if round_index is not None and round_index < config.min_round:
            return
        needs_wr = config.min_win_rate is not None or config.max_win_rate is not None
        if needs_wr and win_rate_lookup is None:
            return
        for group_idx, plan in enumerate(plans):
            if plan.start.ascension < config.min_ascension:
                continue
            if needs_wr:
                assert win_rate_lookup is not None
                obs = win_rate_lookup(plan.start.character, plan.start.ascension)
                if obs is None:
                    continue
                rate, verified = obs
                if verified < _MIN_WIN_RATE_OBSERVATIONS:
                    continue
                if config.min_win_rate is not None and rate < config.min_win_rate:
                    continue
                if config.max_win_rate is not None and rate > config.max_win_rate:
                    continue
            trunk = plan.slots[0]
            if config.group_rate < 1.0:
                u = _fork_uniform(training_seed, trunk.policy_seed, -1)
                if u >= config.group_rate:
                    continue
            self._eligible[trunk.run_id] = (plan, group_idx, trunk.policy_seed)

    @property
    def eligible_count(self) -> int:
        return len(self._eligible)

    @property
    def forked_count(self) -> int:
        return len(self._forked)

    def has_eligible_in_batch(self, run_ids: Sequence[str]) -> bool:
        """True iff at least one leased slot in the batch is an unforked eligible trunk."""
        if len(self._forked) >= len(self._eligible):
            return False
        eligible = self._eligible
        forked = self._forked
        return any(rid in eligible and rid not in forked for rid in run_ids)

    def policy_id_for_child(self, child_run_id: str) -> str | None:
        return self._child_policy_id.get(child_run_id)

    def parent_for_child(self, child_run_id: str) -> str | None:
        return self._child_to_parent.get(child_run_id)

    def select_forks(
        self,
        batch: Any,
        *,
        ordinals: Sequence[int],
        logps: Sequence[float],
        alt_ordinals: Sequence[int],
        alt_logps: Sequence[float],
        entropies: Sequence[float],
    ) -> list[ForkRequest]:
        """Evaluate strictly F_{t*}-measurable triggers for leased batch items before submit_batch."""
        if len(self._forked) >= len(self._eligible):
            return []
        run_ids: Sequence[str] = batch.run_ids
        scene_kinds: Sequence[int] = batch.scene_kinds
        floors: Sequence[int] = batch.floors
        positions: Sequence[int] = batch.positions
        combat_entries: Sequence[bool] = batch.is_combat_entries
        action_counts: Sequence[int] = batch.action_counts

        cfg = self.config
        weights = cfg.scene_weights
        h_ref = max(cfg.min_entropy, 0.5)
        requests: list[ForkRequest] = []

        for idx, run_id in enumerate(run_ids):
            entry = self._eligible.get(run_id)
            if entry is None or run_id in self._forked:
                continue
            if action_counts[idx] < 2:
                continue
            # State-level forkability (max_prob <= 1 - 1e-4) is encoded by alt_ord >= 0.
            alt_ord = int(alt_ordinals[idx])
            if alt_ord < 0 or alt_ord == int(ordinals[idx]):
                continue
            if int(floors[idx]) < cfg.min_floor:
                continue
            ent = float(entropies[idx])
            if not math.isfinite(ent) or ent < cfg.min_entropy:
                continue
            sk = int(scene_kinds[idx])
            if sk == 0:
                base_w = float(weights.get("combat_entry", 0.0)) if combat_entries[idx] else 0.0
            elif 0 < sk < len(_SCENE_KIND_TO_KEY):
                base_w = float(weights.get(_SCENE_KIND_TO_KEY[sk], 0.0))
            else:
                base_w = 0.0
            if base_w <= 0.0:
                continue
            p0 = math.exp(float(logps[idx]))
            alt_lp = float(alt_logps[idx])
            if not math.isfinite(p0) or not (0.0 < p0 < 1.0) or not math.isfinite(alt_lp) or alt_lp > 0.0:
                continue

            # Ex-ante trigger probability depends strictly on state-time metadata (scene, floor, H_t).
            plan, _, trunk_seed = entry
            q = min(1.0, base_w * min(2.0, ent / h_ref))
            pos = int(positions[idx])
            if _fork_uniform(self._training_seed, trunk_seed, pos) >= q:
                continue

            child_group_slot = len(plan.slots)
            child_run_id = f"{run_id}-FORK-{pos}"
            child_seed = online_policy_seed(
                self._training_seed, child_group_slot + 1, pos + 1, plan.start.seed, 0,
            )
            self._forked.add(run_id)
            self._child_policy_id[child_run_id] = plan.policy_id
            self._child_to_parent[child_run_id] = run_id
            requests.append(ForkRequest(
                batch_index=idx,
                child_run_id=child_run_id,
                child_group_slot=child_group_slot,
                child_policy_seed=child_seed,
                alt_ordinal=alt_ord,
                alt_logp=alt_lp,
                parent_probability=p0,
            ))
        return requests

"""Streaming Y-Tree K-way fork capacity ledger, FamilyBuffer, conservative degradation, and diagnostics."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from autospire.config import ForkingConfig, RewardConfig
from autospire.json_types import JSONObject
from autospire.rollouts.native_steps import EpisodeKind, RecipeEpisode, _Attempt
from autospire.rollouts.qualification import GroupPlan
from autospire.training.critic_credit import ensure_credit_step_arrays
from autospire.training.ytree_rloo import (
    ForkStepSpec,
    _scene_name,
    compute_kway_rb_rloo_advantages,
    compute_suffix_macro_return,
    prefix_macro_credit_summary,
    select_fork_branch_count,
)

__all__ = [
    "FamilyBuffer",
    "FamilyId",
    "ForkRequest",
    "compute_fork_critic_diagnostics",
    "compute_fork_reserve",
    "compute_child_suffix_return",
    "fork_child_policy_seed",
    "fork_gate_draw",
]

type FamilyId = tuple[str, int, int]
type ReleasedEpisode = tuple[GroupPlan, _Attempt, str | None]


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def fork_gate_draw(training_seed: int, policy_seed: int, visible_key: int) -> float:
    """Deterministic F_{t*}-measurable uniform draw in [0, 1) independent of sampled actions."""
    mixed = _splitmix64(
        (training_seed & 0xFFFFFFFFFFFFFFFF)
        ^ _splitmix64((policy_seed & 0xFFFFFFFFFFFFFFFF) ^ _splitmix64((visible_key & 0xFFFFFFFFFFFFFFFF) ^ 0x517CC1B727220A95))
    )
    return (mixed >> 11) * (1.0 / (1 << 53))


def fork_child_policy_seed(parent_policy_seed: int, visible_key: int, branch_idx: int) -> int:
    """Derive an independent deterministic uint64 policy seed for counterfactual branch `branch_idx`."""
    return _splitmix64(
        (parent_policy_seed & 0xFFFFFFFFFFFFFFFF)
        ^ _splitmix64((visible_key & 0xFFFFFFFFFFFFFFFF) ^ ((branch_idx * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF))
    )


def compute_fork_reserve(root_capacity: int, config: ForkingConfig) -> int:
    """Compute reserved native fork child slots ensuring at least one max-K fork fits."""
    if root_capacity <= 0:
        raise ValueError("root_capacity must be positive")
    return max(
        config.max_branches - 1,
        int(math.ceil(root_capacity * config.max_fork_budget_fraction)),
    )


@dataclass(frozen=True, slots=True)
class ForkRequest:
    """Duck-typed request object accepted by `NativeRollout.fork_batch`."""

    batch_index: int
    child_run_id: str
    child_group_slot: int
    child_policy_seed: int
    alt_ordinal: int
    alt_logp: float
    parent_probability: float
    record_steps: bool = False
    main_ordinal: int | None = None


@dataclass(slots=True)
class _ActiveForkChild:
    run_id: str
    slot_id: int
    family_id: FamilyId
    branch_idx: int
    dispatched_at: float
    replay_recorded: bool = False


@dataclass(slots=True)
class _PlannedFamily:
    family_id: FamilyId
    parent_run_id: str
    parent_attempt: int
    fork_visible_key: int
    step_index: int
    ordinals: tuple[int, ...]
    base_logps: tuple[float, ...]
    character: str
    act: int
    requests: tuple[ForkRequest, ...]


@dataclass(slots=True)
class _PendingParent:
    plan: GroupPlan
    attempt: _Attempt
    retry_reason: str | None
    parent_epoch: int
    paired_specs: list[ForkStepSpec] = field(default_factory=list)


@dataclass(slots=True)
class _PendingFamily:
    family_id: FamilyId
    parent_run_id: str
    parent_attempt: int
    fork_visible_key: int
    step_index: int
    ordinals: tuple[int, ...]
    base_logps: tuple[float, ...]
    created_epoch: int
    created_round: int
    character: str
    act: int
    expected_children: int
    child_returns: dict[int, float] = field(default_factory=dict)
    child_suffix_meta: dict[int, tuple[bool, int]] = field(default_factory=dict)
    max_observed_epoch: int = 0
    failed_reason: str | None = None


def compute_child_suffix_return(
    completed: Any,
    *,
    reward_config: RewardConfig,
    gamma: float,
) -> tuple[float | None, str | None]:
    """Compute exact suffix macro return for a return-only fork child without `materialize_steps()`."""
    ret, failure, _victory, _suffix_len = compute_child_suffix_outcome(
        completed, reward_config=reward_config, gamma=gamma,
    )
    return ret, failure


def compute_child_suffix_outcome(
    completed: Any,
    *,
    reward_config: RewardConfig,
    gamma: float,
) -> tuple[float | None, str | None, bool, int]:
    """Compute suffix return plus `(victory, suffix_len)` for exact prefix-aligned reward adjustment."""
    failure = getattr(completed, "failure", None)
    if failure is not None:
        return None, ("child_budget" if str(failure) == "budget" else "child_failure"), False, 0
    victory = getattr(completed, "victory", None)
    if victory is None:
        return None, "child_incomplete", False, 0
    deltas = getattr(completed, "suffix_credit_deltas", None)
    if deltas is None:
        return None, "child_missing_deltas", False, 0
    fd, a1, a2, a3 = deltas
    ascension = int(getattr(completed, "ascension", 0))
    ret = compute_suffix_macro_return(
        fd,
        a1,
        a2,
        a3,
        victory=bool(victory),
        ascension=ascension,
        config=reward_config,
        gamma=gamma,
    )
    return float(ret), None, bool(victory), int(len(fd))


def compute_fork_critic_diagnostics(
    episodes: Sequence[RecipeEpisode | None],
    sampled_critic_values: Mapping[int, float | tuple[float, float]],
) -> tuple[float | None, float | None]:
    """Compute offline frozen-Critic pairwise ranking accuracy & MAE over paired fork states."""
    samples: list[tuple[float, float]] = []
    for episode in episodes:
        if episode is None or not episode.fork_steps:
            continue
        for spec in episode.fork_steps:
            if not (0 <= spec.step_index < len(episode.steps)):
                continue
            vkey = getattr(episode.steps[spec.step_index], "visible_key", None)
            if vkey is None:
                continue
            raw_val = sampled_critic_values.get(int(vkey))
            if raw_val is None:
                continue
            v_macro = float(raw_val[1]) if isinstance(raw_val, tuple) else float(raw_val)
            if not math.isfinite(v_macro):
                continue
            probs = np.exp(np.asarray(spec.base_logps, dtype=np.float64))
            p_sum = float(probs.sum())
            rets = np.asarray(spec.returns, dtype=np.float64)
            target = float(np.dot(probs, rets) / p_sum) if p_sum > 0.0 else float(rets.mean())
            if math.isfinite(target):
                samples.append((v_macro, target))

    if not samples:
        return None, None

    mae = sum(abs(v - t) for v, t in samples) / len(samples)
    total_pairs = 0
    correct_pairs = 0.0
    n = len(samples)
    for i in range(n):
        v_i, t_i = samples[i]
        for j in range(i + 1, n):
            v_j, t_j = samples[j]
            if abs(t_i - t_j) <= 1e-6:
                continue
            total_pairs += 1
            prod = (v_i - v_j) * (t_i - t_j)
            if prod > 0.0:
                correct_pairs += 1.0
            elif v_i == v_j:
                correct_pairs += 0.5
    pair_acc = (correct_pairs / total_pairs) if total_pairs > 0 else None
    return pair_acc, mae


class FamilyBuffer:
    """Explicit capacity ledger, identity tracker, family pairing buffer, and diagnostics for Y-Tree forking.

    All methods are designed to be invoked while holding `StreamingRolloutPool._lock`
    (except stateless return calculation helpers).
    """

    def __init__(
        self,
        *,
        root_capacity: int,
        config: ForkingConfig,
        reward_config: RewardConfig,
        gamma: float,
        training_seed: int,
        win_rate_provider: Callable[[str], float | None] | None = None,
    ) -> None:
        self.root_capacity = root_capacity
        self.config = config
        self.reward_config = reward_config
        self.gamma = gamma
        self.training_seed = training_seed
        self._win_rate_provider = win_rate_provider

        self.fork_reserve = compute_fork_reserve(root_capacity, config)
        self.native_capacity = root_capacity + self.fork_reserve
        # Decouple per-round child budget from concurrent fork slots so short suffixes (e.g. Act 2/3)
        # can reuse freed slots cleanly without an artificial mid-round budget cliff.
        self._round_fork_budget_limit = self.fork_reserve * 4
        self.remaining_round_fork_budget = self._round_fork_budget_limit

        # Capacity ledger
        self.in_flight_roots = 0
        self.in_flight_children = 0
        self.reserved_fork_slots = 0
        self.peak_total_in_flight = 0
        self.peak_children_in_flight = 0

        # Tri-state episode identity & slot tracking
        self._episode_kinds: dict[str, EpisodeKind] = {}
        self._seen_roots: set[str] = set()
        self._root_attempts: dict[str, int] = {}
        self._forked_roots: Counter[tuple[str, int]] = Counter()
        self._fork_child_slots: set[int] = set()
        self._fork_child_slots_cache: frozenset[int] | None = frozenset()
        self._unrecorded_child_slots: set[int] = set()
        self._active_children_by_run_id: dict[str, _ActiveForkChild] = {}
        self._active_children_by_slot: dict[int, _ActiveForkChild] = {}
        self._active_scene_ids: frozenset[int] = frozenset(
            sid
            for sid in range(4)
            if (sname := _scene_name(sid)) is not None and config.scene_weights.get(sname, 0.0) > 0.0
        )

        # Active families awaiting pairing (supports multiple forks per root)
        self._families: dict[FamilyId, _PendingFamily] = {}
        self._families_by_parent: dict[str, list[FamilyId]] = {}
        self._pending_parents: dict[str, _PendingParent] = {}

        # Per-round diagnostic accumulators
        self._reset_round_diagnostics()

    def _reset_round_diagnostics(self) -> None:
        self._candidate_steps = 0
        self._root_steps_evaluated = 0
        self._triggered_families = 0
        self._triggered_branch_sum = 0
        self._paired_families = 0
        self._fallback_families = 0
        self._fallback_by_reason: Counter[str] = Counter()
        self._fallback_by_act: Counter[str] = Counter()
        self._fallback_by_character: Counter[str] = Counter()
        self._epoch_spans: list[int] = []
        self._prefix_replay_ms: list[float] = []
        self._capacity_skips = 0
        self._budget_skips = 0

    @property
    def free_fork_slots(self) -> int:
        return max(0, self.fork_reserve - self.in_flight_children - self.reserved_fork_slots)

    @property
    def total_in_flight(self) -> int:
        return self.in_flight_roots + self.in_flight_children + self.reserved_fork_slots

    @property
    def pending_family_count(self) -> int:
        return len(self._families)

    @property
    def fork_child_slots(self) -> frozenset[int]:
        cached = self._fork_child_slots_cache
        if cached is None:
            cached = frozenset(self._fork_child_slots)
            self._fork_child_slots_cache = cached
        return cached

    def _update_peaks(self) -> None:
        total = self.in_flight_roots + self.in_flight_children
        if total > self.peak_total_in_flight:
            self.peak_total_in_flight = total
        if self.in_flight_children > self.peak_children_in_flight:
            self.peak_children_in_flight = self.in_flight_children

    def register_roots(self, plans: Sequence[GroupPlan]) -> None:
        for plan in plans:
            run_id = plan.slots[0].run_id
            kind: EpisodeKind = "restart" if plan.is_restart else "root"
            self._episode_kinds[run_id] = kind
            self.in_flight_roots += 1
        if self.in_flight_roots > self.root_capacity:
            raise RuntimeError(
                f"Streaming root ledger overflow: in_flight_roots={self.in_flight_roots} > capacity={self.root_capacity}",
            )
        self._update_peaks()

    def on_root_ended(self, run_id: str) -> EpisodeKind:
        kind = self._episode_kinds.pop(run_id, "root")
        self.in_flight_roots = max(0, self.in_flight_roots - 1)
        self._seen_roots.discard(run_id)
        attempt = self._root_attempts.pop(run_id, 0)
        for att in range(attempt + 1):
            self._forked_roots.pop((run_id, att), None)
        return kind

    def is_fork_child_slot(self, slot_id: int) -> bool:
        return slot_id in self._fork_child_slots

    def is_fork_child_run_id(self, run_id: str) -> bool:
        return run_id in self._active_children_by_run_id

    def refresh_round_budget(self, target_groups: int | None = None) -> None:
        if target_groups is not None and target_groups > 0:
            self._round_fork_budget_limit = max(
                self.fork_reserve * 4,
                int(math.ceil(target_groups * self.config.max_fork_budget_fraction * 4)),
            )
        self.remaining_round_fork_budget = self._round_fork_budget_limit

    @property
    def active_scene_ids(self) -> frozenset[int]:
        return self._active_scene_ids

    @property
    def has_unrecorded_children(self) -> bool:
        return bool(self._unrecorded_child_slots)

    def note_sampled_child_slots(self, slots: Sequence[int], now: float) -> None:
        unrecorded = self._unrecorded_child_slots
        if not unrecorded:
            return
        for slot_id in slots:
            if slot_id in unrecorded:
                unrecorded.discard(slot_id)
                child = self._active_children_by_slot.get(int(slot_id))
                if child is not None and not child.replay_recorded:
                    child.replay_recorded = True
                    elapsed_ms = max(0.0, (now - child.dispatched_at) * 1000.0)
                    self._prefix_replay_ms.append(elapsed_ms)

    def record_skipped_root_steps(self, count: int) -> None:
        if count > 0:
            self._root_steps_evaluated += count

    def plan_batch_forks(
        self,
        *,
        slots: Sequence[int],
        run_ids: Sequence[str],
        characters: Sequence[str],
        scene_kinds: Sequence[int],
        acts: Sequence[int],
        floors: Sequence[int],
        positions: Sequence[int],
        policy_seeds: Sequence[int],
        visible_keys: Sequence[int],
        action_counts: Sequence[int],
        reset_flags: Sequence[bool],
        main_ordinals: Sequence[int],
        kway_ordinals: Sequence[Sequence[int]],
        kway_base_logps: Sequence[Sequence[float]],
        kway_top1_probs: Sequence[float],
        kway_entropies: Sequence[float],
        kway_eligible_counts: Sequence[int],
        indices: Sequence[int] | None = None,
        sparse_candidates: bool = False,
    ) -> list[_PlannedFamily]:
        """Run F_{t*}-measurable pre-sampling gating over one leased ActorBatch and reserve fork slots."""
        planned: list[_PlannedFamily] = []
        batch_reserved = 0
        cfg = self.config
        child_slots = self._fork_child_slots
        active_children = self._active_children_by_run_id
        active_scenes = self._active_scene_ids
        scene_weights = cfg.scene_weights
        max_forks = cfg.max_forks_per_root
        min_floor = cfg.min_floor
        max_act = cfg.max_act
        max_top1 = cfg.max_top1_prob
        min_ent = cfg.min_entropy

        iter_indices = range(len(slots)) if indices is None else indices
        for meta_pos, idx in enumerate(iter_indices):
            m_idx = meta_pos if sparse_candidates else idx
            slot_id = int(slots[idx])
            if slot_id in child_slots:
                continue
            run_id = str(run_ids[m_idx])
            if run_id in active_children:
                continue

            if bool(reset_flags[idx]) and int(positions[m_idx]) == 0:
                if run_id in self._seen_roots:
                    self._root_attempts[run_id] = self._root_attempts.get(run_id, 0) + 1
                else:
                    self._seen_roots.add(run_id)
                    self._root_attempts.setdefault(run_id, 0)
            else:
                self._seen_roots.add(run_id)

            kind = self._episode_kinds.get(run_id, "root")
            if kind != "root":
                continue

            parent_attempt = self._root_attempts.get(run_id, 0)
            if self._forked_roots.get((run_id, parent_attempt), 0) >= max_forks:
                continue

            self._root_steps_evaluated += 1
            scene_kind = int(scene_kinds[idx])
            if scene_kind not in active_scenes:
                continue
            act = int(acts[m_idx])
            floor = int(floors[m_idx])
            action_count = int(action_counts[m_idx])
            scene_name = _scene_name(scene_kind)
            weight = scene_weights.get(scene_name, 0.0) if scene_name is not None else 0.0
            is_candidate = (
                weight > 0.0
                and floor >= min_floor
                and 1 <= act <= max_act
                and action_count >= 2
            )
            if not is_candidate:
                continue
            self._candidate_steps += 1

            free_now = self.free_fork_slots - batch_reserved
            budget_now = self.remaining_round_fork_budget - batch_reserved
            if free_now < 1:
                self._capacity_skips += 1
                continue
            if budget_now < 1:
                self._budget_skips += 1
                continue

            top1 = float(kway_top1_probs[idx])
            ent = float(kway_entropies[idx])
            if not (math.isfinite(top1) and math.isfinite(ent) and top1 <= max_top1 and ent >= min_ent):
                continue

            vkey = int(visible_keys[m_idx])
            p_seed = int(policy_seeds[m_idx])
            rng_draw = fork_gate_draw(self.training_seed, p_seed, vkey)
            if rng_draw >= weight:
                continue

            char_name = str(characters[m_idx])
            recent_wr = (
                self._win_rate_provider(char_name)
                if self._win_rate_provider is not None
                else None
            )

            k = select_fork_branch_count(
                probs_or_logps=None,
                top1_prob=top1,
                entropy=ent,
                scene_kind=scene_kind,
                act=act,
                floor=floor,
                config=cfg,
                recent_win_rate=recent_wr,
                free_fork_slots=free_now,
                remaining_round_fork_budget=budget_now,
                rng_draw=rng_draw,
                legal_action_count=action_count,
                eligible_action_count=int(kway_eligible_counts[idx]),
            )
            if k < 2:
                if cfg.require_full_branches:
                    wr_ok = (
                        (cfg.min_win_rate == 0.0 and cfg.max_win_rate == 1.0)
                        if recent_wr is None
                        else (math.isfinite(recent_wr) and cfg.min_win_rate <= recent_wr <= cfg.max_win_rate)
                    )
                    if wr_ok:
                        desired_upper = min(cfg.max_branches, action_count)
                        desired_k = min(desired_upper, max(2, int(kway_eligible_counts[idx])))
                        if free_now < desired_k - 1:
                            self._capacity_skips += 1
                        elif budget_now < desired_k - 1:
                            self._budget_skips += 1
                continue

            pos = int(positions[m_idx])

            raw_ords = kway_ordinals[idx]
            raw_lps = kway_base_logps[idx]
            if len(raw_ords) < k or len(raw_lps) < k:
                continue
            branch_ords = tuple(int(raw_ords[m]) for m in range(k))
            branch_lps = tuple(min(0.0, float(raw_lps[m])) for m in range(k))
            if (
                branch_ords[0] != int(main_ordinals[idx])
                or any(o < 0 or o >= action_count for o in branch_ords)
                or len(set(branch_ords)) != k
                or any(not math.isfinite(lp) or lp > 0.0 for lp in branch_lps)
            ):
                continue
            p0 = math.exp(branch_lps[0])
            if not (0.0 < p0 < 1.0):
                continue

            reqs: list[ForkRequest] = []
            for branch_idx in range(1, k):
                child_run_id = f"{run_id}:fork:{vkey}:b{branch_idx}"
                reqs.append(ForkRequest(
                    batch_index=idx,
                    child_run_id=child_run_id,
                    child_group_slot=branch_idx,
                    child_policy_seed=fork_child_policy_seed(p_seed, vkey, branch_idx),
                    alt_ordinal=branch_ords[branch_idx],
                    alt_logp=branch_lps[branch_idx],
                    parent_probability=p0,
                    record_steps=False,
                    main_ordinal=branch_ords[0],
                ))

            batch_reserved += len(reqs)
            planned.append(_PlannedFamily(
                family_id=(run_id, parent_attempt, vkey),
                parent_run_id=run_id,
                parent_attempt=parent_attempt,
                fork_visible_key=vkey,
                step_index=pos,
                ordinals=branch_ords,
                base_logps=branch_lps,
                character=char_name,
                act=act,
                requests=tuple(reqs),
            ))

        if batch_reserved > 0:
            self.reserved_fork_slots += batch_reserved
            self.remaining_round_fork_budget -= batch_reserved
            if self.in_flight_children + self.reserved_fork_slots > self.fork_reserve:
                raise RuntimeError("Streaming fork reserve ledger overflow")
        return planned

    def commit_batch_forks(
        self,
        planned: Sequence[_PlannedFamily],
        child_slot_ids: Sequence[int],
        *,
        current_epoch: int,
        current_round: int,
        dispatched_at: float,
    ) -> None:
        total_children = sum(len(pf.requests) for pf in planned)
        if len(child_slot_ids) != total_children:
            raise RuntimeError(
                f"fork_batch returned {len(child_slot_ids)} child slots for {total_children} requests",
            )
        self.reserved_fork_slots = max(0, self.reserved_fork_slots - total_children)
        self.in_flight_children += total_children
        if self.in_flight_children > self.fork_reserve:
            raise RuntimeError(
                f"in_flight_children={self.in_flight_children} exceeds fork_reserve={self.fork_reserve}",
            )
        self._update_peaks()

        cursor = 0
        for pf in planned:
            fam = _PendingFamily(
                family_id=pf.family_id,
                parent_run_id=pf.parent_run_id,
                parent_attempt=pf.parent_attempt,
                fork_visible_key=pf.fork_visible_key,
                step_index=pf.step_index,
                ordinals=pf.ordinals,
                base_logps=pf.base_logps,
                created_epoch=current_epoch,
                created_round=current_round,
                character=pf.character,
                act=pf.act,
                expected_children=len(pf.requests),
                max_observed_epoch=current_epoch,
            )
            self._families[pf.family_id] = fam
            self._families_by_parent.setdefault(pf.parent_run_id, []).append(pf.family_id)
            self._forked_roots[(pf.parent_run_id, pf.parent_attempt)] += 1
            self._triggered_families += 1
            self._triggered_branch_sum += len(pf.ordinals)

            for branch_idx, req in enumerate(pf.requests, start=1):
                slot_id = int(child_slot_ids[cursor])
                cursor += 1
                child = _ActiveForkChild(
                    run_id=req.child_run_id,
                    slot_id=slot_id,
                    family_id=pf.family_id,
                    branch_idx=branch_idx,
                    dispatched_at=dispatched_at,
                )
                self._fork_child_slots.add(slot_id)
                self._fork_child_slots_cache = None
                self._unrecorded_child_slots.add(slot_id)
                self._active_children_by_run_id[req.child_run_id] = child
                self._active_children_by_slot[slot_id] = child

    def rollback_batch_forks(self, planned: Sequence[_PlannedFamily]) -> None:
        total_children = sum(len(pf.requests) for pf in planned)
        self.reserved_fork_slots = max(0, self.reserved_fork_slots - total_children)
        self.remaining_round_fork_budget = min(
            self._round_fork_budget_limit,
            self.remaining_round_fork_budget + total_children,
        )

    def pop_ended_child(self, run_id: str) -> _ActiveForkChild | None:
        child = self._active_children_by_run_id.pop(run_id, None)
        if child is None:
            return None
        self._active_children_by_slot.pop(child.slot_id, None)
        self._fork_child_slots.discard(child.slot_id)
        self._fork_child_slots_cache = None
        self._unrecorded_child_slots.discard(child.slot_id)
        self.in_flight_children = max(0, self.in_flight_children - 1)
        return child

    def _record_fallback(self, family: _PendingFamily, reason: str) -> None:
        self._fallback_families += 1
        self._fallback_by_reason[reason] += 1
        self._fallback_by_act[f"act{family.act}"] += 1
        self._fallback_by_character[family.character] += 1

    def _remove_family(self, family: _PendingFamily) -> None:
        self._families.pop(family.family_id, None)
        fam_list = self._families_by_parent.get(family.parent_run_id)
        if fam_list is not None:
            with suppress(ValueError):
                fam_list.remove(family.family_id)
            if not fam_list:
                self._families_by_parent.pop(family.parent_run_id, None)

    def _compute_parent_suffix_and_prefix(
        self, episode: RecipeEpisode, step_index: int,
    ) -> tuple[float, float, float]:
        if episode.critic_credit is None:
            return float(episode.victory) * self.reward_config.victory_reward, 0.0, 0.0
        arrays = ensure_credit_step_arrays(episode.critic_credit)
        floors_before, a1_before, a2_before, prefix_progress = prefix_macro_credit_summary(
            arrays, step_index, ascension=episode.ascension, config=self.reward_config,
        )
        parent_ret = compute_suffix_macro_return(
            arrays.floor_delta[step_index:],
            arrays.act1_boss_delta[step_index:],
            arrays.act2_boss_delta[step_index:],
            arrays.act3_first_boss_delta[step_index:],
            victory=episode.victory,
            ascension=episode.ascension,
            config=self.reward_config,
            gamma=self.gamma,
            floors_before=floors_before,
            act1_boss_before=a1_before,
            act2_boss_before=a2_before,
            prefix_progress=prefix_progress,
        )
        phi_start = 0.0
        if self.reward_config.pbrs_scale > 0.0:
            phi_start = self.reward_config.pbrs_scale * (
                min(1.0, max(0.0, float(floors_before) / 50.0))
                + 0.15 * min(1.0, float(max(0, a1_before)))
                + 0.35 * min(1.0, float(max(0, a2_before)))
            )
        return parent_ret, phi_start, prefix_progress

    def _pair_family_into_parent(self, family: _PendingFamily, pending: _PendingParent) -> None:
        episode = pending.attempt.run
        assert episode is not None
        k = len(family.ordinals)
        parent_return, phi_start, prefix_progress = self._compute_parent_suffix_and_prefix(
            episode, family.step_index,
        )
        child_rets: list[float] = []
        for b in range(1, k):
            ret = family.child_returns[b] - phi_start
            if self.reward_config.withhold_progress_until_win and prefix_progress != 0.0:
                c_win, c_len = family.child_suffix_meta.get(b, (False, 0))
                if c_win and c_len > 0:
                    ret += (self.gamma ** (c_len - 1)) * prefix_progress
            child_rets.append(ret)
        returns = (parent_return, *child_rets)
        base_probs = np.exp(np.asarray(family.base_logps, dtype=np.float64))
        advs = compute_kway_rb_rloo_advantages(base_probs, returns)
        spec = ForkStepSpec(
            step_index=family.step_index,
            ordinals=family.ordinals,
            base_logps=family.base_logps,
            advantages=tuple(float(a) for a in advs),
            returns=tuple(float(r) for r in returns),
        )
        pending.paired_specs.append(spec)
        span = max(0, max(family.max_observed_epoch, pending.parent_epoch) - family.created_epoch)
        self._epoch_spans.append(span)
        self._paired_families += 1
        self._remove_family(family)

    def _try_release_parent(self, run_id: str) -> ReleasedEpisode | None:
        if self._families_by_parent.get(run_id):
            return None
        pending = self._pending_parents.pop(run_id, None)
        self._families_by_parent.pop(run_id, None)
        if pending is None:
            return None
        if pending.attempt.run is not None:
            if pending.paired_specs:
                ordered = tuple(sorted(pending.paired_specs, key=lambda s: s.step_index))
                pending.attempt.run = replace(pending.attempt.run, fork_steps=ordered)
            elif pending.attempt.run.fork_steps:
                pending.attempt.run = replace(pending.attempt.run, fork_steps=())
        return (pending.plan, pending.attempt, pending.retry_reason)

    def _degrade_family(self, family: _PendingFamily, reason: str) -> ReleasedEpisode | None:
        self._record_fallback(family, reason)
        self._remove_family(family)
        return self._try_release_parent(family.parent_run_id)

    def on_child_completed(
        self,
        child: _ActiveForkChild,
        *,
        suffix_return: float | None,
        failure_reason: str | None,
        wall_ms: float,
        now: float,
        current_epoch: int,
        child_victory: bool = False,
        child_suffix_len: int = 0,
    ) -> ReleasedEpisode | None:
        if not child.replay_recorded:
            child.replay_recorded = True
            measured_ms = wall_ms if wall_ms > 0.0 else max(0.0, (now - child.dispatched_at) * 1000.0)
            self._prefix_replay_ms.append(measured_ms)

        family = self._families.get(child.family_id)
        if family is None:
            return None

        family.max_observed_epoch = max(family.max_observed_epoch, current_epoch)
        pending = self._pending_parents.get(family.parent_run_id)

        if failure_reason is not None or suffix_return is None:
            reason = failure_reason or "child_failure"
            if pending is not None:
                return self._degrade_family(family, reason)
            if family.failed_reason is None:
                family.failed_reason = reason
            return None

        family.child_returns[child.branch_idx] = suffix_return
        family.child_suffix_meta[child.branch_idx] = (child_victory, child_suffix_len)
        if (
            family.failed_reason is None
            and pending is not None
            and len(family.child_returns) == family.expected_children
        ):
            self._pair_family_into_parent(family, pending)
            return self._try_release_parent(family.parent_run_id)
        return None

    def on_parent_materialized(
        self,
        plan: GroupPlan,
        attempt: _Attempt,
        retry_reason: str | None,
        *,
        parent_attempt: int,
        current_epoch: int,
    ) -> ReleasedEpisode | None:
        run_id = plan.slots[0].run_id
        fam_ids = self._families_by_parent.get(run_id)
        if not fam_ids:
            self._families_by_parent.pop(run_id, None)
            return (plan, attempt, retry_reason)

        episode = attempt.run
        if episode is None:
            # Parent episode failed or hit budget; discard all its families cleanly without pairing.
            for fid in list(fam_ids):
                fam = self._families.get(fid)
                if fam is not None:
                    self._remove_family(fam)
            self._families_by_parent.pop(run_id, None)
            self._pending_parents.pop(run_id, None)
            return (plan, attempt, retry_reason)

        pending = _PendingParent(plan, attempt, retry_reason, current_epoch)
        self._pending_parents[run_id] = pending
        _ = parent_attempt

        for fid in list(fam_ids):
            family = self._families.get(fid)
            if family is None:
                with suppress(ValueError):
                    fam_ids.remove(fid)
                continue
            if family.failed_reason is not None:
                self._record_fallback(family, family.failed_reason)
                self._remove_family(family)
                continue
            # Verify fork step identity via monotonically unique `visible_key` (survives Reset retries cleanly
            # while still catching post-fork parent retries, which receive fresh visible_keys).
            step_valid = (
                0 <= family.step_index < len(episode.steps)
                and getattr(episode.steps[family.step_index], "visible_key", None) == family.fork_visible_key
                and bool(getattr(episode.steps[family.step_index], "has_choice", False))
            )
            if not step_valid:
                self._record_fallback(family, "parent_mismatch")
                self._remove_family(family)
                continue
            family.max_observed_epoch = max(family.max_observed_epoch, current_epoch)
            if len(family.child_returns) == family.expected_children:
                self._pair_family_into_parent(family, pending)

        return self._try_release_parent(run_id)

    def scan_timeouts(self, current_round: int) -> list[ReleasedEpisode]:
        if not self._families:
            return []
        max_lag = self.config.max_family_lag_rounds
        released: list[ReleasedEpisode] = []
        expired = [
            fam
            for fam in self._families.values()
            if current_round - fam.created_round > max_lag
        ]
        for fam in expired:
            if fam.parent_run_id in self._pending_parents:
                item = self._degrade_family(fam, "timeout")
                if item is not None:
                    released.append(item)
            elif fam.failed_reason is None:
                fam.failed_reason = "timeout"
        return released

    def drain_on_shutdown(self) -> list[ReleasedEpisode]:
        released: list[ReleasedEpisode] = []
        for fam in list(self._families.values()):
            if fam.parent_run_id in self._pending_parents:
                item = self._degrade_family(fam, "shutdown")
                if item is not None:
                    released.append(item)
            else:
                self._remove_family(fam)
        # Release any pending parent that had no remaining families left (defensive).
        for run_id in list(self._pending_parents):
            item = self._try_release_parent(run_id)
            if item is not None:
                released.append(item)
        self._families.clear()
        self._families_by_parent.clear()
        self._pending_parents.clear()
        self._fork_child_slots.clear()
        self._fork_child_slots_cache = frozenset()
        self._unrecorded_child_slots.clear()
        self._active_children_by_run_id.clear()
        self._active_children_by_slot.clear()
        self._episode_kinds.clear()
        self._seen_roots.clear()
        self._root_attempts.clear()
        self._forked_roots.clear()
        self.in_flight_roots = 0
        self.in_flight_children = 0
        self.reserved_fork_slots = 0
        return released

    def drain_round_diagnostics(
        self,
        *,
        episodes: Sequence[RecipeEpisode | None],
        sampled_critic_values: Mapping[int, float | tuple[float, float]],
    ) -> JSONObject:
        trigger_rate: float | None
        if self._candidate_steps > 0:
            trigger_rate = self._triggered_families / self._candidate_steps
        elif self._root_steps_evaluated > 0:
            trigger_rate = 0.0
        else:
            trigger_rate = None

        mean_k = (
            self._triggered_branch_sum / self._triggered_families
            if self._triggered_families > 0
            else None
        )
        resolved = self._paired_families + self._fallback_families
        fallback_rate = (
            self._fallback_families / resolved
            if resolved > 0
            else None
        )
        epoch_span = (
            sum(self._epoch_spans) / len(self._epoch_spans)
            if self._epoch_spans
            else None
        )
        prefix_replay_ms = (
            sum(self._prefix_replay_ms) / len(self._prefix_replay_ms)
            if self._prefix_replay_ms
            else None
        )
        pair_acc, critic_mae = compute_fork_critic_diagnostics(episodes, sampled_critic_values)

        diagnostics: JSONObject = {
            "fork_trigger_rate": trigger_rate,
            "fork_mean_k": mean_k,
            "fork_family_fallback_rate": fallback_rate,
            "fork_intra_family_epoch_span": epoch_span,
            "fork_prefix_replay_cpu_ms": prefix_replay_ms,
            "fork_macro_critic_pair_accuracy": pair_acc,
            "fork_macro_critic_mae": critic_mae,
            "fork_fallback_breakdown": {
                "paired": self._paired_families,
                "fallback": self._fallback_families,
                "triggered": self._triggered_families,
                "candidate_steps": self._candidate_steps,
                "capacity_skips": self._capacity_skips,
                "budget_skips": self._budget_skips,
                "by_reason": dict(self._fallback_by_reason),
                "by_act": dict(self._fallback_by_act),
                "by_character": dict(self._fallback_by_character),
            },
        }
        self._reset_round_diagnostics()
        return diagnostics

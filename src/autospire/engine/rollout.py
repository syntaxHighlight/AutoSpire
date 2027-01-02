"""Native batched rollout scheduler and step submission via PyO3."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import count
from threading import Condition, Lock
from typing import TYPE_CHECKING, Any

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH, normalize_character_name
from autospire.engine import EngineError
from autospire.engine.native import rust_frame_budget_bytes

if TYPE_CHECKING:
    from autospire.engine.training_vocabulary import InstalledVocabulary

__all__ = [
    "ActorBatch",
    "LeasedBatchSlots",
    "NativeRollout",
]

_rounds = count()


class LeasedBatchSlots(list[int]):
    """Batch slot list bound to its originating rollout engine and visible keys."""

    __slots__ = ("_bound_slots", "_rollout_id", "_run", "_visible_keys")

    def __init__(
        self,
        run: NativeRollout,
        rollout_id: int,
        slots: Sequence[int],
        visible_keys: Sequence[int],
    ) -> None:
        bound = tuple(int(s) for s in slots)
        super().__init__(bound)
        self._run = run
        self._rollout_id = int(rollout_id)
        self._bound_slots = bound
        self._visible_keys = tuple(int(k) for k in visible_keys)


class ActorBatch:
    """Leased native actor batch bound to its originating rollout engine."""

    __slots__ = ("_raw", "_run", "_slots")

    def __init__(self, run: NativeRollout, raw: Any) -> None:
        self._run = run
        self._raw = raw
        self._slots = LeasedBatchSlots(run, raw.rollout_id, raw.slots, raw.visible_keys)

    @property
    def slots(self) -> LeasedBatchSlots:
        return self._slots

    @property
    def visible_keys(self) -> tuple[int, ...]:
        return self._slots._visible_keys

    def __len__(self) -> int:
        return len(self._raw)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


class NativeRollout:
    number: int
    _ext: Any
    vocabulary: InstalledVocabulary
    _lifetime: Condition
    _take_lock: Lock
    _active: int
    privileged: bool
    capacity: int
    workers: int
    budget: int
    streaming: bool
    _remaining: int
    _closed: bool
    _raw: Any

    def __init__(self) -> None:
        raise TypeError("Use NativeRollout.new_batched(...)")

    @classmethod
    def new_batched(
        cls,
        vocabulary: InstalledVocabulary,
        starts: Sequence[tuple[str, str, int, str, int, int, bool, bool]],
        *,
        workers: int,
        privileged: bool,
        timeout_ms: int,
        max_steps: int,
        retries: int = 1,
        capacity: int,
        scene_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
        prefixes: Sequence[Sequence[int]] | None = None,
        streaming: bool = False,
    ) -> NativeRollout:
        self = cls.__new__(cls)
        self.number = next(_rounds)
        self._ext = vocabulary._ext
        self.vocabulary = vocabulary
        self._lifetime = Condition()
        self._take_lock = Lock()
        self._active = 0
        self.privileged = privileged
        self.capacity = capacity
        self.workers = min(workers, self.capacity)
        self.budget = rust_frame_budget_bytes()
        self.streaming = bool(streaming)
        if min(self.workers, self.budget, max_steps, timeout_ms) <= 0 or retries < 0 or scene_depth < 0:
            raise ValueError("Invalid rollout budgets or concurrency")
        if prefixes is not None and len(prefixes) != len(starts):
            raise ValueError("prefixes length must match starts length")
        items = self._normalize_starts(starts)
        raw_prefixes = self._normalize_prefixes(prefixes)
        self._remaining = len(starts)
        self._closed = False
        try:
            self._raw = self._ext.PyRollout.new_batched(
                vocabulary._raw,
                items,
                self.workers,
                self.capacity,
                self.budget,
                timeout_ms,
                max_steps,
                retries,
                privileged,
                scene_depth,
                raw_prefixes,
                self.streaming,
            )
        except RuntimeError as exc:
            raise EngineError(str(exc)) from exc
        return self

    @staticmethod
    def _normalize_starts(
        starts: Sequence[tuple[str, str, int, str, int, int, bool, bool]],
    ) -> list[tuple[str, str, int, str, int, int, bool, bool]]:
        items: list[tuple[str, str, int, str, int, int, bool, bool]] = []
        for character, seed, ascension, run_id, group_slot, policy_seed, record_steps, audit in starts:
            if "\0" in character or "\0" in seed or not 0 <= ascension <= 255:
                raise EngineError("Invalid native start parameters")
            items.append((
                normalize_character_name(character),
                seed,
                ascension,
                run_id,
                group_slot,
                policy_seed,
                record_steps,
                audit,
            ))
        return items

    @staticmethod
    def _normalize_prefixes(
        prefixes: Sequence[Sequence[int]] | None,
    ) -> list[list[int]] | None:
        if prefixes is None:
            return None
        raw_prefixes = [[int(o) for o in seq] for seq in prefixes]
        if any(o < 0 for seq in raw_prefixes for o in seq):
            raise EngineError("Invalid negative prefix action ordinal")
        return raw_prefixes

    def enqueue_starts(
        self,
        starts: Sequence[tuple[str, str, int, str, int, int, bool, bool]],
        *,
        prefixes: Sequence[Sequence[int]] | None = None,
    ) -> list[int]:
        """Enqueue replacement episodes onto a live streaming rollout engine."""
        if not self.streaming:
            raise EngineError("enqueue_starts requires a streaming NativeRollout")
        if not starts:
            return []
        if prefixes is not None and len(prefixes) != len(starts):
            raise ValueError("prefixes length must match starts length")
        items = self._normalize_starts(starts)
        raw_prefixes = self._normalize_prefixes(prefixes)
        with self._lifetime:
            if self._closed:
                raise EngineError("Native rollout closed")
            self._active += 1
        try:
            try:
                slot_ids = list(self._raw.enqueue_starts(items, raw_prefixes))
            except RuntimeError as exc:
                raise EngineError(str(exc)) from exc
            with self._lifetime:
                self._remaining += len(slot_ids)
            return slot_ids
        finally:
            with self._lifetime:
                self._active -= 1
                if self._closed and not self._active:
                    self._lifetime.notify_all()

    def take_batch(
        self, max_width: int, min_batch: int, work_limit: int, wait_ms: int,
    ) -> tuple[ActorBatch | None, list[Any], bool]:
        if max_width <= 0 or min_batch <= 0 or work_limit <= 0 or wait_ms < 0:
            raise ValueError("Invalid batch request")
        max_width = min(max_width, self.capacity)
        min_batch = min(min_batch, max_width)
        with self._lifetime:
            if self._closed:
                raise EngineError("Native rollout closed")
            self._active += 1
        try:
            with self._take_lock:
                try:
                    raw_batch, ended, done = self._raw.take_batch(max_width, min_batch, work_limit, wait_ms)
                except RuntimeError as exc:
                    raise EngineError(str(exc)) from exc
            if ended:
                with self._lifetime:
                    self._remaining -= len(ended)
            batch = ActorBatch(self, raw_batch) if raw_batch is not None else None
            return batch, ended, bool(done)
        finally:
            with self._lifetime:
                self._active -= 1
                if self._closed and not self._active:
                    self._lifetime.notify_all()

    def fork_batch(
        self,
        batch: ActorBatch | LeasedBatchSlots,
        forks: Sequence[Any],
        immediate_only: bool = False,
    ) -> list[int]:
        """Clone leased parent slots at their current decision and launch counterfactual suffixes.

        Accepts ``ForkRequest`` objects (or matching 7/8/9-tuples for low-level tests).
        """
        if not forks:
            return []
        bound = batch._slots if isinstance(batch, ActorBatch) else batch
        if bound._run is not self:
            raise EngineError("Foreign rollout batch")
        if tuple(bound) != bound._bound_slots:
            raise EngineError("Tampered rollout batch slots")
        batch_len = len(bound._bound_slots)
        seen_pairs: set[tuple[int, int]] = set()
        raw_specs: list[tuple[int, int, str, int, int, int, float, float, bool, int | None]] = []
        for req in forks:
            if hasattr(req, "batch_index"):
                idx = int(req.batch_index)
                child_run_id = str(req.child_run_id)
                child_group_slot = int(req.child_group_slot)
                child_policy_seed = int(req.child_policy_seed)
                alt_ordinal = int(req.alt_ordinal)
                alt_logp = float(req.alt_logp)
                fork_p0 = float(req.parent_probability)
                record_steps = bool(getattr(req, "record_steps", True))
                raw_main = getattr(req, "main_ordinal", None)
                main_ordinal = None if raw_main is None else int(raw_main)
            else:
                req_len = len(req)
                if req_len == 7:
                    idx, child_run_id, child_group_slot, child_policy_seed, alt_ordinal, alt_logp, fork_p0 = req
                    record_steps = True
                    main_ordinal = None
                elif req_len == 8:
                    (
                        idx, child_run_id, child_group_slot, child_policy_seed,
                        alt_ordinal, alt_logp, fork_p0, raw_record_steps,
                    ) = req
                    record_steps = bool(raw_record_steps)
                    main_ordinal = None
                elif req_len == 9:
                    (
                        idx, child_run_id, child_group_slot, child_policy_seed,
                        alt_ordinal, alt_logp, fork_p0, raw_record_steps, raw_main,
                    ) = req
                    record_steps = bool(raw_record_steps)
                    main_ordinal = None if raw_main is None else int(raw_main)
                else:
                    raise EngineError(f"Fork tuple must have 7, 8, or 9 elements, got {req_len}")
                idx = int(idx)
                alt_ordinal = int(alt_ordinal)
            if not (0 <= idx < batch_len):
                raise EngineError(f"Fork batch_index out of range: {idx} (batch size {batch_len})")
            parent_slot = bound._bound_slots[idx]
            if main_ordinal is not None and alt_ordinal == main_ordinal:
                raise EngineError(
                    f"Fork alt_ordinal ({alt_ordinal}) must differ from main_ordinal ({main_ordinal})",
                )
            pair = (parent_slot, alt_ordinal)
            if pair in seen_pairs:
                raise EngineError(f"Duplicate fork request for parent slot {parent_slot} action {alt_ordinal}")
            seen_pairs.add(pair)
            raw_specs.append((
                parent_slot,
                bound._visible_keys[idx],
                str(child_run_id),
                int(child_group_slot),
                int(child_policy_seed),
                alt_ordinal,
                float(alt_logp),
                float(fork_p0),
                record_steps,
                main_ordinal,
            ))
        with self._lifetime:
            if self._closed:
                raise EngineError("Native rollout closed")
            self._active += 1
        try:
            try:
                child_ids = list(self._raw.fork_batch(bound._rollout_id, raw_specs, bool(immediate_only)))
            except RuntimeError as exc:
                raise EngineError(str(exc)) from exc
            with self._lifetime:
                self._remaining += len(child_ids)
            return child_ids
        finally:
            with self._lifetime:
                self._active -= 1
                if self._closed and not self._active:
                    self._lifetime.notify_all()

    def submit_batch(
        self,
        batch: ActorBatch | LeasedBatchSlots | Sequence[int],
        ordinals: Sequence[int],
        logps: Sequence[float] | None,
        errors: Sequence[str | None] | None = None,
    ) -> None:
        if isinstance(batch, ActorBatch):
            bound = batch._slots
        elif isinstance(batch, LeasedBatchSlots):
            bound = batch
        else:
            raise EngineError("Batch submission requires a batch handle or bound batch.slots from take_batch")
        if bound._run is not self:
            raise EngineError("Foreign rollout batch")
        if tuple(bound) != bound._bound_slots:
            raise EngineError("Tampered rollout batch slots")
        err_list: list[str | None] | None = (
            None
            if errors is None
            else [(e.replace("\0", "?") if e is not None else None) for e in errors]
        )
        ord_arg = ordinals if type(ordinals) is list else [int(o) for o in ordinals]
        lp_arg = None if logps is None else (logps if type(logps) is list else [float(lp) for lp in logps])
        with self._lifetime:
            if self._closed:
                raise EngineError("Native rollout closed")
            self._active += 1
        try:
            try:
                self._raw.submit_batch(
                    bound._rollout_id,
                    list(bound._bound_slots),
                    list(bound._visible_keys),
                    ord_arg,
                    lp_arg,
                    err_list,
                )
            except RuntimeError as exc:
                raise EngineError(str(exc)) from exc
        finally:
            with self._lifetime:
                self._active -= 1
                if self._closed and not self._active:
                    self._lifetime.notify_all()

    def stop(self) -> None:
        with self._lifetime:
            if not self._closed:
                self._raw.stop()

    @property
    def done(self) -> bool:
        with self._lifetime:
            return self._closed if self.streaming else self._remaining == 0

    def stats(self) -> dict[str, int]:
        boundaries, forced, steps, submissions, peak_jobs, live_frame_bytes, peak_frame_bytes = self._raw.stats()
        return {
            "workers": self.workers,
            "capacity": self.capacity,
            "frame_budget_bytes": self.budget,
            "jobs": boundaries,
            "boundaries": boundaries,
            "forced": forced,
            "steps": steps,
            "submissions": submissions,
            "peak_jobs": peak_jobs,
            "live_frame_bytes": live_frame_bytes,
            "peak_frame_bytes": peak_frame_bytes,
        }

    def close(self) -> None:
        with self._lifetime:
            if self._closed:
                return
            self._closed = True
            self._raw.stop()
            self._lifetime.notify_all()
            self._lifetime.wait_for(lambda: not self._active)
            self._raw.close()

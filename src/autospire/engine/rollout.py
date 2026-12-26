"""Native rollout scheduler, leased roots, and batched step submission via PyO3."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import count
from threading import Condition, Lock
from typing import TYPE_CHECKING, Any

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH, normalize_character_name
from autospire.engine import EngineError
from autospire.engine.native import rust_frame_budget_bytes
from autospire.engine.native_frame import (
    _OPERATIONS,
    _ROLES,
    BorrowedFrame,
    BorrowedTrajectory,
    FusedSettled,
    NativePairs,
    NativeScene,
    action_routes,
    compact_actions,
    decode_settled,
    materialize_encoding,
    materialize_layout_graph,
    native_layout,
    route_columns,
    scene_encoding_from_native,
    scene_layout_from_native,
    select_rows,
    selected_row_columns,
    settle_step,
)
from autospire.engine.training_vocabulary import SECTIONS

if TYPE_CHECKING:
    from autospire.engine.training_vocabulary import InstalledVocabulary
    from autospire.recipes import DecisionRecipes, RecipeRowGroup
    from autospire.representation.recipe_steps import RecipeStep
    from autospire.representation.scene_layout import SceneLayout

__all__ = [
    "SECTIONS",
    "_OPERATIONS",
    "_ROLES",
    "ActorBatch",
    "BorrowedFrame",
    "BorrowedTrajectory",
    "FusedSettled",
    "LeasedBatchSlots",
    "NativePairs",
    "NativeRollout",
    "NativeScene",
    "Root",
    "action_routes",
    "compact_actions",
    "decode_settled",
    "materialize_encoding",
    "materialize_layout_graph",
    "native_layout",
    "route_columns",
    "scene_encoding_from_native",
    "scene_layout_from_native",
    "select_rows",
    "selected_row_columns",
    "settle_step",
]

_rounds = count()


class _EmptyView:
    outcome = 0
    act = 0
    floor = 0
    in_combat = 0
    player_hp_fraction = -1.0


_EMPTY_VIEW = _EmptyView()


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

    def __len__(self) -> int:
        return len(self._raw)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


class Root:
    """Root or final boundary. Only a leased nonterminal root can be submitted."""

    __slots__ = (
        "_decision", "_frame", "_opening", "_previous", "_revision", "_run", "_settled", "_trajectory",
        "attempt", "failure", "position", "retry_reason", "slot", "view",
    )

    def __init__(self, run: NativeRollout, item: tuple[Any, ...]) -> None:
        slot, attempt, position, py_frame, py_traj, failure, retry_reason, py_opening, py_settled = item
        self._run = run
        self.slot, self.attempt, self.position = slot, attempt, position
        self.failure: str | None = failure
        self.retry_reason: str | None = retry_reason
        self._trajectory = py_traj
        self._frame: BorrowedFrame | None = (
            BorrowedFrame(py_frame, run, ext=run._ext) if py_frame is not None else None
        )
        self.view: Any = py_frame if py_frame is not None else _EMPTY_VIEW
        self._opening = py_opening
        self._settled = py_settled
        self._decision: DecisionRecipes | None = None
        self._revision: str | None = None
        self._previous: str | None = None

    def opening_scene(self, depth: int) -> SceneLayout | None:
        if self._opening is None or self._frame is None:
            return None
        return scene_layout_from_native(self._frame, self._opening, depth)

    def take_settled(
        self, before_frame: BorrowedFrame, after_entities: RecipeRowGroup, depth: int,
    ) -> FusedSettled | None:
        settled_obj = self._settled
        if settled_obj is None or self._frame is None:
            return None
        self._settled = None
        return decode_settled(settled_obj, before_frame, self._frame, after_entities, depth)

    def decision(self) -> DecisionRecipes:
        if self.failure:
            raise EngineError(self.failure)
        assert self._frame is not None
        if self._decision is None:
            key = f"rollout:{self._run.number}:{self.slot}:{self.attempt}:"
            self._revision = f"{key}{self.position}"
            self._previous = f"{key}{self.position - 1}" if self.position else None
            self._decision = self._frame.decision(self._revision, self._previous)
        return self._decision

    def trajectory(self, steps: Sequence[RecipeStep]) -> BorrowedTrajectory:
        if self.failure or self._trajectory is None or not self.view.outcome or len(steps) != self.position:
            raise EngineError("Incomplete native trajectory")
        boundaries = [step.decision for step in steps]
        key = f"rollout:{self._run.number}:{self.slot}:{self.attempt}:"
        if any(d.revision != f"{key}{i}" for i, d in enumerate(boundaries)):
            raise EngineError("Training positions belong to a different rollout")
        boundaries.append(self.decision())
        return BorrowedTrajectory(self._trajectory, self._run, boundaries)


def _prepare_starts(starts: Sequence[tuple[str, str, int]]) -> list[tuple[str, str, int]]:
    items: list[tuple[str, str, int]] = []
    for character, seed, ascension in starts:
        if "\0" in character or "\0" in seed or not 0 <= ascension <= 255:
            raise EngineError("Invalid native start parameters")
        items.append((normalize_character_name(character), seed, ascension))
    return items


class NativeRollout:
    def __init__(
        self,
        vocabulary: InstalledVocabulary,
        starts: Sequence[tuple[str, str, int]],
        *,
        workers: int,
        privileged: bool,
        timeout_ms: int,
        max_steps: int,
        retries: int = 1,
        capacity: int,
        scene_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
    ) -> None:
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
        if min(self.workers, self.budget, max_steps, timeout_ms) <= 0 or retries < 0 or scene_depth < 0:
            raise ValueError("Invalid rollout budgets or concurrency")
        items = _prepare_starts(starts)
        self._remaining = len(starts)
        self._closed = False
        try:
            self._raw = self._ext.PyRollout(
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
            )
        except RuntimeError as exc:
            raise EngineError(str(exc)) from exc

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
        need_successor: bool = True,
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
        if min(self.workers, self.budget, max_steps, timeout_ms) <= 0 or retries < 0 or scene_depth < 0:
            raise ValueError("Invalid rollout budgets or concurrency")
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
                need_successor,
            )
        except RuntimeError as exc:
            raise EngineError(str(exc)) from exc
        return self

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
        err_list: list[str | None] = (
            [None] * len(bound._bound_slots)
            if errors is None
            else [(e.replace("\0", "?") if e is not None else None) for e in errors]
        )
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
                    [int(o) for o in ordinals],
                    None if logps is None else [float(lp) for lp in logps],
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
            return self._remaining == 0

    def take(self, width: int, wait_ms: float = 0.0, *, wait_for_first: bool = False) -> list[Root]:
        if width <= 0 or wait_ms < 0:
            raise ValueError("Invalid batch request")
        width = min(width, self.capacity)
        with self._lifetime:
            if self._closed:
                raise EngineError("Native rollout closed")
            self._active += 1
        try:
            with self._take_lock:
                try:
                    raw_items = self._raw.take(width, int(wait_ms * 1000), wait_for_first)
                except RuntimeError as exc:
                    raise EngineError(str(exc)) from exc
                roots = [Root(self, item) for item in raw_items]
            finished = sum(1 for r in roots if r.failure or r.view.outcome)
            if finished:
                with self._lifetime:
                    self._remaining -= finished
            return roots
        finally:
            with self._lifetime:
                self._active -= 1
                if self._closed and not self._active:
                    self._lifetime.notify_all()

    def submit(
        self, roots: Sequence[Root], samples: Sequence[tuple[int, float] | str],
    ) -> None:
        payload: list[tuple[int, Any, int, float, str | None]] = []
        for root, sample in zip(roots, samples, strict=True):
            if root._run is not self:
                raise EngineError("Foreign rollout root")
            raw_frame = root._frame._raw if root._frame is not None else None
            if isinstance(sample, str):
                payload.append((root.slot, raw_frame, 0, 0.0, (sample or "policy_failure").replace("\0", "?")))
                continue
            route, logp = sample
            if type(route) is not int or not 0 <= route < 1 << 63 or isinstance(logp, bool):
                raise EngineError("Invalid native action")
            payload.append((root.slot, raw_frame, route, float(logp), None))
        with self._lifetime:
            if self._closed:
                raise EngineError("Native rollout closed")
            self._active += 1
        try:
            try:
                self._raw.submit(payload)
            except RuntimeError as exc:
                raise EngineError(str(exc)) from exc
        finally:
            with self._lifetime:
                self._active -= 1
                if self._closed and not self._active:
                    self._lifetime.notify_all()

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

    def set_active_workers(self, limit: int) -> None:
        if not self._closed:
            self._raw.set_active_workers(max(1, int(limit)))

    def close(self) -> None:
        with self._lifetime:
            if self._closed:
                return
            self._closed = True
            self._raw.stop()
            self._lifetime.notify_all()
            self._lifetime.wait_for(lambda: not self._active)
            self._raw.close()

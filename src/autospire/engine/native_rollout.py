"""Batch handoff for the Rust rollout scheduler. The last borrowed array owns the round."""

from __future__ import annotations

import ctypes as ct
import os
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from itertools import count
from threading import Condition
from typing import TYPE_CHECKING
from weakref import finalize

from autospire.engine.native_frame import BorrowedFrame, BorrowedTrajectory, View
from autospire.engine.rust_session import _progress, _source
from autospire.engine.session import RecipeChoicePrefix
from autospire.engine.transport import EngineError
from autospire.recipe_wire import RecipeWireSuccessor

if TYPE_CHECKING:
    from autospire.critic_inputs import CriticInputs
    from autospire.engine.training_vocabulary import InstalledVocabulary
    from autospire.recipes import DecisionRecipes
    from autospire.representation.recipe_steps import RecipeStep

_rounds = count()
_Size = ct.c_size_t


class _Start(ct.Structure):
    _fields_ = [("character", ct.c_char_p), ("seed", ct.c_char_p), ("ascension", ct.c_uint8)]


class _Config(ct.Structure):
    _fields_ = [
        ("workers", _Size), ("capacity", _Size), ("budget", _Size), ("timeout_ms", ct.c_uint64),
        ("max_steps", _Size), ("retries", _Size), ("privileged", ct.c_bool),
    ]


class _Output(ct.Structure):
    _fields_ = [
        ("slot", _Size), ("attempt", _Size), ("position", _Size), ("view", ct.POINTER(View)),
        ("trajectory", ct.c_void_p), ("failure", ct.c_char_p), ("retry_reason", ct.c_char_p),
        ("override_count", _Size),
    ]


class _Sample(ct.Structure):
    _fields_ = [
        ("slot", _Size), ("owner", ct.c_void_p), ("route", _Size), ("picks", ct.POINTER(_Size)),
        ("count", _Size), ("logp", ct.c_double), ("failure", ct.c_char_p),
    ]


class _Stats(ct.Structure):
    _fields_ = [
        ("boundaries", _Size), ("prefixes", _Size), ("forced", ct.c_uint64), ("steps", ct.c_uint64),
        ("submissions", _Size), ("peak_jobs", _Size), ("live_frame_bytes", _Size), ("peak_frame_bytes", _Size),
    ]


class _ReclaimStats(ct.Structure):
    _fields_ = [("rounds", ct.c_uint64), ("last_ns", ct.c_uint64), ("peak_ns", ct.c_uint64)]


def reclaim_stats(lib: ct.CDLL) -> dict[str, int]:
    """Process-wide completed arena drops. Excludes time waiting in the queue."""
    stats = lib.training_rollout_reclaim_stats()
    return dict(rounds=stats.rounds, last_ns=stats.last_ns, peak_ns=stats.peak_ns)


def install(lib: ct.CDLL) -> None:
    lib.training_rollout_reclaim_stats.argtypes = []
    lib.training_rollout_reclaim_stats.restype = _ReclaimStats
    ptr = ct.c_void_p
    lib.training_rollout_new.argtypes = [ptr, ct.POINTER(_Start), _Size, _Config]
    lib.training_rollout_new.restype = ptr
    lib.training_rollout_extend.argtypes = [ptr, ct.POINTER(_Start), _Size]
    lib.training_rollout_extend.restype = ct.c_bool
    lib.training_rollout_release_slots.argtypes = [ptr, ct.POINTER(_Size), _Size]
    lib.training_rollout_release_slots.restype = None
    lib.training_rollout_stream_ready.argtypes = [_Size, _Size, _Size, ct.POINTER(_Size), ct.POINTER(ct.c_bool), _Size]
    lib.training_rollout_stream_ready.restype = ct.c_int
    lib.training_rollout_take.argtypes = [ptr, ct.POINTER(_Output), _Size, ct.c_uint64, ct.c_bool]
    lib.training_rollout_take.restype = ct.c_ssize_t
    lib.training_rollout_submit.argtypes = [ptr, ct.POINTER(_Sample), _Size]
    lib.training_rollout_submit.restype = ct.c_bool
    lib.training_rollout_prefix.argtypes = [ptr, ct.POINTER(_Sample), ct.c_ssize_t, ct.POINTER(ct.c_ssize_t), _Size]
    lib.training_rollout_prefix.restype = ct.c_ssize_t
    lib.training_rollout_stats.argtypes = [ptr]
    lib.training_rollout_stats.restype = _Stats
    lib.training_rollout_set_active_workers.argtypes = [ptr, _Size]
    lib.training_rollout_set_active_workers.restype = None
    lib.training_rollout_close.argtypes = [ptr]
    lib.training_rollout_close.restype = None
    name = "training_rollout_drop"
    setattr(lib, name, ct.PYFUNCTYPE(None, ptr)((name, lib)))


def _picks(values: Sequence[int]) -> ct.Array[ct.c_size_t]:
    if any(type(i) is not int or i < 0 or i >= 1 << 63 for i in values):
        raise EngineError("Invalid selection index")
    return (_Size * len(values))(*values)


class Root:
    """Root or final boundary. Only a leased nonterminal root can be submitted."""

    __slots__ = (
        "_decision", "_frame", "_override", "_previous", "_revision", "_run", "_trajectory",
        "attempt", "failure", "position", "retry_reason", "slot", "view",
    )

    def __init__(self, run: NativeRollout, output: _Output) -> None:
        self._run = run
        self.slot, self.attempt, self.position = output.slot, output.attempt, output.position
        self.failure = output.failure.decode() if output.failure else None
        self.retry_reason = output.retry_reason.decode() if output.retry_reason else None
        self._trajectory = output.trajectory
        # Copy only the column descriptors while the Rust slot is leased.
        self.view = View.from_buffer_copy(output.view.contents) if output.view else View()
        self.view.arena = run
        self._frame = BorrowedFrame(run.lib, self.view, run)
        self._decision: DecisionRecipes | None = None
        self._override = tuple(range(output.override_count)) if output.override_count else None
        key = f"rollout:{run.number}:{self.slot}:{self.attempt}:"
        self._revision = f"{key}{self.position}"
        self._previous = f"{key}{self.position - 1}" if self.position else None

    def decision(self) -> DecisionRecipes:
        if self.failure:
            raise EngineError(self.failure)
        if self._decision is None:
            self._decision = self._frame.decision(self._revision, self._previous)
        return self._decision

    def successor(self) -> RecipeWireSuccessor:
        before, rev, view = self._previous, self._revision, self.view
        decision = self.decision()
        continuity = self._frame.continuity(before, rev) if before else None
        return RecipeWireSuccessor(
            _recipes=None, revision=rev, completed=True if before else None, run_start=None,
            execution_progress=_progress(view), native_steps=view.native_steps,
            native_forced_steps=view.forced_steps, native_battles=view.battles,
            entity_continuity=None, selection_override=self._override, outcome_source=_source(view),
            victory=view.outcome == 1 if view.outcome else None, collection_issues=(), recovered_from=None,
            _direct=(self._run.vocabulary.vocabulary_id, decision, continuity),
        )

    def critic(self) -> CriticInputs | None:
        if self._run.privileged and not self.failure and not self.view.outcome:
            return self._frame.critic(self._revision)
        return None

    def prefix(self, selection: tuple[int, ...], target: int | None = None) -> RecipeChoicePrefix:
        if target is not None and (type(target) is not int or not 0 <= target < 1 << 63):
            raise EngineError("Invalid selection target")
        sample = _Sample(slot=self.slot, owner=self.view.owner, picks=_picks(selection), count=len(selection))
        tokens = (ct.c_ssize_t * (self.view.columns[5].size // 4 + 2))()
        run = self._run
        with run._borrow() as ptr:
            n = run.lib.training_rollout_prefix(ptr, sample, -1 if target is None else target, tokens, len(tokens))
            if n < 0:
                raise EngineError(run.lib.training_error().decode())
        picks = selection if target is None else (*selection, target)
        return RecipeChoicePrefix(picks, tuple("submit" if t == -1 else "cancel" if t == -2 else t for t in tokens[:n]))

    def trajectory(self, steps: Sequence[RecipeStep]) -> BorrowedTrajectory:
        if self.failure or not self._trajectory or not self.view.outcome or len(steps) != self.position:
            raise EngineError("Incomplete native trajectory")
        boundaries = [step.decision for step in steps]
        key = f"rollout:{self._run.number}:{self.slot}:{self.attempt}:"
        if any(d.revision != f"{key}{i}" for i, d in enumerate(boundaries)):
            raise EngineError("Training positions belong to a different rollout")
        boundaries.append(self.decision())
        return BorrowedTrajectory(self._run.lib, self._trajectory, self._run, boundaries)


def stream_ready(
    lib: ct.CDLL, current: int, max_lag: int, size: int, starts: Sequence[int], complete: Sequence[bool],
) -> bool:
    """Test the next learner deadline across every uncommitted group."""
    if len(starts) != len(complete) or current < 0 or max_lag not in (1, 2) or size <= 0:
        raise ValueError("Invalid streaming policy window")
    n = len(starts)
    ready = lib.training_rollout_stream_ready(current, max_lag, size, (_Size * n)(*starts), (ct.c_bool * n)(*complete), n)
    if ready < 0:
        raise EngineError(lib.training_error().decode())
    return bool(ready)


def _starts(starts: Sequence[tuple[str, str, int]]) -> ct.Array[_Start]:
    items = (_Start * len(starts))()
    for i, (character, seed, ascension) in enumerate(starts):
        if "\0" in character or "\0" in seed or not 0 <= ascension <= 255:
            raise EngineError("Invalid native start parameters")
        items[i] = _Start(character.upper().removeprefix("CHARACTER.").encode(), seed.encode(), ascension)
    return items


class NativeRollout:
    def __init__(
        self, vocabulary: InstalledVocabulary, starts: Sequence[tuple[str, str, int]], *,
        workers: int, privileged: bool, timeout_ms: int, max_steps: int, retries: int = 1, capacity: int,
    ) -> None:
        self.number = next(_rounds)
        self.lib = vocabulary.lib
        self.vocabulary = vocabulary
        self._lifetime = Condition()
        self._active = 0
        self.privileged = privileged
        self.capacity = capacity
        self.workers = min(workers, self.capacity)
        self.budget = int(os.environ.get("AUTOSPIRE_RUST_FRAME_MIB", 2048)) << 20
        if min(self.workers, self.budget, max_steps, timeout_ms) <= 0 or retries < 0:
            raise ValueError("Invalid rollout budgets or concurrency")
        cfg = _Config(self.workers, self.capacity, self.budget, timeout_ms, max_steps, retries, privileged)
        items = _starts(starts)
        self._remaining = len(starts)
        self._closed = False
        self._ptr = self.lib.training_rollout_new(vocabulary.ptr, items, len(items), cfg)
        if not self._ptr:
            raise EngineError(self.lib.training_error().decode())
        finalize(self, _release, vocabulary, self._ptr)

    @contextmanager
    def _borrow(self) -> Generator[int]:
        # Keep the slot descriptors alive until take has copied them. Rust
        # serializes individual transitions, never wait for the pool here.
        with self._lifetime:
            if self._closed:
                raise EngineError("Native rollout closed")
            self._active += 1
        try:
            yield self._ptr
        finally:
            with self._lifetime:
                self._active -= 1
                if self._closed and not self._active:
                    self._lifetime.notify_all()

    @property
    def done(self) -> bool:
        return self._remaining == 0

    def extend(self, starts: Sequence[tuple[str, str, int]]) -> None:
        """Append slots without changing a leased root or a sealed trajectory."""
        items = _starts(starts)
        with self._borrow() as ptr:
            if not self.lib.training_rollout_extend(ptr, items, len(items)):
                raise EngineError(self.lib.training_error().decode())
            with self._lifetime:
                self._remaining += len(items)

    def release_slots(self, slots: Sequence[int]) -> None:
        """Release committed terminal trajectories back to the Rust frame budget."""
        if not slots:
            return
        ids = (_Size * len(slots))(*slots)
        with self._lifetime:
            if self._closed:
                return
            self._active += 1
        try:
            self.lib.training_rollout_release_slots(self._ptr, ids, len(slots))
        finally:
            with self._lifetime:
                self._active -= 1
                if self._closed and not self._active:
                    self._lifetime.notify_all()

    def take(self, width: int, wait_ms: float = 0., *, wait_for_first: bool = False) -> list[Root]:
        if width <= 0 or wait_ms < 0:
            raise ValueError("Invalid batch request")
        width = min(width, self.capacity)
        outputs = (_Output * width)()
        with self._borrow() as ptr:
            n = self.lib.training_rollout_take(ptr, outputs, width, int(wait_ms * 1000), wait_for_first)
            if n < 0:
                raise EngineError(self.lib.training_error().decode())
            roots = [Root(self, outputs[i]) for i in range(n)]
            finished = sum(1 for r in roots if r.failure or r.view.outcome)
            if finished:
                with self._lifetime:
                    self._remaining -= finished
            return roots

    def submit(
        self, roots: Sequence[Root], samples: Sequence[tuple[int, Sequence[int] | None, float] | str],
    ) -> None:
        items = (_Sample * len(roots))()
        for i, (root, sample) in enumerate(zip(roots, samples, strict=True)):
            if root._run is not self:
                raise EngineError("Foreign rollout root")
            if isinstance(sample, str):
                items[i] = _Sample(slot=root.slot, owner=root.view.owner, failure=(sample or "policy_failure").replace("\0", "?").encode())
                continue
            route, picks, logp = sample
            if type(route) is not int or not 0 <= route < 1 << 63 or isinstance(logp, bool):
                raise EngineError("Invalid native action")
            items[i] = _Sample(root.slot, root.view.owner, route, None if picks is None else _picks(picks),
                               0 if picks is None else len(picks), logp, None)
        with self._borrow() as ptr:
            if not self.lib.training_rollout_submit(ptr, items, len(items)):
                raise EngineError(self.lib.training_error().decode())

    def stats(self) -> dict[str, int]:
        stats = self.lib.training_rollout_stats(self._ptr)
        return dict(workers=self.workers, capacity=self.capacity, frame_budget_bytes=self.budget,
                    jobs=stats.boundaries + stats.prefixes, **{name: getattr(stats, name) for name, *_ in _Stats._fields_})

    def set_active_workers(self, limit: int) -> None:
        if not self._closed:
            self.lib.training_rollout_set_active_workers(self._ptr, max(1, int(limit)))

    def close(self) -> None:
        with self._lifetime:
            self._closed = True
            self._lifetime.wait_for(lambda: not self._active)
            self.lib.training_rollout_close(self._ptr)


def _release(vocabulary: InstalledVocabulary, ptr: int) -> None:
    # Keep the installed vocabulary alive through cancellation and worker joins.
    vocabulary.lib.training_rollout_drop(ptr)

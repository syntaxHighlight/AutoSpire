"""Publish committed learner state and track local and mirror acknowledgements separately."""

from __future__ import annotations

import asyncio
import contextlib
import sys
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Protocol

from autospire.training._support import Emit, PolicyVersion, _cpu_snapshot, _training_optimizer_state
from autospire.training.adaptive_schedules import AdaptiveScheduleState
from autospire.training.checkpoint import (
    CheckpointError,
    CheckpointMetadata,
    prune_checkpoints,
    save_checkpoint,
    update_checkpoint_progress,
)
from autospire.training.checkpoint_store import save_configuration

if TYPE_CHECKING:
    from concurrent.futures import Executor

    import torch

    from autospire.config import TrainingConfig
    from autospire.json_types import JSONObject, JSONValue
    from autospire.training.adaptive_entropy import AdaptiveEntropyState
    from autospire.training.adaptive_lr import AdaptiveLrState
    from autospire.training.curriculum import CurriculumState
    from autospire.training.optimizing import MoonlightOptimizer

_DEFAULT_CHECKPOINT_EVERY_ROUNDS = 64
_BLOCKING_REASONS = frozenset(("final", "interrupt", "evaluation_error"))


class CheckpointMirror(Protocol):
    @property
    def directory(self) -> Path | str: ...

    def sync(self, checkpoint: CheckpointMetadata, *, reason: str) -> bool: ...


@dataclass(frozen=True, slots=True)
class TrainingState:
    version: PolicyVersion
    curriculum: CurriculumState
    ready: torch.cuda.Event | None
    evaluated_round: int
    evaluation_receipts: JSONObject | None = None
    evaluated_openings: tuple[tuple[str, int], ...] | None = None
    adaptive_entropy: AdaptiveEntropyState | None = None
    adaptive_schedules: AdaptiveScheduleState = field(default_factory=AdaptiveScheduleState.initial)
    adaptive_lr: AdaptiveLrState | None = None


@dataclass(frozen=True, slots=True)
class _CheckpointSnapshot:
    completed_rounds: int
    online_policy_id: str
    optimizer_updates: int
    curriculum_state: JSONObject | None
    evaluated_round: int
    evaluation_receipts: JSONObject | None
    evaluated_openings: tuple[tuple[str, int], ...] | None
    adaptive_entropy_state: JSONObject | None
    adaptive_schedule_state: JSONObject | None
    adaptive_lr_state: JSONObject | None
    weights: dict[str, torch.Tensor]
    optimizer_state: dict[str, torch.Tensor]
    write_config: bool
    archived: bool = False
    training_configuration: JSONObject | None = None


@dataclass(slots=True, kw_only=True)
class CheckpointPublisher:
    directory: Path
    mirror: CheckpointMirror | None
    learner: Executor
    emit: Emit
    model: torch.nn.Module
    optimizer: MoonlightOptimizer
    model_configuration: JSONObject
    vocabulary: JSONObject
    optimizer_configuration: JSONObject
    configuration: TrainingConfig
    local: CheckpointMetadata | None
    confirmed: CheckpointMetadata | None
    checkpoint_every_rounds: int | None = None
    checkpoint_archive_every_rounds: int = 1024
    experiment_kind: str | None = None
    training_configuration: JSONObject | None = None
    _mirror_executor: ThreadPoolExecutor | None = field(default=None, init=False)
    _mirror_task: asyncio.Task[None] | None = field(default=None, init=False)
    _save_task: asyncio.Task[None] | None = field(default=None, init=False)
    _mirror_queue: deque[tuple[CheckpointMetadata, str]] = field(default_factory=deque, init=False)
    _protected_archives: set[int] = field(default_factory=set, init=False)
    _failed_archives: dict[int, tuple[CheckpointMetadata, str, str]] = field(default_factory=dict, init=False)
    _mirror_fatal_error: BaseException | None = field(default=None, init=False)
    _uploading_round: int | None = field(default=None, init=False)
    _saving_round: int | None = field(default=None, init=False)
    _config_synced: bool = field(default=False, init=False)
    _prune_lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    @property
    def failed_archive_rounds(self) -> frozenset[int]:
        return frozenset(self._failed_archives)

    @property
    def protected_archive_rounds(self) -> frozenset[int]:
        return frozenset(self._protected_archives)

    def _resolve_training_configuration(self, override: JSONObject | None = None) -> JSONObject:
        if override is not None:
            return dict(override)
        if self.training_configuration is not None:
            return dict(self.training_configuration)
        return dict(self.configuration.fields)

    def _is_archive_round(self, completed_rounds: int) -> bool:
        return (
            self.checkpoint_archive_every_rounds > 0
            and completed_rounds > 0
            and completed_rounds % self.checkpoint_archive_every_rounds == 0
        )

    async def publish_if_due(
        self,
        state: TrainingState,
        *,
        final: bool,
        promoted: bool = False,
        training_configuration: JSONObject | None = None,
    ) -> tuple[Path | None, float]:
        reason: str | None = None
        if final:
            reason = "final"
        elif promoted:
            reason = "curriculum"
        elif self.local is not None and state.version.completed_rounds == self.local.completed_rounds:
            # A resumed evaluation can complete the round already saved on interrupt.
            reason = "evaluation"
        else:
            completed = state.version.completed_rounds
            if self._is_archive_round(completed):
                reason = "milestone"
            else:
                every = (
                    self.checkpoint_every_rounds
                    if self.checkpoint_every_rounds is not None
                    else _DEFAULT_CHECKPOINT_EVERY_ROUNDS
                )
                if every > 0 and completed > 0 and completed % every == 0:
                    reason = "periodic"
        if reason is None:
            return None, 0.0
        if training_configuration is not None:
            return await self.publish(state, reason, training_configuration=training_configuration)
        return await self.publish(state, reason)

    def _protected_rounds(self) -> frozenset[int]:
        rounds = {m.completed_rounds for m, _ in self._mirror_queue}
        rounds.update(self._protected_archives)
        rounds.update(self._failed_archives)
        if self._uploading_round is not None:
            rounds.add(self._uploading_round)
        if self._saving_round is not None:
            rounds.add(self._saving_round)
        return frozenset(rounds)

    def _reap_done_mirror_task(self) -> None:
        task = self._mirror_task
        if task is None or not task.done():
            return
        self._mirror_task = None
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None and getattr(self, "_mirror_fatal_error", None) is None:
            self._mirror_fatal_error = exc

    def _ensure_mirror_executor(self) -> ThreadPoolExecutor:
        if self._mirror_executor is None:
            self._mirror_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-mirror")
        return self._mirror_executor

    def _prune_locked(self, checkpoint: CheckpointMetadata, *, keep_rounds: frozenset[int]) -> None:
        with self._prune_lock:
            if getattr(self, "mirror", None) is None:
                prune_checkpoints(checkpoint, keep_rounds=keep_rounds)
            else:
                prune_checkpoints(checkpoint, keep_rounds=keep_rounds, keep_archived=False)

    def _snapshot_state(
        self, state: TrainingState, *, training_configuration: JSONObject | None = None,
    ) -> _CheckpointSnapshot:
        """Clone model and optimizer tensors onto CPU on their owning learner thread and verify finiteness."""
        import torch

        version = state.version
        completed = version.completed_rounds
        progress = state.curriculum.to_json() if self.configuration.curriculum is not None else None
        archived = self._is_archive_round(completed) or (
            self.local is not None and self.local.completed_rounds == completed and self.local.archived
        )
        weights = _cpu_snapshot(self.model.state_dict())
        optimizer_state = _training_optimizer_state(self.model, self.optimizer)
        for group_name, tensors in (("model weights", weights), ("optimizer state", optimizer_state)):
            for key, tensor in tensors.items():
                if (
                    tensor.numel()
                    and (tensor.is_floating_point() or tensor.is_complex())
                    and not bool(torch.isfinite(tensor).all().item())
                ):
                    raise CheckpointError(
                        f"Nonfinite tensor in {group_name} ({key}) before checkpoint publication",
                    )
        return _CheckpointSnapshot(
            completed_rounds=completed,
            online_policy_id=version.policy_id,
            optimizer_updates=version.optimizer_updates,
            curriculum_state=progress,
            evaluated_round=state.evaluated_round,
            evaluation_receipts=state.evaluation_receipts,
            evaluated_openings=state.evaluated_openings,
            adaptive_entropy_state=state.adaptive_entropy.to_json() if state.adaptive_entropy is not None else None,
            adaptive_schedule_state=state.adaptive_schedules.to_json(),
            adaptive_lr_state=state.adaptive_lr.to_json() if state.adaptive_lr is not None else None,
            weights=weights,
            optimizer_state=optimizer_state,
            write_config=self.mirror is None and (completed == 0 or not self._config_synced),
            archived=archived,
            training_configuration=self._resolve_training_configuration(training_configuration),
        )

    def _write_snapshot(self, snapshot: _CheckpointSnapshot, keep_rounds: frozenset[int]) -> CheckpointMetadata:
        saved = save_checkpoint(
            self.directory, snapshot.completed_rounds, model_configuration=self.model_configuration,
            vocabulary=self.vocabulary, optimizer_configuration=self.optimizer_configuration,
            weights=snapshot.weights, optimizer_state=snapshot.optimizer_state,
            optimizer_updates=snapshot.optimizer_updates, curriculum_state=snapshot.curriculum_state,
            online_policy_id=snapshot.online_policy_id, evaluated_round=snapshot.evaluated_round,
            evaluation_receipts=snapshot.evaluation_receipts,
            evaluated_openings=snapshot.evaluated_openings,
            adaptive_entropy_state=snapshot.adaptive_entropy_state,
            adaptive_schedule_state=snapshot.adaptive_schedule_state,
            adaptive_lr_state=snapshot.adaptive_lr_state,
            experiment_kind=self.experiment_kind,
            archived=snapshot.archived,
            training_configuration=snapshot.training_configuration,
        )
        if snapshot.write_config:
            save_configuration(
                self.directory,
                self.model_configuration,
                snapshot.training_configuration if snapshot.training_configuration is not None else self.configuration.fields,
            )
            self._config_synced = True
        self._prune_locked(saved, keep_rounds=keep_rounds)
        return saved

    def _save(
        self,
        state: TrainingState,
        keep_rounds: frozenset[int] = frozenset(),
        *,
        training_configuration: JSONObject | None = None,
    ) -> CheckpointMetadata:
        """Read model and optimizer only on their owning thread, and only for a new round."""
        version = state.version
        completed = version.completed_rounds
        progress = state.curriculum.to_json() if self.configuration.curriculum is not None else None
        if self.local is not None and self.local.completed_rounds == completed:
            archived = self.local.archived or self._is_archive_round(completed)
            updated = update_checkpoint_progress(
                self.directory, completed, online_policy_id=version.policy_id,
                optimizer_updates=version.optimizer_updates, curriculum_state=progress,
                evaluated_round=state.evaluated_round, evaluation_receipts=state.evaluation_receipts,
                evaluated_openings=state.evaluated_openings,
                adaptive_entropy_state=state.adaptive_entropy.to_json() if state.adaptive_entropy is not None else None,
                adaptive_schedule_state=state.adaptive_schedules.to_json(),
                adaptive_lr_state=state.adaptive_lr.to_json() if state.adaptive_lr is not None else None,
                archived=archived,
            )
            if self.mirror is None and not self._config_synced:
                save_configuration(
                    self.directory,
                    self.model_configuration,
                    self._resolve_training_configuration(training_configuration),
                )
                self._config_synced = True
            return updated
        return self._write_snapshot(
            self._snapshot_state(state, training_configuration=training_configuration), keep_rounds,
        )

    async def _drain_save_task(self) -> None:
        if self._save_task is None:
            return
        task = self._save_task
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise
        finally:
            if self._save_task is task and task.done():
                self._save_task = None

    async def _background_save_and_mirror(self, snapshot: _CheckpointSnapshot, reason: str) -> None:
        loop = asyncio.get_running_loop()
        executor = self._ensure_mirror_executor()
        self._saving_round = snapshot.completed_rounds
        start = perf_counter()
        try:
            keep_rounds = self._protected_rounds()
            saved = await loop.run_in_executor(executor, self._write_snapshot, snapshot, keep_rounds)
            self.local = saved
            seconds = perf_counter() - start
            self.emit({
                "type": "rloo_checkpoint_saved", "round": saved.completed_rounds, "reason": reason,
                "checkpoint": str(saved.directory), "policy_id": snapshot.online_policy_id,
                "checkpoint_wall_seconds": seconds,
            })
            if self.mirror is not None and self.confirmed is not saved:
                self._enqueue_mirror(saved, reason)
        finally:
            self._saving_round = None

    def _enqueue_mirror(self, checkpoint: CheckpointMetadata, reason: str) -> None:
        if checkpoint.archived or reason == "milestone":
            if not hasattr(self, "_protected_archives"):
                self._protected_archives = set()
            self._protected_archives.add(checkpoint.completed_rounds)
        self._reap_done_mirror_task()
        if (
            reason == "periodic"
            and not checkpoint.archived
            and len(self._mirror_queue) >= 2
            and self._mirror_queue[-1][1] == "periodic"
            and not self._mirror_queue[-1][0].archived
        ):
            self._mirror_queue[-1] = (checkpoint, reason)
        else:
            self._mirror_queue.append((checkpoint, reason))
        fatal = getattr(self, "_mirror_fatal_error", None)
        if fatal is not None:
            raise fatal
        if self._mirror_task is None:
            self._mirror_task = asyncio.create_task(self._drain_mirror_loop())

    def _record_confirmed(self, target: CheckpointMetadata, *, wall_seconds: float) -> None:
        assert self.mirror is not None
        self._protected_archives.discard(target.completed_rounds)
        self._failed_archives.pop(target.completed_rounds, None)
        if self.confirmed is None or target.completed_rounds >= self.confirmed.completed_rounds:
            self.confirmed = target
        self.emit({
            "type": "rloo_checkpoint_synced", "round": target.completed_rounds,
            "checkpoint_store": str(self.mirror.directory),
            "checkpoint_store_wall_seconds": wall_seconds,
        })

    async def _drain_mirror_loop(self) -> None:
        from autospire.storage import StorageError

        assert self.mirror is not None
        loop = asyncio.get_running_loop()
        executor = self._ensure_mirror_executor()
        while self._mirror_queue:
            target, reason = self._mirror_queue.popleft()
            if self.confirmed is target:
                continue
            is_archive = target.archived or reason == "milestone"
            if is_archive:
                self._protected_archives.add(target.completed_rounds)
            self._uploading_round = target.completed_rounds
            start = perf_counter()
            try:
                synced = await loop.run_in_executor(executor, partial(self.mirror.sync, target, reason=reason))
            except (OSError, StorageError) as error:
                if is_archive:
                    self._failed_archives[target.completed_rounds] = (target, reason, str(error))
                self.emit({
                    "type": "rloo_checkpoint_mirror_failed",
                    "round": target.completed_rounds,
                    "reason": reason,
                    "archived": is_archive,
                    "error": str(error),
                })
                print(
                    f"[storage] checkpoint mirror failed (round {target.completed_rounds}): {error}",
                    file=sys.stderr, flush=True,
                )
            except Exception as error:
                if is_archive:
                    self._failed_archives[target.completed_rounds] = (target, reason, str(error))
                self._mirror_fatal_error = error
                self.emit({
                    "type": "rloo_checkpoint_mirror_failed",
                    "round": target.completed_rounds,
                    "reason": reason,
                    "archived": is_archive,
                    "error": str(error),
                })
                print(
                    f"[storage] unexpected checkpoint mirror failure (round {target.completed_rounds}): {error}",
                    file=sys.stderr, flush=True,
                )
                raise
            else:
                if synced:
                    self._record_confirmed(target, wall_seconds=perf_counter() - start)
            finally:
                self._uploading_round = None
                if self.local is not None and target.completed_rounds < self.local.completed_rounds:
                    keep = self._protected_rounds()
                    with contextlib.suppress(OSError):
                        await loop.run_in_executor(executor, partial(self._prune_locked, self.local, keep_rounds=keep))

    async def _retry_failed_archives(self) -> None:
        from autospire.storage import StorageError

        if self.mirror is None or not self._failed_archives:
            return
        loop = asyncio.get_running_loop()
        executor = self._ensure_mirror_executor()
        for round_num in sorted(self._failed_archives):
            target, reason, _ = self._failed_archives[round_num]
            self._protected_archives.add(round_num)
            self._uploading_round = round_num
            start = perf_counter()
            try:
                synced = await loop.run_in_executor(executor, partial(self.mirror.sync, target, reason=reason))
            except (OSError, StorageError) as error:
                self._failed_archives[round_num] = (target, reason, str(error))
                print(
                    f"[storage] archive checkpoint retry failed (round {round_num}): {error}",
                    file=sys.stderr, flush=True,
                )
            except Exception as error:
                self._failed_archives[round_num] = (target, reason, str(error))
                self._mirror_fatal_error = error
                print(
                    f"[storage] unexpected archive checkpoint retry failure (round {round_num}): {error}",
                    file=sys.stderr, flush=True,
                )
                raise
            else:
                if synced:
                    self._record_confirmed(target, wall_seconds=perf_counter() - start)
            finally:
                self._uploading_round = None

    async def flush(self) -> None:
        await self._drain_save_task()
        if self._mirror_task is not None:
            task = self._mirror_task
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                await task
                raise
            finally:
                if self._mirror_task is task and task.done():
                    self._mirror_task = None
        if self._mirror_fatal_error is not None:
            raise self._mirror_fatal_error

    async def close(self) -> None:
        if self._save_task is not None:
            task = self._save_task
            self._save_task = None
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        if self._mirror_task is not None:
            task = self._mirror_task
            self._mirror_task = None
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        if self._mirror_executor is not None:
            self._mirror_executor.shutdown(wait=True)
            self._mirror_executor = None
        unconfirmed = self._protected_archives | set(self._failed_archives)
        if unconfirmed:
            rounds_str = ", ".join(str(r) for r in sorted(unconfirmed))
            print(
                f"[storage] WARNING: unconfirmed archive checkpoint(s) preserved locally: rounds {rounds_str}",
                file=sys.stderr, flush=True,
            )

    async def publish(
        self,
        state: TrainingState,
        reason: str,
        *,
        training_configuration: JSONObject | None = None,
    ) -> tuple[Path | None, float]:
        # A thread executing the rename or upload outlives cancellation of its asyncio future.
        # Record the outcome before the interrupt handler decides what remains to publish.
        pending = asyncio.create_task(
            self._publish(state, reason, training_configuration=training_configuration),
        )
        try:
            return await asyncio.shield(pending)
        except asyncio.CancelledError:
            await pending
            raise

    async def _publish(
        self,
        state: TrainingState,
        reason: str,
        *,
        training_configuration: JSONObject | None = None,
    ) -> tuple[Path | None, float]:
        loop = asyncio.get_running_loop()
        await self._drain_save_task()
        self._reap_done_mirror_task()
        local = self.local
        path = None
        seconds = 0.0
        should_archive = self._is_archive_round(state.version.completed_rounds)
        if self.mirror is not None and (should_archive or reason == "milestone"):
            self._protected_archives.add(state.version.completed_rounds)
        current_lr_json = state.adaptive_lr.to_json() if state.adaptive_lr is not None else None
        needs_save = (
            local is None
            or local.completed_rounds != state.version.completed_rounds
            or local.evaluated_round != state.evaluated_round
            or local.evaluation_receipts != state.evaluation_receipts
            or local.evaluated_openings != state.evaluated_openings
            or local.adaptive_lr_state != current_lr_json
            or (should_archive and not local.archived)
        )
        if needs_save and reason == "periodic" and not should_archive and (
            local is None or local.completed_rounds != state.version.completed_rounds
        ):
            if self._mirror_fatal_error is not None:
                raise self._mirror_fatal_error
            start = perf_counter()
            snapshot = await loop.run_in_executor(
                self.learner,
                partial(self._snapshot_state, state, training_configuration=training_configuration),
            )
            seconds = perf_counter() - start
            self._save_task = asyncio.create_task(self._background_save_and_mirror(snapshot, reason))
            return self.directory / f"round-{snapshot.completed_rounds}", seconds
        if needs_save:
            keep_rounds = self._protected_rounds()
            start = perf_counter()
            local = await loop.run_in_executor(
                self.learner,
                partial(self._save, state, keep_rounds, training_configuration=training_configuration),
            )
            self.local = local
            seconds = perf_counter() - start
            path = local.directory
            self.emit({
                "type": "rloo_checkpoint_saved", "round": local.completed_rounds, "reason": reason,
                "checkpoint": str(path), "policy_id": state.version.policy_id, "checkpoint_wall_seconds": seconds,
            })
        # Each publication has its own immutable metadata object, including same-round revisions.
        if self.mirror is not None and local is not None:
            if local.archived or reason == "milestone":
                self._protected_archives.add(local.completed_rounds)
            if reason in _BLOCKING_REASONS:
                self._mirror_queue = deque(
                    item for item in self._mirror_queue if item[1] != "periodic" or item[0].archived
                )
                await self.flush()
                await self._retry_failed_archives()
                executor = self._ensure_mirror_executor()
                if self.confirmed is not local:
                    start = perf_counter()
                    try:
                        synced = await loop.run_in_executor(executor, partial(self.mirror.sync, local, reason=reason))
                    except Exception as error:
                        if local.archived or reason == "milestone":
                            self._protected_archives.add(local.completed_rounds)
                            self._failed_archives[local.completed_rounds] = (local, reason, str(error))
                        raise
                    if synced:
                        self._record_confirmed(local, wall_seconds=perf_counter() - start)
                keep = self._protected_rounds()
                with contextlib.suppress(OSError):
                    await loop.run_in_executor(executor, partial(self._prune_locked, local, keep_rounds=keep))
                if self._failed_archives:
                    failed_rounds: list[JSONValue] = list(sorted(self._failed_archives))
                    details = ", ".join(
                        f"round-{r} ({err})" for r, (_, _, err) in sorted(self._failed_archives.items())
                    )
                    self.emit({
                        "type": "rloo_checkpoint_archive_incomplete",
                        "rounds": failed_rounds,
                        "error": details,
                    })
                    print(
                        f"[storage] unconfirmed archive checkpoint upload(s) failed: {details}",
                        file=sys.stderr, flush=True,
                    )
                    raise CheckpointError(f"Unconfirmed archive checkpoint upload(s) failed: {details}")
            elif self.confirmed is not local:
                self._enqueue_mirror(local, reason)
        return path, seconds

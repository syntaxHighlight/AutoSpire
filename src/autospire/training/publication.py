"""Publish committed learner state and track local and mirror acknowledgements separately."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Protocol

from autospire.training._support import Emit, PolicyVersion, _training_optimizer_state
from autospire.training.checkpoint import (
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
    from autospire.json_types import JSONObject
    from autospire.training.curriculum import CurriculumState
    from autospire.training.optimizing import MoonlightOptimizer

_CHECKPOINT_INTERVAL_SECONDS = 600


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
    saved_at: float = field(default_factory=perf_counter, init=False)

    async def publish_if_due(
        self, state: TrainingState, *, final: bool, promoted: bool = False,
    ) -> tuple[Path | None, float]:
        if final:
            return await self.publish(state, "final")
        if promoted:
            return await self.publish(state, "curriculum")
        if self.local is not None and state.version.completed_rounds == self.local.completed_rounds:
            # A resumed evaluation can complete the round already saved on interrupt.
            return await self.publish(state, "evaluation")
        if perf_counter() - self.saved_at >= _CHECKPOINT_INTERVAL_SECONDS:
            return await self.publish(state, "periodic")
        return None, 0.0

    def _save(self, state: TrainingState) -> CheckpointMetadata:
        """Read model and optimizer only on their owning thread, and only for a new round."""
        version = state.version
        completed = version.completed_rounds
        progress = state.curriculum.to_json() if self.configuration.curriculum is not None else None
        if self.local is not None and self.local.completed_rounds == completed:
            return update_checkpoint_progress(
                self.directory, completed, online_policy_id=version.policy_id,
                optimizer_updates=version.optimizer_updates, curriculum_state=progress,
                evaluated_round=state.evaluated_round, evaluation_receipts=state.evaluation_receipts,
            )
        if self.mirror is None and completed == 0:
            save_configuration(self.directory, self.model_configuration, self.configuration.fields)
        saved = save_checkpoint(
            self.directory, completed, model_configuration=self.model_configuration,
            vocabulary=self.vocabulary, optimizer_configuration=self.optimizer_configuration,
            weights=self.model.state_dict(), optimizer_state=_training_optimizer_state(self.model, self.optimizer),
            optimizer_updates=version.optimizer_updates, curriculum_state=progress,
            online_policy_id=version.policy_id, evaluated_round=state.evaluated_round,
            evaluation_receipts=state.evaluation_receipts,
        )
        prune_checkpoints(saved)
        return saved

    async def publish(self, state: TrainingState, reason: str) -> tuple[Path | None, float]:
        # A thread executing the rename or upload outlives cancellation of its asyncio future.
        # Record the outcome before the interrupt handler decides what remains to publish.
        pending = asyncio.create_task(self._publish(state, reason))
        try:
            return await asyncio.shield(pending)
        except asyncio.CancelledError:
            await pending
            raise

    async def _publish(self, state: TrainingState, reason: str) -> tuple[Path | None, float]:
        loop = asyncio.get_running_loop()
        local = self.local
        path = None
        seconds = 0.0
        if (local is None or local.completed_rounds != state.version.completed_rounds
                or local.evaluated_round != state.evaluated_round or local.evaluation_receipts != state.evaluation_receipts):
            start = perf_counter()
            local = await loop.run_in_executor(self.learner, self._save, state)
            self.local = local
            self.saved_at = perf_counter()
            seconds = self.saved_at - start
            path = local.directory
            self.emit({
                "type": "rloo_checkpoint_saved", "round": local.completed_rounds, "reason": reason,
                "checkpoint": str(path), "policy_id": state.version.policy_id, "checkpoint_wall_seconds": seconds,
            })
        # Each publication has its own immutable metadata object, including same-round revisions.
        if self.mirror is not None and self.confirmed is not local:
            start = perf_counter()
            if await loop.run_in_executor(self.learner, partial(self.mirror.sync, local, reason=reason)):
                self.confirmed = local
                self.emit({
                    "type": "rloo_checkpoint_synced", "round": local.completed_rounds,
                    "checkpoint_store": str(self.mirror.directory),
                    "checkpoint_store_wall_seconds": perf_counter() - start,
                })
        return path, seconds

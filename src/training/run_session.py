"""Own monitoring resources without owning an algorithm's training state."""

import argparse
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from types import TracebackType
from typing import Protocol

from monitoring.terminal import TrainingUI
from monitoring.tracking import TrackingRun, read_json


class ScalarWriter(Protocol):
    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None: ...

    def close(self) -> None: ...


class TensorBoardWriter:
    """Write scalar events with TensorBoard's own writer, without a model runtime."""

    def __init__(self, directory: str) -> None:
        # TensorBoard ships neither stubs nor py.typed; keep its untyped API here.
        from tensorboard.summary.writer.event_file_writer import (  # type: ignore[import-untyped]
            EventFileWriter,
        )

        self._writer = EventFileWriter(directory)

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
        # Generated TensorBoard protobuf modules also lack type metadata.
        from tensorboard.compat.proto.event_pb2 import Event  # type: ignore[import-untyped]
        from tensorboard.compat.proto.summary_pb2 import Summary  # type: ignore[import-untyped]

        self._writer.add_event(Event(wall_time=time.time(), step=global_step,
                                     summary=Summary(value=[Summary.Value(tag=tag,
                                                                         simple_value=scalar_value)])))

    def close(self) -> None:
        self._writer.close()


class RunSession:
    """Close tracking and TensorBoard consistently across all workflow exits.

    Independent evaluation resumes the training run's metric identity, but its
    outcome must not relabel that run's saved training outcome.
    """

    def __init__(
        self, args: argparse.Namespace, ui: TrainingUI, *, output: Path | None = None,
        config: Mapping[str, object] | None = None, resume: bool | None = None,
        preserve_training_status: bool = False,
        guide: Callable[[TrackingRun], None] | None = None,
    ) -> None:
        self.args = args
        self.ui = ui
        self.output = output if output is not None else Path(args.output)
        self.config = config
        self.resume = bool(args.resume) if resume is None else resume
        self.preserve_training_status = preserve_training_status
        self.guide = guide
        self.outcome = 'failed'
        self.writer: ScalarWriter | None = None
        self._tracking: TrackingRun | None = None
        self._training_status = 'unknown'

    @property
    def tracking(self) -> TrackingRun:
        if self._tracking is None:
            raise RuntimeError('run session has not been entered')
        return self._tracking

    def __enter__(self) -> 'RunSession':
        if self._tracking is not None:
            raise RuntimeError('run session cannot be entered twice')
        saved_status = read_json(self.output / 'tracking-state.json').get('status')
        if isinstance(saved_status, str):
            self._training_status = saved_status
        self._tracking = TrackingRun(
            self.output, enabled=self.args.trackio, project=self.args.trackio_project,
            name=self.output.name, directory=self.args.trackio_directory,
            config=self.config, resume=self.resume, warning=self.ui.log)
        try:
            if self.args.tensorboard:
                self.writer = TensorBoardWriter(str(self.output / 'tensorboard'))
            if self.guide is not None:
                self.guide(self.tracking)
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise
        return self

    def write_scalars(self, metrics: Mapping[str, float], step: int) -> None:
        if self.writer is not None:
            for name, value in metrics.items():
                self.writer.add_scalar(name, value, step)

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        if exc_type is not None:
            self.outcome = 'interrupted' if issubclass(exc_type, KeyboardInterrupt) else 'failed'
        self.ui.defer_interrupt = False
        status = self._training_status if self.preserve_training_status else self.outcome
        try:
            if self._tracking is not None:
                self._tracking.finish(status)
        finally:
            if self.writer is not None:
                self.writer.close()
                self.writer = None

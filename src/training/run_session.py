"""Own monitoring resources without owning an algorithm's training state."""

import argparse
from collections.abc import Callable, Mapping
from pathlib import Path
from types import TracebackType

from monitoring.terminal import TrainingUI
from monitoring.tracking import TrackingRun, read_json


class RunSession:
    """Close tracking consistently across all workflow exits.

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
            if self.guide is not None:
                self.guide(self.tracking)
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        if exc_type is not None:
            self.outcome = 'interrupted' if issubclass(exc_type, KeyboardInterrupt) else 'failed'
        self.ui.defer_interrupt = False
        status = self._training_status if self.preserve_training_status else self.outcome
        if self._tracking is not None:
            self._tracking.finish(status)

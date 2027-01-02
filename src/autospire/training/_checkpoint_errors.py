"""Checkpoint exception hierarchy shared without circular imports or PyTorch dependencies."""

from __future__ import annotations

__all__ = [
    "CheckpointError",
    "CheckpointExistsError",
    "ExperimentLockedError",
]


class CheckpointError(ValueError):
    """Checkpoint metadata, compatibility, or tensor loading failed."""


class CheckpointExistsError(CheckpointError):
    """The requested round already has an entry."""


class ExperimentLockedError(CheckpointError):
    """Another trainer is operating on the experiment."""

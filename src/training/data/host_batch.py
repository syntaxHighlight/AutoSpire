"""Certified CPU batch binding before model-array consumption."""

from collections.abc import Sequence
from dataclasses import dataclass

from policy.host_preparation import HostArrayTrajectory, HostBatchPreparer
from training.data.transitions import CertifiedTrajectory


@dataclass(frozen=True)
class HostTrainingBatch:
    trajectory: HostArrayTrajectory
    certificates: tuple[CertifiedTrajectory, ...]
    preparation_seconds: float = 0.


def validate_batch(trajectories: Sequence[Sequence[object]],
                   certificates: tuple[CertifiedTrajectory, ...]) -> None:
    """Reject mismatched complete-action evidence at the CPU preparation boundary."""
    for steps, certificate in zip(trajectories, certificates, strict=True):
        decisions = [step for step in steps if not getattr(getattr(step, 'space', None), 'terminal', False)]
        if (len(decisions) != len(certificate.transitions)
                or any(getattr(step, 'action', None) != transition.action for step, transition in
                       zip(decisions, certificate.transitions, strict=True))):
            raise ValueError(f'complete-action transition binding differs: {certificate.run_hash}')
        for index, transition in enumerate(certificate.transitions):
            if (transition.decision_index != index or transition.next_index is not None
                    and transition.next_index != index + 1 or transition.next_index is not None
                    and transition.next_index >= len(decisions)):
                raise ValueError('certified successor differs from trajectory decision positions')
        if certificate.mc_returns is not None and len(certificate.mc_returns) != len(decisions):
            raise ValueError('MC returns differ from certified decisions')


def prepare_host_batch(preparer: HostBatchPreparer, trajectories: Sequence[Sequence[object]],
                       certificates: tuple[CertifiedTrajectory, ...]) -> HostTrainingBatch:
    validate_batch(trajectories, certificates)
    return HostTrainingBatch(preparer.prepare_array_trajectory(trajectories), certificates)

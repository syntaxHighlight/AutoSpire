"""Checkpoint replacement and epoch retention must leave unrelated files alone."""

from pathlib import Path

import pytest
import torch

from training.checkpoints import (
    atomic_save_checkpoint,
    save_epoch_snapshot,
    save_evaluation_snapshot,
)


def test_atomic_save_replaces_latest_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / 'trace-latest.pt'
    checkpoint.write_bytes(b'old checkpoint')

    atomic_save_checkpoint(checkpoint, {'step': 7})

    assert torch.load(checkpoint, weights_only=True) == {'step': 7}
    assert not tuple(tmp_path.glob('*.tmp'))


def test_save_epoch_snapshot_keeps_latest_and_only_prunes_owned_old_files(
    tmp_path: Path,
) -> None:
    latest = tmp_path / 'trace-latest.pt'
    latest.write_bytes(b'latest bytes')
    unknown = tmp_path / 'trace-epoch-not-a-number.pt'
    unknown.write_bytes(b'unknown')
    old_target = tmp_path / 'keep-target'
    old_target.write_bytes(b'symlink target')

    for epoch in range(1, 6):
        save_epoch_snapshot(latest, epoch, keep_last=3)
    symlink = tmp_path / 'trace-epoch-0002.pt'
    symlink.symlink_to(old_target)
    save_epoch_snapshot(latest, 6, keep_last=3)

    assert latest.read_bytes() == b'latest bytes'
    assert unknown.read_bytes() == b'unknown'
    assert symlink.is_symlink()
    assert old_target.read_bytes() == b'symlink target'
    assert sorted(path.name for path in tmp_path.glob('trace-epoch-*.pt')) == [
        'trace-epoch-0002.pt', 'trace-epoch-0004.pt', 'trace-epoch-0005.pt',
        'trace-epoch-0006.pt',
        'trace-epoch-not-a-number.pt',
    ]
    assert all((tmp_path / f'trace-epoch-{epoch:04d}.pt').read_bytes() == b'latest bytes'
               for epoch in (4, 5, 6))


def test_failed_snapshot_publication_does_not_prune_existing_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    latest = tmp_path / 'trace-latest.pt'
    latest.write_bytes(b'latest')
    history = [tmp_path / f'trace-epoch-{epoch:04d}.pt' for epoch in (1, 2, 3)]
    for path in history:
        path.write_bytes(path.name.encode())

    def fail_replace(source: Path, destination: Path) -> None:
        raise OSError('simulated atomic publication failure')

    monkeypatch.setattr('training.checkpoints.os.replace', fail_replace)
    with pytest.raises(OSError, match='simulated atomic publication failure'):
        save_epoch_snapshot(latest, 4, keep_last=1)

    assert latest.read_bytes() == b'latest'
    assert [path.read_bytes() for path in history] == [path.name.encode() for path in history]
    assert not tuple(tmp_path.glob('.trace-epoch-0004.pt.*.tmp'))


def test_evaluation_snapshot_is_immutable_and_survives_epoch_retention(tmp_path: Path) -> None:
    latest = tmp_path / 'trace-latest.pt'
    atomic_save_checkpoint(latest, {'step': 0})
    snapshot = save_evaluation_snapshot(latest, epoch=1, round_index=2, global_step=0)
    original = snapshot.read_bytes()

    for epoch in (1, 2):
        atomic_save_checkpoint(latest, {'step': epoch})
        save_epoch_snapshot(latest, epoch, keep_last=1)
    assert save_evaluation_snapshot(latest, epoch=1, round_index=2, global_step=0) == snapshot

    assert snapshot.name == 'trace-eval-epoch-0001-round-0002-step-00000000.pt'
    assert snapshot.read_bytes() == original
    assert torch.load(snapshot, weights_only=True) == {'step': 0}
    assert torch.load(latest, weights_only=True) == {'step': 2}
    assert len(tuple(tmp_path.glob('trace-eval-*.pt'))) == 1
    assert [path.name for path in tmp_path.glob('trace-epoch-*.pt')] == ['trace-epoch-0002.pt']


def test_failed_evaluation_snapshot_is_not_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    latest = tmp_path / 'trace-latest.pt'
    latest.write_bytes(b'latest')

    def fail_replace(source: Path, destination: Path) -> None:
        raise OSError('simulated atomic publication failure')

    monkeypatch.setattr('training.checkpoints.os.replace', fail_replace)
    with pytest.raises(OSError, match='simulated atomic publication failure'):
        save_evaluation_snapshot(latest, epoch=1, round_index=1, global_step=3)

    assert sorted(path.name for path in tmp_path.iterdir()) == ['trace-latest.pt']


@pytest.mark.parametrize(('epoch', 'round_index', 'global_step'), [
    (0, 1, 0), (1, 0, 0), (1, 1, -1), (True, 1, 0), (1, True, 0), (1, 1, True),
])
def test_evaluation_snapshot_rejects_invalid_positions(
    tmp_path: Path, epoch: int, round_index: int, global_step: int,
) -> None:
    with pytest.raises(ValueError):
        save_evaluation_snapshot(tmp_path / 'trace-latest.pt', epoch=epoch,
                                 round_index=round_index, global_step=global_step)


@pytest.mark.parametrize(('epoch', 'keep_last'), [(0, 3), (1, 0), (True, 3), (1, True)])
def test_epoch_snapshot_rejects_nonpositive_or_noninteger_options(
    tmp_path: Path, epoch: int, keep_last: int,
) -> None:
    with pytest.raises(ValueError):
        save_epoch_snapshot(tmp_path / 'trace-latest.pt', epoch, keep_last=keep_last)

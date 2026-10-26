"""Atomic checkpoint writes, evaluation archives and bounded epoch retention."""

import os
import re
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Any

import torch

_EPOCH_NAME = re.compile(r'^trace-epoch-(\d{4,})\.pt$')


def _temporary_file(directory: Path, name: str) -> tuple[int, Path]:
    descriptor, filename = tempfile.mkstemp(prefix=f'.{name}.', suffix='.tmp', dir=directory)
    return descriptor, Path(filename)


def _publish_torch_save(path: Path, state: Any) -> None:
    descriptor, temporary = _temporary_file(path.parent, path.name)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def atomic_save_checkpoint(path: Path, state: Any) -> None:
    """Write one checkpoint and atomically replace its destination."""
    _publish_torch_save(path, state)


def _atomic_copy(source: Path, destination: Path) -> None:
    source_info = source.lstat()
    if not stat.S_ISREG(source_info.st_mode):
        raise ValueError('latest checkpoint must be a regular file')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    source_descriptor = os.open(source, flags)
    descriptor = -1
    temporary: Path | None = None
    try:
        if not stat.S_ISREG(os.fstat(source_descriptor).st_mode):
            raise ValueError('latest checkpoint must be a regular file')
        descriptor, temporary = _temporary_file(destination.parent, destination.name)
        with os.fdopen(source_descriptor, 'rb') as reader, os.fdopen(descriptor, 'wb') as writer:
            source_descriptor = -1
            descriptor = -1
            shutil.copyfileobj(reader, writer)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temporary, destination)
    except BaseException:
        if source_descriptor >= 0:
            os.close(source_descriptor)
        if descriptor >= 0:
            os.close(descriptor)
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def _prune_epoch_snapshots(directory: Path, keep_last: int) -> None:
    snapshots: list[tuple[int, Path]] = []
    with os.scandir(directory) as entries:
        for entry in entries:
            match = _EPOCH_NAME.fullmatch(entry.name)
            if match is not None and entry.is_file(follow_symlinks=False):
                snapshots.append((int(match.group(1)), Path(entry.path)))
    snapshots.sort(key=lambda item: item[0], reverse=True)
    for _, path in snapshots[keep_last:]:
        path.unlink()


def save_epoch_snapshot(latest_path: Path, epoch: int, *, keep_last: int = 3) -> Path:
    """Publish an epoch copy of latest, then prune only older owned snapshots."""
    if type(epoch) is not int or epoch < 1:
        raise ValueError('epoch must be a positive integer')
    if type(keep_last) is not int or keep_last < 1:
        raise ValueError('keep_last must be a positive integer')
    destination = latest_path.parent / f'trace-epoch-{epoch:04d}.pt'
    _atomic_copy(latest_path, destination)
    _prune_epoch_snapshots(latest_path.parent, keep_last)
    return destination


def save_evaluation_snapshot(latest_path: Path, *, epoch: int, round_index: int,
                             global_step: int) -> Path:
    """Retain the first full checkpoint for this evaluation, including on resume."""
    for name, value, minimum in (('epoch', epoch, 1), ('round_index', round_index, 1),
                                 ('global_step', global_step, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    destination = latest_path.parent / (
        f'trace-eval-epoch-{epoch:04d}-round-{round_index:04d}-step-{global_step:08d}.pt')
    try:
        existing = destination.lstat()
    except FileNotFoundError:
        _atomic_copy(latest_path, destination)
    else:
        if not stat.S_ISREG(existing.st_mode):
            raise ValueError('evaluation snapshot must be a regular file')
    return destination

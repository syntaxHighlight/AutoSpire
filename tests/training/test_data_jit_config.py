"""Explicit data JIT settings propagate into isolated loader workers."""

from collections.abc import Sequence
from pathlib import Path
from typing import overload

import pytest

from encoding.array_kernels import _mode
from training.config import parse_args, resolved_config
from training.data.loading import load_microbatches


class _ModeTrajectories(Sequence[str]):
    def __len__(self) -> int:
        return 1

    @overload
    def __getitem__(self, index: int) -> str: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[str]: ...

    def __getitem__(self, index: int | slice) -> str | Sequence[str]:
        if isinstance(index, slice):
            return [_mode.get()][index]
        if index != 0:
            raise IndexError(index)
        return _mode.get()


def test_data_jit_config_and_override(tmp_path: Path) -> None:
    config = tmp_path / 'train.yaml'
    config.write_text(f'data:\n  dataset: {tmp_path}\ntraining:\n  loader:\n    jit: numba\n')
    args = parse_args(['--config', str(config)])
    assert resolved_config(args)['training']['loader']['jit'] == 'numba'
    assert parse_args(['--config', str(config),
        '--set', 'training.loader.jit=off']).data_jit == 'off'
    config.write_text(f'data:\n  dataset: {tmp_path}\ntraining:\n  loader:\n    jit: invalid\n')
    with pytest.raises(SystemExit):
        parse_args(['--config', str(config)])


@pytest.mark.parametrize('workers', [0, 1])
@pytest.mark.parametrize('backend', ['process', 'thread'])
def test_jit_mode_reaches_loader_workers_and_does_not_leak(workers: int, backend: str) -> None:
    pytest.importorskip('numba')
    with load_microbatches(_ModeTrajectories(), [[0]], workers=workers, data_jit='numba',
                           backend=backend) as stream:
        assert next(stream) == ['numba']
    assert _mode.get() == 'off'


def test_loader_rejects_unknown_jit_before_starting_workers() -> None:
    with pytest.raises(ValueError, match='unsupported data JIT mode'):
        with load_microbatches([], [], workers=1, data_jit='invalid'):
            pytest.fail('unknown mode must fail before loading')


def test_loader_backend_config_and_override(tmp_path: Path) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}',
                       '--set', 'training.loader.backend=thread'])
    assert args.data_backend == 'thread'
    assert resolved_config(args)['training']['loader']['backend'] == 'thread'
    assert parse_args(['--set', f'data.dataset={tmp_path}']).data_backend == 'process'
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}',
                    '--set', 'training.loader.backend=invalid'])

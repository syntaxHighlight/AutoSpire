"""Native MLX initialization and explicit compilation, without training or evaluation."""

from pathlib import Path

import pytest

from training.config import parse_args
from training.runtime import initialize_runtime


@pytest.mark.parametrize('device', ['cpu', 'gpu'])
@pytest.mark.parametrize('mode', ['off', 'modules', 'global'])
def test_native_device_seed_and_explicit_compile(
    tmp_path: Path, device: str, mode: str,
) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}', '--set', f'runtime.device={device}',
                       '--set', 'runtime.precision=bf16',
                       '--set', f'runtime.compile.mode={mode}'])
    info = initialize_runtime(args)
    import mlx.core as mx

    assert mx.default_device().type == (mx.cpu if device == 'cpu' else mx.gpu)
    assert info == {'backend': 'mlx', 'version': '0.32.4', 'device': device,
                    'precision': 'bf16', 'compile_mode': mode, 'compile_modules': ['scene', 'trace', 'flow'],
                    'gdn_kernel': 'mlx.core.fast.gated_delta_update[16x128]',
                    'cache_limit_bytes': 2 * 1024**3 if device == 'gpu' else None}
    first = mx.random.uniform(shape=(8,))
    mx.eval(first)
    initialize_runtime(args)
    repeated = mx.random.uniform(shape=(8,))
    assert bool(mx.all(first == repeated))
    # Compilation permission alone does not transform the model. A caller must
    # explicitly select a supported array function for this API.
    def region(values: mx.array) -> mx.array:
        return values.square() + 1

    actual = mx.compile(region)(mx.array([1., 2., 3.]))
    assert actual.tolist() == [2., 5., 10.]

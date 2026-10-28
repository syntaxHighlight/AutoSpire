"""Explicit MLX device initialization, deferred until an execution entrypoint needs it."""

import argparse
from importlib.metadata import version
from typing import TypedDict


class RuntimeInfo(TypedDict):
    backend: str
    version: str
    device: str
    precision: str
    compile_enabled: bool
    gdn_kernel: str


def initialize_runtime(args: argparse.Namespace) -> RuntimeInfo:
    """Select MLX's device and random stream without constructing a model.

    ``compile_enabled`` controls explicit ``mx.compile`` transforms through MLX's
    native global switch. It does not capture the model, provide AOT disk caching,
    or imply parity with any other framework's compiler. CPU remains available
    for diagnostics; the production native GDN kernel itself requires Metal GPU.
    Precision is model execution metadata, not a global MLX default dtype.
    """
    if args.device not in ('cpu', 'gpu') or args.precision not in ('fp32', 'bf16'):
        raise ValueError('MLX requires device cpu/gpu and precision fp32/bf16')
    if type(args.compile_enabled) is not bool:
        raise ValueError('MLX compile_enabled must be a boolean')
    if type(args.seed) is not int or not 0 <= args.seed < 2**32:
        raise ValueError('MLX seed must be in [0, 2**32)')

    import mlx.core as mx

    device = mx.cpu if args.device == 'cpu' else mx.gpu
    if not mx.is_available(device):
        raise RuntimeError(f'MLX {args.device} device is unavailable; no fallback is enabled')
    mx.set_default_device(device)
    if args.compile_enabled:
        mx.enable_compile()
    else:
        mx.disable_compile()
    mx.random.seed(args.seed)
    return RuntimeInfo(backend='mlx', version=version('mlx'), device=args.device,
                       precision=args.precision, compile_enabled=args.compile_enabled,
                       gdn_kernel='mlx.core.fast.gated_delta_update[16x128]')

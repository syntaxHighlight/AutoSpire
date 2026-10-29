"""Explicit MLX device initialization, deferred until an execution entrypoint needs it."""

import argparse
from importlib.metadata import version
from typing import TypedDict


class RuntimeInfo(TypedDict):
    backend: str
    version: str
    device: str
    precision: str
    compile_mode: str
    compile_modules: list[str]
    gdn_kernel: str


def initialize_runtime(args: argparse.Namespace) -> RuntimeInfo:
    """Select MLX's device and random stream without constructing a model.

    Model setup installs the selected compilation boundaries. Their callables
    reuse MLX's in-process cache; no persistent machine-code cache is promised.
    CPU remains available
    for diagnostics; the production native GDN kernel itself requires Metal GPU.
    Precision is model execution metadata, not a global MLX default dtype.
    """
    if args.device not in ('cpu', 'gpu') or args.precision not in ('fp32', 'bf16'):
        raise ValueError('MLX requires device cpu/gpu and precision fp32/bf16')
    if args.compile_mode not in ('off', 'modules', 'global'):
        raise ValueError('MLX compile mode must be off, modules or global')
    if type(args.seed) is not int or not 0 <= args.seed < 2**32:
        raise ValueError('MLX seed must be in [0, 2**32)')

    import mlx.core as mx

    device = mx.cpu if args.device == 'cpu' else mx.gpu
    if not mx.is_available(device):
        raise RuntimeError(f'MLX {args.device} device is unavailable; no fallback is enabled')
    mx.set_default_device(device)
    # Compilation is selected per model, not by a process-global disable flag
    # that could silently change another model's configured execution policy.
    mx.enable_compile()
    mx.random.seed(args.seed)
    return RuntimeInfo(backend='mlx', version=version('mlx'), device=args.device,
                       precision=args.precision, compile_mode=args.compile_mode,
                       compile_modules=args.compile_modules.split(','),
                       gdn_kernel='mlx.core.fast.gated_delta_update[16x128]')

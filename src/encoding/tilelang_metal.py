"""Runtime-shape Metal launch adapter for the pinned TileLang 0.1.15 ABI.

TileLang emits buffers in lowered parameter order and packs all integer scalars
into one constant buffer, with an eight-byte slot per scalar. PyTorch accepts a
Python integer tuple as that buffer. Shape and grid bindings are compiled once;
launches only read tensor metadata and perform integer arithmetic.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, cast

import tilelang  # type: ignore[import-untyped]
import torch
from tilelang import tvm

tirx = tvm.tirx


class _Buffer(Protocol):
    name: str
    shape: Sequence[object]


class _Function(Protocol):
    params: Sequence[object]
    buffer_map: Mapping[object, _Buffer]
    attrs: Mapping[str, object]


class _Module(Protocol):
    functions: Mapping[object, _Function]


class _Artifact(Protocol):
    device_mod: _Module
    kernel_source: str


class _Shader(Protocol):
    def __call__(self, *args: torch.Tensor | tuple[int, ...],
                 threads: tuple[int, int, int], group_size: tuple[int, int, int]) -> None: ...


Binding = Callable[[Sequence[torch.Tensor]], int]


def _expression(expression: object, symbols: Mapping[str, str]) -> str:
    """Translate only integer shape/grid arithmetic, once during compilation."""
    if isinstance(expression, tirx.IntImm):
        return str(int(expression.value))
    if isinstance(expression, tirx.Var):
        name = str(expression.name)
        if name not in symbols:
            raise ValueError(f'Metal launch dimension {name!r} has no tensor-shape binding')
        return symbols[name]
    if isinstance(expression, tirx.Cast):
        return _expression(expression.value, symbols)
    operators = ((tirx.Add, '+'), (tirx.Sub, '-'), (tirx.Mul, '*'),
                 (tirx.FloorDiv, '//'), (tirx.FloorMod, '%'))
    for kind, operator in operators:
        if isinstance(expression, kind):
            return f'({_expression(expression.a, symbols)}{operator}{_expression(expression.b, symbols)})'
    raise ValueError(f'Unsupported Metal launch expression: {expression}')


def _binding(expression: object, symbols: Mapping[str, str]) -> Binding:
    source = _expression(expression, symbols)
    # The source consists solely of validated integer operators and generated
    # tensor-shape accesses; eval creates this callable once, never at launch.
    return cast(Binding, eval(f'lambda args: {source}', {'__builtins__': {}}))


class MetalKernel:
    """One compiled shader shared by every runtime workload shape."""

    def __init__(self, source: str, name: str, buffers: tuple[int, ...],
                 scalars: tuple[Binding, ...], grid: tuple[Binding, Binding, Binding],
                 block: tuple[int, int, int]) -> None:
        self._source = source
        self._buffers = buffers
        self._scalars = scalars
        self._grid = grid
        self._block = block
        self._shader = cast(_Shader, getattr(torch.mps.compile_shader(source), name))

    def get_kernel_source(self, kernel_only: bool = True) -> str:
        # Keep TileLang's diagnostic interface; the source includes helper
        # declarations required to compile the packed scalar ABI.
        return self._source

    def __call__(self, *args: torch.Tensor) -> None:
        grid = tuple(binding(args) for binding in self._grid)
        if 0 in grid:
            return
        threads = (grid[0] * self._block[0], grid[1] * self._block[1],
                   grid[2] * self._block[2])
        buffers = tuple(args[index] for index in self._buffers)
        if self._scalars:
            self._shader(*buffers, tuple(binding(args) for binding in self._scalars),
                         threads=threads, group_size=self._block)
        else:
            self._shader(*buffers, threads=threads, group_size=self._block)


def compile_metal(function: object, *,
                  pass_configs: Mapping[str, object] | None = None) -> MetalKernel:
    """Lower a single-kernel PrimFunc; callers pass all input/output tensors."""
    prim = cast(_Function, function)
    buffers: dict[str, int] = {}
    symbols: dict[str, str] = {}
    for index, param in enumerate(prim.params):
        if param not in prim.buffer_map:
            raise ValueError('Metal adapter infers scalars from tensor shapes; explicit scalars unsupported')
        buffer = prim.buffer_map[param]
        buffers[str(buffer.name)] = index
        for axis, dimension in enumerate(buffer.shape):
            if isinstance(dimension, tirx.Var):
                symbols.setdefault(str(dimension.name), f'args[{index}].shape[{axis}]')
    target = tvm.target.Target('metal')
    with tvm.transform.PassContext(opt_level=3, config=dict(pass_configs or {})), target:
        artifact = cast(_Artifact, tilelang.lower(function, target=target))
    functions = tuple(artifact.device_mod.functions.values())
    if len(functions) != 1:
        raise ValueError('Metal adapter requires one device kernel per PrimFunc')
    device = functions[0]
    buffer_order: list[int] = []
    scalars: list[Binding] = []
    for param in device.params:
        name = str(getattr(param, 'name'))
        if name in buffers:
            buffer_order.append(buffers[name])
        elif str(getattr(param, 'dtype')) in ('int32', 'int64', 'uint32', 'uint64'):
            scalars.append(_binding(param, symbols))
        else:
            raise ValueError(f'Unsupported Metal device parameter: {name}')
    grid: list[Binding] = [lambda args: 1 for _ in range(3)]
    block = [1, 1, 1]
    extents = cast(Mapping[str, object], device.attrs['thread_extent'])
    for tag, extent in extents.items():
        if tag.startswith('blockIdx.'):
            grid['xyz'.index(tag[-1])] = _binding(extent, symbols)
        elif tag.startswith('threadIdx.'):
            if not isinstance(extent, tirx.IntImm):
                raise ValueError('Metal threadgroup dimensions must be static')
            block['xyz'.index(tag[-1])] = int(extent.value)
    return MetalKernel(artifact.kernel_source, str(device.attrs['global_symbol']),
                       tuple(buffer_order), tuple(scalars), (grid[0], grid[1], grid[2]),
                       (block[0], block[1], block[2]))

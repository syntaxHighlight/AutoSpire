"""Reusable compilation boundaries for array-only model computations.

Weights are live captured inputs. Runtime tensors are explicit arguments; neither
examples nor their Python layouts belong in a compiled callable's closure.
"""

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Literal, TypeAlias, cast

import mlx.core as mx
from mlx.nn.layers.base import Module

ArrayTree: TypeAlias = mx.array | tuple['ArrayTree', ...] | list['ArrayTree'] | dict[str, 'ArrayTree']
CompileMode = Literal['off', 'modules', 'global']
SCOPES = frozenset(('scene', 'trace', 'flow'))


@dataclass
class _Kernel:
    function: Callable[..., ArrayTree]
    calls: int = 0
    traces: int = 0
    trace_seconds: float = 0.
    shapeless: bool = False


@dataclass
class Compilation:
    mode: CompileMode = 'off'
    modules: frozenset[str] = SCOPES
    _kernels: dict[tuple[int, str, str], _Kernel] = field(default_factory=dict, repr=False)

    def invalidate(self) -> None:
        """Release traced assumptions after changing numerical execution options."""
        self._kernels.clear()

    def enabled(self, scope: str) -> bool:
        return (self.mode == 'global' if scope == 'global'
                else self.mode == 'modules' and scope in self.modules)

    def call(self, module: Module, scope: str, method_name: str,
             arguments: tuple[ArrayTree, ...]) -> ArrayTree:
        # Dynamic lookup is limited to named model numerical methods. MLX's
        # Module API does not expose their signatures through getattr.
        method = cast(Callable[..., ArrayTree], getattr(module, method_name))
        if not self.enabled(scope):
            return method(*arguments)
        key = (id(module), scope, method_name)
        kernel = self._kernels.get(key)
        if kernel is None:
            kernel = _Kernel(method)

            def traced(*inputs: ArrayTree) -> ArrayTree:
                assert kernel is not None
                kernel.traces += 1
                started = time.perf_counter()
                try:
                    return method(*inputs)
                finally:
                    kernel.trace_seconds += time.perf_counter() - started

            kernel.function = mx.compile(traced, inputs=module.state, outputs=module.state)
            self._kernels[key] = kernel
        kernel.calls += 1
        # Numerical regions do not commit parameters. MLX captured outputs can
        # replace unchanged weights with new array wrappers; restore their
        # identities for live sessions, also on a failed tracing attempt.
        parameters = module.parameters()  # type: ignore[no-untyped-call]
        try:
            return kernel.function(*arguments)
        finally:
            module.update(parameters)

    def report(self) -> dict[str, object]:
        return dict(mode=self.mode, modules=sorted(self.modules),
                    cache='process-local MLX compiled callables; no disk cache',
                    kernels=[dict(scope=scope, method=method, calls=kernel.calls,
                                  traces=kernel.traces, trace_seconds=kernel.trace_seconds,
                                  shapeless=kernel.shapeless)
                             for (_, scope, method), kernel in self._kernels.items()],
                    timing_scope='Python tracing only; excludes Metal compilation and execution')

    def numerical(self, module: Module, scope: str, name: str,
                  function: Callable[..., ArrayTree], arguments: tuple[ArrayTree, ...],
                  *, shapeless: bool = False) -> ArrayTree:
        """Cache a bounded transformed block with explicit parameter inputs.

        Unlike ``call``, this never captures mutable Module state. The caller
        supplies every parameter, including frozen weights, in ``arguments``.
        """
        if self.mode != 'global' and not self.enabled(scope):
            return function(*arguments)
        key = (id(module), scope, name)
        kernel = self._kernels.get(key)
        if kernel is None:
            kernel = _Kernel(function, shapeless=shapeless)

            def traced(*inputs: ArrayTree) -> ArrayTree:
                assert kernel is not None
                kernel.traces += 1
                started = time.perf_counter()
                try:
                    return function(*inputs)
                finally:
                    kernel.trace_seconds += time.perf_counter() - started

            kernel.function = mx.compile(traced, shapeless=shapeless)
            self._kernels[key] = kernel
        kernel.calls += 1
        return kernel.function(*arguments)


def configure_execution(module: Module, mode: str, modules: Iterable[str] = SCOPES) -> Compilation:
    """Configure once at setup; changing policy/precision discards old callables."""
    if mode not in ('off', 'modules', 'global'):
        raise ValueError('compile mode must be off, modules or global')
    selected = frozenset(modules)
    if selected - SCOPES:
        raise ValueError('compile modules must be selected from scene, trace, flow')
    execution = Compilation(cast(CompileMode, mode), selected)
    # Runtime objects must not become model parameters or checkpoint metadata.
    for _, child in module.named_modules():  # type: ignore[no-untyped-call]
        object.__setattr__(child, '_compile_execution', execution)
    return execution


def execution_for(module: Module) -> Compilation | None:
    value = getattr(module, '_compile_execution', None)
    return value if isinstance(value, Compilation) else None


def execute(module: Module, scope: str, method_name: str, *arguments: ArrayTree) -> ArrayTree:
    execution = execution_for(module)
    if execution is None:
        method = cast(Callable[..., ArrayTree], getattr(module, method_name))
        return method(*arguments)
    return execution.call(module, scope, method_name, arguments)

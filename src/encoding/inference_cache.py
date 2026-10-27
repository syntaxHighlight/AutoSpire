"""Optional guarded AOT artifacts for the existing inference compile boundaries."""

from __future__ import annotations

import fcntl
import hashlib
import inspect
import json
import logging
import os
import pickle
import platform
import sys
import threading
import uuid
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO, Iterator, Protocol, cast

import torch
from torch import Tensor, nn

LOGGER = logging.getLogger(__name__)
MAX_ARTIFACTS = 16
_STATS: Counter[str] = Counter()
_DISPATCH_LOCK = threading.RLock()
_CACHE_ERRORS = (OSError, EOFError, RuntimeError, ValueError, TypeError,
                 AttributeError, ImportError, AssertionError, pickle.PickleError)


class _Artifact[**P, R](Protocol):
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...
    def guard_check(self, *args: P.args, **kwargs: P.kwargs) -> bool: ...
    def save_compiled_function(self, path: str, *, external_data: dict[str, object]) -> object: ...


class _Factory[**P, R](Protocol):
    def aot_compile(self, inputs: tuple[tuple[object, ...], dict[str, object]]) -> _Artifact[P, R]: ...


class _Loader(Protocol):
    def __call__(self, stream: BinaryIO, *, f_globals: dict[str, object],
                 external_data: dict[str, object]) -> object: ...


class _CachedInference[**P, R]:
    def __init__(self, run: Callable[P, R]) -> None:
        self.run: Callable[P, R] | None = run

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        if self.run is None:
            raise RuntimeError('A serialized inference dispatcher is a guard snapshot; '
                               'reconfigure compilation on the live model before execution')
        return self.run(*args, **kwargs)

    def __getstate__(self) -> dict[str, object]:
        # Dynamo's AOT guard snapshots pickle the owner's other attributes.
        # Runtime dispatch state contains compiler locks and native guard managers,
        # which are not model state. Execution always uses the live external owner.
        return {'run': None}


def _as_artifact[**P, R](value: object) -> _Artifact[P, R]:
    # Keep runtime generic type parameters out of module-owned nested closures;
    # Dynamo serializes those closures while building AOT guards.
    return cast(_Artifact[P, R], value)


def _capture[**P, R](factory: _Factory[P, R], inputs: tuple[tuple[object, ...], dict[str, object]],
                     ) -> _Artifact[P, R]:
    # Normal Dynamo compilation consumes this restart signal itself. The
    # experimental AOT entry currently exposes it after specializing float inputs.
    from torch._dynamo.exc import TensorifyScalarRestartAnalysis

    for attempt in range(3):
        try:
            return factory.aot_compile(inputs)
        except TensorifyScalarRestartAnalysis as error:
            tracer = getattr(error, '_torch_dynamo_tracer_output', None)
            cleanup = getattr(tracer, '_cleanup_output_graph', None)
            if callable(cleanup):
                cleanup()
            if attempt == 2:
                raise
            _STATS['capture_restart'] += 1
    raise AssertionError('unreachable capture retry')


def get_inference_cache_stats() -> dict[str, int]:
    """Return process totals without exposing or retaining model instances."""
    return dict(_STATS)


def configure_inference_cache(module: nn.Module, directory: str | None) -> None:
    """Set a model-local directory before rebuilding its inference callables.

    None explicitly disables caching, including a legacy environment setting.
    The option is runtime state and does not enter the module state_dict.
    """
    if directory is not None and (not isinstance(directory, str) or not directory.strip()):
        raise ValueError('inference cache directory must be a nonempty string or None')
    setattr(module, '_inference_cache_directory', directory)


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=1)
def _source_version() -> str:
    # Function bodies can inline other modules. Invalidate across source edits,
    # once per process rather than hashing source or weights at every decision.
    root = Path(__file__).resolve().parents[1]
    files = sorted((*root.joinpath('encoding').glob('*.py'),
                    *root.joinpath('policy').glob('*.py')))
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _identity(function: Callable[..., object], device: torch.device) -> str:
    owner = getattr(function, '__self__', None)
    modules: list[object] = []
    if isinstance(owner, nn.Module):
        for name, module in owner.named_modules():
            constants = {key: value for key, value in vars(module).items()
                         if not key.startswith('_') and type(value) in (str, int, float, bool)}
            modules.append((name, type(module).__module__, type(module).__qualname__, constants))
        parameters = [(name, tuple(value.shape), tuple(value.stride()), str(value.dtype),
                       str(value.device), value.requires_grad)
                      for name, value in (*owner.named_parameters(), *owner.named_buffers())]
        modules.append(parameters)
    filename = inspect.getsourcefile(function)
    function_source = (hashlib.sha256(Path(filename).read_bytes()).hexdigest()
                       if filename else None)
    return _digest({
        'format': 1, 'torch': torch.__version__, 'torch_git': torch.version.git_version,
        'python': tuple(sys.version_info[:3]), 'platform': platform.platform(),
        # Conservatively keep artifacts local to a host, including on MPS where
        # a public stable GPU architecture identifier is not exposed by Torch.
        'host': platform.node(), 'machine': platform.machine(), 'device': str(device),
        'source': _source_version(), 'function_source': function_source,
        'function': (function.__module__, function.__qualname__), 'modules': modules,
        'mps_environment': {key: os.environ.get(key) for key in (
            'PYTORCH_MPS_PREFER_METAL', 'PYTORCH_MPS_FAST_MATH',
            'PYTORCH_ENABLE_MPS_FALLBACK', 'PYTORCH_MPS_HIGH_WATERMARK_RATIO',
            'PYTORCH_MPS_LOW_WATERMARK_RATIO')},
    })


def _metadata(value: object) -> object:
    if isinstance(value, Tensor):
        return ('tensor', tuple(min(size, 2) for size in value.shape), str(value.dtype),
                str(value.device), value.requires_grad, value.is_contiguous(),
                value.storage_offset(), torch.is_inference(value))
    if value is None or type(value) in (str, int, float, bool):
        return (type(value).__name__, value)
    if isinstance(value, (tuple, list)):
        return (type(value).__name__, tuple(_metadata(item) for item in value))
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _metadata(item) for key, item in value.items()}
    raise TypeError('AOT inference cache accepts tensor and scalar inputs only')


def _signature(args: tuple[object, ...], kwargs: dict[str, object], device: torch.device) -> str:
    return _digest((_metadata(args), _metadata(kwargs), torch.is_grad_enabled(),
                    torch.is_inference_mode_enabled(), torch.is_autocast_enabled(device.type),
                    str(torch.get_autocast_dtype(device.type)),
                    torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled()))


def _runtime_inputs(args: tuple[object, ...], kwargs: dict[str, object],
                    ) -> tuple[tuple[object, ...], dict[str, object]]:
    """Consume compiler-only dimension hints without mutating the caller tensors.

    Capture retains the marked tensors. Runtime uses equivalent alias views:
    AOT's serialized tensor guard snapshots currently omit mark_dynamic attrs.
    An unmarked runtime tensor satisfies the original marked guard as well as
    the restored guard; all shape, stride, dtype, and alias guards still run.
    """
    aliases: dict[int, Tensor] = {}

    def normalize(value: object) -> object:
        if isinstance(value, Tensor):
            if not hasattr(value, '_has_dynamo_dim_marking'):
                return value
            if id(value) not in aliases:
                aliases[id(value)] = value.view_as(value)
            return aliases[id(value)]
        if isinstance(value, tuple):
            return tuple(normalize(item) for item in value)
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        return value

    return tuple(normalize(item) for item in args), {key: normalize(item) for key, item in kwargs.items()}


def _matches(artifact: _Artifact[..., object], args: tuple[object, ...],
             kwargs: dict[str, object]) -> bool:
    return artifact.guard_check(*args, **kwargs)


@contextmanager
def _write_lock(directory: Path) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    with directory.joinpath('.lock').open('a+b') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def cached_inference_function[**P, R](function: Callable[P, R], fallback: Callable[P, R], *,
                                     device: torch.device,
                                     compiler: Callable[[Callable[P, R]], Callable[P, R]] | None = None,
                                     ) -> Callable[P, R]:
    """Use a configured model directory, falling back to the legacy environment.

    Artifacts contain Python code. Their guards remain enabled, and model
    parameters are external references to the current module, never saved weights.
    Unsupported Torch releases and cache failures retain normal torch.compile.
    """
    owner = getattr(function, '__self__', None)
    directory = getattr(owner, '_inference_cache_directory',
                        os.environ.get('AUTOSPIRE_INFERENCE_CACHE_DIR'))
    loader_value: object = getattr(torch.compiler, 'load_compiled_function', None)
    if not directory or not callable(loader_value) or not callable(getattr(fallback, 'aot_compile', None)):
        return fallback
    # A closure avoids AOT's unbound-signature handling for custom bound methods.
    # Its globals also stay small instead of serializing the policy module globals.
    def invoke(*args: P.args, **kwargs: P.kwargs) -> R:
        return function(*args, **kwargs)

    # Torch dynamically attaches the experimental AOT methods to compiled callables.
    # aot_compile mutates the compiled wrapper's guard hooks. Keep that wrapper
    # separate so an AOT failure cannot weaken normal torch.compile guards.
    factory = cast(_Factory[P, R], compiler(invoke) if compiler is not None else fallback)
    loader = cast(_Loader, loader_value)
    if not isinstance(owner, nn.Module):
        # All production boundaries are module methods. A free closure may hide
        # tensors/modules that cannot safely be rebound through external_data.
        return fallback
    external: dict[str, object] = {'owner': owner}
    function_globals: dict[str, object] = globals()
    root = Path(directory).expanduser()
    path: Path | None = None
    pending: dict[str, list[Path]] = {}
    artifacts: dict[str, list[_Artifact[P, R]]] = {}
    disabled = False

    def report(operation: str, error: BaseException) -> None:
        _STATS[operation + '_error'] += 1
        LOGGER.warning('Inference AOT cache %s failed for %s: %s',
                       operation, function.__qualname__, error)
        LOGGER.debug('Inference AOT cache failure traceback', exc_info=True)

    def selected(call_args: tuple[object, ...], call_kwargs: dict[str, object], /,
                 *args: P.args, **kwargs: P.kwargs) -> _Artifact[P, R] | None:
        nonlocal path, disabled
        if disabled:
            return None
        try:
            signature = _signature(args, kwargs, device)
            if path is None:
                path = root / _identity(function, device)
            if signature not in pending:
                pending[signature] = sorted(path.glob(signature + '-*.aot'))[:MAX_ARTIFACTS]
        except _CACHE_ERRORS as error:
            report('identity', error)
            disabled = True
            return None
        for artifact in tuple(artifacts.get(signature, ())):
            try:
                if _matches(artifact, call_args, call_kwargs):
                    _STATS['memory_hit'] += 1
                    return artifact
            except _CACHE_ERRORS as error:
                report('guard', error)
                artifacts[signature] = [candidate for candidate in artifacts[signature]
                                        if candidate is not artifact]
        while pending[signature]:
            filename = pending[signature].pop(0)
            try:
                with filename.open('rb') as stream:
                    value = loader(stream, f_globals=function_globals, external_data=external)
                if not callable(value) or not callable(getattr(value, 'guard_check', None)):
                    raise TypeError('invalid cached AOT callable')
                artifact = _as_artifact(value)
                _STATS['loaded'] += 1
                matches = _matches(artifact, call_args, call_kwargs)
                artifacts.setdefault(signature, []).append(artifact)
                if matches:
                    _STATS['disk_hit'] += 1
                    return artifact
            except _CACHE_ERRORS as error:
                report('load', error)
        if sum(map(len, artifacts.values())) >= MAX_ARTIFACTS:
            _STATS['limit_fallback'] += 1
            return None
        try:
            # The lock prevents concurrent builders exceeding the per-entry cap;
            # Torch's save method atomically replaces its output file.
            with _write_lock(path):
                if sum(1 for _ in path.glob('*.aot')) >= MAX_ARTIFACTS:
                    _STATS['limit_fallback'] += 1
                    return None
                artifact = _capture(factory, (args, kwargs))
                if not _matches(artifact, call_args, call_kwargs):
                    raise RuntimeError('new AOT artifact rejected its capture inputs')
                artifacts.setdefault(signature, []).append(artifact)
                _STATS['compiled'] += 1
                filename = path / (signature + '-' + uuid.uuid4().hex + '.aot')
                try:
                    artifact.save_compiled_function(str(filename), external_data=external)
                    _STATS['saved'] += 1
                except _CACHE_ERRORS as error:
                    report('save', error)
                return artifact
        except _CACHE_ERRORS as error:
            report('compile', error)
            disabled = True
            return None

    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        if torch.is_grad_enabled():
            return fallback(*args, **kwargs)
        # A global lock stays outside module-owned callable closures, which AOT
        # may serialize while capturing modules with other inference wrappers.
        call_args, call_kwargs = _runtime_inputs(args, kwargs)
        with _DISPATCH_LOCK:
            artifact = selected(call_args, call_kwargs, *args, **kwargs)
        if artifact is None:
            _STATS['fallback'] += 1
            return fallback(*args, **kwargs)
        # Execution failures are model/runtime errors; never hide or retry them.
        execute: Callable[..., R] = artifact
        return execute(*call_args, **call_kwargs)

    return _CachedInference(run)

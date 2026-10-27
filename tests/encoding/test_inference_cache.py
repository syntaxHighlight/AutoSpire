"""Guarded cache dispatch, persistence, and failure boundaries without a GPU."""

import json
import os
import pickle
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import pytest
import torch
from torch import Tensor, nn

import encoding.inference_cache as cache
from encoding.compilation import compile_inference_function


class _Model(nn.Module):
    def __init__(self, weight: float = 2.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(weight))
        self.extra_configuration: int = 0

    def forward(self, value: Tensor) -> Tensor:
        return value * self.weight


class _Saved:
    def __init__(self, model: _Model, size: int) -> None:
        self.model = model
        self.size = size
        self.fail_execution = False
        self.fail_guard = False

    def guard_check(self, value: Tensor) -> bool:
        if self.fail_guard:
            raise RuntimeError('broken serialized guard')
        return min(value.shape[0], 2) == self.size

    def __call__(self, value: Tensor) -> Tensor:
        if self.fail_execution:
            raise RuntimeError('real execution failed')
        assert self.guard_check(value)
        return self.model.forward(value)

    def save_compiled_function(self, path: str, *, external_data: dict[str, object]) -> None:
        assert external_data['owner'] is self.model
        Path(path).write_text(json.dumps({'size': self.size}))


class _Compiled:
    def __init__(self, model: _Model) -> None:
        self.model = model
        self.builds = 0
        self.calls = 0
        self.fail_compile = False
        self.saved: list[_Saved] = []

    def __call__(self, value: Tensor) -> Tensor:
        self.calls += 1
        return self.model.forward(value)

    def aot_compile(self, inputs: tuple[tuple[object, ...], dict[str, object]]) -> _Saved:
        self.builds += 1
        if self.fail_compile:
            raise RuntimeError('unsupported AOT')
        value = inputs[0][0]
        assert isinstance(value, Tensor)
        result = _Saved(self.model, min(value.shape[0], 2))
        self.saved.append(result)
        return result


def _load(stream: BinaryIO, *, f_globals: dict[str, object],
          external_data: dict[str, object]) -> _Saved:
    raw = json.loads(stream.read())
    model = external_data['owner']
    assert isinstance(model, _Model)
    return _Saved(model, int(raw['size']))


@pytest.fixture
def enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv('AUTOSPIRE_INFERENCE_CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(torch.compiler, 'load_compiled_function', _load)
    monkeypatch.setattr(cache, '_STATS', Counter())
    return tmp_path


def test_model_configuration_is_local_and_none_overrides_environment(enabled: Path) -> None:
    first, second, disabled = _Model(2.0), _Model(8.0), _Model(4.0)
    original_keys = tuple(first.state_dict())
    first_directory, second_directory = enabled / 'first', enabled / 'second'
    cache.configure_inference_cache(first, str(first_directory))
    cache.configure_inference_cache(second, str(second_directory))
    cache.configure_inference_cache(disabled, None)
    fallbacks = [_Compiled(model) for model in (first, second, disabled)]
    runs = [cache.cached_inference_function(model.forward, fallback, device=torch.device('cpu'))
            for model, fallback in zip((first, second, disabled), fallbacks, strict=True)]
    with torch.no_grad():
        for run, expected in zip(runs, (2.0, 8.0, 4.0), strict=True):
            torch.testing.assert_close(run(torch.ones(2)), torch.full((2,), expected))
    assert tuple(first.state_dict()) == original_keys
    assert len(list(first_directory.rglob('*.aot'))) == 1
    assert len(list(second_directory.rglob('*.aot'))) == 1
    assert fallbacks[-1].calls == 1 and fallbacks[-1].builds == 0
    assert os.environ['AUTOSPIRE_INFERENCE_CACHE_DIR'] == str(enabled)


def test_cache_reuses_dynamic_sizes_and_rebinds_current_weights(enabled: Path) -> None:
    first = _Model()
    fallback = _Compiled(first)
    run = cache.cached_inference_function(first.forward, fallback, device=torch.device('cpu'))
    with torch.no_grad():
        torch.testing.assert_close(run(torch.ones(2)), torch.full((2,), 2.0))
        torch.testing.assert_close(run(torch.ones(7)), torch.full((7,), 2.0))
        first.weight.fill_(3.0)
        torch.testing.assert_close(run(torch.ones(4)), torch.full((4,), 3.0))
    assert fallback.builds == 1 and fallback.calls == 0
    assert len(list(enabled.rglob('*.aot'))) == 1
    second = _Model(8.0)
    other = _Compiled(second)
    loaded = cache.cached_inference_function(second.forward, other, device=torch.device('cpu'))
    with torch.no_grad():
        torch.testing.assert_close(loaded(torch.ones(5)), torch.full((5,), 8.0))
    assert other.builds == other.calls == 0
    assert cache.get_inference_cache_stats()['disk_hit'] == 1


def test_cache_never_catches_or_retries_execution_errors(enabled: Path) -> None:
    model = _Model()
    fallback = _Compiled(model)
    run = cache.cached_inference_function(model.forward, fallback, device=torch.device('cpu'))
    with torch.no_grad():
        run(torch.ones(2))
        fallback.saved[0].fail_execution = True
        with pytest.raises(RuntimeError, match='real execution failed'):
            run(torch.ones(2))
    assert fallback.calls == 0


def test_new_shapes_build_separate_artifacts_and_limit_falls_back(
    enabled: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cache, 'MAX_ARTIFACTS', 2)
    model = _Model()
    fallback = _Compiled(model)
    run = cache.cached_inference_function(model.forward, fallback, device=torch.device('cpu'))
    with torch.no_grad():
        for size in (0, 1, 2, 3):
            torch.testing.assert_close(run(torch.ones(size)), model(torch.ones(size)))
    assert fallback.builds == 2 and fallback.calls == 2
    assert len(list(enabled.rglob('*.aot'))) == 2


def test_corrupt_artifact_is_ignored_and_rebuilt(enabled: Path) -> None:
    model = _Model()
    first = _Compiled(model)
    with torch.no_grad():
        cache.cached_inference_function(model.forward, first, device=torch.device('cpu'))(torch.ones(2))
    artifact, = enabled.rglob('*.aot')
    artifact.write_bytes(b'not a cache artifact')
    other = _Compiled(model)
    run = cache.cached_inference_function(model.forward, other, device=torch.device('cpu'))
    with torch.no_grad():
        torch.testing.assert_close(run(torch.ones(2)), model(torch.ones(2)))
    assert other.builds == 1
    assert cache.get_inference_cache_stats()['load_error'] == 1


def test_aot_failure_disables_retries_and_uses_normal_compilation(enabled: Path) -> None:
    model = _Model()
    fallback = _Compiled(model)
    fallback.fail_compile = True
    run = cache.cached_inference_function(model.forward, fallback, device=torch.device('cpu'))
    with torch.no_grad():
        run(torch.ones(2))
        run(torch.ones(2))
    assert fallback.builds == 1 and fallback.calls == 2


def test_opt_in_and_api_capability_are_required(
    enabled: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _Model()
    fallback = _Compiled(model)
    monkeypatch.delenv('AUTOSPIRE_INFERENCE_CACHE_DIR')
    assert cache.cached_inference_function(model.forward, fallback, device=torch.device('cpu')) is fallback
    monkeypatch.setenv('AUTOSPIRE_INFERENCE_CACHE_DIR', str(enabled))
    monkeypatch.setattr(torch.compiler, 'load_compiled_function', None)
    assert cache.cached_inference_function(model.forward, fallback, device=torch.device('cpu')) is fallback


def test_module_configuration_and_source_version_isolate_artifacts(
    enabled: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _Model()
    first = _Compiled(model)
    with torch.no_grad():
        cache.cached_inference_function(model.forward, first, device=torch.device('cpu'))(torch.ones(2))
    model.extra_configuration = 4
    other = _Compiled(model)
    with torch.no_grad():
        cache.cached_inference_function(model.forward, other, device=torch.device('cpu'))(torch.ones(2))
    assert other.builds == 1
    monkeypatch.setattr(cache, '_source_version', lambda: 'changed sources')
    last = _Compiled(model)
    with torch.no_grad():
        cache.cached_inference_function(model.forward, last, device=torch.device('cpu'))(torch.ones(2))
    assert last.builds == 1
    assert len(list(enabled.iterdir())) == 3


def test_grad_enabled_calls_keep_normal_compilation_path(enabled: Path) -> None:
    model = _Model()
    fallback = _Compiled(model)
    run = cache.cached_inference_function(model.forward, fallback, device=torch.device('cpu'))
    gradients = torch.autograd.grad(run(torch.ones(2)).sum(), (model.weight,))
    assert fallback.calls == 1 and fallback.builds == 0
    assert gradients[0].item() == 2


class _Linear(nn.Linear):
    _cached_inference: Callable[[Tensor], Tensor]


def test_real_aot_roundtrip_with_cache_callable_attached_to_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AOT guard serialization sees other cached entry points on the owner."""
    if not hasattr(torch.compiler, 'load_compiled_function'):
        pytest.skip('AOT function persistence requires a newer PyTorch')
    monkeypatch.setenv('AUTOSPIRE_INFERENCE_CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(cache, '_STATS', Counter())
    first = _Linear(4, 4).eval()
    first._cached_inference = compile_inference_function(first.forward, device=torch.device('cpu'))
    inputs = torch.randn(2, 4)
    torch._dynamo.mark_dynamic(inputs, [0])
    with torch.no_grad():
        torch.testing.assert_close(first._cached_inference(inputs), first(inputs))
    assert cache.get_inference_cache_stats().get('saved') == 1
    second = _Linear(4, 4).eval()
    second._cached_inference = compile_inference_function(second.forward, device=torch.device('cpu'))
    other_inputs = torch.randn(5, 4)
    torch._dynamo.mark_dynamic(other_inputs, [0])
    with torch.no_grad():
        torch.testing.assert_close(second._cached_inference(other_inputs), second(other_inputs))
        second.weight.mul_(0.5)
        torch.testing.assert_close(second._cached_inference(other_inputs), second(other_inputs))
    assert cache.get_inference_cache_stats().get('disk_hit') == 1
    assert cache.get_inference_cache_stats().get('compiled') == 1
    assert getattr(inputs, '_dynamo_dynamic_indices') == {0}


@pytest.mark.parametrize('runtime_inference', [False, True])
@pytest.mark.parametrize('created_inference', [False, True])
@pytest.mark.parametrize('requires_grad', [False, True])
def test_runtime_hint_views_preserve_metadata_and_nested_aliases(
    runtime_inference: bool, created_inference: bool, requires_grad: bool,
) -> None:
    with torch.inference_mode(created_inference):
        base = torch.randn(3, 4, requires_grad=requires_grad)
        value = base[1:, ::2]
        untouched = torch.randn(2, 4)
    torch._dynamo.mark_dynamic(value, [0])
    expected = (value.shape, value.stride(), value.storage_offset(), value.dtype,
                value.device, value.requires_grad, torch.is_inference(value))
    with torch.inference_mode(runtime_inference):
        args, kwargs = cache._runtime_inputs((value, (value,), untouched), {'value': value})
    alias = args[0]
    assert isinstance(alias, Tensor)
    observed = (alias.shape, alias.stride(), alias.storage_offset(), alias.dtype,
                alias.device, alias.requires_grad, torch.is_inference(alias))
    assert expected == observed
    assert alias.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
    assert isinstance(args[1], tuple) and args[1][0] is alias
    assert kwargs['value'] is alias and args[2] is untouched
    assert not hasattr(alias, '_has_dynamo_dim_marking')
    assert getattr(value, '_dynamo_dynamic_indices') == {0}


@pytest.mark.parametrize('batch', [1, 2])
@pytest.mark.parametrize('inference', [False, True])
def test_runtime_hint_views_preserve_empty_object_axes(batch: int, inference: bool) -> None:
    with torch.inference_mode(inference):
        empty = torch.randn(batch, 8, 2, 16)[:, :, 1:1]
        torch._dynamo.mark_dynamic(empty, [0])
        args, _ = cache._runtime_inputs((empty,), {})
    alias = args[0]
    assert isinstance(alias, Tensor)
    assert alias.shape == empty.shape == (batch, 8, 0, 16)
    assert alias.stride() == empty.stride()
    assert alias.storage_offset() == empty.storage_offset()
    assert torch.is_inference(alias) == torch.is_inference(empty)
    assert not hasattr(alias, '_has_dynamo_dim_marking')
    assert getattr(empty, '_dynamo_dynamic_indices') == {0}


def test_serialized_dispatcher_is_explicitly_nonexecutable(enabled: Path) -> None:
    model = _Model()
    run = cache.cached_inference_function(model.forward, _Compiled(model), device=torch.device('cpu'))
    snapshot = pickle.loads(pickle.dumps(run))
    with pytest.raises(RuntimeError, match='guard snapshot'):
        snapshot(torch.ones(2))
    with torch.no_grad():
        torch.testing.assert_close(run(torch.ones(2)), model.forward(torch.ones(2)))


def test_unusable_memory_guard_is_discarded_without_retrying_execution(enabled: Path) -> None:
    model = _Model()
    fallback = _Compiled(model)
    run = cache.cached_inference_function(model.forward, fallback, device=torch.device('cpu'))
    with torch.no_grad():
        run(torch.ones(2))
        fallback.saved[0].fail_guard = True
        run(torch.ones(2))
        run(torch.ones(2))
    assert fallback.builds == 2 and fallback.calls == 0
    assert cache.get_inference_cache_stats().get('guard_error') == 1


def test_loaded_broken_guard_is_never_retained_in_memory(
    enabled: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _Model()
    first = _Compiled(model)
    with torch.no_grad():
        cache.cached_inference_function(model.forward, first, device=torch.device('cpu'))(torch.ones(2))

    def load_broken(stream: BinaryIO, *, f_globals: dict[str, object],
                    external_data: dict[str, object]) -> _Saved:
        value = _load(stream, f_globals=f_globals, external_data=external_data)
        value.fail_guard = True
        return value

    monkeypatch.setattr(torch.compiler, 'load_compiled_function', load_broken)
    second = _Compiled(model)
    run = cache.cached_inference_function(model.forward, second, device=torch.device('cpu'))
    with torch.no_grad():
        run(torch.ones(2))
        run(torch.ones(2))
    assert second.builds == 1 and second.calls == 0
    assert cache.get_inference_cache_stats().get('load_error') == 1


def test_only_tensorify_analysis_restart_is_retried(enabled: Path) -> None:
    from torch._dynamo.exc import TensorifyScalarRestartAnalysis

    class Restarting(_Compiled):
        remaining = 1

        def aot_compile(self, inputs: tuple[tuple[object, ...], dict[str, object]]) -> _Saved:
            if self.remaining:
                self.remaining -= 1
                raise TensorifyScalarRestartAnalysis
            return super().aot_compile(inputs)

    model = _Model()
    fallback = Restarting(model)
    run = cache.cached_inference_function(model.forward, fallback, device=torch.device('cpu'))
    with torch.no_grad():
        torch.testing.assert_close(run(torch.ones(2)), model.forward(torch.ones(2)))
    assert cache.get_inference_cache_stats().get('capture_restart') == 1
    assert fallback.builds == 1 and fallback.calls == 0


def test_tensorify_analysis_retry_limit_retains_normal_compilation(enabled: Path) -> None:
    from torch._dynamo.exc import TensorifyScalarRestartAnalysis

    class Restarting(_Compiled):
        def aot_compile(self, inputs: tuple[tuple[object, ...], dict[str, object]]) -> _Saved:
            self.builds += 1
            raise TensorifyScalarRestartAnalysis

    model = _Model()
    fallback = Restarting(model)
    run = cache.cached_inference_function(model.forward, fallback, device=torch.device('cpu'))
    with torch.no_grad():
        run(torch.ones(2))
        run(torch.ones(2))
    assert fallback.builds == 3 and fallback.calls == 2

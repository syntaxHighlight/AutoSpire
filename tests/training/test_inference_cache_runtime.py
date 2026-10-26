"""Configured AOT caching remains attached to each model's compile owners."""

from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from encoding.inference_cache import _CachedInference
from tests.policy.test_inference_decode import _case
from training.config import parse_args
from training.model_setup import configure_model_runtime


def test_runtime_installs_model_local_cache_and_null_disables_legacy_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable_capture(inputs: object) -> None:
        raise AssertionError('configuration should not compile a graph')

    def compile_stage[**P, R](function: Callable[P, R], **options: object) -> Callable[P, R]:
        def compiled(*args: P.args, **kwargs: P.kwargs) -> R:
            return function(*args, **kwargs)
        setattr(compiled, 'aot_compile', unavailable_capture)
        return compiled

    monkeypatch.setenv('AUTOSPIRE_INFERENCE_CACHE_DIR', str(tmp_path / 'legacy'))
    monkeypatch.setattr(torch, 'compile', compile_stage)
    first, _ = _case()
    second, _ = _case()
    args = parse_args(['--set', f'data.dataset={tmp_path}', '--set',
                       'runtime.compile_targets=[scene, action_encoder, query_head]',
                       '--set', f'runtime.inference_cache_directory={tmp_path / "configured"}'])
    configure_model_runtime(first, args)
    assert isinstance(first.scene._compiled_inference, _CachedInference)
    assert isinstance(first.action_encoder._compiled_inference_stack, _CachedInference)
    assert isinstance(first.action_head._inference_prepare, _CachedInference)
    # Changing a backend rebuilds compiled closures and must retain model options.
    first.scene.set_attention_backend('sdpa')
    assert isinstance(first.scene._compiled_inference, _CachedInference)
    disabled = parse_args(['--set', f'data.dataset={tmp_path}', '--set',
                           'runtime.compile_targets=[scene, action_encoder, query_head]'])
    configure_model_runtime(second, disabled)
    assert not isinstance(second.scene._compiled_inference, _CachedInference)
    assert not isinstance(second.action_encoder._compiled_inference_stack, _CachedInference)
    assert not isinstance(second.action_head._inference_prepare, _CachedInference)
    assert isinstance(first.action_head._inference_prepare, _CachedInference)

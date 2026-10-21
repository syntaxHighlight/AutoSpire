"""Ephemeral per-loop KV caches agree with full-prefix Trace evaluation."""

from collections.abc import Callable

import pytest
import torch
from torch import Tensor, nn
from transformers.cache_utils import DynamicLayer

from game.observation import ProtocolError
from policy.trace_backbone import TraceBackbone, TraceCache, trace_backbone_config


def _model(loops: int = 1, max_tokens: int = 32) -> TraceBackbone:
    torch.set_num_threads(2)
    return TraceBackbone(dimension=16, heads=2, layers=2, loops=loops,
                         max_tokens=max_tokens).eval()


def _full(model: TraceBackbone, inputs: Tensor) -> Tensor:
    padding = torch.zeros(inputs.shape[:2], dtype=torch.bool, device=inputs.device)
    output = model(inputs, padding)
    assert isinstance(output, Tensor)
    return output


@pytest.mark.parametrize('loops', [1, 3])
@pytest.mark.parametrize('chunks', [(1,) * 9, (3, 2, 4)])
def test_cached_single_and_multiple_token_appends_match_full_prefix(
    loops: int, chunks: tuple[int, ...],
) -> None:
    torch.manual_seed(51)
    model = _model(loops)
    inputs = torch.randn(1, sum(chunks), 16)
    head = torch.randn(16, 7)
    with torch.no_grad():
        cache = model.new_cache()
        stop = 0
        for count in chunks:
            actual = model.incremental(inputs[:, stop:stop + count], cache)
            stop += count
            expected = _full(model, inputs[:, :stop])[:, -count:]
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(actual @ head, expected @ head, atol=4e-6, rtol=1e-5)
            assert cache.length == stop
            assert all(c.get_seq_length(i) == stop for c in cache._loops for i in range(2))
        assert len(cache._loops) == loops
        assert len({id(c) for c in cache._loops}) == loops
        keys = []
        for loop_cache in cache._loops:
            for layer in loop_cache.layers:
                assert isinstance(layer, DynamicLayer)
                keys.append(layer.keys)
        assert len({id(key) for key in keys}) == loops * 2
        assert not actual.requires_grad


@pytest.mark.parametrize('loops', [1, 3])
def test_crop_retains_absolute_prefix_and_supports_zero_then_branching(loops: int) -> None:
    torch.manual_seed(53)
    model = _model(loops)
    original, branch = torch.randn(1, 7, 16), torch.randn(1, 5, 16)
    with torch.no_grad():
        cache = model.new_cache()
        model.incremental(original, cache)
        cache.crop(3)
        assert cache.length == 3
        actual = model.incremental(branch, cache)
        expected = _full(model, torch.cat((original[:, :3], branch), dim=1))[:, 3:]
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        cache.crop(cache.length)
        assert cache.length == 8
        cache.crop(0)
        assert cache.length == 0
        assert all(c.get_seq_length(i) == 0 for c in cache._loops for i in range(2))
        restarted = model.incremental(branch[:, :2], cache)
        torch.testing.assert_close(restarted, _full(model, branch[:, :2]), atol=1e-6, rtol=1e-5)
        for length in (-1, 3, True):
            with pytest.raises(ProtocolError, match='retained prefix length'):
                cache.crop(length)


def test_cache_rejects_training_grad_mode_and_cross_model_reuse() -> None:
    model = _model()
    inputs = torch.randn(1, 1, 16)
    with pytest.raises(ProtocolError, match='gradients'):
        model.new_cache()
    with torch.no_grad():
        cache = model.new_cache()
    with pytest.raises(ProtocolError, match='gradients'):
        model.incremental(inputs, cache)
    with torch.no_grad():
        model.train()
        with pytest.raises(ProtocolError, match='eval mode'):
            model.new_cache()
        with pytest.raises(ProtocolError, match='eval mode'):
            model.incremental(inputs, cache)
        model.eval()
        with pytest.raises(ProtocolError, match='another backbone'):
            _model().incremental(inputs, cache)


def _change_weight(model: TraceBackbone) -> None:
    next(model.parameters()).add_(1)


def _reload(model: TraceBackbone) -> None:
    model.load_state_dict(model.state_dict())


def _change_dtype(model: TraceBackbone) -> None:
    model.double()


def _change_loops(model: TraceBackbone) -> None:
    model.loops += 1


def _replace_weight(model: TraceBackbone) -> None:
    model.norm.weight = nn.Parameter(model.norm.weight.clone())


@pytest.mark.parametrize('change', [_change_weight, _reload, _change_dtype,
                                   _change_loops, _replace_weight])
def test_cache_rejects_changed_model_versions(change: Callable[[TraceBackbone], None]) -> None:
    model = _model(3)
    inputs = torch.randn(1, 2, 16)
    with torch.no_grad():
        cache = model.new_cache()
        model.incremental(inputs, cache)
        change(model)
        with pytest.raises(ProtocolError, match='stale Trace cache'):
            model.incremental(inputs, cache)
    assert cache.length == 2


@pytest.mark.parametrize('shape', [(1, 16), (2, 1, 16), (1, 0, 16), (1, 1, 15)])
def test_cache_accepts_only_nonempty_unpadded_single_trajectory_inputs(
    shape: tuple[int, ...],
) -> None:
    model = _model()
    with torch.no_grad():
        cache = model.new_cache()
        with pytest.raises(ProtocolError, match='nonempty unpadded'):
            model.incremental(torch.zeros(shape), cache)
        assert cache.length == 0


def test_cache_rejects_input_dtype_device_and_resource_overflow_without_mutation() -> None:
    model = _model(max_tokens=3)
    with torch.no_grad():
        cache = model.new_cache()
        for inputs in (torch.zeros(1, 1, 16, dtype=torch.float64),
                       torch.empty(1, 1, 16, device='meta')):
            with pytest.raises(ProtocolError, match='device and dtype'):
                model.incremental(inputs, cache)
        model.incremental(torch.randn(1, 3, 16), cache)
        with pytest.raises(ProtocolError, match='resource limit'):
            model.incremental(torch.randn(1, 1, 16), cache)
        assert cache.length == 3


@pytest.mark.parametrize('failed_loop', [1, 2, 3])
def test_failed_append_rolls_every_loop_and_layer_back_to_committed_prefix(
    failed_loop: int,
) -> None:
    model = _model(3)
    inputs = torch.randn(1, 3, 16)
    with torch.no_grad():
        cache = model.new_cache()
        model.incremental(inputs[:, :2], cache)
        calls = 0

        def fail(module: nn.Module, args: tuple[object, ...], output: object) -> None:
            nonlocal calls
            calls += 1
            if calls == failed_loop:
                raise RuntimeError('failed layer')

        # Fail after KV mutation, including after earlier loops have finished.
        hook = model.layers[1].register_forward_hook(fail)
        try:
            with pytest.raises(RuntimeError, match='failed layer'):
                model.incremental(inputs[:, 2:], cache)
        finally:
            hook.remove()
        assert all(c.get_seq_length(i) == 2 for c in cache._loops for i in range(2))
        actual = model.incremental(inputs[:, 2:], cache)
        torch.testing.assert_close(actual, _full(model, inputs)[:, 2:], atol=1e-6, rtol=1e-5)


def test_cache_is_not_registered_or_serialized_and_full_forward_stays_stateless() -> None:
    model = _model(3)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    inputs = torch.randn(1, 3, 16)
    with torch.no_grad():
        cache = model.new_cache()
        model.incremental(inputs, cache)
        _full(model, inputs)
        assert cache.length == 3
    assert not any(isinstance(value, TraceCache) for value in vars(model).values())
    after = model.state_dict()
    assert before.keys() == after.keys()
    for name, value in before.items():
        torch.testing.assert_close(value, after[name], rtol=0, atol=0)
    assert trace_backbone_config()['use_cache'] is False


@pytest.mark.parametrize('device', ['cpu', 'mps'])
def test_autocast_cache_accepts_master_and_compute_dtype_residuals(device: str) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    torch.manual_seed(59)
    model = _model(loops=2).to(device)
    # Autocast does not cast residual inputs to the compute dtype. Scene and
    # Action encoders may therefore legitimately supply either FP32 or BF16.
    scene = torch.randn(1, 2, 16, device=device)
    action = torch.randn(1, 1, 16, device=device, dtype=torch.bfloat16)
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
        cache = model.new_cache()
        actual_scene = model.incremental(scene, cache)
        torch.testing.assert_close(actual_scene, _full(model, scene), atol=0.02, rtol=0.02)
        actual_action = model.incremental(action, cache)
        expected = _full(model, torch.cat((scene, action), dim=1))[:, -1:]
        torch.testing.assert_close(actual_action, expected, atol=0.02, rtol=0.02)
        with pytest.raises(ProtocolError, match='device and dtype'):
            model.incremental(scene.to(dtype=torch.float16), cache)
        assert cache.length == 3
    with torch.no_grad(), pytest.raises(ProtocolError, match='stale Trace cache'):
        model.incremental(scene, cache)

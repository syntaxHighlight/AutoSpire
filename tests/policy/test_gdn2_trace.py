"""GDN-2 Trace training and transactional online state share one causal definition."""

import pytest
import torch
from torch import Tensor, nn

from game.observation import ProtocolError
from policy.gdn2_trace import GDN2TraceBackbone


def _model(loops: int = 1, *, max_tokens: int = 32) -> GDN2TraceBackbone:
    torch.set_num_threads(2)
    return GDN2TraceBackbone(dimension=16, heads=3, layers=2, loops=loops,
                             max_tokens=max_tokens, key_dimension=5, value_dimension=7,
                             chunk_size=4).eval()


def _full(model: GDN2TraceBackbone, inputs: Tensor) -> Tensor:
    output = model(inputs, torch.zeros(inputs.shape[:2], dtype=torch.bool, device=inputs.device))
    assert isinstance(output, Tensor)
    return output


@pytest.mark.parametrize('loops', [1, 3])
@pytest.mark.parametrize('chunks', [(1,) * 9, (3, 2, 4)])
def test_incremental_appends_match_full_causal_sequence(
    loops: int, chunks: tuple[int, ...],
) -> None:
    torch.manual_seed(701)
    model = _model(loops)
    inputs = torch.randn(1, sum(chunks), 16)
    with torch.no_grad():
        cache = model.new_cache()
        outputs = []
        start = 0
        for count in chunks:
            outputs.append(model.incremental(inputs[:, start:start + count], cache))
            start += count
            assert cache.length == start
        torch.testing.assert_close(torch.cat(outputs, dim=1), _full(model, inputs),
                                   atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize('loops', [1, 3])
def test_crop_rebuilds_arbitrary_prefix_before_branching_and_can_restart(loops: int) -> None:
    torch.manual_seed(703)
    model = _model(loops)
    original, branch = torch.randn(1, 7, 16), torch.randn(1, 5, 16)
    with torch.no_grad():
        cache = model.new_cache()
        model.incremental(original[:, :2], cache)
        model.incremental(original[:, 2:], cache)
        cache.crop(3)
        assert cache.length == 3
        actual = model.incremental(branch, cache)
        expected = _full(model, torch.cat((original[:, :3], branch), dim=1))[:, 3:]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        cache.crop(cache.length)
        assert cache.length == 8
        cache.crop(0)
        assert cache.length == 0
        restarted = model.incremental(branch[:, :2], cache)
        torch.testing.assert_close(restarted, _full(model, branch[:, :2]), atol=1e-5, rtol=1e-4)
        for length in (-1, 3, True):
            with pytest.raises(ProtocolError, match='retained prefix length'):
                cache.crop(length)


def test_games_are_isolated_and_retained_inputs_do_not_alias_the_callers_storage() -> None:
    torch.manual_seed(705)
    model = _model(3)
    original = torch.randn(1, 5, 16)
    expected_prefix = original[:, :2].clone()
    branch = torch.randn(1, 2, 16)
    with torch.no_grad():
        first, second = model.new_cache(), model.new_cache()
        model.incremental(original, first)
        original.zero_()
        unrelated = model.incremental(branch, second)
        torch.testing.assert_close(unrelated, _full(model, branch), atol=1e-5, rtol=1e-4)
        first.crop(2)
        actual = model.incremental(branch, first)
        expected = _full(model, torch.cat((expected_prefix, branch), dim=1))[:, 2:]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        assert second.length == 2


@pytest.mark.parametrize('failed_loop', [1, 2, 3])
def test_failed_append_preserves_committed_history_across_all_layers_and_loops(
    failed_loop: int,
) -> None:
    torch.manual_seed(707)
    model = _model(3)
    inputs = torch.randn(1, 5, 16)
    with torch.no_grad():
        cache = model.new_cache()
        model.incremental(inputs[:, :3], cache)
        calls = 0

        def fail(module: nn.Module, args: tuple[object, ...], output: object) -> None:
            nonlocal calls
            calls += 1
            if calls == failed_loop:
                raise RuntimeError('failed layer')

        hook = model.layers[1].register_forward_hook(fail)
        try:
            with pytest.raises(RuntimeError, match='failed layer'):
                model.incremental(inputs[:, 3:], cache)
        finally:
            hook.remove()
        assert cache.length == 3
        actual = model.incremental(inputs[:, 3:], cache)
        torch.testing.assert_close(actual, _full(model, inputs)[:, 3:], atol=1e-5, rtol=1e-4)


def test_failed_crop_replay_preserves_original_committed_history() -> None:
    torch.manual_seed(709)
    model = _model(2)
    inputs = torch.randn(1, 7, 16)
    with torch.no_grad():
        cache = model.new_cache()
        model.incremental(inputs[:, :5], cache)

        def fail(module: nn.Module, args: tuple[object, ...], output: object) -> None:
            raise RuntimeError('failed normalization')

        hook = model.norm.register_forward_hook(fail)
        try:
            with pytest.raises(RuntimeError, match='failed normalization'):
                cache.crop(2)
        finally:
            hook.remove()
        assert cache.length == 5
        actual = model.incremental(inputs[:, 5:], cache)
        torch.testing.assert_close(actual, _full(model, inputs)[:, 5:], atol=1e-5, rtol=1e-4)


def test_cache_requires_owned_eval_history_with_gradients_disabled() -> None:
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
        model.eval()
        with pytest.raises(ProtocolError, match='another backbone'):
            _model().incremental(inputs, cache)


@pytest.mark.parametrize('change', ['weights', 'reload', 'dtype', 'loops', 'chunk', 'replace'])
def test_old_cache_is_rejected_after_model_or_execution_settings_change(change: str) -> None:
    model = _model(3)
    inputs = torch.randn(1, 2, 16)
    with torch.no_grad():
        cache = model.new_cache()
        model.incremental(inputs, cache)
        if change == 'weights':
            next(model.parameters()).add_(1)
        elif change == 'reload':
            model.load_state_dict(model.state_dict())
        elif change == 'dtype':
            model.bfloat16()
        elif change == 'loops':
            model.loops += 1
        elif change == 'chunk':
            model.config.chunk_size += 1
        else:
            model.norm.weight = nn.Parameter(model.norm.weight.clone())
        with pytest.raises(ProtocolError, match='stale Trace cache'):
            model.incremental(inputs, cache)
        with pytest.raises(ProtocolError, match='stale Trace cache'):
            cache.crop(1)
        assert cache.length == 2


@pytest.mark.parametrize('shape', [(1, 16), (2, 1, 16), (1, 0, 16), (1, 1, 15)])
def test_incremental_rejects_invalid_shapes_without_mutating_history(shape: tuple[int, ...]) -> None:
    model = _model()
    with torch.no_grad():
        cache = model.new_cache()
        with pytest.raises(ProtocolError, match='nonempty unpadded'):
            model.incremental(torch.zeros(shape), cache)
        assert cache.length == 0


def test_incremental_rejects_device_dtype_and_resource_overflow_without_mutation() -> None:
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


def test_padding_skips_history_and_future_tokens_and_other_rows_remain_isolated() -> None:
    torch.manual_seed(711)
    model = _model(3)
    inputs = torch.randn(2, 6, 16, requires_grad=True)
    padding = torch.zeros(2, 6, dtype=torch.bool)
    padding[1] = True
    output = model(inputs, padding)
    changed = inputs.detach().clone()
    changed[0, 4:] = torch.randn(2, 16) * 10
    changed[1] = torch.randn(6, 16) * 10
    other = model(changed, padding)
    torch.testing.assert_close(output[0, :4], other[0, :4], atol=1e-5, rtol=1e-4)
    # With neither RoPE nor convolution, an invalid internal gap never advances
    # recurrent history and must not change the remaining visible sequence.
    spaced = torch.cat((inputs[:, :2], torch.randn(2, 3, 16) * 10, inputs[:, 2:]), dim=1)
    spaced_padding = torch.cat((padding[:, :2], torch.ones(2, 3, dtype=torch.bool),
                                padding[:, 2:]), dim=1)
    spaced_output = model(spaced, spaced_padding)
    torch.testing.assert_close(output[:, :2], spaced_output[:, :2], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(output[:, 2:], spaced_output[:, 5:], atol=1e-5, rtol=1e-4)
    assert torch.count_nonzero(spaced_output[spaced_padding]) == 0
    torch.autograd.backward((output * torch.randn_like(output)).sum())
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    assert torch.count_nonzero(inputs.grad[padding]) == 0


def test_shared_loops_keep_initial_inputs_and_every_parameter_trainable() -> None:
    torch.manual_seed(713)
    single, looped = _model(), _model(3)
    looped.load_state_dict(single.state_dict())
    assert single.state_dict().keys() == looped.state_dict().keys()
    assert sum(p.numel() for p in single.parameters()) == sum(p.numel() for p in looped.parameters())
    inputs = torch.randn(2, 5, 16, requires_grad=True)
    padding = torch.zeros(2, 5, dtype=torch.bool)
    output = looped(inputs, padding)
    assert not torch.allclose(output, single(inputs, padding))
    torch.autograd.backward((output * torch.randn_like(output)).sum())
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    assert torch.count_nonzero(inputs.grad) > 0
    for parameter in looped.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0


@pytest.mark.parametrize('device', ['cpu', 'mps'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_checkpoint_matches_plain_forward_and_every_training_gradient(
    device: str, dtype: torch.dtype,
) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    torch.manual_seed(715)
    plain, recomputed = _model(2).to(device).train(), _model(2).to(device).train()
    recomputed.load_state_dict(plain.state_dict())
    recomputed.activation_checkpointing = True
    inputs = torch.randn(2, 7, 16, device=device)
    padding = torch.zeros(2, 7, dtype=torch.bool, device=device)
    padding[0, 4:] = True
    weight = torch.randn_like(inputs)
    outputs = []
    for model in (plain, recomputed):
        with torch.autocast(device, dtype=dtype, enabled=dtype == torch.bfloat16):
            output = model(inputs, padding)
            loss = (output * weight).sum()
        torch.autograd.backward(loss)
        outputs.append(output)
    torch.testing.assert_close(outputs[0], outputs[1], atol=1e-5, rtol=1e-4)
    for actual, expected in zip(plain.parameters(), recomputed.parameters(), strict=True):
        assert actual.grad is not None and expected.grad is not None
        assert torch.isfinite(actual.grad).all()
        torch.testing.assert_close(actual.grad, expected.grad, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize('device', ['cpu', 'mps'])
def test_autocast_cache_accepts_master_and_compute_dtype_inputs_and_replays_crop(device: str) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    torch.manual_seed(717)
    model = _model(2).to(device)
    scene = torch.randn(1, 3, 16, device=device)
    action = torch.randn(1, 2, 16, device=device, dtype=torch.bfloat16)
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
        cache = model.new_cache()
        actual_scene = model.incremental(scene, cache)
        torch.testing.assert_close(actual_scene, _full(model, scene), atol=0.003, rtol=0.02)
        actual_action = model.incremental(action, cache)
        expected = _full(model, torch.cat((scene, action), dim=1))[:, 3:]
        torch.testing.assert_close(actual_action, expected, atol=0.02, rtol=0.02)
        cache.crop(4)
        actual = model.incremental(action[:, 1:], cache)
        torch.testing.assert_close(actual, actual_action[:, 1:], atol=0.003, rtol=0.02)
        with pytest.raises(ProtocolError, match='device and dtype'):
            model.incremental(scene.half(), cache)
    with torch.no_grad(), pytest.raises(ProtocolError, match='stale Trace cache'):
        model.incremental(scene, cache)


def test_full_forward_and_cache_do_not_modify_serialized_weights() -> None:
    torch.manual_seed(719)
    model, reloaded = _model(3), _model(3)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    inputs = torch.randn(1, 7, 16)
    with torch.no_grad():
        cache = model.new_cache()
        model.incremental(inputs, cache)
        expected = _full(model, inputs)
        assert cache.length == 7
        cache.crop(3)
        reloaded.load_state_dict(model.state_dict())
        torch.testing.assert_close(_full(reloaded, inputs), expected, atol=0, rtol=0)
    assert before.keys() == model.state_dict().keys()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)


def test_discarded_transaction_restores_prefix_and_later_branch_matches_full_sequence() -> None:
    torch.manual_seed(721)
    model = _model(3)
    prefix, predicted, teacher = (torch.randn(1, n, 16) for n in (3, 2, 4))
    with torch.no_grad():
        cache = model.new_cache()
        model.incremental(prefix, cache)
        with cache.transaction(commit=False):
            speculative = model.incremental(predicted, cache)
            assert cache.length == 5
            torch.testing.assert_close(speculative,
                                       _full(model, torch.cat((prefix, predicted), dim=1))[:, 3:],
                                       atol=1e-5, rtol=1e-4)
        assert cache.length == 3
        with cache.transaction():
            actual = model.incremental(teacher, cache)
        assert cache.length == 7
        torch.testing.assert_close(actual, _full(model, torch.cat((prefix, teacher), dim=1))[:, 3:],
                                   atol=1e-5, rtol=1e-4)


def test_transaction_rolls_back_without_replaying_a_persistently_failing_layer() -> None:
    torch.manual_seed(723)
    model = _model(3)
    inputs = torch.randn(1, 7, 16)
    with torch.no_grad():
        cache = model.new_cache()
        model.incremental(inputs[:, :3], cache)

        def fail(module: nn.Module, args: tuple[object, ...], output: object) -> None:
            raise RuntimeError('persistent layer failure')

        hook = None
        try:
            with pytest.raises(RuntimeError, match='persistent layer failure'):
                with cache.transaction():
                    model.incremental(inputs[:, 3:5], cache)
                    hook = model.layers[0].register_forward_hook(fail)
                    model.incremental(inputs[:, 5:], cache)
            assert cache.length == 3
        finally:
            if hook is not None:
                hook.remove()
        actual = model.incremental(inputs[:, 3:], cache)
        torch.testing.assert_close(actual, _full(model, inputs)[:, 3:], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize('error', [RuntimeError, KeyboardInterrupt])
def test_transaction_restores_prefix_after_any_aborted_scope(error: type[BaseException]) -> None:
    model = _model()
    inputs = torch.randn(1, 4, 16)
    with torch.no_grad():
        cache = model.new_cache()
        model.incremental(inputs[:, :2], cache)
        with pytest.raises(error):
            with cache.transaction():
                model.incremental(inputs[:, 2:], cache)
                raise error('aborted inference')
        assert cache.length == 2
        actual = model.incremental(inputs[:, 2:], cache)
        torch.testing.assert_close(actual, _full(model, inputs)[:, 2:], atol=1e-5, rtol=1e-4)

"""Independent online histories share computation without sharing state."""

from contextlib import ExitStack

import pytest
import torch
from torch import Tensor, nn

from game.observation import ProtocolError
from policy.gdn2_trace import GDN2TraceBackbone, GDN2TraceCache
from policy.trace_backbone import TraceBackbone, TraceState


def _model(backend: str) -> TraceBackbone | GDN2TraceBackbone:
    torch.set_num_threads(2)
    if backend == 'gdn2':
        return GDN2TraceBackbone(dimension=16, heads=2, layers=2, loops=2,
                                 max_tokens=40, key_dimension=5, value_dimension=7,
                                 chunk_size=4).eval()
    return TraceBackbone(dimension=16, heads=2, layers=2, loops=2, max_tokens=40).eval()


@pytest.mark.parametrize('backend', ['sdpa', 'gdn2'])
@pytest.mark.parametrize('amp', [False, True])
@pytest.mark.parametrize('device', ['cpu', 'mps'])
def test_ragged_cached_batch_reordering_crop_and_full_prefix_agree(
    backend: str, amp: bool, device: str,
) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    torch.manual_seed(791)
    model = _model(backend).to(device)
    histories = [torch.randn(1, count, 16, device=device) for count in (2, 5, 1)]
    additions = [torch.randn(1, count, 16, device=device) for count in (3, 1, 2)]
    seen_batch: list[int] = []

    def capture(module: nn.Module, args: tuple[object, ...], output: object) -> None:
        assert isinstance(args[0], Tensor)
        seen_batch.append(args[0].shape[0])

    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
        caches = [model.new_cache() for _ in histories]
        references = [model.new_cache() for _ in histories]
        expected = [model.incremental(values, cache)
                    for values, cache in zip(histories, references, strict=True)]
        hook = model.layers[0].register_forward_hook(capture)
        try:
            actual = model.incremental_batch(histories, caches)
        finally:
            hook.remove()
        assert seen_batch and set(seen_batch) == {len(histories)}
        atol, rtol = (0.03, 0.03) if amp else (3e-6, 3e-5)
        for left, right in zip(actual, expected, strict=True):
            torch.testing.assert_close(left, right, atol=atol, rtol=rtol)
        order = [2, 0, 1]
        actual = model.incremental_batch([additions[i] for i in order],
                                         [caches[i] for i in order])
        for index, left in zip(order, actual, strict=True):
            right = model.incremental(additions[index], references[index])
            torch.testing.assert_close(left, right, atol=atol, rtol=rtol)
            complete = torch.cat((histories[index], additions[index]), dim=1)
            full = model(complete, torch.zeros(complete.shape[:2], device=device, dtype=torch.bool))
            torch.testing.assert_close(left, full[:, -left.shape[1]:], atol=atol, rtol=rtol)
            assert caches[index].length == complete.shape[1]
            caches[index].crop(1)
        fresh = [torch.randn(1, 2, 16, device=device) for _ in histories]
        actual = model.incremental_batch(fresh, caches)
        for index, left in enumerate(actual):
            complete = torch.cat((histories[index][:, :1], fresh[index]), dim=1)
            right = model(complete, torch.zeros(complete.shape[:2], device=device, dtype=torch.bool))
            torch.testing.assert_close(left, right[:, -2:], atol=atol, rtol=rtol)
            assert caches[index].length == 3
        if backend == 'gdn2':
            for cache in caches:
                assert isinstance(cache, GDN2TraceCache) and cache._states is not None
                assert all(state.dtype == torch.float32 for loop in cache._states for state in loop)


@pytest.mark.parametrize('backend', ['sdpa', 'gdn2'])
def test_batch_append_stages_all_cache_changes_and_transactions_remain_independent(
    backend: str,
) -> None:
    torch.manual_seed(793)
    model = _model(backend)
    histories = [torch.randn(1, count, 16) for count in (2, 4)]
    additions = [torch.randn(1, count, 16) for count in (1, 3)]
    with torch.no_grad():
        caches = [model.new_cache() for _ in histories]
        model.incremental_batch(histories, caches)
        expected_lengths = [cache.length for cache in caches]

        def fail(module: nn.Module, args: tuple[object, ...], output: object) -> None:
            raise RuntimeError('failed after computing cached layers')

        hook = model.norm.register_forward_hook(fail)
        try:
            with pytest.raises(RuntimeError, match='failed after computing'):
                model.incremental_batch(additions, caches)
        finally:
            hook.remove()
        assert [cache.length for cache in caches] == expected_lengths
        with ExitStack() as transactions:
            for cache in caches:
                transactions.enter_context(cache.transaction(commit=False))
            transient = model.incremental_batch(additions, caches)
        assert [cache.length for cache in caches] == expected_lengths
        actual = model.incremental_batch(additions, caches)
        for left, right in zip(actual, transient, strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        for history, values, output in zip(histories, additions, actual, strict=True):
            complete = torch.cat((history, values), dim=1)
            expected = model(complete, torch.zeros(complete.shape[:2], dtype=torch.bool))
            torch.testing.assert_close(output, expected[:, -values.shape[1]:], atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize('backend', ['sdpa', 'gdn2'])
def test_batch_validation_does_not_mutate_an_earlier_valid_cache(backend: str) -> None:
    model = _model(backend)
    with torch.no_grad():
        caches: list[TraceState] = [model.new_cache(), model.new_cache()]
        inputs = [torch.randn(1, 2, 16), torch.randn(1, 3, 16)]
        assert model.incremental_batch([], []) == []
        with pytest.raises(ProtocolError, match='batch size mismatch'):
            model.incremental_batch(inputs, caches[:1])
        with pytest.raises(ProtocolError, match='distinct caches'):
            model.incremental_batch(inputs, [caches[0], caches[0]])
        with pytest.raises(ProtocolError, match='nonempty unpadded'):
            model.incremental_batch([inputs[0], inputs[1][..., :15]], caches)
        assert [cache.length for cache in caches] == [0, 0]
        model.incremental_batch(inputs, caches)
        with pytest.raises(ProtocolError, match='resource limit'):
            model.incremental_batch([inputs[0], torch.randn(1, 40, 16)], caches)
        assert [cache.length for cache in caches] == [2, 3]

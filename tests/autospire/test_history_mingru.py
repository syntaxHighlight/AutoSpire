from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from autospire.torch_model.history import HistoryEncoder, RecurrentPrefix
from autospire.torch_model.layers import policy_linear
from kernels.torch_device import default_device


@pytest.fixture(params=[
    "cpu",
    pytest.param(
        "mps",
        marks=(
            pytest.mark.metal,
            pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal/MPS unavailable"),
        ),
    ),
])
def torch_device(request: pytest.FixtureRequest) -> torch.device:
    return torch.device(request.param)


def _equal(actual: torch.Tensor, expected: torch.Tensor, *, atol: float = 1e-5, rtol: float = 1e-5) -> None:
    np.testing.assert_allclose(
        actual.detach().float().cpu().numpy(),
        expected.detach().float().cpu().numpy(),
        atol=atol, rtol=rtol,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("slots", [1, 2, 3])
def test_history_pooling_matches_independent_steps_and_gradients(dtype: torch.dtype, slots: int) -> None:
    device = default_device()
    torch.manual_seed(23)
    model = HistoryEncoder(width=16, heads=4, layers=1, slots=slots, input_width=7).to(device)
    actions = torch.randn((3, 7), device=device).to(dtype)
    changes = torch.randn((5, 7), device=device).to(dtype)

    def packed(action_rows: torch.Tensor, change_rows: torch.Tensor) -> torch.Tensor:
        return model.encode_steps(action_rows, change_rows, (0, 1, 1, 5))

    def independent(action_rows: torch.Tensor, change_rows: torch.Tensor) -> torch.Tensor:
        queries = model.pooling_queries.to(dtype).unsqueeze(0)
        attn = model.pooling_attention
        heads = attn.num_heads
        head_dim = model.width // heads
        records = (
            torch.cat((action_rows[:1], change_rows[:1]), dim=0),
            action_rows[1:2],
            torch.cat((action_rows[2:], change_rows[1:]), dim=0),
        )
        outputs = []
        for rows in records:
            q = policy_linear(attn.query_proj, queries).reshape(1, slots, heads, head_dim).transpose(1, 2).float()
            k = policy_linear(attn.key_proj, rows.unsqueeze(0)).reshape(1, len(rows), heads, head_dim).transpose(1, 2).float()
            v = policy_linear(attn.value_proj, rows.unsqueeze(0)).reshape(1, len(rows), heads, head_dim).transpose(1, 2).float()
            attended = F.scaled_dot_product_attention(q, k, v, scale=head_dim**-0.5)
            pooled = attended.transpose(1, 2).reshape(1, slots, model.width).to(dtype)
            outputs.append(queries + policy_linear(attn.out_proj, pooled))
        return torch.cat(outputs, dim=0)

    seed = torch.randn((3, slots, 16), device=device).to(dtype)
    a_p, c_p = actions.detach().clone().requires_grad_(True), changes.detach().clone().requires_grad_(True)
    pooled = packed(a_p, c_p)
    grads = torch.autograd.grad(pooled, (a_p, c_p), grad_outputs=seed)

    a_r, c_r = actions.detach().clone().requires_grad_(True), changes.detach().clone().requires_grad_(True)
    expected = independent(a_r, c_r)
    reference_grads = torch.autograd.grad(expected, (a_r, c_r), grad_outputs=seed)

    tolerance = 0.015 if dtype == torch.bfloat16 else 1e-5
    assert pooled.dtype == expected.dtype == dtype
    _equal(pooled, expected, atol=tolerance)
    for grad, reference in zip(grads, reference_grads, strict=True):
        _equal(grad, reference, atol=tolerance)


def test_packed_history_discards_padded_readouts() -> None:
    device = default_device()
    model = HistoryEncoder(width=1, heads=1, layers=1, slots=1, output_width=2).to(device)
    layer = model.mingru.layers[0]
    assert isinstance(layer, nn.Linear)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.0], [1.0]], dtype=torch.float32, device=device))
        layer.bias.zero_()
        model.readout.weight.copy_(torch.tensor([[3e38], [3e38]], dtype=torch.float32, device=device))
        model.readout.bias.copy_(torch.tensor([3e38, 3e38], dtype=torch.float32, device=device))
    short = torch.tensor([[[-3.0]]], dtype=torch.float32, device=device)
    long = torch.tensor([[[-3.0]], [[-3.0]]], dtype=torch.float32, device=device)
    padded_prefix = model._project_readout(
        model._scan_prefix_batch(torch.tensor([[[[-3.0]], [[0.0]]]], dtype=torch.float32, device=device)),
    )
    assert torch.all(torch.isinf(padded_prefix[0, 1])).item()

    packed_short, packed_long = model.read_packed((short, long))
    assert packed_short.shape == (2, 1, 2)
    assert packed_long.shape == (3, 1, 2)
    contraction = (packed_short[1:] * 1e-37).sum() + (packed_long[1:] * 1e-37).sum()
    expected = torch.stack([
        model.read_packed((short,))[0][-1],
        model.read_packed((short,))[0][-1],
        model.read_packed((long,))[0][-1],
    ])
    _equal(contraction, (expected * 1e-37).sum())


def test_history_slots_match_independent_scans_with_shared_weights(torch_device: torch.device) -> None:
    torch.manual_seed(17)
    model = HistoryEncoder(width=8, heads=2, layers=2, slots=3).to(torch_device)
    assert isinstance(model.readout_norm, nn.RMSNorm)
    assert isinstance(model.readout, nn.Linear)
    vectors = torch.randn((5, 3, 8), device=torch_device)
    raw = torch.stack([model.mingru(vectors[:, slot].unsqueeze(0))[0][0] for slot in range(3)], dim=1)
    expected = model._project_readout(raw)
    _equal(model.read_packed((vectors,))[0][1:], expected)

    first, second = model.extend_recurrent_caches([
        RecurrentPrefix(None, list(vectors)), RecurrentPrefix(None, list(-vectors)),
    ])
    _equal(first.latest, expected[-1])
    _equal(second.latest, model.read_packed((-vectors,))[0][-1])
    assert model.cache_bytes(torch.float32) == (2 * 3 * 8 + 3 * 8) * 4


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mingru_packed_readouts_match_online_ragged_caches(
    torch_device: torch.device, dtype: torch.dtype,
) -> None:
    torch.manual_seed(12)
    model = HistoryEncoder(width=16, heads=2, layers=2, slots=3, output_width=12).to(torch_device)
    tokens = torch.randn((41, 3, 16), device=torch_device).to(dtype)
    shorter = torch.randn((3, 3, 16), device=torch_device).to(dtype)
    full, blank, small = model.read_packed([tokens, shorter[:0], shorter])
    assert (full.shape, blank.shape, small.shape) == ((42, 3, 12), (1, 3, 12), (4, 3, 12))
    assert torch.equal(blank, torch.zeros((1, 3, 12), dtype=dtype, device=torch_device))
    assert torch.equal(full[:1], blank)
    tolerance = 0.01 if dtype == torch.bfloat16 else 1e-5

    initial, = model.extend_recurrent_caches([RecurrentPrefix(None, [tokens[0]])])
    second, first, different_length = model.extend_recurrent_caches([
        RecurrentPrefix(initial, list(tokens[1:3])),
        RecurrentPrefix(None, list(shorter[:2])),
        RecurrentPrefix(None, list(shorter)),
    ])
    _equal(second.latest, full[3], atol=tolerance)
    _equal(first.latest, small[2], atol=tolerance)
    _equal(different_length.latest, small[3], atol=tolerance)
    cache = second
    for index in range(3, 11):
        cache, = model.extend_recurrent_caches([RecurrentPrefix(cache, [tokens[index]])])
        _equal(cache.latest, full[index + 1], atol=tolerance)

    cache, = model.extend_recurrent_caches([RecurrentPrefix(cache, list(tokens[11:35]))])
    _equal(cache.latest, full[35], atol=tolerance)
    cache, = model.extend_recurrent_caches([RecurrentPrefix(cache, list(tokens[35:]))])
    _equal(cache.latest, full[-1], atol=tolerance)

    assert len(cache.recurrent) == 2
    assert all(state.shape == (3, 16) and state.dtype == torch.float32 for state in cache.recurrent)
    assert cache.latest.dtype == dtype
    assert model.cache_bytes(dtype) == 2 * 3 * 16 * 4 + 3 * 12 * dtype.itemsize
    _equal(model.read_packed((tokens,))[0][-1], full[-1], atol=tolerance)
    _equal(model.read_packed((shorter,))[0][-1], small[-1], atol=tolerance)

    _, initial_states = model.mingru(tokens[:3].transpose(0, 1))
    suffix, final_states = model.mingru(tokens[3:].transpose(0, 1), initial_states)
    _equal(suffix[:, -1], cache.recurrent[-1].to(dtype), atol=tolerance)
    for actual, online in zip(final_states, cache.recurrent, strict=True):
        _equal(actual, online, atol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mingru_packed_vjp_matches_sequential_cached_readout(
    torch_device: torch.device, dtype: torch.dtype,
) -> None:
    torch.manual_seed(19)
    model = HistoryEncoder(width=8, heads=2, layers=2, slots=2, output_width=12).to(torch_device)
    tracked_names = (
        "mingru.layers.0.weight", "mingru.layers.0.bias",
        "mingru.layers.1.weight", "mingru.layers.1.bias",
        "readout_norm.weight", "readout.weight", "readout.bias",
    )
    tracked_params = {name: param for name, param in model.named_parameters() if name in tracked_names}
    assert set(tracked_params) == set(tracked_names)

    lengths = (7, 4)
    batch = torch.randn((len(lengths), max(lengths), 2, 8), device=torch_device).to(dtype)
    probes = torch.randn((len(lengths), max(lengths), 2, 12), device=torch_device)

    def run_packed(vectors: torch.Tensor) -> torch.Tensor:
        histories = model.read_packed([vectors[i, :length] for i, length in enumerate(lengths)])
        return sum(
            ((history[1:].float() * probes[i, :length]).sum() for i, (history, length) in
             enumerate(zip(histories, lengths, strict=True))),
            start=torch.zeros((), dtype=torch.float32, device=torch_device),
        )

    def run_online(vectors: torch.Tensor) -> torch.Tensor:
        result = torch.zeros((), dtype=torch.float32, device=torch_device)
        for episode, length in enumerate(lengths):
            cache = None
            for index in range(length):
                cache, = model.extend_recurrent_caches([RecurrentPrefix(cache, [vectors[episode, index]])])
                result = result + (cache.latest.float() * probes[episode, index]).sum()
        return result

    model.zero_grad()
    packed_vec = batch.detach().clone().requires_grad_(True)
    actual = run_packed(packed_vec)
    actual.backward()
    assert packed_vec.grad is not None
    vector_grads = packed_vec.grad.detach().clone()
    gradients = {name: param.grad.detach().clone() for name, param in tracked_params.items() if param.grad is not None}

    model.zero_grad()
    online_vec = batch.detach().clone().requires_grad_(True)
    reference = run_online(online_vec)
    reference.backward()
    assert online_vec.grad is not None
    expected_vectors = online_vec.grad.detach().clone()
    expected = {name: param.grad.detach().clone() for name, param in tracked_params.items() if param.grad is not None}

    # Batched and stepwise BF16 readouts accumulate gradients in different orders
    # before reaching the FP32 parameter tree (BF16 ULP is 2^-7 ~ 0.0078 relative).
    atol = 0.06 if dtype == torch.bfloat16 else 1e-5
    rtol = 0.01 if dtype == torch.bfloat16 else 1e-5
    _equal(actual, reference, atol=atol, rtol=rtol)
    _equal(vector_grads, expected_vectors, atol=atol, rtol=rtol)
    _equal(vector_grads[1, lengths[1]:], torch.zeros_like(vector_grads[1, lengths[1]:]), atol=0, rtol=0)
    assert gradients.keys() == expected.keys() == set(tracked_names)
    for name, gradient in gradients.items():
        assert torch.any(gradient != 0).item()
        _equal(gradient, expected[name], atol=atol, rtol=rtol)


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_history_reuses_bound_layout_with_ragged_prefix_gradients(device: str) -> None:
    from autospire.torch_model.history import PreparedEpisodes

    torch.manual_seed(513)
    model = HistoryEncoder(width=16, heads=2, layers=2, slots=3, output_width=12).to(device)
    lengths = (0, 2, 5, 0, 1)
    actions = torch.randn((8, 16), device=device, requires_grad=True)
    changes = torch.randn((7, 16), device=device, requires_grad=True)
    starts = (0, 1, 1, 1, 3, 4, 4, 7, 7)
    layout = PreparedEpisodes.from_lengths(lengths)
    plan = model.prepare_steps(starts)
    with torch.no_grad():
        model.refresh_pool_cache()
        frozen = model.encode_steps(actions, changes, starts, plan)
        frozen_readouts = model.read_vectors(frozen, lengths, layout=layout)
    gather, attention, bound = plan.gather, plan.attention, layout.bound
    assert gather is not None and attention is not None and bound is not None
    actual = model.read_vectors(model.encode_steps(actions, changes, starts, plan), lengths, layout=layout)
    assert plan.gather is gather and plan.attention is attention and layout.bound is bound
    model.clear_pool_cache()
    reference = model.read_packed(model.encode_steps(actions, changes, starts).split(lengths))
    probes = [torch.randn_like(row) for row in reference]
    for cached, result, expected in zip(frozen_readouts, actual, reference, strict=True):
        torch.testing.assert_close(cached, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(result, expected)
    variables = (actions, changes, *model.parameters())
    grads = torch.autograd.grad(torch.cat(actual), variables, torch.cat(probes))
    expected_grads = torch.autograd.grad(torch.cat(reference), variables, torch.cat(probes))
    for grad, expected in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(grad, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
@torch.inference_mode()
def test_single_step_carry_and_readout_match_mixed_ragged_runs(device: str) -> None:
    torch.manual_seed(97)
    # Non-power-of-two width exercises inactive lanes of the fused RMS reduction.
    encoder = HistoryEncoder(width=48, heads=3, layers=2, slots=4, output_width=16).to(device)
    prior, current = torch.randn((2, 3, 4, 48), device=device)
    initial = encoder.extend_recurrent_packed([None] * 3, prior, (1, 1, 1))
    caches = [initial[2], None, initial[0]]
    actual = encoder.extend_recurrent_packed(caches, current, (1, 1, 1))
    for index, previous in enumerate(caches):
        rows = current[index].unsqueeze(1)
        expected, states = encoder.mingru(rows, previous.recurrent if previous is not None else None)
        expected_readout = encoder.readout(encoder.readout_norm(expected[:, 0]))
        torch.testing.assert_close(actual[index].latest, expected_readout, atol=1e-5, rtol=1e-5)
        for carry, reference in zip(actual[index].recurrent, states, strict=True):
            torch.testing.assert_close(carry, reference, atol=1e-5, rtol=1e-5)

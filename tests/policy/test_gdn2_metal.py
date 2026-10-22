"""Production GDN-2 operator numerical and training contract."""

from typing import Callable

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from policy.gdn2 import gdn2
from policy.gdn2_reference import gdn2_recurrent_reference


def _metal_inputs(
    *,
    batch: int,
    time: int,
    heads: int,
    key_dimension: int,
    value_dimension: int,
    dtype: torch.dtype = torch.float32,
    normalize_qk: bool = False,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device="cpu").manual_seed(1234 + time + key_dimension)
    shape = (batch, time, heads, key_dimension)
    value_shape = (batch, time, heads, value_dimension)
    initial_shape = (batch, heads, key_dimension, value_dimension)
    q = torch.randn(shape, generator=generator, dtype=torch.float32).to(dtype)
    k = torch.randn(shape, generator=generator, dtype=torch.float32).to(dtype)
    if normalize_qk:
        q = torch.nn.functional.normalize(q.float(), dim=-1).to(dtype)
        k = torch.nn.functional.normalize(k.float(), dim=-1).to(dtype)
    v = torch.randn(value_shape, generator=generator, dtype=torch.float32).to(dtype)
    decay = -torch.rand(shape, generator=generator, dtype=torch.float32) * 0.2
    erase = torch.rand(shape, generator=generator, dtype=torch.float32)
    write = torch.rand(value_shape, generator=generator, dtype=torch.float32)
    initial = torch.randn(initial_shape, generator=generator, dtype=torch.float32) * 0.2
    return tuple(
        tensor.to(device).requires_grad_() for tensor in (q, k, v, decay, erase, write, initial)
    )


def _cpu_leaf(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to("cpu").requires_grad_()


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("loss_on", ["output", "state", "both"])
def test_partial_losses_preserve_all_input_gradients(
    device: str, dtype: torch.dtype, checkpointed: bool, loss_on: str,
) -> None:
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS required")
    inputs = _metal_inputs(
        batch=2, time=9, heads=1, key_dimension=3, value_dimension=5,
        dtype=dtype, normalize_qk=True, device=torch.device(device),
    )
    reference_inputs = tuple(_cpu_leaf(tensor) for tensor in inputs)
    padding = torch.zeros((2, 9), dtype=torch.bool, device=device)
    padding[0, 2::3] = True
    padding[1] = True

    def run(*values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q, k, v, decay, erase, write, initial = values
        return gdn2(q, k, v, decay, erase, write, initial, padding=padding, chunk_size=4)

    actual = checkpoint(run, *inputs, use_reentrant=False) if checkpointed else run(*inputs)
    cq, ck, cv, cd, ce, cw, ci = reference_inputs
    expected = gdn2_recurrent_reference(cq, ck, cv, cd, ce, cw, ci, padding=padding.cpu())

    def loss(values: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        if loss_on == "output":
            return values[0].float().square().sum()
        if loss_on == "state":
            return values[1].square().sum()
        return values[0].float().square().sum() + values[1].square().sum()

    actual_gradients = torch.autograd.grad(loss(actual), inputs)
    expected_gradients = torch.autograd.grad(loss(expected), reference_inputs)
    tolerance = (2e-2, 3e-3) if dtype == torch.bfloat16 else (1e-4, 1e-5)
    for got, want in zip((*actual, *actual_gradients),
                         (*expected, *expected_gradients), strict=True):
        torch.testing.assert_close(got.cpu(), want, rtol=tolerance[0], atol=tolerance[1])


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
@pytest.mark.parametrize("chunk_size", [64, 128])
def test_large_chunks_fit_metal_shared_memory(chunk_size: int) -> None:
    inputs = _metal_inputs(
        batch=1, time=chunk_size + 1, heads=2, key_dimension=128,
        value_dimension=96, normalize_qk=True, device=torch.device("mps"),
    )
    _compare_metal_and_recurrent(inputs, chunk_size=chunk_size)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_large_key_dimension_uses_tiled_state_storage() -> None:
    inputs = _metal_inputs(
        batch=1, time=33, heads=1, key_dimension=257,
        value_dimension=3, normalize_qk=True, device=torch.device("mps"),
    )
    _compare_metal_and_recurrent(inputs)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("time", "chunk_size"), [(129, 32), (193, 32), (13, 3)])
def test_bucket_padding_keeps_final_state_and_all_input_gradients(
    dtype: torch.dtype, time: int, chunk_size: int,
) -> None:
    inputs = _metal_inputs(
        batch=2, time=time, heads=1, key_dimension=5,
        value_dimension=3, normalize_qk=True, dtype=dtype, device=torch.device("mps"),
    )
    padding = torch.zeros((2, time), device="mps", dtype=torch.bool)
    padding[0, 2::7] = True
    padding[1] = True
    _compare_metal_and_recurrent(
        inputs, padding=padding, chunk_size=chunk_size,
        rtol=2e-2 if dtype == torch.bfloat16 else 1e-4,
        atol=2e-2 if dtype == torch.bfloat16 else 1e-5,
    )


def _compare_metal_and_recurrent(
    inputs: tuple[torch.Tensor, ...],
    *,
    padding: torch.Tensor | None = None,
    chunk_size: int = 32,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    operation: Callable[[tuple[torch.Tensor, ...]], tuple[torch.Tensor, torch.Tensor]]
    | None = None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
    cpu_inputs = tuple(_cpu_leaf(tensor) for tensor in inputs)
    q, k, v, decay, erase, write, initial = inputs
    cq, ck, cv, cd, ce, cw, ci = cpu_inputs
    cpu_padding = None if padding is None else padding.detach().cpu()
    expected = gdn2_recurrent_reference(cq, ck, cv, cd, ce, cw, ci, padding=cpu_padding)
    actual = (
        gdn2(q, k, v, decay, erase, write, initial, padding=padding, chunk_size=chunk_size)
        if operation is None
        else operation(inputs)
    )

    output_weight = torch.linspace(
        -0.7,
        0.9,
        actual[0].numel(),
        device=actual[0].device,
        dtype=torch.float32,
    ).reshape(actual[0].shape)
    state_weight = torch.linspace(
        0.8,
        -0.6,
        actual[1].numel(),
        device=actual[1].device,
        dtype=torch.float32,
    ).reshape(actual[1].shape)
    actual_loss = (actual[0].float() * output_weight).sum() + (actual[1] * state_weight).sum()
    expected_loss = (expected[0].float() * output_weight.cpu()).sum() + (
        expected[1] * state_weight.cpu()
    ).sum()
    actual_gradients = torch.autograd.grad(actual_loss, inputs)
    expected_gradients = torch.autograd.grad(expected_loss, cpu_inputs)

    torch.testing.assert_close(actual[0].cpu(), expected[0], rtol=rtol, atol=atol)
    torch.testing.assert_close(actual[1].cpu(), expected[1], rtol=rtol, atol=atol)
    for got, want in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(got.cpu(), want, rtol=rtol, atol=atol)
    return actual[0], actual[1], actual_gradients


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_metal_single_step_and_state_gradients() -> None:
    device = torch.device("mps")
    q = torch.tensor([[[[2.0]]]], device=device, requires_grad=True)
    k = torch.tensor([[[[0.5]]]], device=device, requires_grad=True)
    v = torch.tensor([[[[3.0]]]], device=device, requires_grad=True)
    decay = torch.zeros_like(q, requires_grad=True)
    erase = torch.full_like(q, 0.4, requires_grad=True)
    write = torch.full_like(v, 0.6, requires_grad=True)
    initial = torch.tensor([[[[4.0]]]], device=device, requires_grad=True)
    output, state = gdn2(q, k, v, decay, erase, write, initial)
    torch.testing.assert_close(output.cpu(), torch.tensor([[[[9.0]]]]))
    torch.testing.assert_close(state.cpu(), torch.tensor([[[[4.5]]]]))
    gradients = torch.autograd.grad(
        output.sum() + state.sum(), (q, k, v, decay, erase, write, initial)
    )
    expected = (4.5, 0.6, 0.9, 10.8, -3.0, 4.5, 2.7)
    for actual, value in zip(gradients, expected, strict=True):
        torch.testing.assert_close(actual.cpu(), torch.full(actual.shape, value))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
@pytest.mark.parametrize(
    ("dtype", "batch", "time", "heads", "key_dimension", "value_dimension"),
    [
        (torch.float32, 2, 9, 2, 3, 5),
        (torch.bfloat16, 1, 7, 1, 5, 3),
    ],
)
def test_metal_matches_recurrent_outputs_and_all_input_gradients(
    dtype: torch.dtype,
    batch: int,
    time: int,
    heads: int,
    key_dimension: int,
    value_dimension: int,
) -> None:
    device = torch.device("mps")
    inputs = _metal_inputs(
        batch=batch,
        time=time,
        heads=heads,
        key_dimension=key_dimension,
        value_dimension=value_dimension,
        dtype=dtype,
        device=device,
    )
    padding = torch.zeros((batch, time), device=device, dtype=torch.bool)
    padding[0, 2] = True
    if batch > 1:
        padding[1] = True
    output, final, _ = _compare_metal_and_recurrent(
        inputs,
        padding=padding,
        chunk_size=4,
        rtol=2e-2 if dtype == torch.bfloat16 else 1e-4,
        atol=3e-3 if dtype == torch.bfloat16 else 1e-5,
    )
    assert output.dtype == dtype
    assert final.dtype == torch.float32


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_metal_empty_and_noncontiguous_inputs_keep_state_and_gradients() -> None:
    device = torch.device("mps")
    empty = _metal_inputs(
        batch=1,
        time=0,
        heads=1,
        key_dimension=3,
        value_dimension=5,
        device=device,
    )
    q, k, v, decay, erase, write, initial = empty
    output, final = gdn2(q, k, v, decay, erase, write, initial)
    gradients = torch.autograd.grad(output.sum() + final.sum(), empty)
    assert output.shape == (1, 0, 1, 5)
    torch.testing.assert_close(final, empty[-1])
    for gradient, tensor in zip(gradients[:-1], empty[:-1], strict=True):
        assert gradient.shape == tensor.shape
        assert torch.count_nonzero(gradient) == 0
    torch.testing.assert_close(gradients[-1], torch.ones_like(empty[-1]))

    contiguous = _metal_inputs(
        batch=1,
        time=11,
        heads=2,
        key_dimension=3,
        value_dimension=5,
        device=device,
    )
    inputs = tuple(tensor.transpose(-1, -2).contiguous().transpose(-1, -2) for tensor in contiguous)
    assert all(not tensor.is_contiguous() for tensor in inputs)
    padding = torch.zeros((1, 11), device=device, dtype=torch.bool)
    padding[:, (1, 6)] = True
    _compare_metal_and_recurrent(inputs, padding=padding, chunk_size=4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
@pytest.mark.parametrize("time", [7, 8, 9])
def test_metal_chunk_edges_match_recurrent(time: int) -> None:
    inputs = _metal_inputs(
        batch=1,
        time=time,
        heads=2,
        key_dimension=3,
        value_dimension=5,
        device=torch.device("mps"),
    )
    _compare_metal_and_recurrent(inputs, chunk_size=8)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
@pytest.mark.xfail(
    strict=True,
    reason=(
        "1024-step unnormalized q/k accumulate small FP32 gradient differences beyond "
        "rtol=1e-4, atol=1e-5; the production layer normalizes q/k before this operator"
    ),
)
def test_metal_unnormalized_long_sequence_strict_tolerance_diagnostic() -> None:
    inputs = _metal_inputs(
        batch=1,
        time=1024,
        heads=1,
        key_dimension=3,
        value_dimension=5,
        device=torch.device("mps"),
    )
    _compare_metal_and_recurrent(inputs, chunk_size=32)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_unnormalized_pressure_has_no_large_norm_drift() -> None:
    # Separate regression guard, not a replacement for the strict diagnostic above.
    # The fixed CPU FP32 chunk-order comparison peaks at 1.764e-6 relative L2;
    # 1e-5 allows modest backend rounding but rejects the former ~5e-3 drift.
    inputs = _metal_inputs(
        batch=1, time=1024, heads=1, key_dimension=3, value_dimension=5,
        device=torch.device("mps"),
    )
    reference_inputs = tuple(_cpu_leaf(tensor) for tensor in inputs)
    q, k, v, decay, erase, write, initial = inputs
    cq, ck, cv, cd, ce, cw, ci = reference_inputs
    actual = gdn2(q, k, v, decay, erase, write, initial)
    reference = gdn2_recurrent_reference(cq, ck, cv, cd, ce, cw, ci)
    weights = (
        torch.linspace(-0.7, 0.9, actual[0].numel()).reshape(actual[0].shape),
        torch.linspace(0.8, -0.6, actual[1].numel()).reshape(actual[1].shape),
    )
    actual_loss = ((actual[0] * weights[0].to("mps")).sum()
                   + (actual[1] * weights[1].to("mps")).sum())
    reference_loss = ((reference[0] * weights[0]).sum()
                      + (reference[1] * weights[1]).sum())
    actual_gradients = torch.autograd.grad(actual_loss, inputs)
    reference_gradients = torch.autograd.grad(reference_loss, reference_inputs)
    for got, want in zip((*actual, *actual_gradients),
                         (*reference, *reference_gradients), strict=True):
        got64, want64 = got.detach().cpu().double(), want.detach().double()
        assert torch.isfinite(got64).all()
        relative_error = (got64 - want64).norm() / want64.norm().clamp_min(1e-30)
        assert relative_error <= 1e-5, float(relative_error)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_metal_long_sequence_matches_recurrent() -> None:
    inputs = _metal_inputs(
        batch=1,
        time=1024,
        heads=1,
        key_dimension=3,
        value_dimension=5,
        normalize_qk=True,
        device=torch.device("mps"),
    )
    _compare_metal_and_recurrent(inputs, chunk_size=32)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_metal_training_length_eight_head_full_gradients_match_recurrent() -> None:
    inputs = _metal_inputs(
        batch=1,
        time=1024,
        heads=8,
        key_dimension=32,
        value_dimension=32,
        normalize_qk=True,
        device=torch.device("mps"),
    )
    _compare_metal_and_recurrent(inputs, chunk_size=32)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_metal_strong_decay_binary_gates_and_padding_match_recurrent() -> None:
    inputs = list(
        _metal_inputs(
            batch=1,
            time=19,
            heads=1,
            key_dimension=7,
            value_dimension=11,
            normalize_qk=True,
            device=torch.device("mps"),
        )
    )
    inputs[3] = torch.full_like(inputs[3], -80.0, requires_grad=True)
    erase = torch.empty_like(inputs[4])
    erase[..., ::2] = 0.0
    erase[..., 1::2] = 1.0
    inputs[4] = erase.requires_grad_()
    write = torch.empty_like(inputs[5])
    write[..., ::2] = 1.0
    write[..., 1::2] = 0.0
    inputs[5] = write.requires_grad_()
    padding = torch.zeros((1, 19), device=torch.device("mps"), dtype=torch.bool)
    padding[:, (3, 11)] = True

    _compare_metal_and_recurrent(
        tuple(inputs),
        padding=padding,
        chunk_size=7,
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_metal_repeated_full_gradient_comparison_is_stable() -> None:
    inputs = _metal_inputs(
        batch=2,
        time=33,
        heads=4,
        key_dimension=32,
        value_dimension=32,
        normalize_qk=True,
        device=torch.device("mps"),
    )
    for _ in range(5):
        _compare_metal_and_recurrent(inputs, chunk_size=32)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
@pytest.mark.parametrize(
    ("key_dimension", "value_dimension"),
    [
        (32, 64),
        (64, 32),
        (96, 96),
        (128, 96),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_metal_representative_aligned_dimensions(
    key_dimension: int,
    value_dimension: int,
    dtype: torch.dtype,
) -> None:
    inputs = _metal_inputs(
        batch=1,
        time=3,
        heads=1,
        key_dimension=key_dimension,
        value_dimension=value_dimension,
        dtype=dtype,
        normalize_qk=True,
        device=torch.device("mps"),
    )
    _compare_metal_and_recurrent(
        inputs,
        chunk_size=2,
        rtol=2e-2 if dtype == torch.bfloat16 else 1e-4,
        atol=3e-3 if dtype == torch.bfloat16 else 1e-5,
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_metal_fullgraph_compile_runs_forward_and_backward(noncontiguous: bool) -> None:
    inputs = _metal_inputs(
        batch=1,
        time=5,
        heads=1,
        key_dimension=3,
        value_dimension=2,
        device=torch.device("mps"),
    )
    if noncontiguous:
        inputs = tuple(
            tensor.detach().transpose(-1, -2).contiguous().transpose(-1, -2).requires_grad_()
            for tensor in inputs
        )
        assert not inputs[-1].is_contiguous()

    def run(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        decay: torch.Tensor,
        erase: torch.Tensor,
        write: torch.Tensor,
        initial: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return gdn2(q, k, v, decay, erase, write, initial, chunk_size=4)

    compiled = torch.compile(run, fullgraph=True)
    output, final, gradients = _compare_metal_and_recurrent(
        inputs,
        operation=lambda values: compiled(*values),
    )
    assert output.shape == inputs[2].shape
    assert final.shape == inputs[-1].shape
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_metal_activation_checkpoint_recomputes_with_matching_gradients() -> None:
    inputs = _metal_inputs(
        batch=1,
        time=9,
        heads=1,
        key_dimension=3,
        value_dimension=2,
        device=torch.device("mps"),
    )

    def run(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        decay: torch.Tensor,
        erase: torch.Tensor,
        write: torch.Tensor,
        initial: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return gdn2(q, k, v, decay, erase, write, initial, chunk_size=4)

    expected = run(*inputs)
    expected_gradients = torch.autograd.grad(
        expected[0].square().sum() + expected[1].square().sum(),
        inputs,
    )
    actual = checkpoint(run, *inputs, use_reentrant=False)
    actual_gradients = torch.autograd.grad(
        actual[0].square().sum() + actual[1].square().sum(),
        inputs,
    )
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    for got, want in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
